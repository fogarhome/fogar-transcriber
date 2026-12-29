#include <gtest/gtest.h>
#include "whisper/TranscriptionPipeline.h"
#include "whisper/InferenceLimiter.h"
#include "whisper/InferenceStats.h"
#include "whisper/StatePool.h"
#include "log/WhisperLog.h"

#include <whisper.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef PROJECT_ROOT
#define PROJECT_ROOT "."
#endif

using namespace std::chrono_literals;

namespace {

constexpr int kRate = 16000;

class ScriptedVad : public FrameVad {
public:
    std::vector<float> probabilities(const float* samples, int n_frames) override {
        std::vector<float> p;
        for (int i = 0; i < n_frames; ++i) {
            p.push_back(samples[static_cast<size_t>(i) * kFrameSamples] >= 0.9f ? 0.9f : 0.05f);
        }
        return p;
    }
};

// Records every call. By default answers " c<n>" with the chunk length in tenths of a
// second, so texts tell chunks apart; `respond` overrides that (and may throw).
struct FakeDecoderLog {
    std::mutex m;
    std::vector<size_t> sizes;           // chunk decodes only
    std::vector<std::string> prompts;    // chunk decodes only
    int partial_calls = 0;
    std::function<std::string(size_t samples, int call)> respond;
    std::function<std::vector<text::WordProb>(const std::string& text)> words;   // per-word probabilities of a chunk's text
    // Set before the pipeline starts. With block_partials a partial decode runs until its abort
    // check fires (then returns "", like WhisperChunkDecoder) or partial_block elapses, so a
    // test that fails waits a few seconds instead of hanging.
    bool block_partials = false;
    std::chrono::milliseconds partial_block{5000};
    std::function<void()> chunk_hook;    // runs before each chunk decode, outside the lock (may block)
    std::atomic<int> partials_started{0};
    std::atomic<int> partials_aborted{0};
    std::atomic<int> chunks_with_abort{0};   // chunk decodes given a non-empty abort check

    std::vector<size_t> chunkSizes() { std::lock_guard<std::mutex> l(m); return sizes; }
    int partials() { std::lock_guard<std::mutex> l(m); return partial_calls; }
};

class FakeDecoder : public ChunkDecoder {
public:
    explicit FakeDecoder(std::shared_ptr<FakeDecoderLog> log, std::chrono::milliseconds delay = 0ms)
        : log_(std::move(log)), delay_(delay) {}
    std::string decode(const std::vector<float>& audio, const std::string& prompt, bool partial,
                       const AbortCheck& abort) override {
        std::this_thread::sleep_for(delay_);
        if (partial && log_->block_partials) {
            ++log_->partials_started;
            const auto deadline = std::chrono::steady_clock::now() + log_->partial_block;
            while (!(abort && abort()) && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
            if (abort && abort()) {
                ++log_->partials_aborted;
                return {};
            }
        }
        if (!partial) {
            if (abort) ++log_->chunks_with_abort;
            if (log_->chunk_hook) log_->chunk_hook();
        }
        std::lock_guard<std::mutex> l(log_->m);
        if (partial) {
            ++log_->partial_calls;
        } else {
            log_->sizes.push_back(audio.size());
            log_->prompts.push_back(prompt);
        }
        const std::string text = log_->respond ? log_->respond(audio.size(), static_cast<int>(log_->sizes.size()))
                                               : " c" + std::to_string(audio.size() * 10 / kRate);
        words_ = log_->words ? log_->words(text) : std::vector<text::WordProb>{};
        return text;
    }
    const std::vector<text::WordProb>& lastWords() const override { return words_; }
private:
    std::vector<text::WordProb> words_;
    std::shared_ptr<FakeDecoderLog> log_;
    std::chrono::milliseconds delay_;
};

std::vector<float> tone(double s, float v = 1.0f) { return std::vector<float>(static_cast<size_t>(s * kRate), v); }

template <class Pred>
bool waitFor(Pred pred, std::chrono::milliseconds timeout = 3000ms) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

// Collects callbacks and lets a test wait for finals.
struct Sink {
    std::mutex m;
    std::condition_variable cv;
    std::vector<std::pair<int, std::string>> segments;   // (utterance, text)
    std::vector<int> segment_indices;
    std::vector<std::string> partials;
    std::vector<TranscriptionPipeline::Final> finals;
    std::vector<bool> busy;

    std::vector<std::string> segmentTexts() {
        std::lock_guard<std::mutex> l(m);
        std::vector<std::string> out;
        for (const auto& s : segments) out.push_back(s.second);
        return out;
    }
    size_t partialCount() { std::lock_guard<std::mutex> l(m); return partials.size(); }
    size_t segmentCount() { std::lock_guard<std::mutex> l(m); return segments.size(); }

    TranscriptionPipeline::Callbacks callbacks() {
        TranscriptionPipeline::Callbacks cb;
        cb.onSegment = [this](int u, int i, const std::string& t, int64_t, int64_t) {
            std::lock_guard<std::mutex> l(m); segments.emplace_back(u, t); segment_indices.push_back(i);
        };
        cb.onPartial = [this](int, const std::string& t) { std::lock_guard<std::mutex> l(m); partials.push_back(t); };
        cb.onFinal = [this](const TranscriptionPipeline::Final& f) {
            { std::lock_guard<std::mutex> l(m); finals.push_back(f); } cv.notify_all();
        };
        cb.onBusy = [this](bool b) { std::lock_guard<std::mutex> l(m); busy.push_back(b); };
        return cb;
    }
    bool waitFinals(size_t n, std::chrono::milliseconds timeout = 5000ms) {
        std::unique_lock<std::mutex> l(m);
        return cv.wait_for(l, timeout, [&] { return finals.size() >= n; });
    }
};

class PipelineTest : public ::testing::Test {
protected:
    void SetUp() override {
        InferenceLimiter::instance().resetForTesting();
        InferenceLimiter::instance().setMaxConcurrency(4);
    }
    void TearDown() override {
        InferenceLimiter::instance().resetForTesting();
        InferenceLimiter::instance().setMaxConcurrency(4);
    }

    std::unique_ptr<TranscriptionPipeline> make(SpeechSegmenter::Config seg_cfg, TranscriptionPipeline::Config cfg,
                                                std::chrono::milliseconds delay = 0ms) {
        return std::make_unique<TranscriptionPipeline>(
            std::make_unique<SpeechSegmenter>(std::make_unique<ScriptedVad>(), seg_cfg),
            std::make_unique<FakeDecoder>(log_, delay), cfg, sink_.callbacks());
    }
    static TranscriptionPipeline::Config noPartials() { TranscriptionPipeline::Config c; c.partials = false; return c; }

    static void feedLive(TranscriptionPipeline& p, const std::vector<float>& audio, bool real_time = false) {
        for (size_t i = 0; i < audio.size(); i += 1600) {
            p.feed(audio.data() + i, std::min<size_t>(1600, audio.size() - i));
            if (real_time) std::this_thread::sleep_for(100ms);
        }
    }

    std::shared_ptr<FakeDecoderLog> log_ = std::make_shared<FakeDecoderLog>();
    Sink sink_;
};

}  // namespace

TEST_F(PipelineTest, EachChunkIsDecodedOnceInOrderAndTheFinalConcatenatesThem) {
    auto p = make({}, noPartials());
    feedLive(*p, [] { auto a = tone(2.0); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
                      a.insert(a.end(), s.begin(), s.end()); a.insert(a.end(), b.begin(), b.end()); return a; }());
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));

    // One pass per chunk, nothing re-decoded, in feed order: the 2 s chunk, then the 1.5 s one.
    ASSERT_EQ(log_->chunkSizes().size(), 2u);
    EXPECT_GT(log_->chunkSizes()[0], log_->chunkSizes()[1]);
    EXPECT_EQ(sink_.segmentTexts(), (std::vector<std::string>{" c22", " c18"}));
    EXPECT_EQ(sink_.segment_indices, (std::vector<int>{0, 1}));
    const auto& f = sink_.finals[0];
    EXPECT_EQ(f.utterance, 1);
    // raw_text is what the segments add up to; text is that, cleaned (here: without the leading space).
    EXPECT_EQ(f.raw_text, sink_.segments[0].second + sink_.segments[1].second);
    EXPECT_EQ(f.text, "c22 c18");
    EXPECT_TRUE(f.complete);
    EXPECT_EQ(f.reason, "");
}

TEST_F(PipelineTest, PromptIsTheTailOfTheUtteranceSoFar) {
    auto p = make({}, noPartials());
    auto audio = tone(2.0); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    feedLive(*p, audio);
    p->commit();
    p->commit();  // next utterance: the prompt starts empty again
    feedLive(*p, tone(1.5));
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(3));
    ASSERT_EQ(log_->prompts.size(), 3u);
    EXPECT_EQ(log_->prompts[0], "");
    EXPECT_EQ(log_->prompts[1], sink_.segments[0].second);
    EXPECT_EQ(log_->prompts[2], "");
}

TEST_F(PipelineTest, CommitWithoutNewAudioGivesAnEmptyCompleteFinal) {
    auto p = make({}, noPartials());
    p->commit();
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(2));
    EXPECT_EQ(sink_.finals[0].utterance, 1);
    EXPECT_EQ(sink_.finals[1].utterance, 2);
    for (const auto& f : sink_.finals) {
        EXPECT_EQ(f.text, "");
        EXPECT_TRUE(f.complete);
        EXPECT_EQ(f.reason, "");
    }
    EXPECT_TRUE(log_->sizes.empty());
}

TEST_F(PipelineTest, EndpointingEndsTheUtteranceWithoutACommit) {
    SpeechSegmenter::Config seg;
    seg.endpoint_silence_ms = 800;
    auto p = make(seg, noPartials());
    auto audio = tone(1.5); auto s = tone(1.2, 0.0f);
    audio.insert(audio.end(), s.begin(), s.end());
    feedLive(*p, audio);
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.finals[0].reason, "endpointing");
    EXPECT_TRUE(sink_.finals[0].complete);
    EXPECT_FALSE(sink_.finals[0].text.empty());

    p->commit();  // the client's commit races the endpoint: empty final, no error
    ASSERT_TRUE(sink_.waitFinals(2));
    EXPECT_EQ(sink_.finals[1].utterance, 2);
    EXPECT_EQ(sink_.finals[1].text, "");
    EXPECT_TRUE(sink_.finals[1].complete);
}

TEST_F(PipelineTest, SilenceSafetyNetDeliversWhatWasSaid) {
    SpeechSegmenter::Config seg;
    seg.max_silence_ms = 2000;
    auto p = make(seg, noPartials());
    auto audio = tone(1.2); auto s = tone(2.5, 0.0f);
    audio.insert(audio.end(), s.begin(), s.end());
    feedLive(*p, audio);
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.finals[0].reason, "silence_timeout");
    EXPECT_TRUE(sink_.finals[0].complete);
    EXPECT_FALSE(sink_.finals[0].text.empty());
}

TEST_F(PipelineTest, NoInferenceSlotInTimeMakesTheFinalIncomplete) {
    InferenceLimiter::instance().setMaxConcurrency(1);
    InferenceLimiter::Guard held;  // the GPU is taken by someone else
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.chunk_slot_timeout = 200ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(1.5));
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_FALSE(sink_.finals[0].complete);
    EXPECT_EQ(sink_.finals[0].reason, "gpu_timeout");
    ASSERT_FALSE(sink_.busy.empty());
    EXPECT_TRUE(sink_.busy.front());
}

TEST_F(PipelineTest, ChunksWaitForASlotAndKeepTheirOrder) {
    InferenceLimiter::instance().setMaxConcurrency(1);
    auto held = std::make_unique<InferenceLimiter::Guard>();
    auto p = make({}, noPartials());
    auto audio = tone(2.0); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    feedLive(*p, audio);
    p->commit();
    std::this_thread::sleep_for(300ms);
    EXPECT_TRUE(sink_.finals.empty());
    held.reset();  // the slot frees up
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_TRUE(sink_.finals[0].complete);
    EXPECT_EQ(sink_.segmentTexts(), (std::vector<std::string>{" c22", " c18"}));  // feed order
    EXPECT_EQ(sink_.busy, (std::vector<bool>{true, false}));
}

TEST_F(PipelineTest, PartialsCoverOnlyTheOpenChunkAndNeverDelayAChunk) {
    SpeechSegmenter::Config seg;
    seg.max_chunk_ms = 10000;
    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 300ms;
    auto p = make(seg, cfg);

    auto audio = tone(2.0); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    feedLive(*p, audio, /*real_time=*/true);
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));

    EXPECT_FALSE(sink_.partials.empty());
    EXPECT_EQ(sink_.segments.size(), 2u);
    // Every decode is a chunk or the open chunk: never more audio than the longest chunk.
    for (size_t n : log_->sizes) EXPECT_LE(n, static_cast<size_t>(2.6 * kRate));
    // At most one partial per interval: ~4 s of audio, 300 ms apart.
    EXPECT_LE(sink_.partials.size(), 14u);
}

// partials:false is the cheap session: not one decode of the open chunk, even with the
// same live audio that gives partials above.
TEST_F(PipelineTest, PartialsOffNeverDecodesTheOpenChunk) {
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.partial_interval = 100ms;
    auto p = make({}, cfg);
    auto audio = tone(2.0); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    feedLive(*p, audio, /*real_time=*/true);
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(log_->partials(), 0);
    EXPECT_EQ(sink_.partialCount(), 0u);
    EXPECT_EQ(sink_.segments.size(), 2u);                          // the pause cut two chunks
    EXPECT_EQ(log_->chunkSizes().size(), sink_.segments.size());   // only chunk decodes
}

TEST_F(PipelineTest, NoPartialWhenTheGpuIsBusyAndSegmentsKeepTheirOrder) {
    InferenceLimiter::instance().setMaxConcurrency(1);
    auto held = std::make_unique<InferenceLimiter::Guard>();
    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 100ms;
    auto p = make({}, cfg);
    auto audio = tone(2.0); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    feedLive(*p, audio, /*real_time=*/true);
    EXPECT_EQ(sink_.partialCount(), 0u);
    EXPECT_EQ(log_->partials(), 0);
    EXPECT_TRUE(log_->chunkSizes().empty());
    held.reset();
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.segmentTexts(), (std::vector<std::string>{" c22", " c18"}));
}

TEST_F(PipelineTest, PartialsNeverTakeTheLastFreeSlot) {
    InferenceLimiter::instance().setMaxConcurrency(1);   // the only slot is free, but it is the last one
    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 100ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(1.5), /*real_time=*/true);
    EXPECT_EQ(log_->partials(), 0);
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.segmentTexts().size(), 1u);  // chunks still get it
}

// Segments show their own text with the rules applied; the final applies them once
// over the whole raw utterance, so a rule spanning two segments still applies; the
// prompt keeps Whisper's raw text.
TEST_F(PipelineTest, ReplacementsApplyToSegmentsAndOnceToTheWholeFinal) {
    log_->respond = [](size_t samples, int) {
        return samples > 2 * kRate ? std::string(" sobre Mine pul") : std::string(" request hecho");
    };
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.replacements = text::Replacements({{"r1", "mine", "main"}, {"r2", "pul request", "pull request"},
                                           {"r3", "nunca", "jamás"}});
    auto p = make({}, cfg);
    auto audio = tone(2.2); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    feedLive(*p, audio);
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.segmentTexts(), (std::vector<std::string>{" sobre main pul", " request hecho"}));
    EXPECT_EQ(sink_.finals[0].raw_text, " sobre main pull request hecho");
    EXPECT_EQ(sink_.finals[0].text, "sobre main pull request hecho");
    EXPECT_EQ(sink_.finals[0].applied_replacements, (std::vector<std::string>{"r1", "r2"}));
    std::lock_guard<std::mutex> l(log_->m);
    ASSERT_EQ(log_->prompts.size(), 2u);
    EXPECT_EQ(log_->prompts[1], " sobre Mine pul");   // raw, as Whisper wrote it
}

// The text rules run on the final only: the confirmed segments are never rewritten, so
// final.text may differ from them. raw_text is what the segments (plus replacements) add up to.
TEST_F(PipelineTest, TheFinalIsCleanedButSegmentsAndRawTextStayAsWhisperWroteThem) {
    log_->respond = [](size_t, int) { return std::string("Quedamos el lunes, no, no, el miércoles."); };
    auto p = make({}, noPartials());
    feedLive(*p, tone(2.0));
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.segmentTexts(), (std::vector<std::string>{"Quedamos el lunes, no, no, el miércoles."}));
    const auto& f = sink_.finals[0];
    EXPECT_EQ(f.text, "Quedamos el miércoles.");
    EXPECT_EQ(f.raw_text, "Quedamos el lunes, no, no, el miércoles.");
    EXPECT_EQ(f.edits, (std::vector<std::string>{"self_correction"}));
}

// Layer 5 (C6): doubtful words are marked over the final's text, in order across chunks, and
// marking never changes what the client gets otherwise.
TEST_F(PipelineTest, UncertainWordsOfAllChunksAreMarkedAndNothingElseChanges) {
    log_->respond = [](size_t samples, int) { return samples < 2 * kRate ? std::string(" ya está") : std::string(" Quedamos el lunes, no, no, el miércoles."); };
    log_->words = [](const std::string& t) {
        if (t == " ya está") return std::vector<text::WordProb>{{" ya", 0.9f}, {" está", 0.2f}};
        return std::vector<text::WordProb>{{" Quedamos", 0.9f}, {" el", 0.9f}, {" lunes,", 0.1f}, {" no,", 0.9f},
                                           {" no,", 0.9f}, {" el", 0.9f}, {" miércoles.", 0.1f}};
    };
    auto audio = tone(1.5); auto sil = tone(0.6, 0.0f); auto b = tone(2.0);
    audio.insert(audio.end(), sil.begin(), sil.end()); audio.insert(audio.end(), b.begin(), b.end());

    auto run = [&](double threshold) {
        Sink sink;
        TranscriptionPipeline::Config cfg = noPartials();
        cfg.uncertain_threshold = threshold;
        TranscriptionPipeline p(std::make_unique<SpeechSegmenter>(std::make_unique<ScriptedVad>(), SpeechSegmenter::Config{}),
                                std::make_unique<FakeDecoder>(log_), cfg, sink.callbacks());
        feedLive(p, audio);
        p.commit();
        EXPECT_TRUE(sink.waitFinals(1));
        std::lock_guard<std::mutex> l(sink.m);
        return std::make_pair(sink.finals.at(0), sink.segments);
    };
    const auto [off, off_segments] = run(0.0);
    const auto [on, on_segments] = run(0.5);

    EXPECT_TRUE(off.uncertain.empty());
    EXPECT_EQ(on.text, off.text);
    EXPECT_EQ(on.raw_text, off.raw_text);
    EXPECT_EQ(on.edits, off.edits);
    EXPECT_EQ(on_segments, off_segments);
    EXPECT_EQ(on.text, "ya está Quedamos el miércoles.");   // "lunes" went with the self-correction
    ASSERT_EQ(on.uncertain.size(), 2u);
    EXPECT_EQ(on.uncertain[0].start, 3u);    // está
    EXPECT_EQ(on.uncertain[0].end, 7u);
    EXPECT_EQ(on.uncertain[1].start, 20u);   // miércoles
    EXPECT_EQ(on.uncertain[1].end, 29u);
}

TEST_F(PipelineTest, UncertainWordsOfADroppedChunkAreNotKept) {
    log_->respond = [](size_t samples, int) {
        return samples < 2 * kRate ? std::string(" la la la la la la") : std::string(" hola");
    };
    log_->words = [](const std::string& t) {
        if (t == " hola") return std::vector<text::WordProb>{{" hola", 0.1f}};
        return std::vector<text::WordProb>{{" la", 0.1f}, {" la", 0.1f}, {" la", 0.1f}, {" la", 0.1f}, {" la", 0.1f}, {" la", 0.1f}};
    };
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.uncertain_threshold = 0.5;
    auto p = make({}, cfg);
    auto audio = tone(2.0); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    feedLive(*p, audio);
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    ASSERT_EQ(sink_.finals[0].uncertain.size(), 1u);
    EXPECT_EQ(sink_.finals[0].uncertain[0].start, 0u);
    EXPECT_EQ(sink_.finals[0].uncertain[0].end, 4u);
}

TEST_F(PipelineTest, LiteralModeStillReportsUncertainWordsOverTheRawText) {
    log_->respond = [](size_t, int) { return std::string(" Quedamos el lunes, no, no, el miércoles."); };
    log_->words = [](const std::string&) {
        return std::vector<text::WordProb>{{" Quedamos", 0.9f}, {" el", 0.9f}, {" lunes,", 0.1f}, {" no,", 0.9f},
                                           {" no,", 0.9f}, {" el", 0.9f}, {" miércoles.", 0.9f}};
    };
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.text_mode = "literal";
    cfg.uncertain_threshold = 0.5;
    auto p = make({}, cfg);
    feedLive(*p, tone(2.0));
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    const auto& f = sink_.finals[0];
    EXPECT_EQ(f.text, " Quedamos el lunes, no, no, el miércoles.");
    ASSERT_EQ(f.uncertain.size(), 1u);
    EXPECT_EQ(f.uncertain[0].start, 13u);   // lunes (the literal text keeps its leading space)
    EXPECT_EQ(f.uncertain[0].end, 18u);
}

TEST_F(PipelineTest, LiteralModeKeepsTheFinalEqualToRawTextAndRawTextIsAlwaysSet) {
    log_->respond = [](size_t, int) { return std::string("Quedamos el lunes, no, no, el miércoles."); };
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.text_mode = "literal";
    auto p = make({}, cfg);
    feedLive(*p, tone(2.0));
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    const auto& f = sink_.finals[0];
    EXPECT_EQ(f.text, "Quedamos el lunes, no, no, el miércoles.");
    EXPECT_EQ(f.raw_text, f.text);
    EXPECT_TRUE(f.edits.empty());
}

// raw_text is there even when nothing changed (and for an empty utterance), and it already
// carries the client's replacements.
TEST_F(PipelineTest, RawTextIsAlwaysSetAndHoldsTheReplacements) {
    log_->respond = [](size_t, int) { return std::string("Hola, buenos días."); };
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.replacements = text::Replacements({{"r1", "buenos", "felices"}});
    auto p = make({}, cfg);
    feedLive(*p, tone(2.0));
    p->commit();
    p->commit();   // an empty utterance
    ASSERT_TRUE(sink_.waitFinals(2));
    EXPECT_EQ(sink_.finals[0].raw_text, "Hola, felices días.");
    EXPECT_EQ(sink_.finals[0].text, "Hola, felices días.");
    EXPECT_TRUE(sink_.finals[0].edits.empty());
    EXPECT_EQ(sink_.finals[1].raw_text, "");
    EXPECT_EQ(sink_.finals[1].text, "");
}

namespace {
struct FakeRefiner : text::TextRefiner {
    std::function<std::string(const std::string&)> fn;
    std::atomic<int> calls{0};
    std::string refine(const std::string& t, const std::vector<std::string>&) override {
        ++calls;
        return fn ? fn(t) : t;
    }
};
}  // namespace

// The optional LLM layer: absent, slow or failing, the final is the rules' text, with no
// error and no wait beyond the timeout.
TEST_F(PipelineTest, WithoutARefinerTheFinalIsTheRulesOutput) {
    log_->respond = [](size_t, int) { return std::string("Quedamos el lunes, no, no, el miércoles."); };
    auto p = make({}, noPartials());   // refiner left null, as with an empty TEXT_LLM_URL
    feedLive(*p, tone(2.0));
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.finals[0].text, "Quedamos el miércoles.");
}

TEST_F(PipelineTest, ARefinerSlowerThanTheTimeoutIsLeftBehind) {
    log_->respond = [](size_t, int) { return std::string("Quedamos el lunes, no, no, el miércoles."); };
    auto refiner = std::make_shared<FakeRefiner>();
    refiner->fn = [](const std::string&) { std::this_thread::sleep_for(1500ms); return std::string("slow text"); };
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.refiner = refiner;
    cfg.refiner_timeout = 100ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(2.0));
    const auto t0 = std::chrono::steady_clock::now();
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    const auto took = std::chrono::steady_clock::now() - t0;
    EXPECT_LT(took, 1200ms) << "the final waited for the slow refiner";
    EXPECT_EQ(sink_.finals[0].text, "Quedamos el miércoles.");
    EXPECT_EQ(sink_.finals[0].raw_text, "Quedamos el lunes, no, no, el miércoles.");
    EXPECT_TRUE(sink_.finals[0].complete);
    EXPECT_TRUE(sink_.finals[0].reason.empty());
    EXPECT_EQ(refiner->calls, 1);
}

TEST_F(PipelineTest, ARefinerThatThrowsLeavesTheRulesOutput) {
    log_->respond = [](size_t, int) { return std::string("Quedamos el lunes, no, no, el miércoles."); };
    auto refiner = std::make_shared<FakeRefiner>();
    refiner->fn = [](const std::string&) -> std::string { throw std::runtime_error("llm down"); };
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.refiner = refiner;
    auto p = make({}, cfg);
    feedLive(*p, tone(2.0));
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.finals[0].text, "Quedamos el miércoles.");
    EXPECT_TRUE(sink_.finals[0].complete);
    EXPECT_EQ(refiner->calls, 1);
}

TEST_F(PipelineTest, ARefinersTextBecomesTheFinalAndRawTextIsUntouched) {
    log_->respond = [](size_t, int) { return std::string("Quedamos el lunes, no, no, el miércoles."); };
    auto refiner = std::make_shared<FakeRefiner>();
    auto seen = std::make_shared<std::string>();   // the refiner's thread may outlive this frame
    auto seen_mutex = std::make_shared<std::mutex>();
    refiner->fn = [seen, seen_mutex](const std::string& t) {
        std::lock_guard<std::mutex> l(*seen_mutex);
        *seen = t;
        return std::string("Quedamos el miércoles, gracias.");
    };
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.refiner = refiner;
    cfg.refiner_timeout = 5000ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(2.0));
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1, 10000ms));
    EXPECT_EQ(sink_.finals[0].text, "Quedamos el miércoles, gracias.");
    EXPECT_EQ(sink_.finals[0].raw_text, "Quedamos el lunes, no, no, el miércoles.");
    std::lock_guard<std::mutex> l(*seen_mutex);
    EXPECT_EQ(*seen, "Quedamos el miércoles.");   // it refines the rules' output
}

// A failure in the text rules themselves must not lose the final: the client gets raw_text.
TEST_F(PipelineTest, AFailureInTheTextRulesStillDeliversTheFinalWithRawText) {
    log_->respond = [](size_t, int) { return std::string("Quedamos el lunes, no, no, el miércoles."); };
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.before_text_rules = [] { throw std::runtime_error("rules blew up"); };
    auto p = make({}, cfg);
    feedLive(*p, tone(2.0));
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    const auto& f = sink_.finals[0];
    EXPECT_EQ(f.text, "Quedamos el lunes, no, no, el miércoles.");
    EXPECT_EQ(f.raw_text, f.text);
    EXPECT_TRUE(f.edits.empty());
    EXPECT_TRUE(f.complete);
}

TEST_F(PipelineTest, LiteralModeNeverReachesTheRefiner) {
    log_->respond = [](size_t, int) { return std::string("hola"); };
    auto refiner = std::make_shared<FakeRefiner>();
    refiner->fn = [](const std::string&) { return std::string("changed"); };
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.text_mode = "literal";
    cfg.refiner = refiner;
    auto p = make({}, cfg);
    feedLive(*p, tone(2.0));
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.finals[0].text, "hola");
    EXPECT_EQ(refiner->calls, 0);
}

TEST_F(PipelineTest, AChunkThatReadsBackTheVocabularyPromptIsDropped) {
    log_->respond = [](size_t samples, int) {
        return samples > 2 * kRate ? std::string(" Glosario: Docker, rebase.") : std::string(" hola");
    };
    auto p = make({}, noPartials());
    auto audio = tone(2.2); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    feedLive(*p, audio);
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.finals[0].text, "hola");
}

TEST_F(PipelineTest, AHallucinatedLastChunkIsDroppedAndTheFinalStaysComplete) {
    log_->respond = [](size_t samples, int) {
        return samples < 2 * kRate ? std::string(" la la la la la la") : std::string(" hola");
    };
    auto p = make({}, noPartials());
    auto audio = tone(2.0); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    feedLive(*p, audio);
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.finals[0].text, "hola");
    EXPECT_TRUE(sink_.finals[0].complete);
    EXPECT_EQ(sink_.segmentTexts(), (std::vector<std::string>{" hola"}));
}

TEST_F(PipelineTest, ADecodeErrorMakesTheFinalIncompleteWithItsOwnReason) {
    log_->respond = [](size_t, int call) -> std::string {
        if (call == 2) throw std::runtime_error("whisper_full failed");
        return " ok";
    };
    auto p = make({}, noPartials());
    auto audio = tone(2.0); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    feedLive(*p, audio);
    p->commit();
    feedLive(*p, tone(1.5));
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(2));
    EXPECT_EQ(sink_.finals[0].text, "ok");
    EXPECT_FALSE(sink_.finals[0].complete);
    EXPECT_EQ(sink_.finals[0].reason, "decode_error");
    EXPECT_TRUE(sink_.finals[1].complete);  // the next utterance starts clean
    EXPECT_EQ(sink_.finals[1].reason, "");
}

TEST_F(PipelineTest, StopReturnsQuicklyWhileAChunkWaitsForTheGpu) {
    InferenceLimiter::instance().setMaxConcurrency(1);
    InferenceLimiter::Guard held;
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.chunk_slot_timeout = 10000ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(1.5));
    p->commit();
    feedLive(*p, tone(1.5));
    p->commit();
    std::this_thread::sleep_for(150ms);
    const auto t0 = std::chrono::steady_clock::now();
    p->stop();
    EXPECT_LT(std::chrono::steady_clock::now() - t0, 500ms);
    EXPECT_TRUE(log_->chunkSizes().empty());   // queued audio discarded, nothing decoded
}

TEST_F(PipelineTest, TheGlobalQueueCounterReturnsToItsStartWhenAPipelineStops) {
    const double before = InferenceStats::instance().queuedAudioSeconds();
    InferenceLimiter::instance().setMaxConcurrency(1);
    InferenceLimiter::Guard held;
    auto p = make({}, noPartials());
    for (int i = 0; i < 3; ++i) { feedLive(*p, tone(1.5)); p->commit(); }
    std::this_thread::sleep_for(150ms);
    EXPECT_GT(InferenceStats::instance().queuedAudioSeconds(), before);   // chunks waiting
    p->stop();
    EXPECT_NEAR(InferenceStats::instance().queuedAudioSeconds(), before, 1e-9);
}

TEST_F(PipelineTest, ACallbackThatThrowsOrStopsThePipelineIsSafe) {
    TranscriptionPipeline* self = nullptr;
    TranscriptionPipeline::Callbacks cb = sink_.callbacks();
    cb.onSegment = [](int, int, const std::string&, int64_t, int64_t) { throw std::runtime_error("socket gone"); };
    auto inner = cb.onFinal;
    cb.onFinal = [&self, inner](const TranscriptionPipeline::Final& f) { inner(f); self->stop(); };
    TranscriptionPipeline p(std::make_unique<SpeechSegmenter>(std::make_unique<ScriptedVad>(), SpeechSegmenter::Config{}),
                            std::make_unique<FakeDecoder>(log_), noPartials(), cb);
    self = &p;
    feedLive(p, tone(1.5));
    p.commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_FALSE(sink_.finals[0].text.empty());  // the throwing onSegment did not stop the final
}

TEST_F(PipelineTest, PromptIsCutToPromptCharsWithoutSplittingAUtf8Character) {
    log_->respond = [](size_t, int) { return std::string(" \xC3\xB1" "and\xC3\xBA"); };  // " ñandú", 8 bytes
    TranscriptionPipeline::Config cfg = noPartials();
    cfg.prompt_chars = 6;   // the cut falls in the middle of "ñ"
    auto p = make({}, cfg);
    auto audio = tone(2.0); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    feedLive(*p, audio);
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    std::lock_guard<std::mutex> l(log_->m);
    ASSERT_EQ(log_->prompts.size(), 2u);
    EXPECT_EQ(log_->prompts[1], "and\xC3\xBA");
}

TEST_F(PipelineTest, QueuedAudioIsReportedForBackPressure) {
    InferenceLimiter::instance().setMaxConcurrency(1);
    auto held = std::make_unique<InferenceLimiter::Guard>();
    auto p = make({}, noPartials());
    feedLive(*p, tone(1.5));
    p->commit();
    // Wait until the worker has taken the first chunk (it waits for a slot, out of the queue).
    for (int i = 0; i < 200 && p->queuedAudioSeconds() > 0.0; ++i) std::this_thread::sleep_for(10ms);
    ASSERT_DOUBLE_EQ(p->queuedAudioSeconds(), 0.0);
    feedLive(*p, tone(2.0));
    p->commit();
    EXPECT_NEAR(p->queuedAudioSeconds(), 2.0, 0.1);  // the second chunk; the first is out of the queue
    held.reset();
    ASSERT_TRUE(sink_.waitFinals(2));
    EXPECT_DOUBLE_EQ(p->queuedAudioSeconds(), 0.0);
}

// ── Partials yield to confirmed text ────────────────────────────────────────

// The partial below would run for 5 s; the commit aborts it and the final arrives at once.
TEST_F(PipelineTest, APartialInFlightIsAbortedByACommitAndDoesNotDelayTheFinal) {
    log_->block_partials = true;
    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 100ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(1.5));
    ASSERT_TRUE(waitFor([&] { return log_->partials_started.load() > 0; }));

    const auto t0 = std::chrono::steady_clock::now();
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1, 4000ms));
    EXPECT_LT(std::chrono::steady_clock::now() - t0, 1000ms);
    EXPECT_EQ(log_->partials_aborted.load(), 1);
    EXPECT_EQ(sink_.partialCount(), 0u);          // the aborted guess is dropped
    EXPECT_EQ(sink_.segmentCount(), 1u);
    EXPECT_TRUE(sink_.finals[0].complete);
}

TEST_F(PipelineTest, AChunkThatClosesDuringAPartialAbortsIt) {
    log_->block_partials = true;
    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 100ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(1.5));
    ASSERT_TRUE(waitFor([&] { return log_->partials_started.load() > 0; }));

    const auto t0 = std::chrono::steady_clock::now();
    feedLive(*p, tone(0.6, 0.0f));   // the pause closes the chunk
    ASSERT_TRUE(waitFor([&] { return sink_.segmentCount() == 1; }, 4000ms));
    EXPECT_LT(std::chrono::steady_clock::now() - t0, 1000ms);
    EXPECT_EQ(log_->partials_aborted.load(), 1);
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.partialCount(), 0u);
}

// Another session's chunk holds a slot and decodes (as a slow GPU would): this session gets
// no partial meanwhile, even with free slots, and gets them again once that chunk is done.
TEST_F(PipelineTest, APartialDoesNotStartWhileAnotherPipelinesChunkDecodes) {
    auto other_log = std::make_shared<FakeDecoderLog>();
    std::atomic<bool> release{false};
    other_log->chunk_hook = [&] { waitFor([&] { return release.load(); }, 5000ms); };
    Sink other_sink;
    TranscriptionPipeline other(std::make_unique<SpeechSegmenter>(std::make_unique<ScriptedVad>(), SpeechSegmenter::Config{}),
                                std::make_unique<FakeDecoder>(other_log), noPartials(), other_sink.callbacks());
    feedLive(other, tone(1.5));
    other.commit();
    ASSERT_TRUE(waitFor([] { return InferenceLimiter::instance().confirmedPending() == 1; }));

    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 100ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(1.0), /*real_time=*/true);
    EXPECT_EQ(log_->partials(), 0);
    EXPECT_TRUE(InferenceLimiter::instance().hasCapacity());   // a slot was free: priority, not slots

    release = true;
    ASSERT_TRUE(other_sink.waitFinals(1));
    EXPECT_EQ(InferenceLimiter::instance().confirmedPending(), 0);
    feedLive(*p, tone(1.0), /*real_time=*/true);
    EXPECT_GT(log_->partials(), 0);
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
}

TEST_F(PipelineTest, APartialInFlightAbortsWhenAnotherPipelinesChunkArrives) {
    log_->block_partials = true;
    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 100ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(1.5));
    ASSERT_TRUE(waitFor([&] { return log_->partials_started.load() > 0; }));

    auto other_log = std::make_shared<FakeDecoderLog>();
    // That chunk takes a while, as a real decode does (an instant one could slip between two checks).
    other_log->chunk_hook = [this] { waitFor([this] { return log_->partials_aborted.load() > 0; }, 2000ms); };
    Sink other_sink;
    TranscriptionPipeline other(std::make_unique<SpeechSegmenter>(std::make_unique<ScriptedVad>(), SpeechSegmenter::Config{}),
                                std::make_unique<FakeDecoder>(other_log), noPartials(), other_sink.callbacks());
    const auto t0 = std::chrono::steady_clock::now();
    feedLive(other, tone(1.5));
    other.commit();
    ASSERT_TRUE(waitFor([&] { return log_->partials_aborted.load() == 1; }, 4000ms));
    EXPECT_LT(std::chrono::steady_clock::now() - t0, 1000ms);
    ASSERT_TRUE(other_sink.waitFinals(1));
    EXPECT_TRUE(other_sink.finals[0].complete);
    EXPECT_EQ(sink_.partialCount(), 0u);

    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.segmentCount(), 1u);   // this session's own chunk is unaffected
}

TEST_F(PipelineTest, StopCutsAPartialInFlightShort) {
    log_->block_partials = true;
    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 100ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(1.5));
    ASSERT_TRUE(waitFor([&] { return log_->partials_started.load() > 0; }));
    const auto t0 = std::chrono::steady_clock::now();
    p->stop();
    EXPECT_LT(std::chrono::steady_clock::now() - t0, 1000ms);   // not the 5 s partial
    EXPECT_EQ(log_->partials_aborted.load(), 1);
    EXPECT_EQ(sink_.partialCount(), 0u);
}

// An aborted partial spent nothing worth waiting for: with a 5 s interval, the next one still
// starts as soon as the other session's chunk is done.
TEST_F(PipelineTest, AnAbortedPartialDoesNotUseUpItsInterval) {
    log_->block_partials = true;
    log_->partial_block = 3000ms;
    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 5000ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(1.5));
    ASSERT_TRUE(waitFor([&] { return log_->partials_started.load() == 1; }));

    auto other_log = std::make_shared<FakeDecoderLog>();
    other_log->chunk_hook = [this] { waitFor([this] { return log_->partials_aborted.load() > 0; }, 2000ms); };
    Sink other_sink;
    TranscriptionPipeline other(std::make_unique<SpeechSegmenter>(std::make_unique<ScriptedVad>(), SpeechSegmenter::Config{}),
                                std::make_unique<FakeDecoder>(other_log), noPartials(), other_sink.callbacks());
    feedLive(other, tone(1.5));
    other.commit();
    ASSERT_TRUE(other_sink.waitFinals(1));
    EXPECT_EQ(log_->partials_aborted.load(), 1);
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_TRUE(waitFor([&] { return log_->partials_started.load() == 2; }, 2000ms));
    EXPECT_LT(std::chrono::steady_clock::now() - t0, 1000ms);
    p->stop();
}

// Refused for want of a spare slot: the partial starts once one frees up, not 5 s later.
TEST_F(PipelineTest, ARefusedPartialDoesNotUseUpItsInterval) {
    InferenceLimiter::instance().setMaxConcurrency(2);
    auto held = std::make_unique<InferenceLimiter::Guard>();   // one left: the last, never for a partial
    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 5000ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(1.5));
    std::this_thread::sleep_for(300ms);
    EXPECT_EQ(log_->partials(), 0);
    const auto t0 = std::chrono::steady_clock::now();
    held.reset();
    ASSERT_TRUE(waitFor([&] { return log_->partials() == 1; }, 2000ms));
    EXPECT_LT(std::chrono::steady_clock::now() - t0, 1000ms);
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
}

// Chunks are decoded with no abort check at all, so nothing can cut them short: not a queued
// job, not another session's chunk, not partials running alongside.
TEST_F(PipelineTest, ChunksAndFinalsAreNeverAborted) {
    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 100ms;
    auto p = make({}, cfg, /*delay=*/50ms);
    auto other_log = std::make_shared<FakeDecoderLog>();
    Sink other_sink;
    TranscriptionPipeline other(std::make_unique<SpeechSegmenter>(std::make_unique<ScriptedVad>(), SpeechSegmenter::Config{}),
                                std::make_unique<FakeDecoder>(other_log, 50ms), cfg, other_sink.callbacks());
    auto audio = tone(2.0); auto s = tone(0.6, 0.0f); auto b = tone(1.5);
    audio.insert(audio.end(), s.begin(), s.end()); audio.insert(audio.end(), b.begin(), b.end());
    for (size_t i = 0; i < audio.size(); i += 1600) {
        p->feed(audio.data() + i, std::min<size_t>(1600, audio.size() - i));
        other.feed(audio.data() + i, std::min<size_t>(1600, audio.size() - i));
        std::this_thread::sleep_for(50ms);
    }
    p->commit();
    p->commit();   // a job queued behind the chunks
    other.commit();
    ASSERT_TRUE(sink_.waitFinals(2));
    ASSERT_TRUE(other_sink.waitFinals(1));
    EXPECT_EQ(log_->chunks_with_abort.load(), 0);
    EXPECT_EQ(other_log->chunks_with_abort.load(), 0);
    EXPECT_EQ(sink_.segmentTexts(), (std::vector<std::string>{" c22", " c18"}));
    EXPECT_EQ(other_sink.segmentTexts(), (std::vector<std::string>{" c22", " c18"}));
    EXPECT_TRUE(sink_.finals[0].complete);
}

// ── Real model ──────────────────────────────────────────────────────────────

namespace {
const std::string kBase = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/models/ggml-base.bin";
const std::string kVad = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/models/ggml-silero-v5.1.2.bin";
const std::string kJfk = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/samples/jfk.wav";

std::vector<float> loadWav(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (size_t i = 12; i + 8 <= b.size();) {
        uint32_t sz = static_cast<uint8_t>(b[i + 4]) | (static_cast<uint8_t>(b[i + 5]) << 8) |
                      (static_cast<uint8_t>(b[i + 6]) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(b[i + 7])) << 24);
        if (b[i] == 'd' && b[i + 1] == 'a' && b[i + 2] == 't' && b[i + 3] == 'a') {
            std::vector<float> out;
            for (size_t p = i + 8; p + 1 < std::min(b.size(), i + 8 + sz); p += 2) {
                out.push_back(static_cast<int16_t>(static_cast<uint8_t>(b[p]) | (static_cast<uint8_t>(b[p + 1]) << 8)) / 32768.0f);
            }
            return out;
        }
        i += 8 + sz + (sz & 1);
    }
    return {};
}
}  // namespace

TEST_F(PipelineTest, RealModelTranscribesEachChunkOnce) {
    if (!std::filesystem::exists(kBase) || !std::filesystem::exists(kVad) || !std::filesystem::exists(kJfk)) {
        GTEST_SKIP() << "ggml-base, Silero or jfk.wav not found";
    }
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = true;
    cp.flash_attn = false;
    whisper_context* ctx = whisper_init_from_file_with_params(kBase.c_str(), cp);
    ASSERT_NE(ctx, nullptr);
    {
        WhisperStatePool pool(ctx, 1);
        WhisperChunkDecoder::Params dp;
        dp.language = "en";
        dp.n_threads = 4;
        const double passes0 = [] {
            const std::string m = InferenceStats::instance().getMetrics();
            const std::string key = "transcription_inference_passes_total ";
            return std::stod(m.substr(m.find("\n" + key) + key.size() + 1));
        }();
        TranscriptionPipeline p(std::make_unique<SpeechSegmenter>(std::make_unique<SileroFrameVad>(kVad, 2),
                                                                  SpeechSegmenter::Config{}),
                                std::make_unique<WhisperChunkDecoder>(pool, dp), noPartials(), sink_.callbacks());
        feedLive(p, loadWav(kJfk));
        p.commit();
        ASSERT_TRUE(sink_.waitFinals(1, 120000ms));
        EXPECT_NE(sink_.finals[0].text.find("country"), std::string::npos) << sink_.finals[0].text;
        EXPECT_TRUE(sink_.finals[0].complete);

        const std::string m = InferenceStats::instance().getMetrics();
        const std::string key = "transcription_inference_passes_total ";
        const double passes = std::stod(m.substr(m.find("\n" + key) + key.size() + 1)) - passes0;
        EXPECT_GE(passes, static_cast<double>(sink_.segments.size()));   // dropped chunks still cost a pass
        EXPECT_LE(passes, 4.0);                                          // ~11 s of speech: a few chunks, each once
    }
    whisper_free(ctx);
}

namespace {
const std::string kSmall = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/models/ggml-small.bin";

double metric(const std::string& name) {
    const std::string m = InferenceStats::instance().getMetrics();
    const std::string key = "\n" + name + " ";
    const size_t at = m.find(key);
    return at == std::string::npos ? -1.0 : std::stod(m.substr(at + key.size()));
}
}  // namespace

// An abort check that is always true: a partial stops and returns nothing, a chunk ignores it,
// and the same (pooled) whisper_state decodes normally after the aborted pass.
TEST(WhisperChunkDecoderTest, OnlyPartialsAbortAndTheStateStaysUsable) {
    if (!std::filesystem::exists(kSmall) || !std::filesystem::exists(kJfk)) {
        GTEST_SKIP() << "ggml-small or jfk.wav not found";
    }
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context* ctx = whisper_init_from_file_with_params(kSmall.c_str(), cp);
    ASSERT_NE(ctx, nullptr);
    {
        WhisperStatePool pool(ctx, 1);
        WhisperChunkDecoder::Params dp;
        dp.language = "en";
        dp.n_threads = 2;
        WhisperChunkDecoder decoder(pool, dp);
        const std::vector<float> audio = loadWav(kJfk);
        ASSERT_FALSE(audio.empty());
        int checks = 0;
        const ChunkDecoder::AbortCheck always = [&checks] { ++checks; return true; };

        const double passes0 = metric("transcription_inference_passes_total");
        const double aborted0 = metric("transcription_inference_aborted_passes_total");
        const double decoded0 = metric("transcription_decoded_audio_seconds_total");
        EXPECT_EQ(decoder.decode(audio, "", true, always), "");
        EXPECT_EQ(checks, 1);   // stopped before the encoder
        EXPECT_DOUBLE_EQ(metric("transcription_inference_passes_total") - passes0, 1.0);
        EXPECT_DOUBLE_EQ(metric("transcription_inference_aborted_passes_total") - aborted0, 1.0);
        EXPECT_NEAR(metric("transcription_decoded_audio_seconds_total") - decoded0, 0.0, 1e-6);

        const std::string chunk = decoder.decode(audio, "", false, always);
        EXPECT_NE(chunk.find("country"), std::string::npos) << chunk;
        EXPECT_EQ(checks, 1);   // never asked
        EXPECT_FALSE(decoder.lastWords().empty());

        // Aborted after the encoder (the first check passes), then a plain chunk again.
        int calls = 0;
        const ChunkDecoder::AbortCheck second = [&calls] { return ++calls >= 2; };
        EXPECT_EQ(decoder.decode(audio, "", true, second), "");
        EXPECT_GE(calls, 2);
        EXPECT_EQ(decoder.decode(audio, "", false, {}), chunk);
        EXPECT_FALSE(whisperAbortRequested());   // the log filter is back to normal
    }
    whisper_free(ctx);
}

// whisper_full_with_state() frees the state when it cannot grow the KV cache (rc -7); the decoder
// then tells the pool, which forgets it. That failure needs an allocation to fail, so the test
// frees the pooled state the same way and checks that the next decode gets a new one (and the
// pool does not free it twice).
TEST(WhisperChunkDecoderTest, AFreedStateIsRecreatedOnTheNextDecode) {
    if (!std::filesystem::exists(kSmall) || !std::filesystem::exists(kJfk)) {
        GTEST_SKIP() << "ggml-small or jfk.wav not found";
    }
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context* ctx = whisper_init_from_file_with_params(kSmall.c_str(), cp);
    ASSERT_NE(ctx, nullptr);
    {
        WhisperStatePool pool(ctx, 1);
        WhisperChunkDecoder::Params dp;
        dp.language = "en";
        dp.n_threads = 2;
        WhisperChunkDecoder decoder(pool, dp);
        std::vector<float> audio = loadWav(kJfk);
        ASSERT_GT(audio.size(), static_cast<size_t>(4 * kRate));
        audio.resize(4 * kRate);   // "And so my fellow Americans"
        const std::string before = decoder.decode(audio, "", false, {});
        EXPECT_NE(before.find("fellow"), std::string::npos) << before;

        {
            WhisperStatePool::Lease lease = pool.borrow();
            whisper_free_state(lease.state());
            lease.markFreed();
        }
        EXPECT_EQ(pool.created(), 0);
        EXPECT_EQ(decoder.decode(audio, "", false, {}), before);
        EXPECT_EQ(pool.created(), 1);
        EXPECT_FALSE(decoder.lastWords().empty());
    }
    whisper_free(ctx);
}
