#include <gtest/gtest.h>
#include "whisper/TranscriptionPipeline.h"
#include "whisper/InferenceLimiter.h"
#include "whisper/InferenceStats.h"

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

// Records every call; answers "<n>s" with the chunk length in tenths of a second.
struct FakeDecoderLog {
    std::mutex m;
    std::vector<size_t> sizes;
    std::vector<std::string> prompts;
};

class FakeDecoder : public ChunkDecoder {
public:
    explicit FakeDecoder(std::shared_ptr<FakeDecoderLog> log, std::chrono::milliseconds delay = 0ms)
        : log_(std::move(log)), delay_(delay) {}
    std::string decode(const std::vector<float>& audio, const std::string& prompt) override {
        std::this_thread::sleep_for(delay_);
        std::lock_guard<std::mutex> l(log_->m);
        log_->sizes.push_back(audio.size());
        log_->prompts.push_back(prompt);
        return " c" + std::to_string(audio.size() * 10 / kRate);
    }
private:
    std::shared_ptr<FakeDecoderLog> log_;
    std::chrono::milliseconds delay_;
};

std::vector<float> tone(double s, float v = 1.0f) { return std::vector<float>(static_cast<size_t>(s * kRate), v); }

// Collects callbacks and lets a test wait for finals.
struct Sink {
    std::mutex m;
    std::condition_variable cv;
    std::vector<std::pair<int, std::string>> segments;   // (utterance, text)
    std::vector<int> segment_indices;
    std::vector<std::string> partials;
    std::vector<TranscriptionPipeline::Final> finals;
    std::vector<bool> busy;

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

    ASSERT_EQ(sink_.segments.size(), 2u);
    EXPECT_EQ(log_->sizes.size(), 2u);                 // one pass per chunk, nothing re-decoded
    EXPECT_EQ(sink_.segment_indices, (std::vector<int>{0, 1}));
    const auto& f = sink_.finals[0];
    EXPECT_EQ(f.utterance, 1);
    EXPECT_EQ(f.text, sink_.segments[0].second + sink_.segments[1].second);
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
    EXPECT_EQ(sink_.segment_indices, (std::vector<int>{0, 1}));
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

TEST_F(PipelineTest, NoPartialWhenTheGpuIsBusy) {
    InferenceLimiter::instance().setMaxConcurrency(1);
    auto held = std::make_unique<InferenceLimiter::Guard>();
    TranscriptionPipeline::Config cfg;
    cfg.partial_interval = 100ms;
    auto p = make({}, cfg);
    feedLive(*p, tone(1.5), /*real_time=*/true);
    EXPECT_TRUE(sink_.partials.empty());
    EXPECT_TRUE(log_->sizes.empty());
    held.reset();
    p->commit();
    ASSERT_TRUE(sink_.waitFinals(1));
    EXPECT_EQ(sink_.segments.size(), 1u);
}

TEST_F(PipelineTest, QueuedAudioIsReportedForBackPressure) {
    InferenceLimiter::instance().setMaxConcurrency(1);
    auto held = std::make_unique<InferenceLimiter::Guard>();
    auto p = make({}, noPartials());
    feedLive(*p, tone(1.5));
    p->commit();
    std::this_thread::sleep_for(100ms);  // the worker took the chunk and waits for a slot
    feedLive(*p, tone(2.0));
    p->commit();
    EXPECT_NEAR(p->queuedAudioSeconds(), 2.0, 0.1);  // the second chunk; the first is out of the queue
    held.reset();
    ASSERT_TRUE(sink_.waitFinals(2));
    EXPECT_DOUBLE_EQ(p->queuedAudioSeconds(), 0.0);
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
                                std::make_unique<WhisperChunkDecoder>(ctx, dp), noPartials(), sink_.callbacks());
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
