#include <gtest/gtest.h>
#include "whisper/SpeechSegmenter.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#ifndef PROJECT_ROOT
#define PROJECT_ROOT "."
#endif

namespace {

using Kind = SpeechSegmenter::EventKind;
constexpr int kRate = 16000;

// Scripted VAD: a frame is as speech-like as its first sample says.
// 1.0 -> speech (0.9), 0.0 -> silence (0.05), 0.5 -> in-between (0.4).
class ScriptedVad : public FrameVad {
public:
    std::vector<float> probabilities(const float* samples, int n_frames) override {
        std::vector<float> p;
        for (int i = 0; i < n_frames; ++i) {
            const float s = samples[static_cast<size_t>(i) * kFrameSamples];
            p.push_back(s >= 0.9f ? 0.9f : (s > 0.1f ? 0.4f : 0.05f));
        }
        return p;
    }
};

std::vector<float> tone(double seconds, float value = 1.0f) {
    return std::vector<float>(static_cast<size_t>(seconds * kRate), value);
}

std::vector<float> concat(std::initializer_list<std::vector<float>> parts) {
    std::vector<float> out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

SpeechSegmenter makeScripted(SpeechSegmenter::Config cfg = {}) {
    return SpeechSegmenter(std::make_unique<ScriptedVad>(), cfg);
}

// Feed in 100 ms pieces (not a multiple of the 512-sample frame), like a client would.
std::vector<SpeechSegmenter::Event> feedLive(SpeechSegmenter& seg, const std::vector<float>& audio) {
    std::vector<SpeechSegmenter::Event> all;
    for (size_t i = 0; i < audio.size(); i += 1600) {
        const size_t n = std::min<size_t>(1600, audio.size() - i);
        auto ev = seg.feed(audio.data() + i, n);
        for (auto& e : ev) all.push_back(std::move(e));
    }
    return all;
}

int count(const std::vector<SpeechSegmenter::Event>& ev, Kind k) {
    int n = 0;
    for (const auto& e : ev) n += (e.kind == k);
    return n;
}

double seconds(int64_t samples) { return static_cast<double>(samples) / kRate; }

}  // namespace

TEST(SpeechSegmenter, CutsInTheMiddleOfAPauseAfterEnoughSpeech) {
    auto seg = makeScripted();
    auto ev = feedLive(seg, concat({tone(2.0), tone(0.6, 0.0f), tone(1.0)}));

    ASSERT_EQ(count(ev, Kind::Chunk), 1);
    const auto& c = ev[0].chunk;
    EXPECT_EQ(c.start_sample, 0);
    EXPECT_NEAR(seconds(c.end_sample), 2.2, 0.05);  // 2 s of speech + half of the 0.4 s pause
    EXPECT_NEAR(c.speech_ms, 2000, 40);
    EXPECT_EQ(c.samples.size(), static_cast<size_t>(c.end_sample - c.start_sample));

    auto rest = seg.flush();
    ASSERT_EQ(count(rest, Kind::Chunk), 1);
    // Only silence between the chunks is dropped: the next one starts inside the pause.
    EXPECT_GE(rest[0].chunk.start_sample, c.end_sample);
    EXPECT_LT(seconds(rest[0].chunk.start_sample), 2.6);
    EXPECT_NEAR(rest[0].chunk.speech_ms, 1000, 40);
}

TEST(SpeechSegmenter, ShortPauseDoesNotCut) {
    auto seg = makeScripted();
    auto ev = feedLive(seg, concat({tone(2.0), tone(0.3, 0.0f), tone(1.0)}));
    EXPECT_EQ(count(ev, Kind::Chunk), 0);
    auto rest = seg.flush();
    ASSERT_EQ(count(rest, Kind::Chunk), 1);
    EXPECT_NEAR(rest[0].chunk.speech_ms, 3000, 40);
}

TEST(SpeechSegmenter, ShortWordWaitsForALongPause) {
    auto seg = makeScripted();
    auto ev = feedLive(seg, concat({tone(0.5), tone(0.8, 0.0f)}));
    EXPECT_EQ(count(ev, Kind::Chunk), 0);   // < 1 s of speech: a 0.4 s pause is not enough
    ev = feedLive(seg, tone(1.0, 0.0f));      // 1.8 s of silence in total
    ASSERT_EQ(count(ev, Kind::Chunk), 1);
    EXPECT_NEAR(ev[0].chunk.speech_ms, 500, 40);
}

TEST(SpeechSegmenter, DropsChunksWithTooLittleSpeech) {
    auto seg = makeScripted();
    feedLive(seg, concat({tone(1.0, 0.0f), tone(0.1)}));
    EXPECT_EQ(count(seg.flush(), Kind::Chunk), 0);
}

TEST(SpeechSegmenter, SilenceProducesNothingAndMemoryStaysBounded) {
    auto seg = makeScripted();
    auto ev = feedLive(seg, tone(30.0, 0.0f));
    EXPECT_TRUE(ev.empty());
    EXPECT_LE(seg.openChunk().size(), static_cast<size_t>(0.35 * kRate));  // pre-roll only
    EXPECT_TRUE(seg.flush().empty());
}

TEST(SpeechSegmenter, LeadingAndTrailingSilenceAreTrimmedToThePreroll) {
    auto seg = makeScripted();
    feedLive(seg, concat({tone(5.0, 0.0f), tone(1.0), tone(1.0, 0.0f)}));
    auto rest = seg.flush();
    ASSERT_EQ(count(rest, Kind::Chunk), 1);
    const auto& c = rest[0].chunk;
    EXPECT_NEAR(seconds(c.start_sample), 4.7, 0.05);           // 0.3 s pre-roll before the speech
    EXPECT_NEAR(seconds(c.end_sample - c.start_sample), 1.6, 0.07);  // pre-roll + speech + 0.3 s tail
}

TEST(SpeechSegmenter, ForcesACutAtTheLeastSpeechLikeFrameWhenNobodyPauses) {
    auto seg = makeScripted();
    // 25 s of continuous speech with a slightly less speech-like dip at 18.5 s.
    auto audio = concat({tone(18.5), tone(0.064, 0.5f), tone(6.436)});
    auto ev = feedLive(seg, audio);
    auto rest = seg.flush();
    ev.insert(ev.end(), rest.begin(), rest.end());

    ASSERT_EQ(count(ev, Kind::Chunk), 2);
    EXPECT_NEAR(seconds(ev[0].chunk.end_sample), 18.5, 0.05);
    for (const auto& e : ev) {
        EXPECT_LE(e.chunk.samples.size(), static_cast<size_t>(20 * kRate));
    }
    EXPECT_EQ(ev[1].chunk.start_sample, ev[0].chunk.end_sample);
}

TEST(SpeechSegmenter, ForcedCutNeverExceedsMaxChunkWithFlatSpeech) {
    SpeechSegmenter::Config cfg;
    cfg.max_chunk_ms = 10000;  // a shorter limit, so the test needs less audio
    auto seg = makeScripted(cfg);
    auto ev = feedLive(seg, tone(35.0));
    auto rest = seg.flush();
    ev.insert(ev.end(), rest.begin(), rest.end());
    ASSERT_GE(count(ev, Kind::Chunk), 4);
    int64_t expected_start = 0;
    for (const auto& e : ev) {
        EXPECT_LE(e.chunk.samples.size(), static_cast<size_t>(10 * kRate));
        EXPECT_EQ(e.chunk.start_sample, expected_start);
        expected_start = e.chunk.end_sample;
    }
}

TEST(SpeechSegmenter, EndpointingEndsTheUtteranceAndTheNextOneStartsAtZero) {
    SpeechSegmenter::Config cfg;
    cfg.endpoint_silence_ms = 800;
    auto seg = makeScripted(cfg);
    auto ev = feedLive(seg, concat({tone(2.0), tone(0.5, 0.0f), tone(1.0), tone(1.2, 0.0f),
                                    tone(1.5), tone(1.2, 0.0f)}));

    ASSERT_EQ(ev.size(), 5u);
    EXPECT_EQ(ev[0].kind, Kind::Chunk);   // cut at the 0.5 s pause (no end: < 800 ms)
    EXPECT_EQ(ev[1].kind, Kind::Chunk);
    EXPECT_EQ(ev[2].kind, Kind::Endpointing);
    EXPECT_EQ(ev[3].kind, Kind::Chunk);
    EXPECT_EQ(ev[4].kind, Kind::Endpointing);
    EXPECT_LT(seconds(ev[3].chunk.start_sample), 0.5);  // utterance-relative timeline restarted
    EXPECT_NEAR(ev[3].chunk.speech_ms, 1500, 40);
    EXPECT_TRUE(seg.flush().empty());  // a commit right after the end: nothing left
}

TEST(SpeechSegmenter, SilenceSafetyNetClosesTheUtteranceWithItsSpeech) {
    SpeechSegmenter::Config cfg;
    cfg.max_silence_ms = 3000;  // MAX_SILENCE_SEC, shortened for the test
    auto seg = makeScripted(cfg);
    auto ev = feedLive(seg, concat({tone(0.6), tone(3.5, 0.0f)}));

    ASSERT_EQ(ev.size(), 2u);
    EXPECT_EQ(ev[0].kind, Kind::Chunk);
    EXPECT_NEAR(ev[0].chunk.speech_ms, 600, 40);  // what was said is kept
    EXPECT_EQ(ev[1].kind, Kind::SilenceTimeout);
}

TEST(SpeechSegmenter, SilenceSafetyNetNeedsSpeechFirst) {
    SpeechSegmenter::Config cfg;
    cfg.max_silence_ms = 3000;
    auto seg = makeScripted(cfg);
    EXPECT_TRUE(feedLive(seg, tone(10.0, 0.0f)).empty());
}

TEST(SpeechSegmenter, AClickDoesNotEndAnUtterance) {
    SpeechSegmenter::Config cfg;
    cfg.endpoint_silence_ms = 800;
    cfg.max_silence_ms = 2000;
    auto seg = makeScripted(cfg);
    EXPECT_TRUE(feedLive(seg, concat({tone(0.1), tone(3.0, 0.0f)})).empty());
}

TEST(SpeechSegmenter, FlushNeverReturnsAnEndEvenWhenItsLastFrameReachesTheEndpoint) {
    SpeechSegmenter::Config cfg;
    cfg.endpoint_silence_ms = 800;   // 25 frames
    auto seg = makeScripted(cfg);
    // 1.5 s of tone = 46 frames + 448 samples; then 64 + 24 * 512 + 100 samples of silence:
    // 24 silent frames are processed and 100 samples wait for the commit's zero padding.
    auto ev = seg.feed(concat({tone(1.5), tone((64 + 24 * 512 + 100) / double(kRate), 0.0f)}).data(),
                       24000 + 64 + 24 * 512 + 100);
    EXPECT_EQ(count(ev, Kind::Endpointing), 0);
    auto rest = seg.flush();
    EXPECT_EQ(count(rest, Kind::Endpointing), 0);
    EXPECT_EQ(count(rest, Kind::SilenceTimeout), 0);
    EXPECT_EQ(count(ev, Kind::Chunk) + count(rest, Kind::Chunk), 1);
}

TEST(SpeechSegmenter, ForcedCutLooksOnlyAtTheLastSeconds) {
    auto seg = makeScripted();
    // The only dip is at 16 s, outside the 3 s window before the 20 s limit: not the cut point.
    auto ev = feedLive(seg, concat({tone(16.0), tone(0.064, 0.5f), tone(6.0)}));
    ASSERT_EQ(count(ev, Kind::Chunk), 1);
    EXPECT_GT(seconds(ev[0].chunk.end_sample), 19.0);
}

TEST(SpeechSegmenter, EventsDoNotDependOnHowTheAudioIsSplit) {
    SpeechSegmenter::Config cfg;
    cfg.endpoint_silence_ms = 800;
    const auto audio = concat({tone(2.0), tone(0.5, 0.0f), tone(1.0), tone(1.2, 0.0f), tone(1.5), tone(1.2, 0.0f)});
    auto live = makeScripted(cfg);
    auto once = makeScripted(cfg);
    auto a = feedLive(live, audio);
    auto b = once.feed(audio.data(), audio.size());
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].kind, b[i].kind);
        EXPECT_EQ(a[i].chunk.start_sample, b[i].chunk.start_sample);
        EXPECT_EQ(a[i].chunk.end_sample, b[i].chunk.end_sample);
    }
}

TEST(SpeechSegmenter, HysteresisKeepsTheCurrentState) {
    // In-between probabilities (0.4) never start speech...
    auto quiet = makeScripted();
    EXPECT_TRUE(feedLive(quiet, concat({tone(1.0, 0.0f), tone(30.0, 0.5f)})).empty());
    EXPECT_TRUE(quiet.flush().empty());
    // ...and never end it: no pause, so no cut before the flush.
    auto talking = makeScripted();
    EXPECT_TRUE(feedLive(talking, concat({tone(2.0), tone(3.0, 0.5f)})).empty());
    auto rest = talking.flush();
    ASSERT_EQ(count(rest, Kind::Chunk), 1);
    EXPECT_NEAR(rest[0].chunk.speech_ms, 5000, 60);
}

TEST(SpeechSegmenter, LongPauseCutKeepsOnlyAShortTail) {
    auto seg = makeScripted();
    auto ev = feedLive(seg, concat({tone(0.5), tone(1.6, 0.0f)}));
    ASSERT_EQ(count(ev, Kind::Chunk), 1);
    EXPECT_LE(seconds(ev[0].chunk.end_sample - ev[0].chunk.start_sample), 0.5 + 0.35 + 0.35);
}

TEST(SpeechSegmenter, FlushKeepsTheLastPartialFrame) {
    auto seg = makeScripted();
    std::vector<float> audio = tone(1.0);
    audio.resize(audio.size() + 100, 1.0f);  // 100 samples past the last whole frame
    seg.feed(audio.data(), audio.size());
    auto rest = seg.flush();
    ASSERT_EQ(count(rest, Kind::Chunk), 1);
    EXPECT_GE(rest[0].chunk.samples.size(), audio.size());
}

// ── Real Silero ─────────────────────────────────────────────────────────────

namespace {

const std::string kVadModel = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/models/ggml-silero-v5.1.2.bin";
const std::string kJfk = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/samples/jfk.wav";

std::vector<float> loadWav16kMono(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (size_t i = 12; i + 8 <= b.size();) {
        uint32_t sz = static_cast<uint8_t>(b[i + 4]) | (static_cast<uint8_t>(b[i + 5]) << 8) |
                      (static_cast<uint8_t>(b[i + 6]) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(b[i + 7])) << 24);
        if (b[i] == 'd' && b[i + 1] == 'a' && b[i + 2] == 't' && b[i + 3] == 'a') {
            std::vector<float> out;
            for (size_t p = i + 8; p + 1 < std::min(b.size(), i + 8 + sz); p += 2) {
                int16_t s = static_cast<int16_t>(static_cast<uint8_t>(b[p]) | (static_cast<uint8_t>(b[p + 1]) << 8));
                out.push_back(s / 32768.0f);
            }
            return out;
        }
        i += 8 + sz + (sz & 1);
    }
    return {};
}

}  // namespace

class SileroSegmenterTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(kVadModel) || !std::filesystem::exists(kJfk)) {
            GTEST_SKIP() << "Silero model or jfk.wav not found";
        }
        jfk_ = loadWav16kMono(kJfk);
        ASSERT_FALSE(jfk_.empty());
    }
    std::vector<float> jfk_;
};

// Feeding whole frames over several calls must equal one call: the streaming
// segmenter relies on it (the LSTM state carries over, nothing else does).
TEST_F(SileroSegmenterTest, ProbabilitiesDoNotDependOnHowTheAudioIsSplit) {
    const int frames = static_cast<int>(jfk_.size() / FrameVad::kFrameSamples);
    SileroFrameVad whole(kVadModel, 2);
    const auto expected = whole.probabilities(jfk_.data(), frames);

    SileroFrameVad split(kVadModel, 2);
    std::vector<float> got;
    for (int i = 0; i < frames;) {
        const int n = std::min(3, frames - i);  // 96 ms at a time, like a live client
        auto p = split.probabilities(jfk_.data() + static_cast<size_t>(i) * FrameVad::kFrameSamples, n);
        got.insert(got.end(), p.begin(), p.end());
        i += n;
    }
    ASSERT_EQ(got.size(), expected.size());
    for (size_t i = 0; i < got.size(); ++i) {
        EXPECT_NEAR(got[i], expected[i], 1e-4) << "frame " << i;
    }
}

TEST_F(SileroSegmenterTest, RealSpeechIsCutIntoChunksAndEndpointingSplitsUtterances) {
    SpeechSegmenter::Config cfg;
    cfg.endpoint_silence_ms = 800;
    SpeechSegmenter seg(std::make_unique<SileroFrameVad>(kVadModel, 2), cfg);

    auto ev = feedLive(seg, concat({jfk_, std::vector<float>(static_cast<size_t>(1.5 * kRate), 0.0f), jfk_,
                                    std::vector<float>(static_cast<size_t>(1.5 * kRate), 0.0f)}));
    // jfk.wav has inner pauses of ~1 s, so it may end more utterances than the two forced ones.
    EXPECT_GE(count(ev, Kind::Endpointing), 2);
    EXPECT_EQ(ev.back().kind, Kind::Endpointing);
    EXPECT_GE(count(ev, Kind::Chunk), 2);
    int speech_ms = 0;
    for (const auto& e : ev) {
        if (e.kind != Kind::Chunk) continue;
        EXPECT_LE(e.chunk.samples.size(), static_cast<size_t>(20 * kRate));
        speech_ms += e.chunk.speech_ms;
    }
    EXPECT_GT(speech_ms, 2 * 7000);  // jfk.wav holds ~8 s of speech, twice
}
