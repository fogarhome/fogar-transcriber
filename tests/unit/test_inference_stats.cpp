#include <gtest/gtest.h>
#include "whisper/InferenceStats.h"
#include <sstream>
#include <string>

// Value of a "<name> <value>" line in the metrics text, or -1 if absent.
static double metricValue(const std::string& metrics, const std::string& name) {
    std::istringstream in(metrics);
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(name + " ", 0) == 0) return std::stod(line.substr(name.size() + 1));
    }
    return -1.0;
}

TEST(InferenceStats, MetricsContainAllCounters) {
    const std::string m = InferenceStats::instance().getMetrics();
    for (const char* name : {"transcription_inference_passes_total",
                             "transcription_inference_seconds_total",
                             "transcription_decoded_audio_seconds_total",
                             "transcription_received_audio_seconds_total"}) {
        EXPECT_GE(metricValue(m, name), 0.0) << name;
    }
}

TEST(InferenceStats, CountersAccumulateInSecondsOf16kHzAudio) {
    auto& stats = InferenceStats::instance();  // process-wide: compare deltas, never absolutes
    const std::string before = stats.getMetrics();

    stats.addReceived(32000);       // 2 s of audio
    stats.addPass(16000, 250000);   // 1 s decoded in 0.25 s
    stats.addPass(8000, -5);        // negative durations are clamped to 0

    const std::string after = stats.getMetrics();
    auto delta = [&](const char* name) { return metricValue(after, name) - metricValue(before, name); };
    EXPECT_DOUBLE_EQ(delta("transcription_inference_passes_total"), 2.0);
    EXPECT_NEAR(delta("transcription_received_audio_seconds_total"), 2.0, 1e-6);
    EXPECT_NEAR(delta("transcription_decoded_audio_seconds_total"), 1.5, 1e-6);
    EXPECT_NEAR(delta("transcription_inference_seconds_total"), 0.25, 1e-6);
}

TEST(InferenceStats, AnAbortedPassCountsItsTimeButNoDecodedAudio) {
    auto& stats = InferenceStats::instance();
    const std::string before = stats.getMetrics();

    stats.addAbortedPass(400000);   // a stale partial, stopped after 0.4 s

    const std::string after = stats.getMetrics();
    auto delta = [&](const char* name) { return metricValue(after, name) - metricValue(before, name); };
    EXPECT_DOUBLE_EQ(delta("transcription_inference_passes_total"), 1.0);
    EXPECT_DOUBLE_EQ(delta("transcription_inference_aborted_passes_total"), 1.0);
    EXPECT_NEAR(delta("transcription_inference_seconds_total"), 0.4, 1e-6);
    EXPECT_NEAR(delta("transcription_decoded_audio_seconds_total"), 0.0, 1e-9);
}
