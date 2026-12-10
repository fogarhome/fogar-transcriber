#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

/**
 * @brief Process-wide cumulative inference counters, exposed on /metrics.
 *
 * They let the benchmark (bench/) measure how many Whisper passes a session
 * costs, how much audio is decoded versus received, and the inference time
 * per second of audio. Counters only grow (Prometheus counters).
 */
class InferenceStats {
public:
    static InferenceStats& instance() {
        static InferenceStats inst;
        return inst;
    }

    // Audio received from a client (WebSocket chunk or decoded HTTP upload), 16 kHz samples.
    void addReceived(size_t samples) { received_samples_ += samples; }

    // One whisper_full_with_state() call over `samples` 16 kHz samples that took `micros`.
    void addPass(size_t samples, int64_t micros) {
        ++passes_;
        decoded_samples_ += samples;
        inference_micros_ += static_cast<uint64_t>(micros > 0 ? micros : 0);
    }

    // Prometheus text format: HELP, TYPE and value together for each counter.
    std::string getMetrics() const {
        auto counter = [](const char* name, const char* help, const std::string& value) {
            return std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " counter\n" +
                   name + " " + value + "\n";
        };
        auto seconds = [](uint64_t v, double per_second) {
            return std::to_string(static_cast<double>(v) / per_second);
        };
        return counter("transcription_inference_passes_total",
                       "Whisper decode passes (WebSocket and HTTP)",
                       std::to_string(passes_.load())) +
               counter("transcription_inference_seconds_total",
                       "Wall time spent inside Whisper decode passes",
                       seconds(inference_micros_.load(), 1e6)) +
               counter("transcription_decoded_audio_seconds_total",
                       "Audio passed to Whisper, after VAD gating",
                       seconds(decoded_samples_.load(), 16000.0)) +
               counter("transcription_received_audio_seconds_total",
                       "Audio received from clients",
                       seconds(received_samples_.load(), 16000.0));
    }

private:
    InferenceStats() = default;
    InferenceStats(const InferenceStats&) = delete;
    InferenceStats& operator=(const InferenceStats&) = delete;

    std::atomic<uint64_t> passes_{0};
    std::atomic<uint64_t> decoded_samples_{0};
    std::atomic<uint64_t> received_samples_{0};
    std::atomic<uint64_t> inference_micros_{0};
};
