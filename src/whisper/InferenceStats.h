#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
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

    // A partial pass aborted because it went stale (see TranscriptionPipeline). It is
    // still a pass and its wall time is GPU time spent, but its audio was not decoded,
    // so decoded_audio_seconds leaves it out (it stays "audio Whisper turned into text").
    void addAbortedPass(int64_t micros) {
        ++aborted_passes_;
        addPass(0, micros);
    }

    // Audio closed into chunks and waiting for the GPU, across all sessions (16 kHz samples).
    void addQueued(int64_t samples) { queued_samples_ += samples; }
    double queuedAudioSeconds() const { return static_cast<double>(queued_samples_.load()) / 16000.0; }
    // The one definition of "the GPU queue is full" (MAX_QUEUED_AUDIO_SEC): new sessions are
    // refused with QUEUE_FULL, new audio is dropped, and /ready answers busy.
    bool queueFull(double max_queued_audio_sec) const { return queuedAudioSeconds() >= max_queued_audio_sec; }

    // Something refused or dropped because a limit was reached; `reason` is a fixed label.
    void addRejected(const std::string& reason) {
        std::lock_guard<std::mutex> lock(rejected_mutex_);
        ++rejected_[reason];
    }

    // Prometheus text format: HELP, TYPE and value(s) together for each metric.
    std::string getMetrics() const {
        std::string rejected =
            "# HELP transcription_rejected_total Connections, sessions or audio refused by a limit\n"
            "# TYPE transcription_rejected_total counter\n";
        {
            std::lock_guard<std::mutex> lock(rejected_mutex_);
            for (const auto& [reason, n] : rejected_) {
                rejected += "transcription_rejected_total{reason=\"" + reason + "\"} " + std::to_string(n) + "\n";
            }
        }
        rejected +=
            "# HELP transcription_queue_audio_seconds Audio waiting to be decoded, all sessions\n"
            "# TYPE transcription_queue_audio_seconds gauge\n"
            "transcription_queue_audio_seconds " + std::to_string(queuedAudioSeconds()) + "\n";
        return rejected + countersText();
    }

private:
    std::string countersText() const {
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
               counter("transcription_inference_aborted_passes_total",
                       "Partial passes aborted because they went stale (a chunk or the utterance end queued, the session stopped, or any session's chunk waiting for or using the GPU); included in passes_total",
                       std::to_string(aborted_passes_.load())) +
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

    InferenceStats() = default;
    InferenceStats(const InferenceStats&) = delete;
    InferenceStats& operator=(const InferenceStats&) = delete;

    std::atomic<uint64_t> passes_{0};
    std::atomic<uint64_t> aborted_passes_{0};
    std::atomic<uint64_t> decoded_samples_{0};
    std::atomic<uint64_t> received_samples_{0};
    std::atomic<uint64_t> inference_micros_{0};
    std::atomic<int64_t> queued_samples_{0};
    mutable std::mutex rejected_mutex_;
    std::map<std::string, uint64_t> rejected_;
};
