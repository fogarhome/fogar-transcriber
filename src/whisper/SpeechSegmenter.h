#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct whisper_vad_context;

/**
 * @brief Speech probabilities for consecutive 512-sample frames (32 ms @ 16 kHz).
 *
 * Stateful: frames must be fed in order. An interface so the segmenter's
 * cutting rules can be tested with scripted probabilities, and with real
 * Silero in a separate test.
 */
class FrameVad {
public:
    static constexpr int kFrameSamples = 512;

    virtual ~FrameVad() = default;
    /// `n_frames * kFrameSamples` samples in, one probability per frame out.
    virtual std::vector<float> probabilities(const float* samples, int n_frames) = 0;
};

/// Silero VAD through whisper.cpp's streaming API: CPU, LSTM state kept across calls.
/// Feeding whole frames in several calls gives the same probabilities as one call
/// (whisper.cpp runs Silero frame by frame with no context beyond the LSTM state).
class SileroFrameVad : public FrameVad {
public:
    SileroFrameVad(const std::string& model_path, int n_threads);
    ~SileroFrameVad() override;

    SileroFrameVad(const SileroFrameVad&) = delete;
    SileroFrameVad& operator=(const SileroFrameVad&) = delete;

    std::vector<float> probabilities(const float* samples, int n_frames) override;

private:
    whisper_vad_context* ctx_ = nullptr;
};

/**
 * @brief Cuts a live 16 kHz mono stream into speech chunks at pauses.
 *
 * Each closed chunk is meant to be decoded exactly once. Rules, per utterance:
 * - a chunk is cut once it holds >= min_chunk_speech_ms_to_cut of speech and a
 *   pause of >= pause_ms follows it, or after any speech and a pause of
 *   >= long_pause_ms; the cut goes in the middle of the pause;
 * - a chunk that reaches max_chunk_ms is cut at its least speech-like frame of
 *   the last forced_cut_lookback_ms;
 * - chunks with < min_speech_ms of speech are dropped (silence, clicks, coughs);
 * - silence before the first speech of a chunk is trimmed to a short pre-roll,
 *   and so is silence after the last speech when the utterance ends, so memory
 *   stays bounded while nobody speaks;
 * - the segmenter ends the utterance itself after endpoint_silence_ms without
 *   speech (only if asked for, > 0) or after max_silence_ms (always), counted
 *   from the last speech frame and only once the utterance has had at least
 *   min_speech_ms of speech (a click does not start the clock).
 *
 * The VAD state (Silero LSTM and the speech/silence hysteresis) is never reset
 * between utterances: the stream is continuous, and an utterance can end in the
 * middle of a feed() whose probabilities are already computed.
 *
 * Not thread-safe: one instance per session, fed from one thread at a time.
 */
class SpeechSegmenter {
public:
    struct Config {
        float threshold = 0.5f;                  // speech if p >= threshold
        float neg_threshold = 0.35f;             // silence if p < neg_threshold; in between keeps the state
        int pause_ms = 400;
        int long_pause_ms = 1500;                // cuts even after a short word
        int min_chunk_speech_ms_to_cut = 1000;
        int min_speech_ms = 250;
        int max_chunk_ms = 20000;
        int forced_cut_lookback_ms = 3000;
        int preroll_ms = 300;
        int endpoint_silence_ms = 0;             // 0 = off: the client ends utterances
        int max_silence_ms = 60000;              // the MAX_SILENCE_SEC safety net
    };

    struct Chunk {
        std::vector<float> samples;
        int64_t start_sample = 0;                // relative to the start of the utterance
        int64_t end_sample = 0;
        int speech_ms = 0;
    };

    enum class EventKind { Chunk, Endpointing, SilenceTimeout };

    /// A closed chunk, or the end of the utterance decided by the segmenter.
    /// Events come in stream order; after an end event, chunks belong to the next utterance.
    struct Event {
        EventKind kind;
        Chunk chunk;                             // only for EventKind::Chunk
    };

    SpeechSegmenter(std::unique_ptr<FrameVad> vad, Config config);

    /// Feed any amount of audio; returns what it closed, in order.
    std::vector<Event> feed(const float* samples, size_t n);

    /// The client ends the utterance (commit): closes the open chunk, keeping it
    /// only if it holds enough speech. Never returns an end event. The next audio
    /// starts a new utterance.
    std::vector<Event> flush();

    /// The open chunk so far (for partial transcripts) and its speech. The reference
    /// is invalidated by the next feed() or flush(): copy it under the caller's lock.
    const std::vector<float>& openChunk() const { return open_; }
    int openChunkSpeechMs() const { return framesToMs(open_speech_frames_); }

    const Config& config() const { return cfg_; }

private:
    static int framesToMs(int frames) { return frames * FrameVad::kFrameSamples / 16; }
    static int msToFrames(int ms) { return (ms * 16 + FrameVad::kFrameSamples - 1) / FrameVad::kFrameSamples; }

    void processFrame(const float* frame, float prob, std::vector<Event>& out, bool allow_end);
    void cutAt(size_t frames, std::vector<Event>& out);   // closes frames [0, frames) of the open chunk
    void closeUtterance(std::vector<Event>& out);           // last chunk, trailing silence trimmed
    void startUtterance();

    std::unique_ptr<FrameVad> vad_;
    Config cfg_;

    std::vector<float> pending_;                 // < one frame, waiting for more audio
    std::vector<float> open_;                    // open chunk, whole frames only
    std::vector<float> open_probs_;              // one per frame of open_
    std::vector<char> open_speech_;              // one per frame of open_
    int64_t open_start_sample_ = 0;              // utterance-relative start of open_
    int open_speech_frames_ = 0;
    int trailing_silence_frames_ = 0;            // non-speech frames at the end of open_
    bool in_speech_ = false;                     // hysteresis state, continuous across utterances

    bool utterance_had_speech_ = false;
    int silence_since_speech_frames_ = 0;        // across chunk cuts, for the utterance end rules
};
