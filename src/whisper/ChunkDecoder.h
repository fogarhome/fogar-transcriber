#pragma once

#include <memory>
#include <string>
#include <vector>

struct whisper_context;
struct whisper_state;

/// Decodes one chunk of 16 kHz mono audio to text. An interface so the pipeline
/// can be tested without a model. Not thread-safe: one per session.
class ChunkDecoder {
public:
    virtual ~ChunkDecoder() = default;
    /// `prompt` is the text that precedes the chunk (may be empty). `partial` marks a
    /// throwaway guess over the open chunk. Throws on failure.
    virtual std::string decode(const std::vector<float>& audio, const std::string& prompt, bool partial) = 0;
};

/// Whisper decoder: one pass per chunk, encoder context cut to the chunk length.
class WhisperChunkDecoder : public ChunkDecoder {
public:
    struct Params {
        std::string language = "es";
        int n_threads = 4;
        int beam_size = 1;
        float temperature = 0.0f;
        float temperature_inc = 0.0f;
        float no_speech_thold = 0.3f;
        float logprob_thold = -0.7f;
        std::string initial_prompt;   // server-wide vocabulary, put before the per-chunk prompt
    };

    /// `ctx` is shared (owned by ModelCache); the decoder owns its own whisper_state.
    WhisperChunkDecoder(whisper_context* ctx, Params params);
    ~WhisperChunkDecoder() override;

    WhisperChunkDecoder(const WhisperChunkDecoder&) = delete;
    WhisperChunkDecoder& operator=(const WhisperChunkDecoder&) = delete;

    std::string decode(const std::vector<float>& audio, const std::string& prompt, bool partial) override;

    /// Language actually used: "auto" is locked to the one detected in the first chunk
    /// (never in a partial, which may hold too little speech).
    const std::string& language() const { return params_.language; }

private:
    whisper_context* ctx_;
    whisper_state* state_ = nullptr;
    Params params_;
};
