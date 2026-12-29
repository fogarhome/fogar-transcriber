#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "text/Uncertain.h"

struct whisper_context;
struct whisper_state;
class WhisperStatePool;

/// Decodes one chunk of 16 kHz mono audio to text. An interface so the pipeline
/// can be tested without a model. Not thread-safe: one per session.
class ChunkDecoder {
public:
    virtual ~ChunkDecoder() = default;
    /// Says whether a partial decode in flight should stop. Called from the decoding thread,
    /// many times per pass: it must be cheap and lock-free.
    using AbortCheck = std::function<bool()>;

    /// `prompt` is the text that precedes the chunk (may be empty). `partial` marks a
    /// throwaway guess over the open chunk. Throws on failure.
    ///
    /// `abort` (may be empty) only applies to partials and is ignored otherwise: chunks are
    /// never aborted. Once it returns true the decode stops as soon as it can and returns
    /// "" (an aborted partial is not a failure and does not throw).
    virtual std::string decode(const std::vector<float>& audio, const std::string& prompt, bool partial,
                               const AbortCheck& abort) = 0;

    /// Per-word probabilities of the last decode() that returned, in order, so that the words
    /// joined are its text. Empty if the decoder has none (the default). Personal data.
    virtual const std::vector<text::WordProb>& lastWords() const { return no_words_; }

private:
    inline static const std::vector<text::WordProb> no_words_{};
};

/// Whisper decoder: one pass per chunk, with the full 30 s encoder context.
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

    /// `pool` is shared (owned by ModelCache with the model) and must outlive the decoder. The
    /// decoder owns no whisper_state: each decode() borrows one from the pool for the call and
    /// gives it back, so the caller must hold an InferenceLimiter slot around decode().
    WhisperChunkDecoder(WhisperStatePool& pool, Params params);
    ~WhisperChunkDecoder() override = default;

    WhisperChunkDecoder(const WhisperChunkDecoder&) = delete;
    WhisperChunkDecoder& operator=(const WhisperChunkDecoder&) = delete;

    /// Throws if no state can be borrowed (see WhisperStatePool::borrow).
    /// A partial with `abort` is checked before the encoder, after it and after every
    /// decoder step (whisper.cpp's encoder_begin and abort callbacks). An aborted pass counts
    /// in InferenceStats as a pass with its wall time but no decoded audio.
    std::string decode(const std::vector<float>& audio, const std::string& prompt, bool partial,
                       const AbortCheck& abort) override;

    const std::vector<text::WordProb>& lastWords() const override { return words_; }

    /// Language actually used: "auto" is locked to the one detected in the first chunk
    /// (never in a partial, which may hold too little speech).
    const std::string& language() const { return params_.language; }

private:
    void collectWords(whisper_state* state, int n_segments);

    WhisperStatePool& pool_;
    whisper_context* ctx_;
    Params params_;
    std::vector<text::WordProb> words_;
};
