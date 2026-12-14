#pragma once
#include <whisper.h>

#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>

#include "server/ServerConfig.h"
#include "whisper/ChunkDecoder.h"
#include "whisper/SpeechSegmenter.h"
#include "whisper/TranscriptionPipeline.h"

/// Options of one streaming session, shared by the WebSocket `start` message and
/// the query of POST /v1/audio/stream, and the one way to build its pipeline.
struct SessionOptions {
    /// The silence safety net: an utterance with speech and then this long without
    /// any closes on its own (reason "silence_timeout"), keeping what was said.
    static constexpr int MAX_SILENCE_SEC = 60;
    static constexpr size_t MAX_PROMPT_BYTES = 1000;
    static constexpr int MIN_ENDPOINT_MS = 200;
    static constexpr int MAX_ENDPOINT_MS = 10000;

    std::string language = "es";
    bool partials = true;
    std::string prompt;
    int endpoint_ms = 0;   // 0 = the client ends utterances

    /// ISO 639-1 code known to Whisper, or "auto". Checked without whisper_lang_id(),
    /// which logs unknown codes: client text must not reach the logs.
    static bool isKnownLanguage(const std::string& lang) {
        if (lang == "auto") return true;
        if (lang.size() < 2 || lang.size() > 3) return false;
        for (char c : lang) if (c < 'a' || c > 'z') return false;
        for (int i = 0; i <= whisper_lang_max_id(); ++i) {
            if (lang == whisper_lang_str(i)) return true;
        }
        return false;
    }

    /// "" if valid, else an error message safe to send back (no client text in it).
    std::string check() const {
        if (!isKnownLanguage(language)) return "Unknown 'language'";
        if (prompt.size() > MAX_PROMPT_BYTES) return "'prompt' is longer than 1000 bytes";
        if (endpoint_ms != 0 && (endpoint_ms < MIN_ENDPOINT_MS || endpoint_ms > MAX_ENDPOINT_MS)) {
            return "endpointing silence must be 200-10000 ms";
        }
        return "";
    }
};

/// How the session's audio is cut. The forced cut is 20 s with or without partials:
/// Whisper drops words at the edges of chunks that start or end mid-sentence, and
/// 10 s chunks doubled those edges. The encoder always runs its full 30 s context,
/// so a shorter open chunk would not make a partial much cheaper.
inline SpeechSegmenter::Config segmenterConfig(const ServerConfig& cfg, const SessionOptions& opts,
                                               int max_silence_ms) {
    SpeechSegmenter::Config sc;
    sc.threshold = cfg.vad_threshold;
    sc.max_chunk_ms = 20000;
    sc.endpoint_silence_ms = opts.endpoint_ms;
    sc.max_silence_ms = max_silence_ms;
    return sc;
}

/// The pipeline for one session: Silero segmenter, Whisper decoder with the server's
/// parameters plus the client's prompt. `ctx` is the shared model (ModelCache).
inline std::unique_ptr<TranscriptionPipeline> makePipeline(const ServerConfig& cfg, whisper_context* ctx,
                                                           const SessionOptions& opts,
                                                           TranscriptionPipeline::Callbacks callbacks,
                                                           int max_silence_ms,
                                                           std::chrono::milliseconds chunk_slot_timeout) {
    if (cfg.vad_model_path.empty()) throw std::runtime_error("no VAD model configured (--vad-model)");

    WhisperChunkDecoder::Params dp;
    dp.language = opts.language;
    dp.n_threads = cfg.whisper_threads;
    dp.beam_size = cfg.whisper_beam_size;
    dp.temperature = cfg.whisper_temperature;
    dp.temperature_inc = cfg.whisper_temperature_inc;
    dp.no_speech_thold = cfg.whisper_no_speech_thold;
    dp.logprob_thold = cfg.whisper_logprob_thold;
    dp.initial_prompt = cfg.whisper_initial_prompt;
    if (!opts.prompt.empty()) {
        if (!dp.initial_prompt.empty()) dp.initial_prompt += ' ';
        dp.initial_prompt += opts.prompt;
    }

    TranscriptionPipeline::Config pc;
    pc.partials = opts.partials;
    pc.chunk_slot_timeout = chunk_slot_timeout;

    return std::make_unique<TranscriptionPipeline>(
        std::make_unique<SpeechSegmenter>(std::make_unique<SileroFrameVad>(cfg.vad_model_path, cfg.whisper_threads),
                                          segmenterConfig(cfg, opts, max_silence_ms)),
        std::make_unique<WhisperChunkDecoder>(ctx, dp), pc, std::move(callbacks));
}
