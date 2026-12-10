#include "whisper/ChunkDecoder.h"

#include <whisper.h>

#include <chrono>
#include <stdexcept>
#include <utility>

#include "whisper/InferenceStats.h"

WhisperChunkDecoder::WhisperChunkDecoder(whisper_context* ctx, Params params)
    : ctx_(ctx), params_(std::move(params)) {
    if (!ctx_) throw std::invalid_argument("[WhisperChunkDecoder] null whisper context");
    state_ = whisper_init_state(ctx_);
    if (!state_) throw std::runtime_error("[WhisperChunkDecoder] failed to create whisper state");
}

WhisperChunkDecoder::~WhisperChunkDecoder() {
    if (state_) whisper_free_state(state_);
}

std::string WhisperChunkDecoder::decode(const std::vector<float>& audio, const std::string& prompt, bool partial) {
    if (audio.empty()) return {};

    whisper_full_params p = whisper_full_default_params(
        params_.beam_size > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    if (params_.beam_size > 1) p.beam_search.beam_size = params_.beam_size;
    p.language = params_.language.c_str();
    p.n_threads = params_.n_threads;
    p.print_progress = false;
    p.print_timestamps = false;
    p.print_realtime = false;
    p.print_special = false;
    p.translate = false;
    p.no_context = true;            // context goes through the prompt, never through decoder state
    p.single_segment = false;
    p.suppress_blank = true;
    p.suppress_nst = true;
    p.temperature = params_.temperature;
    p.temperature_inc = params_.temperature_inc;
    p.no_speech_thold = params_.no_speech_thold;
    p.logprob_thold = params_.logprob_thold;

    // audio_ctx stays at its full 30 s on purpose. Cutting it to the chunk length made
    // Whisper repeat chunks or drop them (FLEURS, ggml-base: 26% WER against 6.6% with
    // the full context, even on whisper.cpp v1.9.6). The old sliding window cut it too.

    std::string full_prompt = params_.initial_prompt;
    if (!prompt.empty()) {
        if (!full_prompt.empty()) full_prompt += ' ';
        full_prompt += prompt;
    }
    if (!full_prompt.empty()) p.initial_prompt = full_prompt.c_str();

    const auto t0 = std::chrono::steady_clock::now();
    const int rc = whisper_full_with_state(ctx_, state_, p, audio.data(), static_cast<int>(audio.size()));
    InferenceStats::instance().addPass(
        audio.size(),
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    if (rc != 0) throw std::runtime_error("[WhisperChunkDecoder] whisper_full failed: " + std::to_string(rc));

    if (!partial && params_.language == "auto") {
        const char* detected = whisper_lang_str(whisper_full_lang_id_from_state(state_));
        if (detected) params_.language = detected;
    }

    std::string text;
    const int n = whisper_full_n_segments_from_state(state_);
    for (int i = 0; i < n; ++i) {
        if (const char* t = whisper_full_get_segment_text_from_state(state_, i)) text += t;
    }
    return text;
}
