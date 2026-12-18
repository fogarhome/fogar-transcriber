#include "whisper/ChunkDecoder.h"

#include <whisper.h>

#include <algorithm>
#include <cctype>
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

namespace {

bool hasLetterOrDigit(const char* s) {
    for (; *s; ++s) {
        const auto c = static_cast<unsigned char>(*s);
        if (c >= 0x80 || std::isalnum(c)) return true;   // a non-ASCII byte belongs to a letter here
    }
    return false;
}

}  // namespace

std::string WhisperChunkDecoder::decode(const std::vector<float>& audio, const std::string& prompt, bool partial) {
    words_.clear();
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
    if (!partial) collectWords(n);
    return text;
}

// A word is the tokens up to the next one that starts with a space; its probability is the
// lowest among its tokens that hold a letter or a digit (a doubtful comma must not flag the word
// before it). Special tokens (timestamps, end of text) are not text and are skipped.
void WhisperChunkDecoder::collectWords(int n_segments) {
    const whisper_token eot = whisper_token_eot(ctx_);
    for (int s = 0; s < n_segments; ++s) {
        const int nt = whisper_full_n_tokens_from_state(state_, s);
        for (int t = 0; t < nt; ++t) {
            const whisper_token_data d = whisper_full_get_token_data_from_state(state_, s, t);
            const char* piece = whisper_full_get_token_text_from_state(ctx_, state_, s, t);
            if (d.id >= eot || !piece) continue;
            if (words_.empty() || piece[0] == ' ') words_.push_back({"", 1.0f});
            text::WordProb& w = words_.back();
            w.text += piece;
            if (hasLetterOrDigit(piece)) w.p = std::min(w.p, d.p);
        }
    }
}
