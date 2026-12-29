#include "whisper/ChunkDecoder.h"

#include <whisper.h>

#include <chrono>
#include <stdexcept>
#include <utility>

#include "log/WhisperLog.h"
#include "whisper/InferenceStats.h"
#include "whisper/StatePool.h"

namespace {

// The one error code of whisper_full_with_state() after which the state is gone: it failed to
// grow the self-attention KV cache for more decoders and freed the state (whisper.cpp ~7343).
constexpr int kStateFreed = -7;

// Shared by whisper's encoder_begin and abort callbacks for one pass. Sticky: once the
// check said stop, every later callback says stop too.
struct AbortState {
    const ChunkDecoder::AbortCheck* check = nullptr;
    bool fired = false;
};

bool abortRequested(void* data) {
    auto* a = static_cast<AbortState*>(data);
    if (!a->fired && (*a->check)()) {
        a->fired = true;
        whisperAbortRequested() = true;   // whisper's unwinding ERROR lines are expected now
    }
    return a->fired;
}

// Clears the per-thread log flag however the pass ends.
struct AbortLogScope {
    ~AbortLogScope() { whisperAbortRequested() = false; }
};

}  // namespace

WhisperChunkDecoder::WhisperChunkDecoder(WhisperStatePool& pool, Params params)
    : pool_(pool), ctx_(pool.ctx()), params_(std::move(params)) {}

std::string WhisperChunkDecoder::decode(const std::vector<float>& audio, const std::string& prompt, bool partial,
                                        const AbortCheck& abort) {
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

    // Only partials can be aborted: chunks always run to the end, with the same params as
    // without this. whisper_full_with_state() resets what a pass uses at its start (results,
    // mel, decoders, KV cache; no_context clears the past prompt), so an aborted pass leaves
    // the state fine for the next call, which may be another session's.
    AbortState abort_state;
    AbortLogScope abort_log_scope;
    if (partial && abort) {
        abort_state.check = &abort;
        p.encoder_begin_callback = [](whisper_context*, whisper_state*, void* data) { return !abortRequested(data); };
        p.encoder_begin_callback_user_data = &abort_state;
        p.abort_callback = abortRequested;
        p.abort_callback_user_data = &abort_state;
    }

    // Borrowed for the call and for reading its results; given back when `lease` goes out of scope.
    // Any earlier user's text context is already cleared (and no_context clears it anyway).
    WhisperStatePool::Lease lease = pool_.borrow();
    whisper_state* state = lease.state();

    const auto t0 = std::chrono::steady_clock::now();
    const int rc = whisper_full_with_state(ctx_, state, p, audio.data(), static_cast<int>(audio.size()));
    const int64_t micros =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    if (rc == kStateFreed) {
        // whisper_full_with_state() already called whisper_free_state() on the state: the pool
        // forgets the pointer (freeing it again, or handing it out, would be a use-after-free).
        lease.markFreed();
        InferenceStats::instance().addPass(audio.size(), micros);   // as any failed pass
        throw std::runtime_error("[WhisperChunkDecoder] whisper_full failed: " + std::to_string(rc) +
                                 " (state freed, the pool makes a new one)");
    }
    // Aborted: whisper returns an error code (stopped after the encoder or a decoder step) or
    // 0 with whatever it had (stopped before an encoder). Either way the guess is stale.
    if (abort_state.fired) {
        InferenceStats::instance().addAbortedPass(micros);
        return {};
    }
    InferenceStats::instance().addPass(audio.size(), micros);
    if (rc != 0) throw std::runtime_error("[WhisperChunkDecoder] whisper_full failed: " + std::to_string(rc));

    if (!partial && params_.language == "auto") {
        const char* detected = whisper_lang_str(whisper_full_lang_id_from_state(state));
        if (detected) params_.language = detected;
    }

    std::string text;
    const int n = whisper_full_n_segments_from_state(state);
    for (int i = 0; i < n; ++i) {
        if (const char* t = whisper_full_get_segment_text_from_state(state, i)) text += t;
    }
    if (!partial) collectWords(state, n);
    return text;
}

// Special tokens (timestamps, end of text) are not text and are skipped; the rest is grouped into
// words with their probabilities by text::groupWords.
void WhisperChunkDecoder::collectWords(whisper_state* state, int n_segments) {
    const whisper_token eot = whisper_token_eot(ctx_);
    std::vector<text::TokenProb> tokens;
    for (int s = 0; s < n_segments; ++s) {
        const int nt = whisper_full_n_tokens_from_state(state, s);
        for (int t = 0; t < nt; ++t) {
            const whisper_token_data d = whisper_full_get_token_data_from_state(state, s, t);
            const char* piece = whisper_full_get_token_text_from_state(ctx_, state, s, t);
            if (d.id < eot && piece) tokens.push_back({piece, d.p});
        }
    }
    words_ = text::groupWords(tokens);
}
