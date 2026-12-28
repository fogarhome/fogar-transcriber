#include "whisper/StatePool.h"

#include <whisper.h>

#include <stdexcept>
#include <string>

#include "log/Log.h"
#include "log/WhisperLog.h"

WhisperStatePool::Hooks WhisperStatePool::whisperHooks() {
    return Hooks{[](whisper_context* ctx) { return whisper_init_state(ctx); },
                 [](whisper_state* state) { whisper_free_state(state); },
                 &WhisperStatePool::clearTextContext};
}

WhisperStatePool::WhisperStatePool(whisper_context* ctx, int size, Hooks hooks)
    : ctx_(ctx), hooks_(std::move(hooks)), slots_(static_cast<size_t>(size > 0 ? size : 1)) {
    if (!ctx_) throw std::invalid_argument("[WhisperStatePool] null whisper context");
}

WhisperStatePool::~WhisperStatePool() {
    std::unique_lock<std::mutex> lock(mutex_);
    // ModelCache frees the pool only once no session holds the model, so nothing should be
    // borrowed here; if a decode is still running (forceUnload), let it finish first.
    cv_.wait(lock, [this] {
        for (const Slot& s : slots_) if (s.busy) return false;
        return true;
    });
    for (Slot& s : slots_) {
        if (s.state) hooks_.destroy(s.state);
        s.state = nullptr;
    }
}

WhisperStatePool::Lease::Lease(Lease&& other) noexcept
    : pool_(other.pool_), index_(other.index_), state_(other.state_), freed_(other.freed_) {
    other.pool_ = nullptr;
}

WhisperStatePool::Lease::~Lease() {
    if (pool_) pool_->giveBack(index_, freed_);
}

WhisperStatePool::Lease WhisperStatePool::borrow(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    size_t index = slots_.size();
    auto pick = [this, &index] {
        // An idle state that already exists first, so new ones (VRAM) are made only for concurrency.
        size_t empty = slots_.size();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].busy) continue;
            if (slots_[i].state) { index = i; return true; }
            if (empty == slots_.size()) empty = i;
        }
        index = empty;
        return index < slots_.size();
    };
    if (!cv_.wait_for(lock, timeout, pick)) {
        // Every borrower holds an inference slot and there are as many states as slots, so this
        // means the pool is smaller than the slot count or a lease was not given back.
        Log::error("WhisperStatePool: no free whisper state within " + std::to_string(timeout.count()) +
                   " ms (" + std::to_string(slots_.size()) + " states)");
        throw std::runtime_error("[WhisperStatePool] no free whisper state");
    }
    Slot& slot = slots_[index];
    slot.busy = true;
    whisper_state* state = slot.state;
    const bool used = slot.used;
    lock.unlock();

    // Slow (allocations, possibly on the GPU): outside the lock, the slot is ours. Whatever happens
    // here, the slot must end idle again or with a lease: a slot left busy would make the pool one
    // state short for good, and its destructor (run by ModelCache under its lock) wait forever.
    bool ok = true;
    try {
        if (!state) {
            state = hooks_.create(ctx_);
            ok = state != nullptr;
            if (ok) Log::info("WhisperStatePool: created whisper state " + std::to_string(index + 1) + "/" +
                              std::to_string(slots_.size()));
        } else if (used && !hooks_.clear(ctx_, state)) {
            whisper_state* unusable = state;
            state = nullptr;
            ok = false;
            hooks_.destroy(unusable);
        }
    } catch (...) {
        // A throw from clear() leaves the state half-cleared: drop it (a new one is made next time).
        // One created just before a later throw is fresh and stays.
        if (state && used) {
            whisper_state* unusable = state;
            state = nullptr;
            try { hooks_.destroy(unusable); } catch (...) {}
        }
        lock.lock();
        slot.state = state;
        slot.used = false;
        slot.busy = false;
        cv_.notify_all();
        throw;
    }

    lock.lock();
    slot.state = state;
    slot.used = false;
    if (!ok) {
        slot.busy = false;
        cv_.notify_all();
        throw std::runtime_error("[WhisperStatePool] failed to create or clear a whisper state");
    }
    return Lease(this, index, state);
}

void WhisperStatePool::giveBack(size_t index, bool freed) {
    std::lock_guard<std::mutex> lock(mutex_);
    Slot& slot = slots_[index];
    if (freed) {
        slot.state = nullptr;   // whisper already freed it; the slot makes a new one when needed
        slot.used = false;
    } else {
        slot.used = true;
    }
    slot.busy = false;
    cv_.notify_all();
}

int WhisperStatePool::created() const {
    std::lock_guard<std::mutex> lock(mutex_);
    int n = 0;
    for (const Slot& s : slots_) n += s.state ? 1 : 0;
    return n;
}

int WhisperStatePool::borrowed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    int n = 0;
    for (const Slot& s : slots_) n += s.busy ? 1 : 0;
    return n;
}

namespace {
// Marks this thread's whisper logs as expected (see WhisperLog.h) however the call ends.
struct QuietWhisperLog {
    bool saved = whisperQuiet();
    QuietWhisperLog() { whisperQuiet() = true; }
    ~QuietWhisperLog() { whisperQuiet() = saved; }
};
}  // namespace

// Evidence (third_party/whisper.cpp/src/whisper.cpp, whisper_full_with_state): a call clears
// result_all (~6993), recomputes the mel from its samples (~6997), sets lang_id (~7019 / ~7166),
// re-seeds every decoder's RNG (~7089, ~7102), sets exp_n_audio_ctx (~7159), resets each decoder's
// sequence and flags per window (~7269) and clears kv_self before each prompt (~7350); kv_cross is
// written by every encoder pass. Only prompt_past0/1 survive between calls (~7106), and only
// no_context=true clears them (~7108). That clearing happens before the first encoder_begin
// callback (~7220), so a call with no_context=true that stops there clears them and nothing else
// (it also leaves lang_id and the RNGs as every real call sets them anyway).
bool WhisperStatePool::clearTextContext(whisper_context* ctx, whisper_state* state) {
    // n_samples = 0 keeps the state's mel instead of computing one; 1 s of silent mel gets the call
    // past its "input is too short" return (~7047), which comes before the clearing.
    const int n_mel = whisper_model_n_mels(ctx);
    const int n_len = 100;
    const std::vector<float> mel(static_cast<size_t>(n_len) * static_cast<size_t>(n_mel), 0.0f);
    if (whisper_set_mel_with_state(ctx, state, mel.data(), n_len, n_mel) != 0) return false;

    whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.n_threads = 1;
    p.language = "en";              // never "auto": no language detection pass
    p.no_context = true;            // the point of the call
    p.greedy.best_of = 1;
    p.temperature_inc = 0.0f;
    p.print_progress = false;
    p.print_timestamps = false;
    p.print_realtime = false;
    p.print_special = false;
    p.encoder_begin_callback = [](whisper_context*, whisper_state*, void*) { return false; };
    // whisper logs the stop as an ERROR (and, for distilled models, a no_timestamps WARN): expected
    // on every reuse, so dropped even with LOG_LEVEL=debug.
    QuietWhisperLog quiet;
    return whisper_full_with_state(ctx, state, p, nullptr, 0) == 0;
}
