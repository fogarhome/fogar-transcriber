#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <vector>

struct whisper_context;
struct whisper_state;

/// The whisper states of one loaded model, shared by every decode of every session.
///
/// A whisper_state holds the per-decode buffers (mel, KV caches, compute buffers): ~236 MiB of
/// VRAM for large-v3-turbo when created, ~357 MiB once a beam search has grown its self-attention
/// cache. One per session made VRAM grow with the number of connections (6 dictations at once
/// ran a 3 GB GPU out of memory and killed the process). Decodes are already capped by
/// InferenceLimiter, so the pool holds one state per inference slot and VRAM is the model plus
/// at most `size` states, however many sessions are open.
///
/// Contract: a decode borrows a state only while it holds an InferenceLimiter slot, for the
/// whisper_full_with_state() call plus reading its results, and gives it back right after. With
/// `size` equal to the slot count a slot holder always finds a free state; if that is ever broken
/// borrow() waits for one and fails cleanly (throws) after its timeout.
///
/// States are created lazily, the first time no idle one exists, so a pool that never sees
/// concurrent decodes keeps a single state. They are not warmed up at load: on CPU (ggml-small)
/// warming 4 states with a short beam decode took ~1.5 s before the first `ready` and made the
/// first chunk no faster (RealModelPoolTest.DISABLED_WarmUpCost). A borrowed state behaves as a fresh one: its text
/// context from earlier decodes is cleared before it is handed out (see clearTextContext), and
/// everything else whisper_full_with_state() resets itself at the start of every call.
///
/// Owned by ModelCache with the model; freed before whisper_free(). Thread-safe.
class WhisperStatePool {
public:
    /// How states are made, freed and cleared. Tests replace them to run without a model.
    struct Hooks {
        std::function<whisper_state*(whisper_context*)> create;               // null on failure
        std::function<void(whisper_state*)> destroy;
        std::function<bool(whisper_context*, whisper_state*)> clear;          // false: the state is unusable
    };

    static constexpr std::chrono::milliseconds kDefaultBorrowTimeout{30000};

    /// The real hooks: whisper_init_state, whisper_free_state and clearTextContext.
    static Hooks whisperHooks();

    /// `size` states at most (at least 1). `ctx` must outlive the pool.
    WhisperStatePool(whisper_context* ctx, int size, Hooks hooks = whisperHooks());
    /// Waits for every lease to come back, then frees the states.
    ~WhisperStatePool();

    WhisperStatePool(const WhisperStatePool&) = delete;
    WhisperStatePool& operator=(const WhisperStatePool&) = delete;

    /// A borrowed state, given back when the lease is destroyed. Movable, not copyable.
    class Lease {
    public:
        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&&) = delete;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease();

        whisper_state* state() const { return state_; }
        /// whisper_full_with_state() returned -7 and already freed the state (it could not grow
        /// its KV cache): the pool forgets it and makes a new one the next time that slot is needed.
        void markFreed() { freed_ = true; }

    private:
        friend class WhisperStatePool;
        Lease(WhisperStatePool* pool, size_t index, whisper_state* state)
            : pool_(pool), index_(index), state_(state) {}

        WhisperStatePool* pool_;
        size_t index_;
        whisper_state* state_;
        bool freed_ = false;
    };

    /// A free state, created if needed. Waits up to `timeout` for one to be given back; throws
    /// std::runtime_error on timeout or when a state cannot be created or cleared.
    Lease borrow(std::chrono::milliseconds timeout = kDefaultBorrowTimeout);

    whisper_context* ctx() const { return ctx_; }
    int size() const { return static_cast<int>(slots_.size()); }
    /// States alive now (idle or borrowed).
    int created() const;
    /// States borrowed now.
    int borrowed() const;

    /// Makes `state` (borrowed and used before) indistinguishable from a fresh one for the next
    /// whisper_full_with_state(). That call resets everything it uses at its start (results, mel,
    /// decoders, RNGs, KV caches, language) except the text context it carries between calls
    /// (prompt_past), which only no_context=true clears. Callers with no_context=false (the HTTP
    /// file endpoint) would otherwise get the previous decode's text as context. Clears it with a
    /// whisper_full_with_state() call that stops before its first encoder pass: no GPU work, no
    /// mel computed, microseconds. Returns false if whisper refused the call.
    static bool clearTextContext(whisper_context* ctx, whisper_state* state);

private:
    struct Slot {
        whisper_state* state = nullptr;   // null: not created yet, or freed by whisper (-7)
        bool busy = false;
        bool used = false;                // decoded since it was created or cleared
    };

    void giveBack(size_t index, bool freed);

    whisper_context* ctx_;
    Hooks hooks_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<Slot> slots_;
};
