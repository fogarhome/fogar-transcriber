#pragma once
#include <string>
#include <mutex>
#include <condition_variable>
#include <future>
#include <chrono>
#include <functional>
#include <memory>
#include <whisper.h>
#include <ggml-backend.h>
#include "log/Log.h"
#include "whisper/StatePool.h"

/**
 * @brief Singleton cache for the whisper model context.
 *
 * Manages the lifecycle of a shared whisper_context using reference counting
 * and a configurable TTL. The model loads on the first acquire() call and
 * unloads automatically after the TTL expires with no active sessions.
 *
 * Thread-safe: all public methods are protected by a mutex.
 *
 * The model comes with its WhisperStatePool: one whisper_state per inference slot, shared by
 * all sessions, so VRAM is the model plus at most that many states however many sessions are
 * open. A decode borrows a state from statePool() while it holds an InferenceLimiter slot. The
 * pool is freed with the model, before whisper_free().
 */
class ModelCache {
public:
    static ModelCache& instance() {
        static ModelCache inst;
        return inst;
    }

    /**
     * @brief Configure the cache before first use.
     * @param ttl_seconds  Seconds to keep the model after the last release().
     *                     0 = unload immediately. -1 = keep forever.
     */
    void configure(int ttl_seconds) {
        std::lock_guard<std::mutex> lock(mutex_);
        ttl_seconds_ = ttl_seconds;
    }

    /**
     * @brief Configure the cache before first use, with the size of the state pool.
     * @param state_pool_size  States in the pool of the next model loaded: the number of inference
     *                         slots (InferenceLimiter, --max-concurrent-inference). Ignored if not
     *                         positive, as InferenceLimiter::setMaxConcurrency() ignores it, so the
     *                         two keep the same size (the server refuses such a value anyway).
     */
    void configure(int ttl_seconds, int state_pool_size) {
        std::lock_guard<std::mutex> lock(mutex_);
        ttl_seconds_ = ttl_seconds;
        if (state_pool_size > 0) state_pool_size_ = state_pool_size;
    }

    /**
     * @brief Acquire a reference to the model.
     *
     * Loads the model from disk if it is not already cached.
     * Blocks until the model is ready.
     *
     * @param model_path  Path to the .bin model file.
     * @param use_gpu     Whether to use GPU acceleration.
     * @return A valid whisper_context pointer (never null).
     * @throws std::runtime_error if loading fails.
     */
    whisper_context* acquire(const std::string& model_path, bool use_gpu = true) {
        std::lock_guard<std::mutex> lock(mutex_);

        // Cancel any pending unload
        cancelUnloadLocked();

        if (ctx_ && loaded_path_ == model_path) {
            // Model already loaded — just bump the ref count
            ++ref_count_;
            return ctx_;
        }

        // Different model requested while one is loaded — unload first
        if (ctx_) {
            Log::info("ModelCache: unloading previous model: " + loaded_path_);
            pool_.reset();   // its states belong to ctx_
            whisper_free(ctx_);
            ctx_ = nullptr;
            loaded_path_.clear();
        }

        // Load the model
        Log::info("ModelCache: loading model: " + model_path);
        whisper_context_params cparams = whisper_context_default_params();
        cparams.use_gpu    = use_gpu;
        cparams.flash_attn = true;

        ctx_ = whisper_init_from_file_with_params(model_path.c_str(), cparams);
        if (!ctx_) {
            throw std::runtime_error("[ModelCache] Failed to load whisper model: " + model_path);
        }

        // States are created on first use, so loading costs no more VRAM than before.
        pool_ = std::make_unique<WhisperStatePool>(ctx_, state_pool_size_);

        loaded_path_ = model_path;
        ref_count_ = 1;
        logDevice(use_gpu);
        return ctx_;
    }

    /**
     * @brief The state pool of the loaded model, or null if none is loaded.
     *
     * Valid as long as the caller holds a reference (acquire() or Guard), like the context.
     */
    WhisperStatePool* statePool() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return pool_.get();
    }

    /// States in the pool of the next model loaded (configure()).
    int statePoolSize() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return state_pool_size_;
    }

    /// whisper.cpp reports its device at INFO, which the log filter drops: say it here,
    /// so a container that lost its GPU and fell back to the CPU shows up in the logs.
    static void logDevice(bool use_gpu) {
        std::string gpu;
        for (size_t i = 0; i < ggml_backend_dev_count() && gpu.empty(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(d);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                gpu = ggml_backend_dev_description(d);
            }
        }
        if (!use_gpu) Log::info("ModelCache: model loaded on CPU");
        else if (gpu.empty()) Log::warn("ModelCache: no GPU found, model loaded on CPU");
        else Log::info("ModelCache: model loaded on GPU (" + gpu + ")");
    }

    /**
     * @brief Release a reference to the model.
     *
     * When the ref count reaches zero, a background timer starts. If no new
     * acquire() happens within ttl_seconds_, the model is freed.
     */
    void release() {
        std::future<void> old_future;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (ref_count_ <= 0) return;

            --ref_count_;
            if (ref_count_ == 0) {
                if (ttl_seconds_ == 0) {
                    // Immediate unload
                    unloadLocked();
                } else if (ttl_seconds_ > 0) {
                    // Schedule deferred unload; capture old future to drain outside lock
                    old_future = scheduleUnloadLocked();
                }
                // ttl < 0 → keep forever (no-op)
            }
        }
        // Drain old timer task outside the lock to prevent deadlock:
        // if old task was notified but hadn't re-acquired mutex yet,
        // getting the future here (lock released) lets it exit cleanly.
        if (old_future.valid()) old_future.get();
    }

    /**
     * @brief Force-unload the model, ignoring ref count.
     */
    void forceUnload() {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelUnloadLocked();
        unloadLocked();
    }

    /// Current number of active references.
    int refCount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return ref_count_;
    }

    /// Whether a model is currently loaded.
    bool isLoaded() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return ctx_ != nullptr;
    }

    /**
     * @brief Get telemetry metrics in Prometheus format
     */
    std::string getMetrics() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return "transcription_model_loaded " + std::to_string(ctx_ ? 1 : 0) + "\n" +
               "transcription_model_ref_count " + std::to_string(ref_count_) + "\n";
    }

    /**
     * @brief RAII guard that acquires the model on construction and releases on destruction.
     *
     * Non-movable: use std::optional<Guard> with emplace() for deferred construction.
     */
    class Guard {
    public:
        explicit Guard(const std::string& path, bool use_gpu = true)
            : ctx_(ModelCache::instance().acquire(path, use_gpu)), pool_(ModelCache::instance().statePool()) {}
        ~Guard() { ModelCache::instance().release(); }
        whisper_context* ctx() const { return ctx_; }
        WhisperStatePool& pool() const { return *pool_; }
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;
        Guard(Guard&&) = delete;
    private:
        whisper_context* ctx_;
        WhisperStatePool* pool_;
    };

    // Non-copyable
    ModelCache(const ModelCache&) = delete;
    ModelCache& operator=(const ModelCache&) = delete;

    ~ModelCache() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            shutdown_ = true;
            unload_pending_ = false;
        }
        cv_.notify_all();
        if (unload_future_.valid())
            unload_future_.get();
        // Do not free ctx_ or the pool's states here: at static-destruction time the CUDA runtime
        // may be shutting down and cudaFree aborts. The OS reclaims the memory at exit.
        (void)pool_.release();
    }

private:
    ModelCache() = default;

    void unloadLocked() {
        if (ctx_) {
            Log::info("ModelCache: unloading model: " + loaded_path_);
            pool_.reset();   // its states belong to ctx_: freed first
            whisper_free(ctx_);
            ctx_ = nullptr;
            loaded_path_.clear();
            ref_count_ = 0;
        }
    }

    void cancelUnloadLocked() { // caller holds mutex_
        if (unload_pending_) {
            unload_pending_ = false;
            cv_.notify_all();
        }
    }

    std::future<void> scheduleUnloadLocked() {
        std::future<void> old = std::move(unload_future_);
        if (old.valid()) {
            unload_pending_ = false;
            cv_.notify_all();
        }
        unload_pending_ = true;
        int ttl = ttl_seconds_;
        unload_future_ = std::async(std::launch::async, [this, ttl]() {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait_for(lock, std::chrono::seconds(ttl),
                         [this]() { return !unload_pending_ || shutdown_; });
            if (unload_pending_ && !shutdown_) {
                unloadLocked();
                unload_pending_ = false;
            }
        });
        return old;
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    whisper_context* ctx_ = nullptr;
    std::unique_ptr<WhisperStatePool> pool_;   // states of ctx_; reset before whisper_free(ctx_)
    std::string loaded_path_;
    int ref_count_ = 0;
    int ttl_seconds_ = 300; // default 5 minutes
    int state_pool_size_ = 4; // InferenceLimiter's default slot count
    bool unload_pending_ = false; // always accessed under mutex_
    bool shutdown_ = false;       // set true in destructor; signals timer task to exit without unloading
    std::future<void> unload_future_;
};
