#include <gtest/gtest.h>
#include "whisper/ChunkDecoder.h"
#include "whisper/StatePool.h"

#include <whisper.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef PROJECT_ROOT
#define PROJECT_ROOT "."
#endif

using namespace std::chrono_literals;

// ── Fake states: the pool's bookkeeping, without a model ────────────────────

namespace {

// whisper_state is opaque: fake states are distinct addresses the fake hooks count.
struct FakeStates {
    std::vector<std::unique_ptr<char>> storage;
    std::set<whisper_state*> alive;
    std::atomic<int> created{0}, destroyed{0}, cleared{0};
    bool fail_create = false;
    bool fail_clear = false;

    WhisperStatePool::Hooks hooks() {
        return {[this](whisper_context*) -> whisper_state* {
                    if (fail_create) return nullptr;
                    storage.push_back(std::make_unique<char>());
                    auto* s = reinterpret_cast<whisper_state*>(storage.back().get());
                    alive.insert(s);
                    ++created;
                    return s;
                },
                [this](whisper_state* s) {
                    EXPECT_EQ(alive.erase(s), 1u) << "freed a state that is not alive";
                    ++destroyed;
                },
                [this](whisper_context*, whisper_state* s) {
                    EXPECT_EQ(alive.count(s), 1u) << "cleared a state that is not alive";
                    ++cleared;
                    return !fail_clear;
                }};
    }
};

// Never dereferenced by the fake hooks.
whisper_context* fakeCtx() {
    static char c;
    return reinterpret_cast<whisper_context*>(&c);
}

}  // namespace

TEST(WhisperStatePoolTest, HandsOutDistinctStatesUpToItsSize) {
    FakeStates f;
    WhisperStatePool pool(fakeCtx(), 3, f.hooks());
    EXPECT_EQ(pool.size(), 3);
    EXPECT_EQ(pool.created(), 0);   // lazily: nothing until the first borrow
    {
        WhisperStatePool::Lease a = pool.borrow();
        WhisperStatePool::Lease b = pool.borrow();
        WhisperStatePool::Lease c = pool.borrow();
        EXPECT_EQ(std::set<whisper_state*>({a.state(), b.state(), c.state()}).size(), 3u);
        EXPECT_EQ(pool.created(), 3);
        EXPECT_EQ(pool.borrowed(), 3);
        // A fourth borrower (more slot holders than states: a broken invariant) fails cleanly.
        EXPECT_THROW(pool.borrow(50ms), std::runtime_error);
        EXPECT_EQ(pool.borrowed(), 3);
    }
    EXPECT_EQ(pool.borrowed(), 0);
    EXPECT_EQ(f.created, 3);
    EXPECT_EQ(f.cleared, 0);   // none was used twice
}

TEST(WhisperStatePoolTest, RecyclesStatesAndClearsThemBeforeReuse) {
    FakeStates f;
    WhisperStatePool pool(fakeCtx(), 4, f.hooks());
    whisper_state* first = nullptr;
    { first = pool.borrow().state(); }
    { EXPECT_EQ(pool.borrow().state(), first); }
    EXPECT_EQ(f.created, 1);   // one decode at a time never needs a second state
    EXPECT_EQ(f.cleared, 1);   // the second borrower got it cleared

    // Two at once: an existing idle state is handed out before a new one is made.
    WhisperStatePool::Lease a = pool.borrow();
    WhisperStatePool::Lease b = pool.borrow();
    whisper_state* second = b.state();
    EXPECT_NE(a.state(), second);
    { WhisperStatePool::Lease gone = std::move(b); }   // moved-from `b` gives nothing back
    EXPECT_EQ(pool.borrowed(), 1);
    WhisperStatePool::Lease c = pool.borrow();
    EXPECT_EQ(c.state(), second);
    EXPECT_EQ(f.created, 2);
}

TEST(WhisperStatePoolTest, ABorrowerWaitsForAStateToBeGivenBack) {
    FakeStates f;
    WhisperStatePool pool(fakeCtx(), 1, f.hooks());
    auto held = std::make_unique<WhisperStatePool::Lease>(pool.borrow());
    whisper_state* only = held->state();
    std::atomic<bool> got{false};
    std::thread t([&] {
        WhisperStatePool::Lease l = pool.borrow(5000ms);
        EXPECT_EQ(l.state(), only);
        got = true;
    });
    std::this_thread::sleep_for(50ms);
    EXPECT_FALSE(got);
    held.reset();
    t.join();
    EXPECT_TRUE(got);
    EXPECT_EQ(f.created, 1);
}

// whisper_full_with_state() frees the state itself when it returns -7: the pool must forget it,
// never free it again nor hand it out, and make a new one for the next borrower.
TEST(WhisperStatePoolTest, ReplacesAStateWhisperFreed) {
    FakeStates f;
    WhisperStatePool pool(fakeCtx(), 1, f.hooks());
    whisper_state* lost = nullptr;
    {
        WhisperStatePool::Lease l = pool.borrow();
        lost = l.state();
        f.alive.erase(lost);   // as whisper_free_state() inside whisper_full_with_state()
        l.markFreed();
    }
    EXPECT_EQ(pool.created(), 0);
    {
        WhisperStatePool::Lease l = pool.borrow();
        EXPECT_NE(l.state(), lost);
        EXPECT_EQ(f.alive.count(l.state()), 1u);
    }
    EXPECT_EQ(f.created, 2);
    EXPECT_EQ(f.cleared, 0);   // a new state needs no clearing
    EXPECT_EQ(f.destroyed, 0);
}

TEST(WhisperStatePoolTest, AStateThatCannotBeMadeOrClearedFailsOnlyThatBorrow) {
    FakeStates f;
    WhisperStatePool pool(fakeCtx(), 1, f.hooks());
    f.fail_create = true;
    EXPECT_THROW(pool.borrow(50ms), std::runtime_error);
    EXPECT_EQ(pool.borrowed(), 0);   // the slot is free again
    f.fail_create = false;
    { pool.borrow(); }

    f.fail_clear = true;   // an unusable used state is freed, not handed out
    EXPECT_THROW(pool.borrow(50ms), std::runtime_error);
    EXPECT_EQ(f.destroyed, 1);
    EXPECT_EQ(pool.created(), 0);
    f.fail_clear = false;
    { pool.borrow(); }
    EXPECT_EQ(f.created, 2);
}

// whisper_init_state() and the clear call allocate: a throw (bad_alloc) must leave the slot free.
// A slot left busy would make the pool one state short for good, and its destructor (run by
// ModelCache under its lock on unload) wait forever: this test would hang at the end of the scope.
TEST(WhisperStatePoolTest, AThrowWhileMakingOrClearingAStateFreesTheSlot) {
    FakeStates f;
    {
        WhisperStatePool::Hooks hooks = f.hooks();
        bool throw_create = true, throw_clear = false;
        auto create = hooks.create;
        auto clear = hooks.clear;
        hooks.create = [&, create](whisper_context* c) -> whisper_state* {
            if (throw_create) throw std::bad_alloc();
            return create(c);
        };
        hooks.clear = [&, clear](whisper_context* c, whisper_state* s) {
            if (throw_clear) throw std::bad_alloc();
            return clear(c, s);
        };
        WhisperStatePool pool(fakeCtx(), 1, hooks);
        EXPECT_THROW(pool.borrow(50ms), std::bad_alloc);
        EXPECT_EQ(pool.borrowed(), 0);
        EXPECT_EQ(pool.created(), 0);

        throw_create = false;
        { pool.borrow(50ms); }
        throw_clear = true;   // a half-cleared state is freed, not handed out
        EXPECT_THROW(pool.borrow(50ms), std::bad_alloc);
        EXPECT_EQ(pool.borrowed(), 0);
        EXPECT_EQ(pool.created(), 0);
        EXPECT_EQ(f.destroyed, 1);

        throw_clear = false;
        { WhisperStatePool::Lease l = pool.borrow(50ms); EXPECT_NE(l.state(), nullptr); }
        EXPECT_EQ(f.created, 2);
    }
    EXPECT_TRUE(f.alive.empty());
}

// N borrowers at once on a pool of N: never two holding the same state.
TEST(WhisperStatePoolTest, ConcurrentBorrowersNeverShareAState) {
    FakeStates f;
    std::mutex hooks_mutex;   // the fake hooks are not thread-safe; the pool calls them unlocked
    WhisperStatePool::Hooks hooks = f.hooks();
    auto create = hooks.create;
    auto clear = hooks.clear;
    hooks.create = [&, create](whisper_context* c) {
        std::lock_guard<std::mutex> l(hooks_mutex);
        return create(c);
    };
    hooks.clear = [&, clear](whisper_context* c, whisper_state* st) {
        std::lock_guard<std::mutex> l(hooks_mutex);
        return clear(c, st);
    };
    constexpr int kThreads = 4;
    WhisperStatePool pool(fakeCtx(), kThreads, hooks);
    std::mutex held_mutex;
    std::set<whisper_state*> held;
    std::atomic<bool> shared{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < 200; ++i) {
                WhisperStatePool::Lease l = pool.borrow(5000ms);
                {
                    std::lock_guard<std::mutex> g(held_mutex);
                    if (!held.insert(l.state()).second) shared = true;
                }
                std::this_thread::yield();
                std::lock_guard<std::mutex> g(held_mutex);
                held.erase(l.state());
            }
        });
    }
    for (auto& t : threads) t.join();
    EXPECT_FALSE(shared);
    EXPECT_LE(f.created, kThreads);
    EXPECT_EQ(pool.borrowed(), 0);
}

TEST(WhisperStatePoolTest, FreesEveryStateWhenDestroyed) {
    FakeStates f;
    {
        WhisperStatePool pool(fakeCtx(), 3, f.hooks());
        WhisperStatePool::Lease a = pool.borrow();
        WhisperStatePool::Lease b = pool.borrow();
    }
    EXPECT_EQ(f.created, 2);
    EXPECT_EQ(f.destroyed, 2);
    EXPECT_TRUE(f.alive.empty());
}

// ── Real model: a pooled state decodes exactly like a fresh one ─────────────

namespace {
const std::string kSmall = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/models/ggml-small.bin";
const std::string kJfk = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/samples/jfk.wav";
constexpr int kRate = 16000;

std::vector<float> loadWav(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (size_t i = 12; i + 8 <= b.size();) {
        uint32_t sz = static_cast<uint8_t>(b[i + 4]) | (static_cast<uint8_t>(b[i + 5]) << 8) |
                      (static_cast<uint8_t>(b[i + 6]) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(b[i + 7])) << 24);
        if (b[i] == 'd' && b[i + 1] == 'a' && b[i + 2] == 't' && b[i + 3] == 'a') {
            std::vector<float> out;
            for (size_t p = i + 8; p + 1 < std::min(b.size(), i + 8 + sz); p += 2) {
                out.push_back(static_cast<int16_t>(static_cast<uint8_t>(b[p]) | (static_cast<uint8_t>(b[p + 1]) << 8)) / 32768.0f);
            }
            return out;
        }
        i += 8 + sz + (sz & 1);
    }
    return {};
}

class RealModelPoolTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(kSmall) || !std::filesystem::exists(kJfk)) {
            GTEST_SKIP() << "ggml-small or jfk.wav not found";
        }
        whisper_context_params cp = whisper_context_default_params();
        cp.use_gpu = false;
        cp.flash_attn = true;   // as ModelCache loads it
        ctx_ = whisper_init_from_file_with_params(kSmall.c_str(), cp);
        ASSERT_NE(ctx_, nullptr);
        audio_ = loadWav(kJfk);
        ASSERT_GT(audio_.size(), static_cast<size_t>(8 * kRate));
    }
    void TearDown() override {
        if (ctx_) whisper_free(ctx_);
    }

    static WhisperChunkDecoder::Params params(const std::string& initial_prompt = "") {
        WhisperChunkDecoder::Params dp;
        dp.language = "en";
        dp.n_threads = 2;
        dp.beam_size = 5;   // grows the KV cache: the pooled state is not shaped like a fresh one
        dp.initial_prompt = initial_prompt;
        return dp;
    }

    whisper_context* ctx_ = nullptr;
    std::vector<float> audio_;
};

// Every token with its probability: equal only if the decodes were bit-identical.
using Tokens = std::vector<std::pair<whisper_token, float>>;

Tokens tokensOf(whisper_state* state) {
    Tokens out;
    for (int s = 0; s < whisper_full_n_segments_from_state(state); ++s) {
        for (int t = 0; t < whisper_full_n_tokens_from_state(state, s); ++t) {
            const whisper_token_data d = whisper_full_get_token_data_from_state(state, s, t);
            out.emplace_back(d.id, d.p);
        }
    }
    return out;
}

// The HTTP file endpoint's call: no_context=false, so whisper keeps the text context between
// windows of one call, and between calls on one state unless something clears it.
Tokens decodeWithContext(whisper_context* ctx, whisper_state* state, const std::vector<float>& audio,
                         const char* prompt) {
    whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH);
    p.beam_search.beam_size = 5;
    p.language = "en";
    p.n_threads = 2;
    p.no_context = false;
    p.print_progress = false;
    p.print_realtime = false;
    p.print_timestamps = false;
    p.initial_prompt = prompt;
    EXPECT_EQ(whisper_full_with_state(ctx, state, p, audio.data(), static_cast<int>(audio.size())), 0);
    return tokensOf(state);
}

std::vector<std::pair<std::string, float>> wordsOf(const WhisperChunkDecoder& d) {
    std::vector<std::pair<std::string, float>> out;
    for (const auto& w : d.lastWords()) out.emplace_back(w.text, w.p);
    return out;
}
}  // namespace

// The WebSocket path: the same chunk through a fresh state, through the pooled state, and through
// it again after another session's decode with another prompt, audio and abort: same text, same
// word probabilities.
TEST_F(RealModelPoolTest, ChunkDecoderGivesTheSameResultAsWithAFreshState) {
    std::string fresh_text;
    std::vector<std::pair<std::string, float>> fresh_words;
    {
        WhisperStatePool fresh(ctx_, 1);
        WhisperChunkDecoder d(fresh, params("Kennedy speech."));
        fresh_text = d.decode(audio_, "We choose to go.", false, {});
        fresh_words = wordsOf(d);
    }
    ASSERT_NE(fresh_text.find("country"), std::string::npos) << fresh_text;

    WhisperStatePool pool(ctx_, 1);   // one state: every decoder below shares it
    WhisperChunkDecoder mine(pool, params("Kennedy speech."));
    WhisperChunkDecoder other(pool, params("Una reunión de vecinos en Lugo."));
    EXPECT_EQ(mine.decode(audio_, "We choose to go.", false, {}), fresh_text);
    EXPECT_EQ(wordsOf(mine), fresh_words);

    const std::vector<float> head(audio_.begin(), audio_.begin() + 4 * kRate);
    EXPECT_NE(other.decode(head, "Some other prompt, much longer than the first one.", false, {}), "");
    int calls = 0;   // a partial aborted after its encoder leaves the state mid-pass
    EXPECT_EQ(other.decode(head, "x", true, [&calls] { return ++calls >= 2; }), "");
    EXPECT_EQ(pool.created(), 1);

    EXPECT_EQ(mine.decode(audio_, "We choose to go.", false, {}), fresh_text);
    EXPECT_EQ(wordsOf(mine), fresh_words);
}

// The HTTP file path keeps no_context=false: a state reused as is would carry the previous
// request's text into this one. A borrowed state comes cleared, so it decodes like a fresh one.
TEST_F(RealModelPoolTest, ABorrowedStateCarriesNoTextContextFromItsLastUser) {
    const std::vector<float> head(audio_.begin(), audio_.begin() + 4 * kRate);
    Tokens fresh;
    {
        whisper_state* s = whisper_init_state(ctx_);
        ASSERT_NE(s, nullptr);
        fresh = decodeWithContext(ctx_, s, audio_, "Kennedy speech.");
        // Without clearing, the previous call's text leaks into the next (the control).
        Tokens leaked = decodeWithContext(ctx_, s, audio_, "Kennedy speech.");
        EXPECT_NE(leaked, fresh) << "whisper no longer carries text between calls: the clear may be moot";
        whisper_free_state(s);
    }
    ASSERT_FALSE(fresh.empty());

    WhisperStatePool pool(ctx_, 1);
    {
        WhisperStatePool::Lease l = pool.borrow();
        decodeWithContext(ctx_, l.state(), head, "A different request with its own prompt.");
    }
    WhisperStatePool::Lease l = pool.borrow();
    EXPECT_EQ(decodeWithContext(ctx_, l.state(), audio_, "Kennedy speech."), fresh);
}

// What warming each pooled state at load would cost: creating the states, and a decode on a
// little silence with beam search so the KV cache is already beam-sized. Reported, not asserted;
// run by hand (--gtest_also_run_disabled_tests). On CPU, ggml-small, 2 threads: 4 states took
// 116 ms to create and 1526 ms to create and warm, and the first chunk was no faster (7079 ms
// cold, 6975 ms warmed), so the pool does not warm up.
TEST_F(RealModelPoolTest, DISABLED_WarmUpCost) {
    auto ms = [](auto d) { return std::chrono::duration_cast<std::chrono::milliseconds>(d).count(); };
    const auto warm = [](whisper_context* ctx, whisper_state* state) {
        const std::vector<float> silence(kRate, 0.0f);
        whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH);
        p.beam_search.beam_size = 5;
        p.language = "en";
        p.n_threads = 2;
        p.no_context = true;
        p.audio_ctx = 64;       // a tiny encoder pass: only the KV cache growth matters
        p.max_tokens = 1;
        p.temperature_inc = 0.0f;
        p.print_progress = false;
        return whisper_full_with_state(ctx, state, p, silence.data(), static_cast<int>(silence.size())) == 0;
    };
    // Borrowing n leases at once makes the pool create n states.
    auto fill = [](WhisperStatePool& pool, int n, const std::function<void(whisper_state*)>& each) {
        std::vector<WhisperStatePool::Lease> leases;
        for (int i = 0; i < n; ++i) leases.push_back(pool.borrow());
        for (auto& l : leases) each(l.state());
    };
    for (int n : {1, 4}) {
        WhisperStatePool cold(ctx_, n);
        auto t0 = std::chrono::steady_clock::now();
        fill(cold, n, [](whisper_state*) {});
        const auto create_ms = ms(std::chrono::steady_clock::now() - t0);

        WhisperStatePool warmed(ctx_, n);
        t0 = std::chrono::steady_clock::now();
        fill(warmed, n, [&](whisper_state* s) { EXPECT_TRUE(warm(ctx_, s)); });
        const auto warm_ms = ms(std::chrono::steady_clock::now() - t0);

        // The first real chunk on a cold and on a warmed state.
        WhisperChunkDecoder cold_d(cold, params());
        t0 = std::chrono::steady_clock::now();
        const std::string cold_text = cold_d.decode(audio_, "", false, {});
        const auto cold_first_ms = ms(std::chrono::steady_clock::now() - t0);
        WhisperChunkDecoder warm_d(warmed, params());
        t0 = std::chrono::steady_clock::now();
        EXPECT_EQ(warm_d.decode(audio_, "", false, {}), cold_text);
        const auto warm_first_ms = ms(std::chrono::steady_clock::now() - t0);

        std::cout << "[ warm-up  ] states=" << n << " create=" << create_ms << " ms, create+warm=" << warm_ms
                  << " ms; first chunk cold=" << cold_first_ms << " ms, warmed=" << warm_first_ms << " ms\n";
    }
}
