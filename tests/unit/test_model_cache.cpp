#include <gtest/gtest.h>
#include "whisper/ModelCache.h"
#include "whisper/InferenceLimiter.h"
#include "server/ServerConfig.h"
#include <filesystem>
#include <thread>
#include <chrono>

#ifndef PROJECT_ROOT
#define PROJECT_ROOT "."
#endif

const std::string MODEL_PATH =
    std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/models/ggml-small.bin";

class ModelCacheTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(MODEL_PATH)) {
            GTEST_SKIP() << "Model not found: " << MODEL_PATH;
        }
        ModelCache::instance().forceUnload();
        ModelCache::instance().configure(-1); // keep forever durante los tests
    }

    void TearDown() override {
        ModelCache::instance().forceUnload();
        ModelCache::instance().configure(300, 4); // restore the defaults
    }
};

TEST_F(ModelCacheTest, AcquireLoadsModel) {
    auto* ctx = ModelCache::instance().acquire(MODEL_PATH);
    EXPECT_NE(ctx, nullptr);
    EXPECT_TRUE(ModelCache::instance().isLoaded());
    EXPECT_EQ(ModelCache::instance().refCount(), 1);
    ModelCache::instance().release();
}

TEST_F(ModelCacheTest, AcquireSamePathReturnsSamePointer) {
    auto* ctx1 = ModelCache::instance().acquire(MODEL_PATH);
    auto* ctx2 = ModelCache::instance().acquire(MODEL_PATH);
    EXPECT_EQ(ctx1, ctx2);              // mismo contexto
    EXPECT_EQ(ModelCache::instance().refCount(), 2);
    ModelCache::instance().release();
    ModelCache::instance().release();
}

TEST_F(ModelCacheTest, ReleaseDecrementsRefCount) {
    ModelCache::instance().acquire(MODEL_PATH);
    ModelCache::instance().acquire(MODEL_PATH);
    EXPECT_EQ(ModelCache::instance().refCount(), 2);
    ModelCache::instance().release();
    EXPECT_EQ(ModelCache::instance().refCount(), 1);
    ModelCache::instance().release();
}

TEST_F(ModelCacheTest, TTLZeroUnloadsImmediately) {
    ModelCache::instance().configure(0);
    ModelCache::instance().acquire(MODEL_PATH);
    ModelCache::instance().release(); // ref_count -> 0, TTL=0 -> unload inmediato
    EXPECT_FALSE(ModelCache::instance().isLoaded());
}

TEST_F(ModelCacheTest, TTLNegativeKeepsModelLoaded) {
    ModelCache::instance().configure(-1);
    ModelCache::instance().acquire(MODEL_PATH);
    ModelCache::instance().release();
    EXPECT_TRUE(ModelCache::instance().isLoaded()); // no debe haber descargado
}

TEST_F(ModelCacheTest, ForceUnloadFreesModel) {
    ModelCache::instance().acquire(MODEL_PATH);
    EXPECT_TRUE(ModelCache::instance().isLoaded());
    ModelCache::instance().forceUnload();
    EXPECT_FALSE(ModelCache::instance().isLoaded());
}

TEST_F(ModelCacheTest, MetricsContainExpectedKeys) {
    ModelCache::instance().acquire(MODEL_PATH);
    std::string m = ModelCache::instance().getMetrics();
    EXPECT_NE(m.find("transcription_model_loaded"), std::string::npos);
    EXPECT_NE(m.find("transcription_model_ref_count"), std::string::npos);
    ModelCache::instance().release();
}

TEST_F(ModelCacheTest, GuardAcquiresAndReleasesOnDestruction) {
    EXPECT_EQ(ModelCache::instance().refCount(), 0);
    {
        ModelCache::Guard guard(MODEL_PATH);
        EXPECT_EQ(ModelCache::instance().refCount(), 1);
        EXPECT_NE(guard.ctx(), nullptr);
    }
    // Guard destroyed → released
    EXPECT_EQ(ModelCache::instance().refCount(), 0);
}

TEST_F(ModelCacheTest, GuardReleasesOnExceptionPath) {
    // Verify the ref count is 0 after a guard scope exits even via exception
    try {
        ModelCache::Guard guard(MODEL_PATH);
        EXPECT_EQ(ModelCache::instance().refCount(), 1);
        throw std::runtime_error("simulated error");
    } catch (...) {}
    EXPECT_EQ(ModelCache::instance().refCount(), 0);
}

// The model comes with one pool of whisper states (as many as inference slots), created with it
// and freed with it, before the context.
TEST_F(ModelCacheTest, StatePoolLivesAndDiesWithTheModel) {
    ModelCache::instance().configure(-1, 2);
    EXPECT_EQ(ModelCache::instance().statePool(), nullptr);
    {
        ModelCache::Guard guard(MODEL_PATH, false);
        WhisperStatePool* pool = ModelCache::instance().statePool();
        ASSERT_NE(pool, nullptr);
        EXPECT_EQ(&guard.pool(), pool);
        EXPECT_EQ(pool->ctx(), guard.ctx());
        EXPECT_EQ(pool->size(), 2);
        EXPECT_EQ(pool->created(), 0);   // states only on first use
        { WhisperStatePool::Lease l = pool->borrow(); EXPECT_NE(l.state(), nullptr); }
        EXPECT_EQ(pool->created(), 1);
    }
    ModelCache::instance().forceUnload();   // frees the states, then the context
    EXPECT_EQ(ModelCache::instance().statePool(), nullptr);

    // Unloaded by the TTL too.
    ModelCache::instance().configure(0, 2);
    ModelCache::instance().acquire(MODEL_PATH, false);
    { WhisperStatePool::Lease l = ModelCache::instance().statePool()->borrow(); }
    ModelCache::instance().release();
    EXPECT_FALSE(ModelCache::instance().isLoaded());
    EXPECT_EQ(ModelCache::instance().statePool(), nullptr);
    ModelCache::instance().configure(-1, 4);
}

// Regression: exiting the process with the model still cached used to kill CUDA builds.
// The cache's static destructor freed the GPU buffers after the CUDA runtime had started
// shutting down ("CUDA error: driver shutting down" -> ggml_abort; exit 139 on `docker stop`).
// shortcut: CUDA-only guard, not run in CI (CPU build, no model): run it by hand on a GPU host.
using ModelCacheDeathTest = ModelCacheTest;

TEST_F(ModelCacheDeathTest, ProcessExitWithModelLoadedIsClean) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            ModelCache::instance().acquire(MODEL_PATH);  // GPU when the build has it
            std::exit(0);                                // runs the static destructors
        },
        ::testing::ExitedWithCode(0), "");
}

// Standalone test — runs even when the model file is absent.
// Verifies that a failed Guard construction (acquire throws) does not call
// release(), keeping the ref count unchanged. This documents the C++ rule
// that destructors only run for fully-constructed objects.
TEST(ModelCacheGuardNoModel, ConstructionThrowDoesNotCallRelease) {
    ModelCache::instance().forceUnload();
    int count_before = ModelCache::instance().refCount();
    EXPECT_THROW(ModelCache::Guard("/nonexistent/model.bin"), std::runtime_error);
    EXPECT_EQ(ModelCache::instance().refCount(), count_before);
}

// The slot count sizes InferenceLimiter and the state pool: a value one of them would ignore must
// not split them (the limiter keeps its size, so the pool keeps its own), and the server refuses it.
TEST(ModelCacheConfig, PoolAndLimiterKeepTheSameSizeOnAnInvalidSlotCount) {
    auto limiterMax = [] {
        const std::string m = InferenceLimiter::instance().getMetrics();
        const std::string key = "transcription_max_inferences ";
        return std::stoi(m.substr(m.find(key) + key.size()));
    };
    InferenceLimiter::instance().setMaxConcurrency(3);
    ModelCache::instance().configure(300, 3);
    for (int bad : {0, -1}) {
        InferenceLimiter::instance().setMaxConcurrency(bad);
        ModelCache::instance().configure(300, bad);
        EXPECT_EQ(limiterMax(), 3);
        EXPECT_EQ(ModelCache::instance().statePoolSize(), 3);
        EXPECT_NE(maxConcurrentInferenceError(bad), "");
    }
    ModelCache::instance().configure(300);   // the TTL-only overload keeps the size
    EXPECT_EQ(ModelCache::instance().statePoolSize(), 3);
    EXPECT_EQ(maxConcurrentInferenceError(1), "");
    EXPECT_EQ(maxConcurrentInferenceError(4), "");
    EXPECT_EQ(maxConcurrentInferenceError(64), "");
    EXPECT_NE(maxConcurrentInferenceError(65), "");
    InferenceLimiter::instance().setMaxConcurrency(4);
    ModelCache::instance().configure(300, 4);
}
