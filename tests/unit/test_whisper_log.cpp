#include <gtest/gtest.h>

#include "log/WhisperLog.h"

TEST(WhisperLog, OnlyWarningsAndErrorsPassByDefault) {
    bool last = false;
    EXPECT_FALSE(whisperLogPasses(GGML_LOG_LEVEL_DEBUG, false, last));
    EXPECT_FALSE(whisperLogPasses(GGML_LOG_LEVEL_INFO, false, last));
    EXPECT_TRUE(whisperLogPasses(GGML_LOG_LEVEL_WARN, false, last));
    EXPECT_TRUE(whisperLogPasses(GGML_LOG_LEVEL_ERROR, false, last));
}

TEST(WhisperLog, ContinuationFollowsThePreviousFragment) {
    bool last = false;
    EXPECT_FALSE(whisperLogPasses(GGML_LOG_LEVEL_CONT, false, last));   // nothing to continue yet
    whisperLogPasses(GGML_LOG_LEVEL_INFO, false, last);
    EXPECT_FALSE(whisperLogPasses(GGML_LOG_LEVEL_CONT, false, last));
    whisperLogPasses(GGML_LOG_LEVEL_ERROR, false, last);
    EXPECT_TRUE(whisperLogPasses(GGML_LOG_LEVEL_CONT, false, last));
}

TEST(WhisperLog, DebugLetsEverythingThrough) {
    bool last = false;
    EXPECT_TRUE(whisperLogPasses(GGML_LOG_LEVEL_DEBUG, true, last));
    EXPECT_TRUE(whisperLogPasses(GGML_LOG_LEVEL_INFO, true, last));
    EXPECT_TRUE(whisperLogPasses(GGML_LOG_LEVEL_CONT, true, last));
}

TEST(WhisperLog, AbortLinesAreDroppedOnlyDuringAnAbort) {
    bool last = false;
    const char* encode = "whisper_full_with_state: failed to encode\n";
    const char* decode = "whisper_full_with_state: failed to decode\n";
    const char* begin = "whisper_full_with_state: encoder_begin_callback returned false - aborting\n";
    // While a stale partial is being aborted, whisper's unwinding lines are expected.
    EXPECT_FALSE(whisperLogKeeps(GGML_LOG_LEVEL_ERROR, encode, false, true, last));
    EXPECT_FALSE(whisperLogKeeps(GGML_LOG_LEVEL_CONT, "\n", false, true, last));
    EXPECT_FALSE(whisperLogKeeps(GGML_LOG_LEVEL_ERROR, decode, false, true, last));
    EXPECT_FALSE(whisperLogKeeps(GGML_LOG_LEVEL_ERROR, begin, false, true, last));
    // Other errors during an abort, the same lines without one, and debug mode all pass.
    EXPECT_TRUE(whisperLogKeeps(GGML_LOG_LEVEL_ERROR, "ggml: out of memory\n", false, true, last));
    EXPECT_TRUE(whisperLogKeeps(GGML_LOG_LEVEL_ERROR, encode, false, false, last));
    EXPECT_TRUE(whisperLogKeeps(GGML_LOG_LEVEL_ERROR, decode, true, true, last));
    EXPECT_FALSE(whisperLogKeeps(GGML_LOG_LEVEL_INFO, "info\n", false, true, last));
}

// The state pool's clear call stops whisper on purpose on every reuse of a state: everything it
// logs is dropped, at any level and in debug mode too.
TEST(WhisperLog, QuietCallsLogNothingEvenInDebug) {
    bool last = true;
    const char* begin = "whisper_full_with_state: encoder_begin_callback returned false - aborting\n";
    EXPECT_FALSE(whisperLogKeeps(GGML_LOG_LEVEL_ERROR, begin, true, false, last, true));
    EXPECT_FALSE(whisperLogKeeps(GGML_LOG_LEVEL_CONT, "\n", true, false, last, true));
    EXPECT_FALSE(whisperLogKeeps(GGML_LOG_LEVEL_WARN, "forcing no_timestamps\n", false, false, last, true));
    EXPECT_TRUE(whisperLogKeeps(GGML_LOG_LEVEL_ERROR, begin, true, false, last));   // not quiet: debug shows it
    EXPECT_FALSE(whisperQuiet());
}
