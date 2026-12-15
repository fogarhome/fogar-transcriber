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
