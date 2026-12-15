#pragma once
#include <whisper.h>

#include <cstdio>

// whisper.cpp and ggml log every VAD call and decode step at INFO: thousands of lines
// per dictation. Keep only WARN and ERROR, unless LOG_LEVEL=debug.

/// Whether one whisper.cpp/ggml log fragment is printed. CONT continues the previous
/// fragment, so it follows that fragment's decision (`last`, kept per thread).
inline bool whisperLogPasses(ggml_log_level level, bool debug, bool& last) {
    if (level != GGML_LOG_LEVEL_CONT) {
        last = debug ? level != GGML_LOG_LEVEL_NONE : level >= GGML_LOG_LEVEL_WARN;
    }
    return last;
}

/// Routes whisper.cpp and ggml logs through whisperLogPasses. Call once at startup,
/// before any model is loaded.
inline void installWhisperLogFilter(bool debug) {
    static bool s_debug;
    s_debug = debug;
    whisper_log_set(
        [](ggml_log_level level, const char* text, void* user_data) {
            thread_local bool last = false;
            if (whisperLogPasses(level, *static_cast<const bool*>(user_data), last)) {
                std::fputs(text, stderr);
            }
        },
        &s_debug);
}
