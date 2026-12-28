#pragma once
#include <whisper.h>

#include <cstdio>
#include <cstring>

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

/// Per thread: a whisper call on this thread was told to abort (a stale partial, see
/// WhisperChunkDecoder). Set by the abort callback, cleared when the call returns.
inline bool& whisperAbortRequested() {
    thread_local bool requested = false;
    return requested;
}

/// Per thread: a whisper call on this thread logs only expected lines, dropped at any log level.
/// Set by WhisperStatePool around the call that clears a reused state (stopped on purpose before
/// its encoder, once per reuse: an ERROR line per chunk otherwise, with LOG_LEVEL=debug).
inline bool& whisperQuiet() {
    thread_local bool quiet = false;
    return quiet;
}

/// The ERROR lines whisper_full_with_state() prints while it unwinds after its abort or
/// encoder_begin callback stopped it. Expected then, so not worth a line per abort.
inline bool isWhisperAbortLine(const char* text) {
    if (!text) return false;
    for (const char* line : {"failed to encode", "failed to decode", "encoder_begin_callback returned false",
                             "failed to auto-detect language"}) {
        if (std::strstr(text, line)) return true;
    }
    return false;
}

/// whisperLogPasses, except that the known abort lines are dropped (outside debug) while
/// `aborting`. The same lines outside an abort are real failures and still pass.
/// `quiet` (whisperQuiet()) drops everything, at any level, CONT fragments included.
inline bool whisperLogKeeps(ggml_log_level level, const char* text, bool debug, bool aborting, bool& last,
                            bool quiet = false) {
    if (quiet) {
        last = false;
        return false;
    }
    if (!debug && aborting && level == GGML_LOG_LEVEL_ERROR && isWhisperAbortLine(text)) {
        last = false;   // and any CONT fragment of it
        return false;
    }
    return whisperLogPasses(level, debug, last);
}

/// Routes whisper.cpp and ggml logs through whisperLogKeeps. Call once at startup,
/// before any model is loaded.
inline void installWhisperLogFilter(bool debug) {
    static bool s_debug;
    s_debug = debug;
    whisper_log_set(
        [](ggml_log_level level, const char* text, void* user_data) {
            thread_local bool last = false;
            if (whisperLogKeeps(level, text, *static_cast<const bool*>(user_data), whisperAbortRequested(), last,
                                whisperQuiet())) {
                std::fputs(text, stderr);
            }
        },
        &s_debug);
}
