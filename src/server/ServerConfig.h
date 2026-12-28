#pragma once
#include <cstdint>
#include <string>
#include <cfloat>
#include "data/UsageDefaults.h"

struct ServerConfig {
    std::string model_path = "third_party/whisper.cpp/models/ggml-small.bin";
    std::string bind_address = "127.0.0.1"; // loopback by default: exposing the server is an explicit choice
    unsigned short port = 9001;
    std::string cert_path;
    std::string key_path;
    size_t max_connections = 256;           // technical cap on open sockets (file descriptors)
    size_t max_connections_per_ip = 32;     // connections per IP that have not authenticated yet (a gateway reconnect burst fits)
    size_t max_sessions_per_token = 64;     // WebSocket sessions per credential (the gateway is one)
    double max_queued_audio_sec = 120.0;    // audio waiting for the GPU, all sessions; beyond it new audio is dropped
    int session_timeout_sec = 30;       // seconds before disconnecting idle sessions
    int handshake_timeout_sec = 10;     // seconds to complete TLS/HTTP-upgrade handshake before forcing the socket closed
    int auth_timeout_sec = 10;          // seconds after the WS upgrade to send a valid "start" (0 = off)
    int max_session_sec = 1800;         // cap on one utterance's audio, start to end (0 = unlimited)
    size_t max_input_bytes_per_window = 200 * 1024 * 3;   // WebSocket audio per 3 s window (~3x real time); not an env var

    // Auth
    std::string auth_token;             // static token; empty = auth disabled
    bool allow_no_auth = false;         // permit an empty auth_token on a non-loopback bind

    int whisper_beam_size = 1;          // beam search size (1 = greedy, fastest for streaming)
    int whisper_threads = 4;            // threads per transcription
    int max_concurrent_inference = 2;   // Max simultaneous whisper decodes, and whisper states kept in VRAM (one per slot)
    int model_cache_ttl = 300;          // seconds to keep model after last session (0 = immediate, -1 = forever)
    std::string whisper_initial_prompt; // optional initial prompt for decoder guidance
    std::string whisper_style_prompt;   // optional writing-style example; used only with a session vocabulary

    // Whisper inference quality/speed tuning
    float whisper_temperature = 0.0f;       // initial sampling temperature (0.0=greedy, fastest for streaming)
    float whisper_temperature_inc = 0.0f;   // temperature increment on repetition (0.0 disables fallback)
    float whisper_no_speech_thold = 0.3f;   // probability threshold to reject non-speech segments
    float whisper_logprob_thold = -0.7f;    // log-prob threshold to reject low-confidence segments (-1.0=disabled)

    // Final text, layer 5: words whose probability is below this go in final.uncertain
    // (0 = off). Marks only, never changes the text. 0.65 comes from the E3 bench (README, "Doubtful
    // words"): about 5 flags per 100 words over a mixed bench, but on real voice alone 2.6 per 100
    // with ~22 % of the wrong words caught and ~20 % precision (4 of 5 flags are not errors). Clients
    // should not show the marks by default until it is measured on real dictations.
    float uncertain_p_threshold = 0.65f;

    // VAD silence gating (Silero, via whisper.cpp public API)
    std::string vad_model_path = "third_party/whisper.cpp/models/ggml-silero-v5.1.2.bin";
    float vad_threshold       = 0.5f;
    int   vad_min_speech_ms   = 250;
    int   vad_min_silence_ms  = 2000;
    float vad_max_speech_s    = FLT_MAX;
    int   vad_speech_pad_ms   = 400;
    float vad_samples_overlap = 0.1f;

    int shutdown_timeout_sec = 10;      // max seconds to wait for sessions to close on SIGINT/SIGTERM
    size_t max_upload_bytes = 25 * 1024 * 1024; // 25 MB — matches OpenAI limit
    int max_audio_duration_sec = 600;   // 10 min — cap on DECODED PCM duration for /v1/audio/transcriptions (independent of max_upload_bytes, which caps upload bytes)

    // HTTP-only temperature fallback (POST /v1/audio/transcriptions). Kept
    // separate from whisper_temperature_inc (WS path) so streaming sessions
    // keep their low-latency default of 0.0 unchanged.
    float whisper_temperature_inc_http = 0.2f; // whisper.cpp's own upstream default

    // Optional HTTP endpoints (see Routes.h). The OpenAI-style endpoint feeds
    // client files to FFmpeg, so it is off unless asked for.
    bool enable_http_api = false; // POST /v1/audio/transcriptions
    bool enable_metrics  = true;  // GET /metrics (aggregate counters only)
    bool enable_vocabulary_api = false;   // POST /v1/vocabulary/candidates (text only, no GPU)
    std::string common_words_path;        // one lowercase word per line; empty = no replacement candidates

    // Usage data (text pairs kept only with the user's consent, see data/UsageStore.h). Empty
    // directory = off: nothing is stored and /v1/data/{subject} does not exist. Needs USAGE_DATA_TOKEN.
    std::string usage_data_dir;
    std::string usage_data_token;   // Bearer token of /v1/data/ only (32+ chars, not AUTH_TOKEN); never logged
    int usage_data_retention_days = usage_defaults::kRetentionDays;   // 0 = keep forever
    uint64_t usage_data_max_bytes = usage_defaults::kMaxBytes;        // 0 = unlimited

    // Optional LLM pass over the final text (TEXT_LLM_URL). Empty = off: no refiner is built and
    // nothing goes over the network. Past the timeout, or on any error, the final keeps the rules' text.
    std::string text_llm_url;
    int text_llm_timeout_ms = 800;

    // Port of the local punctuation service (punctuation/), always on 127.0.0.1. 0 = off.
    int punctuation_port = 0;
};

/// The inference slot count sizes both InferenceLimiter and the whisper state pool (one state per
/// slot, kept in VRAM): they must agree, so a value either would ignore or clamp is refused at
/// startup. "" if valid.
inline std::string maxConcurrentInferenceError(int n) {
    if (n < 1 || n > 64) return "Invalid MAX_CONCURRENT_INFERENCE: must be 1-64 (each slot keeps a whisper state in VRAM)";
    return "";
}
