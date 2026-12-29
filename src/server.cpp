#include <boost/asio.hpp>
#include <boost/asio/ssl.hpp>
#include <boost/beast.hpp>
#include <iostream>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <sstream>
#include <cstdlib>
#include <unistd.h> // environ
#include "server/SessionHandler.h"
#include "server/ServerConfig.h"
#include "server/TlsConfig.h"
#include "server/ConnectionLimiter.h"
#include "server/AuthManager.h"
#include "whisper/ModelCache.h"
#include "whisper/InferenceLimiter.h"
#include "server/SessionTracker.h"
#include "server/Routes.h"
#include "data/UsageStore.h"
#include "server/handlers/HandleUsageData.h"
#include "log/Log.h"
#include "log/WhisperLog.h"

using tcp = boost::asio::ip::tcp;
namespace ssl = boost::asio::ssl;

namespace 
{

// ---------------------------------------------------------------------------
// .env loader
// ---------------------------------------------------------------------------
void loadDotEnv(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        return;
    }

    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        if (line.empty() || line[0] == '#') {
            continue;
        }

        auto eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }

        std::string key   = line.substr(0, eq);
        std::string value = line.substr(eq + 1);

        if (value.size() >= 2) {
            char q = value.front();
            if ((q == '"' || q == '\'') && value.back() == q) {
                value = value.substr(1, value.size() - 2);
            }
        }

        if (!key.empty() && ::getenv(key.c_str()) == nullptr) {
            ::setenv(key.c_str(), value.c_str(), 0);
        }
    }
}

std::string env(const char* var) {
    const char* v = ::getenv(var);
    return v ? std::string(v) : std::string{};
}

ServerConfig configFromEnv() {
    ServerConfig cfg;

    if (auto v = env("MODEL_PATH"); !v.empty())
        cfg.model_path = v;

    if (auto v = env("BIND_ADDRESS"); !v.empty())
        cfg.bind_address = v;

    if (auto v = env("PORT"); !v.empty())
        cfg.port = static_cast<unsigned short>(std::stoul(v));

    if (auto v = env("AUTH_TOKEN"); !v.empty())
        cfg.auth_token = v;

    if (auto v = env("ALLOW_NO_AUTH"); !v.empty())
        cfg.allow_no_auth = (v == "true" || v == "1");

    // The external auth API (jota-db) was removed. Refuse to start rather than
    // silently run without auth when an old config still sets it.
    if (auto removed = AuthManager::findRemovedAuthVar(environ); !removed.empty()) {
        Log::error(removed + " is no longer supported (the external auth API was removed). "
                   "Unset all AUTH_API_* variables; use AUTH_TOKEN for static-token auth, or leave it unset to disable auth.");
        std::exit(1);
    }

    if (auto v = env("TLS_CERT"); !v.empty())
        cfg.cert_path = v;

    if (auto v = env("TLS_KEY"); !v.empty())
        cfg.key_path = v;

    if (auto v = env("MAX_CONNECTIONS"); !v.empty())
        cfg.max_connections = static_cast<size_t>(std::stoul(v));

    if (auto v = env("MAX_CONNECTIONS_PER_IP"); !v.empty())
        cfg.max_connections_per_ip = static_cast<size_t>(std::stoul(v));

    if (auto v = env("MAX_SESSIONS_PER_TOKEN"); !v.empty())
        cfg.max_sessions_per_token = static_cast<size_t>(std::stoul(v));

    if (auto v = env("MAX_QUEUED_AUDIO_SEC"); !v.empty())
        cfg.max_queued_audio_sec = std::stod(v);

    // Limits now follow the credential, not the IP: trusted proxies are not needed.
    for (const char* removed : {"TRUSTED_PROXY_HOSTS", "TRUSTED_PROXY_REFRESH_SEC"}) {
        if (!env(removed).empty()) {
            Log::warn(std::string(removed) + " is no longer used and is ignored: after authentication, "
                      "limits apply per token (MAX_SESSIONS_PER_TOKEN), not per IP.");
        }
    }

    // Whisper quality params
    if (auto v = env("WHISPER_BEAM_SIZE"); !v.empty())
        cfg.whisper_beam_size = std::stoi(v);

    if (auto v = env("WHISPER_THREADS"); !v.empty())
        cfg.whisper_threads = std::stoi(v);

    if (auto v = env("MAX_CONCURRENT_INFERENCE"); !v.empty())
        cfg.max_concurrent_inference = std::stoi(v);

    if (auto v = env("MODEL_CACHE_TTL"); !v.empty())
        cfg.model_cache_ttl = std::stoi(v);

    if (auto v = env("WHISPER_INITIAL_PROMPT"); !v.empty())
        cfg.whisper_initial_prompt = v;

    if (auto v = env("WHISPER_STYLE_PROMPT"); !v.empty())
        cfg.whisper_style_prompt = v;

    if (auto v = env("SESSION_TIMEOUT_SEC"); !v.empty())
        cfg.session_timeout_sec = std::stoi(v);

    if (auto v = env("HANDSHAKE_TIMEOUT_SEC"); !v.empty())
        cfg.handshake_timeout_sec = std::stoi(v);

    if (auto v = env("AUTH_TIMEOUT_SEC"); !v.empty())
        cfg.auth_timeout_sec = std::stoi(v);

    if (auto v = env("MAX_SESSION_SEC"); !v.empty())
        cfg.max_session_sec = std::stoi(v);

    if (auto v = env("WHISPER_TEMPERATURE"); !v.empty())
        cfg.whisper_temperature = std::stof(v);

    if (auto v = env("WHISPER_TEMPERATURE_INC"); !v.empty())
        cfg.whisper_temperature_inc = std::stof(v);

    if (auto v = env("WHISPER_TEMPERATURE_INC_HTTP"); !v.empty())
        cfg.whisper_temperature_inc_http = std::stof(v);

    if (auto v = env("WHISPER_NO_SPEECH_THOLD"); !v.empty())
        cfg.whisper_no_speech_thold = std::stof(v);

    if (auto v = env("UNCERTAIN_P_THRESHOLD"); !v.empty())
        cfg.uncertain_p_threshold = std::stof(v);

    if (auto v = env("WHISPER_LOGPROB_THOLD"); !v.empty())
        cfg.whisper_logprob_thold = std::stof(v);


    if (auto v = env("SHUTDOWN_TIMEOUT_SEC"); !v.empty())
        cfg.shutdown_timeout_sec = std::stoi(v);

    if (auto v = env("MAX_UPLOAD_BYTES"); !v.empty())
    cfg.max_upload_bytes = static_cast<size_t>(std::stoull(v));

    if (auto v = env("MAX_AUDIO_DURATION_SEC"); !v.empty())
        cfg.max_audio_duration_sec = std::stoi(v);

    if (auto v = env("ENABLE_HTTP_API"); !v.empty())
        cfg.enable_http_api = (v == "true" || v == "1");

    if (auto v = env("ENABLE_METRICS"); !v.empty())
        cfg.enable_metrics = (v == "true" || v == "1");

    if (auto v = env("ENABLE_VOCABULARY_API"); !v.empty())
        cfg.enable_vocabulary_api = (v == "true" || v == "1");

    if (auto v = env("COMMON_WORDS_PATH"); !v.empty())
        cfg.common_words_path = v;

    if (auto v = env("USAGE_DATA_DIR"); !v.empty())
        cfg.usage_data_dir = v;

    if (auto v = env("USAGE_DATA_TOKEN"); !v.empty())
        cfg.usage_data_token = v;   // env only: an argument would show in ps

    if (auto v = env("USAGE_DATA_RETENTION_DAYS"); !v.empty())
        cfg.usage_data_retention_days = std::stoi(v);

    if (auto v = env("USAGE_DATA_MAX_BYTES"); !v.empty())
        cfg.usage_data_max_bytes = std::stoull(v);

    if (auto v = env("TEXT_LLM_URL"); !v.empty())
        cfg.text_llm_url = v;

    if (auto v = env("TEXT_LLM_TIMEOUT_MS"); !v.empty())
        cfg.text_llm_timeout_ms = std::stoi(v);

    if (auto v = env("PUNCTUATION_PORT"); !v.empty())
        cfg.punctuation_port = std::stoi(v);

    return cfg;
}

// ---------------------------------------------------------------------------

void printUsage(const char* binary) {
    std::cout << "Usage: " << binary
              << " [--model path] [--bind address] [--port N]"
              << " [--auth-token TOKEN] [--allow-no-auth]"
              << " [--cert cert.pem] [--key key.pem]"
              << " [--max-connections N] [--max-connections-per-ip N]"
              << " [--max-sessions-per-token N] [--max-queued-audio-sec N]"
              << " [--whisper-beam-size N] [--whisper-threads N]"
              << " [--max-concurrent-inference N] [--model-cache-ttl N]"
              << " [--whisper-initial-prompt TEXT] [--whisper-style-prompt TEXT] [--session-timeout-sec N] [--handshake-timeout-sec N] [--auth-timeout-sec N] [--max-session-sec N] [--shutdown-timeout-sec N]"
              << " [--whisper-temperature-inc-http F] [--uncertain-p-threshold F]"
              << " [--vad-model PATH] [--vad-threshold F] [--vad-min-speech-ms N]"
              << " [--vad-min-silence-ms N] [--vad-max-speech-s F] [--vad-speech-pad-ms N]"
              << " [--vad-samples-overlap F]"
              << " [--env-file path]"
              << " [--max-upload-bytes N]"
              << " [--max-audio-duration-sec N]"
              << " [--enable-http-api] [--disable-metrics]"
              << " [--enable-vocabulary-api] [--common-words PATH]"
              << " [--text-llm-url URL] [--text-llm-timeout-ms N]"
              << " [--punctuation-port N]"
              << " [--usage-data-dir PATH] [--usage-data-retention-days N] [--usage-data-max-bytes N]" << std::endl;
    std::cout << "  --vad-model PATH           VAD (Silero) model file (default: third_party/whisper.cpp/models/ggml-silero-v5.1.2.bin)\n"
              << "  --vad-threshold F          VAD speech probability threshold (default: 0.5)\n"
              << "  --vad-min-speech-ms N      min speech segment duration (default: 250)\n"
              << "  --vad-min-silence-ms N     silence >= this is trimmed before Whisper (default: 2000)\n"
              << "  --vad-max-speech-s F       max speech segment before forced split (default: unlimited)\n"
              << "  --vad-speech-pad-ms N      audio kept each side of a kept segment (default: 400)\n"
              << "  --vad-samples-overlap F    overlap seconds between segments (default: 0.1)\n";
    std::cout << "All options can also be set via environment variables (or a .env file):" << std::endl;
    std::cout << "  MODEL_PATH, BIND_ADDRESS, PORT," << std::endl;
    std::cout << "  AUTH_TOKEN, ALLOW_NO_AUTH," << std::endl;
    std::cout << "  TLS_CERT, TLS_KEY, MAX_CONNECTIONS, MAX_CONNECTIONS_PER_IP," << std::endl;
    std::cout << "  MAX_SESSIONS_PER_TOKEN, MAX_QUEUED_AUDIO_SEC," << std::endl;
    std::cout << "  WHISPER_BEAM_SIZE, WHISPER_THREADS, MAX_CONCURRENT_INFERENCE," << std::endl;
    std::cout << "  MODEL_CACHE_TTL, WHISPER_INITIAL_PROMPT, WHISPER_STYLE_PROMPT, SESSION_TIMEOUT_SEC, HANDSHAKE_TIMEOUT_SEC, AUTH_TIMEOUT_SEC, MAX_SESSION_SEC, SHUTDOWN_TIMEOUT_SEC," << std::endl;
    std::cout << "  WHISPER_TEMPERATURE, WHISPER_TEMPERATURE_INC, WHISPER_TEMPERATURE_INC_HTTP," << std::endl;
    std::cout << "  WHISPER_NO_SPEECH_THOLD, WHISPER_LOGPROB_THOLD, UNCERTAIN_P_THRESHOLD (0 = off)" << std::endl;
    std::cout << "  MAX_UPLOAD_BYTES, MAX_AUDIO_DURATION_SEC" << std::endl;
    std::cout << "  ENABLE_HTTP_API (default false), ENABLE_METRICS (default true)" << std::endl;
    std::cout << "  ENABLE_VOCABULARY_API (default false), COMMON_WORDS_PATH" << std::endl;
    std::cout << "  TEXT_LLM_URL (default empty = off), TEXT_LLM_TIMEOUT_MS (default 800)" << std::endl;
    std::cout << "  PUNCTUATION_PORT (default 0 = off; the local service of punctuation/)" << std::endl;
    std::cout << "  USAGE_DATA_DIR (default empty = off; needs USAGE_DATA_TOKEN), USAGE_DATA_RETENTION_DAYS (default 90, 0 = forever)," << std::endl;
    std::cout << "  USAGE_DATA_MAX_BYTES (default 1073741824, 0 = unlimited)" << std::endl;
    std::cout << "  LOG_LEVEL=debug (also print whisper.cpp/ggml INFO and DEBUG lines)" << std::endl;
    std::cout << "CLI arguments override environment variables." << std::endl;
}

std::string extractEnvFile(int argc, char* argv[]) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--env-file" && i + 1 < argc) {
            return argv[i + 1];
        }
    }
    return ".env";
}

ServerConfig parseArgs(int argc, char* argv[]) {
    ServerConfig config = configFromEnv();

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help") {
            printUsage(argv[0]);
            std::exit(0);
        } else if (arg == "--env-file" && i + 1 < argc) {
            ++i;
        } else if (arg == "--model" && i + 1 < argc) {
            config.model_path = argv[++i];
        } else if (arg == "--bind" && i + 1 < argc) {
            config.bind_address = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            config.port = static_cast<unsigned short>(std::stoul(argv[++i]));
        } else if (arg == "--auth-token" && i + 1 < argc) {
            config.auth_token = argv[++i];
        } else if (arg == "--allow-no-auth") {
            config.allow_no_auth = true;
        } else if (arg == "--cert" && i + 1 < argc) {
            config.cert_path = argv[++i];
        } else if (arg == "--key" && i + 1 < argc) {
            config.key_path = argv[++i];
        } else if (arg == "--max-connections" && i + 1 < argc) {
            config.max_connections = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (arg == "--max-connections-per-ip" && i + 1 < argc) {
            config.max_connections_per_ip = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (arg == "--max-sessions-per-token" && i + 1 < argc) {
            config.max_sessions_per_token = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (arg == "--max-queued-audio-sec" && i + 1 < argc) {
            config.max_queued_audio_sec = std::stod(argv[++i]);
        } else if (arg == "--whisper-beam-size" && i + 1 < argc) {
            config.whisper_beam_size = std::stoi(argv[++i]);
        } else if (arg == "--whisper-threads" && i + 1 < argc) {
            config.whisper_threads = std::stoi(argv[++i]);
        } else if (arg == "--max-concurrent-inference" && i + 1 < argc) {
            config.max_concurrent_inference = std::stoi(argv[++i]);
        } else if (arg == "--model-cache-ttl" && i + 1 < argc) {
            config.model_cache_ttl = std::stoi(argv[++i]);
        } else if (arg == "--whisper-initial-prompt" && i + 1 < argc) {
            config.whisper_initial_prompt = argv[++i];
        } else if (arg == "--whisper-style-prompt" && i + 1 < argc) {
            config.whisper_style_prompt = argv[++i];
        } else if (arg == "--session-timeout-sec" && i + 1 < argc) {
            config.session_timeout_sec = std::stoi(argv[++i]);
        } else if (arg == "--handshake-timeout-sec" && i + 1 < argc) {
            config.handshake_timeout_sec = std::stoi(argv[++i]);
        } else if (arg == "--auth-timeout-sec" && i + 1 < argc) {
            config.auth_timeout_sec = std::stoi(argv[++i]);
        } else if (arg == "--max-session-sec" && i + 1 < argc) {
            config.max_session_sec = std::stoi(argv[++i]);
        } else if (arg == "--shutdown-timeout-sec" && i + 1 < argc) {
            config.shutdown_timeout_sec = std::stoi(argv[++i]);
        } else if (arg == "--whisper-temperature" && i + 1 < argc) {
            config.whisper_temperature = std::stof(argv[++i]);
        } else if (arg == "--whisper-temperature-inc" && i + 1 < argc) {
            config.whisper_temperature_inc = std::stof(argv[++i]);
        } else if (arg == "--whisper-temperature-inc-http" && i + 1 < argc) {
            config.whisper_temperature_inc_http = std::stof(argv[++i]);
        } else if (arg == "--uncertain-p-threshold" && i + 1 < argc) {
            config.uncertain_p_threshold = std::stof(argv[++i]);
        } else if (arg == "--whisper-no-speech-thold" && i + 1 < argc) {
            config.whisper_no_speech_thold = std::stof(argv[++i]);
        } else if (arg == "--whisper-logprob-thold" && i + 1 < argc) {
            config.whisper_logprob_thold = std::stof(argv[++i]);
        } else if (arg == "--vad-model" && i + 1 < argc) {
            config.vad_model_path = argv[++i];
        } else if (arg == "--vad-threshold" && i + 1 < argc) {
            config.vad_threshold = std::stof(argv[++i]);
        } else if (arg == "--vad-min-speech-ms" && i + 1 < argc) {
            config.vad_min_speech_ms = std::stoi(argv[++i]);
        } else if (arg == "--vad-min-silence-ms" && i + 1 < argc) {
            config.vad_min_silence_ms = std::stoi(argv[++i]);
        } else if (arg == "--vad-max-speech-s" && i + 1 < argc) {
            config.vad_max_speech_s = std::stof(argv[++i]);
        } else if (arg == "--vad-speech-pad-ms" && i + 1 < argc) {
            config.vad_speech_pad_ms = std::stoi(argv[++i]);
        } else if (arg == "--vad-samples-overlap" && i + 1 < argc) {
            config.vad_samples_overlap = std::stof(argv[++i]);
        } else if (arg == "--thread-safe") {
            // accepted for backwards compatibility
        } else if (arg.rfind("--", 0) != 0 &&
                   config.model_path == ServerConfig{}.model_path) {
            config.model_path = arg;
        
        } else if (arg == "--max-upload-bytes" && i + 1 < argc) {
            config.max_upload_bytes = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--max-audio-duration-sec" && i + 1 < argc) {
            config.max_audio_duration_sec = std::stoi(argv[++i]);
        } else if (arg == "--enable-http-api") {
            config.enable_http_api = true;
        } else if (arg == "--disable-metrics") {
            config.enable_metrics = false;
        } else if (arg == "--enable-vocabulary-api") {
            config.enable_vocabulary_api = true;
        } else if (arg == "--common-words" && i + 1 < argc) {
            config.common_words_path = argv[++i];
        } else if (arg == "--usage-data-dir" && i + 1 < argc) {
            config.usage_data_dir = argv[++i];
        } else if (arg == "--usage-data-retention-days" && i + 1 < argc) {
            config.usage_data_retention_days = std::stoi(argv[++i]);
        } else if (arg == "--usage-data-max-bytes" && i + 1 < argc) {
            config.usage_data_max_bytes = std::stoull(argv[++i]);
        } else if (arg == "--text-llm-url" && i + 1 < argc) {
            config.text_llm_url = argv[++i];
        } else if (arg == "--text-llm-timeout-ms" && i + 1 < argc) {
            config.text_llm_timeout_ms = std::stoi(argv[++i]);
        } else if (arg == "--punctuation-port" && i + 1 < argc) {
            config.punctuation_port = std::stoi(argv[++i]);
        } else {
            // Drop anything after '=': "--auth-token=VALUE" must not print the secret.
            Log::error("Unknown argument: " + arg.substr(0, arg.find('=')));
            printUsage(argv[0]);
            std::exit(1);
        }
    }

    return config;
}


} // namespace

int main(int argc, char* argv[]) {
    try {
        loadDotEnv(extractEnvFile(argc, argv));
        const std::string log_level = env("LOG_LEVEL");
        installWhisperLogFilter(log_level == "debug");
        if (!log_level.empty() && log_level != "debug") Log::warn("LOG_LEVEL only accepts 'debug'; ignored");

        ServerConfig config = parseArgs(argc, argv);

        if (auto err = AuthManager::startupError(config.bind_address, config.auth_token,
                                                 config.allow_no_auth); !err.empty()) {
            Log::error(err);
            return 1;
        }
        // A zero, negative (wrapped by stoul) or NaN limit would reject everything or nothing.
        if (config.max_connections == 0 || config.max_connections > 100000 ||
            config.max_connections_per_ip == 0 || config.max_connections_per_ip > 100000 ||
            config.max_sessions_per_token == 0 || config.max_sessions_per_token > 100000 ||
            !(config.max_queued_audio_sec > 0 && config.max_queued_audio_sec <= 86400)) {
            Log::error("Invalid limits: MAX_CONNECTIONS, MAX_CONNECTIONS_PER_IP and MAX_SESSIONS_PER_TOKEN "
                       "must be 1-100000, and MAX_QUEUED_AUDIO_SEC a number of seconds above 0");
            return 1;
        }
        if (auto err = maxConcurrentInferenceError(config.max_concurrent_inference); !err.empty()) {
            Log::error(err);
            return 1;
        }
        if (!(config.uncertain_p_threshold >= 0.0f && config.uncertain_p_threshold <= 1.0f)) {
            Log::error("Invalid UNCERTAIN_P_THRESHOLD: must be 0 (off) to 1");
            return 1;
        }
        if (config.text_llm_timeout_ms < 1 || config.text_llm_timeout_ms > 10000) {
            Log::error("Invalid TEXT_LLM_TIMEOUT_MS: must be 1-10000");
            return 1;
        }
        if (auto err = tlsConfigError(config.cert_path, config.key_path); !err.empty()) {
            Log::error(err);
            return 1;
        }
        if (config.punctuation_port < 0 || config.punctuation_port > 65535) {
            Log::error("Invalid PUNCTUATION_PORT: must be 0 (off) to 65535");
            return 1;
        }
        if (!config.text_llm_url.empty()) {
            // Never log the URL: it may carry credentials.
            Log::warn("TEXT_LLM_URL is set but the LLM client is not implemented yet; ignored");
        }
        const UsageStore::Config usage_config = HandleUsageData::storeConfig(config);
        if (auto err = HandleUsageData::startupError(config); !err.empty()) {
            Log::error(err);
            return 1;
        }
        if (config.auth_token.empty() && !AuthManager::isLoopback(config.bind_address)) {
            Log::warn("ALLOW_NO_AUTH: listening on " + config.bind_address +
                      " without authentication; anyone who reaches this port can use it");
        }

        std::cout << "fogar-transcriber" << std::endl;
        std::cout << "─────────────────" << std::endl;

        bool use_ssl    = !config.cert_path.empty() && !config.key_path.empty();

        Log::info("Model:   " + config.model_path);
        Log::info("Bind:    " + config.bind_address + ":" + std::to_string(config.port));
        Log::info("SSL:     " + std::string(use_ssl ? "enabled" : "disabled"));
        Log::info("Auth:    " + std::string(config.auth_token.empty() ? "disabled" : "static token"));
        Log::info("Endpoints: " + enabledEndpoints(config));
        Log::info("Limits:  " + std::to_string(config.max_connections) + " connections, " +
                  std::to_string(config.max_connections_per_ip) + " unauthenticated per IP, " +
                  std::to_string(config.max_sessions_per_token) + " sessions per token, " +
                  std::to_string(static_cast<int>(config.max_queued_audio_sec)) + " s of queued audio");
        Log::info("Whisper: beam_size=" + std::to_string(config.whisper_beam_size) +
                  "  threads=" + std::to_string(config.whisper_threads) +
                  "  max_concurrent=" + std::to_string(config.max_concurrent_inference) +
                  "  cache_ttl=" + std::to_string(config.model_cache_ttl) + "s");
        Log::info("Whisper: temperature=" + std::to_string(config.whisper_temperature) +
                  "  temperature_inc=" + std::to_string(config.whisper_temperature_inc) +
                  "  no_speech_thold=" + std::to_string(config.whisper_no_speech_thold) +
                  "  logprob_thold=" + std::to_string(config.whisper_logprob_thold));
        Log::info("Text:    uncertain_p_threshold=" + std::to_string(config.uncertain_p_threshold) +
                  (config.uncertain_p_threshold > 0 ? "" : " (off)"));
        Log::info("Engine:  VAD segments, each chunk decoded once (protocol 2)");
        if (!config.whisper_initial_prompt.empty()) {
            Log::info("Whisper: initial_prompt=\"" + config.whisper_initial_prompt + "\"");
        }
        if (!config.whisper_style_prompt.empty()) {
            Log::info("Whisper: style_prompt set (" + std::to_string(config.whisper_style_prompt.size()) +
                      " bytes, only with a session vocabulary)");
        }

        // Configure the model cache and inference limiter
        // One whisper state per inference slot: every decode holds a slot while it borrows a state.
        ModelCache::instance().configure(config.model_cache_ttl, config.max_concurrent_inference);
        InferenceLimiter::instance().setMaxConcurrency(config.max_concurrent_inference);

        std::shared_ptr<ssl::context> ssl_ctx;
        if (use_ssl) {
            try {
                ssl_ctx = std::make_shared<ssl::context>(ssl::context::tlsv12);
                ssl_ctx->use_certificate_chain_file(config.cert_path);
                ssl_ctx->use_private_key_file(config.key_path, ssl::context::pem);
                Log::info("SSL context loaded (cert=" + config.cert_path + ")");
            } catch (std::exception& e) {
                Log::error(std::string("SSL init failed: ") + e.what());
                return 1;
            }
        }

        // The store holds personal data (with consent): if it was asked for and cannot run, stop.
        std::shared_ptr<UsageStore> usage_store;
        if (!config.usage_data_dir.empty()) {
            try {
                usage_store = std::make_shared<UsageStore>(usage_config);
            } catch (const std::exception& e) {
                Log::error(std::string("Usage data store unavailable: ") + e.what());
                return 1;
            }
            try {
                usage_store->startPurgeTimer();
            } catch (const std::exception&) {   // e.g. no thread: the store still works, only the hourly purge is missing
                Log::error("Usage store purge timer could not start; expired records are purged at the next start");
            }
            Log::info("Usage data: stored with consent (retention " + std::to_string(config.usage_data_retention_days) +
                      " days, max " + std::to_string(config.usage_data_max_bytes) + " bytes, dir " + config.usage_data_dir + ")");
        }

        boost::asio::io_context ioc;
        auto bind_address = boost::asio::ip::make_address(config.bind_address);
        tcp::acceptor acceptor(ioc, tcp::endpoint(bind_address, config.port));

        auto limiter = std::make_shared<ConnectionLimiter>(
            config.max_connections,
            config.max_connections_per_ip,
            config.max_sessions_per_token
        );

        auto auth_manager = std::make_shared<AuthManager>(config.auth_token);

        Log::info("Listening on " + std::string(use_ssl ? "wss" : "ws") +
                  "://" + config.bind_address + ":" + std::to_string(config.port));

        // One thread per connection. Finished ones are joined on the next accept, or a
        // joinable thread keeps its stack mapped and long runs (health probes included)
        // would leak memory until pthread_create fails.
        struct SessionThread {
            std::thread thread;
            std::shared_ptr<std::atomic<bool>> done;
        };
        std::vector<SessionThread> session_threads;
        auto reapFinished = [&session_threads]() {
            for (auto it = session_threads.begin(); it != session_threads.end();) {
                if (it->done->load()) {
                    if (it->thread.joinable()) it->thread.join();
                    it = session_threads.erase(it);
                } else {
                    ++it;
                }
            }
        };

        // Run ioc in a dedicated thread so async_wait fires even while accept() blocks.
        // ioc outlives ioc_thread: declared in this scope, joined at end of scope.
        std::thread ioc_thread([&ioc]() { ioc.run(); });

        boost::asio::signal_set signals(ioc, SIGINT, SIGTERM);
        signals.async_wait([&](boost::system::error_code const&, int signum) {
            Log::info("Signal " + std::to_string(signum) + " received — stopping accept loop");
            acceptor.close();
            SessionTracker::instance().shutdownAll();
        });

        HttpRouter router = buildRouter(config, limiter, usage_store);

        while (acceptor.is_open()) {
            tcp::socket socket(ioc);
            boost::system::error_code ec;
            acceptor.accept(socket, ec);

            reapFinished();

            if (ec) {
                if (ec == boost::asio::error::operation_aborted) break;
                // EINTR means a signal interrupted the syscall; the signal handler
                // will close the acceptor — exit the loop so we can join threads.
                if (ec == boost::asio::error::interrupted) break;
                Log::error("Accept error: " + ec.message());
                continue;
            }

            const auto peer = SessionHandler::peerAddress(socket);
            if (!peer) {
                Log::info("Connection closed by the client before it was served");
                continue;
            }
            const std::string& client_ip = *peer;
            if (!limiter->tryAcquireConnection(client_ip)) {
                Log::warn("Connection rejected (limit reached): " + client_ip);
                boost::system::error_code close_ec;
                socket.close(close_ec);
                continue;
            }

            Log::info("New connection from " + client_ip);

            try {
                auto done = std::make_shared<std::atomic<bool>>(false);
                // Room first: once the thread exists nothing below may throw (a joinable
                // std::thread being destroyed ends the process).
                session_threads.reserve(session_threads.size() + 1);
                std::thread t([s = std::move(socket), &limiter, client_ip, &config, &auth_manager,
                               &ssl_ctx, &router, &usage_store, done]() mutable {
                    SessionHandler::handleSession(std::move(s), limiter, client_ip, config,
                                                  auth_manager, ssl_ctx, router, usage_store);
                    *done = true;
                });
                session_threads.push_back({std::move(t), done});
            } catch (const std::exception& e) {
                limiter->releasePreauth(client_ip);
                limiter->releaseConnection();
                Log::error("Failed to spawn session thread: " + std::string(e.what()) +
                           " — connection rejected");
                // do not re-throw; session_threads must be joined on shutdown
            }
        }

        // Accept loop exited — all sockets already cancelled by shutdownAll().
        // Join session threads with a configurable timeout via a watchdog.
        Log::info("Waiting up to " + std::to_string(config.shutdown_timeout_sec) +
                  "s for " + std::to_string(session_threads.size()) + " session(s) to finish...");

        // static: the detached watchdog may still read it for up to 100 ms after main returns.
        static std::atomic<bool> all_joined{false};
        std::thread watchdog([ timeout = config.shutdown_timeout_sec]() {
            auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::seconds(timeout);
            while (!all_joined) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    Log::warn("Shutdown timeout (" + std::to_string(timeout) +
                              "s) exceeded, forcing exit");
                    // _Exit, not exit: session threads are still running, and running the
                    // static destructors under them crashes the process (SIGSEGV, exit 139).
                    // Log lines are already flushed (std::endl); the OS reclaims the rest.
                    std::_Exit(0);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100)); // poll every 100 ms
            }
        });
        watchdog.detach();

        for (auto& s : session_threads) {
            if (s.thread.joinable()) s.thread.join();
        }


        ioc.stop();
        if (ioc_thread.joinable()) ioc_thread.join();
        all_joined = true; // disarm watchdog only after all threads are joined

        Log::info("Graceful shutdown complete.");
    } catch (std::exception& e) {
        Log::error(std::string("Fatal server error: ") + e.what());
        return 1;
    }

    return 0;
}
