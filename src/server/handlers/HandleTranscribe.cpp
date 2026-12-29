#include "HandleTranscribe.h"
#include "server/ServerConfig.h"
#include "server/AuthManager.h"
#include "server/MultipartParser.h"
#include "audio/AudioDecoder.h"
#include "whisper/ModelCache.h"
#include "whisper/InferenceLimiter.h"
#include "whisper/InferenceStats.h"
#include "whisper/VadGate.h"
#include "log/Log.h"
#include <whisper.h>
#include <nlohmann/json.hpp>
#include <boost/beast/version.hpp>
#include <optional>
#include <memory>
#include <unordered_set>
#include <sstream>
#include <iomanip>
#include <ctime>
#include <random>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

using json = nlohmann::json;
namespace http = boost::beast::http;

namespace {

http::response<http::string_body> makeJson(http::status status,
                                           const std::string& body,
                                           unsigned version) {
    http::response<http::string_body> res;
    res.version(version);
    res.result(status);
    res.set(http::field::server, BOOST_BEAST_VERSION_STRING);
    res.set(http::field::content_type, "application/json");
    res.body() = body;
    res.prepare_payload();
    return res;
}

http::response<http::string_body> makeError(http::status status,
                                             const std::string& message,
                                             const std::string& type,
                                             unsigned version) {
    json err = {{"error", {{"message", message}, {"type", type}}}};
    return makeJson(status, err.dump(-1, ' ', false, json::error_handler_t::replace), version);
}

bool isWhisperLanguage(const std::string& lang) {
    if (lang.empty() || lang == "auto") return true;
    for (int i = 0; i <= whisper_lang_max_id(); ++i) {
        if (lang == whisper_lang_str(i) || lang == whisper_lang_str_full(i)) return true;
    }
    return false;
}

} // namespace

void HandleTranscribe::handle(const http::request<http::string_body>& req,
                              SendFn send,
                              const ServerConfig& config,
                              const std::shared_ptr<AuthManager>& auth) {
    const unsigned ver = req.version();

    // ── 1. Auth ───────────────────────────────────────────────────────────────
    const bool auth_configured = !config.auth_token.empty();
    if (!auth && auth_configured) {
        Log::error("HandleTranscribe: auth_manager is null but auth is configured — rejecting");
        send(makeError(http::status::internal_server_error,
                       "Internal server error", "server_error", ver));
        return;
    }
    if (auth && auth->isAuthEnabled()) {
        const std::string token = AuthManager::bearerToken(std::string(req[http::field::authorization]));
        if (!auth->validate(token)) {
            send(makeError(http::status::unauthorized,
                           "Invalid or missing authorization token",
                           "invalid_request_error", ver));
            return;
        }
    }

    // ── 2. Parse multipart ────────────────────────────────────────────────────
    std::string content_type = std::string(req[http::field::content_type]);
    std::string boundary = MultipartParser::extractBoundary(content_type);
    if (boundary.empty()) {
        send(makeError(http::status::bad_request,
                       "Content-Type must be multipart/form-data with a boundary",
                       "invalid_request_error", ver));
        return;
    }

    std::unordered_map<std::string, MultipartParser::Part> parts;
    try {
        parts = MultipartParser::parse(req.body(), boundary);
    } catch (const std::exception& e) {
        send(makeError(http::status::bad_request,
                       std::string("Failed to parse multipart body: ") + e.what(),
                       "invalid_request_error", ver));
        return;
    }

    if (!parts.count("file")) {
        send(makeError(http::status::bad_request,
                       "Missing required field: file",
                       "invalid_request_error", ver));
        return;
    }
    if (!parts.count("model")) {
        send(makeError(http::status::bad_request,
                       "Missing required field: model",
                       "invalid_request_error", ver));
        return;
    }

    // ── 3. Check body size ────────────────────────────────────────────────────
    if (req.body().size() > config.max_upload_bytes) {
        send(makeError(http::status::payload_too_large,
                       "Request body exceeds maximum upload size",
                       "payload_too_large_error", ver));
        return;
    }

    // ── 3b. response_format ───────────────────────────────────────────────────
    std::string response_format = "json";
    if (parts.count("response_format")) {
        response_format.assign(parts.at("response_format").data.begin(),
                               parts.at("response_format").data.end());
    }
    static const std::unordered_set<std::string> kSupportedFormats{"json", "text", "verbose_json"};
    if (!kSupportedFormats.count(response_format)) {
        send(makeError(http::status::bad_request,   // never echoed: it is the client's text
                       "response_format is not supported. Supported values: json, text, verbose_json",
                       "invalid_request_error", ver));
        return;
    }
    // ── 3c. language: checked before the (costly) decode ──────────────────────
    std::string language = "auto";
    if (parts.count("language")) {
        language.assign(parts.at("language").data.begin(),
                        parts.at("language").data.end());
    }

    // What whisper_lang_id() accepts (code or full name; empty or "auto" detect it),
    // checked without calling it: it logs an unknown value, and client text stays out of logs.
    if (!isWhisperLanguage(language)) {
        send(makeError(http::status::bad_request, "Unknown language", "invalid_request_error", ver));
        return;
    }

    // ── 4. Decode audio ───────────────────────────────────────────────────────
    std::vector<float> pcm;
    try {
        pcm = AudioDecoder::decode(parts.at("file").data);
    } catch (const std::exception& e) {
        send(makeError(http::status::bad_request,
                       std::string("Failed to decode audio: ") + e.what(),
                       "invalid_request_error", ver));
        return;
    }

    // ── 4b. Duration cap (decoded PCM duration, independent of upload bytes) ──
    const double audio_duration_sec = static_cast<double>(pcm.size()) / 16000.0;
    if (audio_duration_sec > config.max_audio_duration_sec) {
        send(makeError(http::status::payload_too_large,
                       "Decoded audio exceeds maximum duration of " +
                       std::to_string(config.max_audio_duration_sec) + " seconds",
                       "payload_too_large_error", ver));
        return;
    }

    // ── 4c. Request fields needed on every path, including the VAD no-speech
    //        short-circuit below (verbose_json reports them regardless). ─────
    std::string task = "transcribe";
    if (parts.count("task")) {
        task.assign(parts.at("task").data.begin(),
                    parts.at("task").data.end());
    }

    // Validated up front so an invalid value always 400s, even when VAD
    // later determines there's no speech to decode at all.
    std::optional<float> temperature_override;
    if (parts.count("temperature")) {
        std::optional<float> val;
        try {
            val = std::stof(std::string(parts.at("temperature").data.begin(), parts.at("temperature").data.end()));
        } catch (const std::out_of_range&) {
            val = std::numeric_limits<float>::infinity();   // beyond a float: out of range below
        } catch (...) { /* non-numeric: ignored, the default applies */ }
        if (val && (!std::isfinite(*val) || *val < 0.0f || *val > 1.0f)) {   // NaN fails every comparison
            send(makeError(http::status::bad_request,
                           "temperature must be between 0.0 and 1.0",
                           "invalid_request_error", ver));
            return;
        }
        temperature_override = val;
    }

    InferenceStats::instance().addReceived(pcm.size());

    // ── 4d. VAD silence gating — mirrors the WS path; no-op when unconfigured ─
    std::unique_ptr<VadGate> vad_gate;
    std::vector<float> gated_samples;
    const std::vector<float>* decode_ptr = &pcm;
    bool had_speech = true;
    if (!config.vad_model_path.empty()) {
        vad_gate = VadGate::create(config.vad_model_path, config.vad_threshold,
                                   config.vad_min_speech_ms, config.vad_min_silence_ms,
                                   config.vad_max_speech_s, config.vad_speech_pad_ms,
                                   config.vad_samples_overlap, config.whisper_threads);
        VadGate::GatedResult gated;
        try {
            gated = vad_gate->gate(pcm);
        } catch (const std::exception& e) {
            Log::error(std::string("HandleTranscribe: VAD gating failed: ") + e.what());
            send(makeError(http::status::internal_server_error,
                           "VAD gating failed", "server_error", ver));
            return;
        }
        had_speech = gated.had_speech;
        if (had_speech) {
            gated_samples = std::move(gated.samples);
            decode_ptr = &gated_samples;
        }
    }
    const std::vector<float>& decode_buf = *decode_ptr;

    // ── 7. Transcribe (skipped entirely when VAD found nothing but silence) ──
    struct Segment {
        float       start;
        float       end;
        std::string text;
        float       no_speech_prob;
    };
    std::vector<Segment> segments;
    std::string text;

    if (had_speech) {
        // Acquire model context
        std::optional<ModelCache::Guard> model_guard;
        try {
            model_guard.emplace(config.model_path);
        } catch (const std::exception& e) {
            Log::error(std::string("HandleTranscribe: model load failed: ") + e.what());
            send(makeError(http::status::internal_server_error,
                           "Failed to load model", "server_error", ver));
            return;
        }
        whisper_context* ctx = model_guard->ctx();

        // Acquire inference slot (atomic try — no TOCTOU).
        // Must be acquired AFTER model_guard so it outlives the inference block.
        InferenceLimiter::TryGuard inf_guard;
        if (!inf_guard.acquired()) {
            // model_guard releases the model automatically on scope exit.
            send(makeError(http::status::service_unavailable,
                           "Server is at maximum inference capacity, try again later",
                           "server_error", ver));
            return;
        }

        // A state from the model's pool, held with the slot for the decode and for reading its
        // results, given back when `lease` goes out of scope. It comes with no text context from
        // earlier decodes (no_context=false below would otherwise pick up another request's text).
        std::optional<WhisperStatePool::Lease> lease;
        try {
            lease.emplace(model_guard->pool().borrow());
        } catch (const std::exception& e) {
            Log::error(std::string("HandleTranscribe: ") + e.what());
            send(makeError(http::status::internal_server_error,
                           "Failed to initialize whisper state", "server_error", ver));
            return;
        }
        whisper_state* state = lease->state();

        whisper_full_params params = (config.whisper_beam_size > 1)
            ? whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH)
            : whisper_full_default_params(WHISPER_SAMPLING_GREEDY);

        params.language         = language.c_str();
        params.n_threads        = config.whisper_threads;
        params.print_progress   = false;
        params.print_timestamps = false;
        params.print_realtime   = false;
        params.print_special    = false;
        params.translate        = (task == "translate");
        params.no_context       = false; // context helps for full-file transcription
        params.suppress_blank   = true;
        params.suppress_nst     = true;
        params.temperature      = temperature_override.value_or(config.whisper_temperature);
        params.temperature_inc  = config.whisper_temperature_inc_http;
        params.no_speech_thold  = config.whisper_no_speech_thold;
        params.logprob_thold    = config.whisper_logprob_thold;

        if (config.whisper_beam_size > 1)
            params.beam_search.beam_size = config.whisper_beam_size;

        std::string prompt;
        if (parts.count("prompt")) {
            prompt.assign(parts.at("prompt").data.begin(), parts.at("prompt").data.end());
            params.initial_prompt = prompt.c_str();
        } else if (!config.whisper_initial_prompt.empty()) {
            params.initial_prompt = config.whisper_initial_prompt.c_str();
        }

        const auto t_start = std::chrono::steady_clock::now();
        int rc = whisper_full_with_state(
            ctx, state, params,
            decode_buf.data(), static_cast<int>(decode_buf.size()));
        InferenceStats::instance().addPass(
            decode_buf.size(),
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_start).count());

        if (rc != 0) {
            // -7: whisper_full_with_state() already freed the state (it could not grow the KV
            // cache for more decoders): the pool must forget it, not hand it out again.
            if (rc == -7) lease->markFreed();
            Log::error("HandleTranscribe: whisper returned " + std::to_string(rc));
            send(makeError(http::status::internal_server_error,
                           "Whisper inference failed", "server_error", ver));
            return;
        }

        int n = whisper_full_n_segments_from_state(state);
        for (int i = 0; i < n; ++i) {
            const char* seg = whisper_full_get_segment_text_from_state(state, i);
            if (!seg) continue;
            if (response_format == "verbose_json") {
                int64_t t0  = whisper_full_get_segment_t0_from_state(state, i);
                int64_t t1  = whisper_full_get_segment_t1_from_state(state, i);
                float   nsp = whisper_full_get_segment_no_speech_prob_from_state(state, i);
                float start_sec, end_sec;
                if (vad_gate) {
                    // t0/t1 are in the GATED (trimmed) timeline — translate
                    // back to the timeline of the audio the client uploaded.
                    start_sec = static_cast<float>(vad_gate->toOriginalSamples(t0)) / 16000.0f;
                    end_sec   = static_cast<float>(vad_gate->toOriginalSamples(t1)) / 16000.0f;
                } else {
                    start_sec = t0 / 100.0f;
                    end_sec   = t1 / 100.0f;
                }
                segments.push_back({start_sec, end_sec, seg, nsp});
            }
            text += seg;
        }
    }

    Log::info("HandleTranscribe: decoded " + std::to_string(pcm.size()) +
            " samples" + (had_speech ? "" : " (no speech detected — inference skipped)") +
            " → " + std::to_string(text.size()) + " chars"
                + " format=" + response_format);

    if (response_format == "text") {
        auto first = text.find_first_not_of(" \t\r\n");
        auto last  = text.find_last_not_of(" \t\r\n");
        std::string trimmed = (first == std::string::npos) ? ""
                            : text.substr(first, last - first + 1);
        http::response<http::string_body> res;
        res.version(ver);
        res.result(http::status::ok);
        res.set(http::field::server, BOOST_BEAST_VERSION_STRING);
        res.set(http::field::content_type, "text/plain; charset=utf-8");
        res.body() = trimmed;
        res.prepare_payload();
        send(res);
        return;
    }

    if (response_format == "json") {
        send(makeJson(http::status::ok, json{{"text", text}}.dump(-1, ' ', false, json::error_handler_t::replace), ver));
        return;
    }

    // verbose_json
    json segs = json::array();
    for (const auto& s : segments) {
        segs.push_back({
            {"start",          s.start},
            {"end",            s.end},
            {"text",           s.text},
            {"no_speech_prob", s.no_speech_prob}
        });
    }

    // Generate id (thread-safe via thread_local RNG)
    static thread_local std::mt19937_64 rng(std::random_device{}());
    std::stringstream ss;
    ss << "transcribe-" << std::hex << std::setw(16) << std::setfill('0') << rng();
    std::string id = ss.str();

    // Format timestamp (thread-safe via gmtime_r)
    std::time_t now = std::time(nullptr);
    struct tm tm_buf{};
    gmtime_r(&now, &tm_buf);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_buf);


    json vj = {
        {"id",         id},
        {"created_at",  std::string(buf)},
        {"task",       task},
        {"language",   language},
        {"duration",   segments.empty() ? 0.0f : segments.back().end},
        {"text",       text},
        {"segments",   segs}
    };
    // Whisper can split a UTF-8 character, and language/task are echoed: replace, never throw.
    send(makeJson(http::status::ok, vj.dump(-1, ' ', false, json::error_handler_t::replace), ver));
}