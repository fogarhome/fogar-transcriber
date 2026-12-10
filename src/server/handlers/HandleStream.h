#pragma once
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <nlohmann/json.hpp>

#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "log/Log.h"
#include "server/AuthManager.h"
#include "server/ConnectionGuard.h"
#include "server/ServerConfig.h"
#include "server/SessionOptions.h"
#include "server/SocketUtil.h"
#include "whisper/InferenceStats.h"
#include "whisper/ModelCache.h"

/**
 * POST /v1/audio/stream: raw float32 16 kHz mono audio in the body (chunked or with
 * a Content-Length), transcribed WHILE it arrives by the same pipeline as the
 * WebSocket, so that when the body ends only the last chunk is left. The response
 * comes once, at the end: {text, segments, complete, reason?}.
 *
 * Query: language, prompt, endpointing_silence_ms (ends the response at the first
 * pause that long). Same token (Bearer), limits and switch (ENABLE_HTTP_API) as the
 * rest of the HTTP API. No partials: an HTTP client cannot read while it uploads.
 */
namespace HandleStream {

namespace http = boost::beast::http;
using json = nlohmann::json;

constexpr const char* kPath = "/v1/audio/stream";

inline std::string urlDecode(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '+') {
            out += ' ';
        } else if (s[i] == '%' && i + 2 < s.size() && std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
                   std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            out += static_cast<char>(std::stoi(s.substr(i + 1, 2), nullptr, 16));
            i += 2;
        } else {
            out += s[i];
        }
    }
    return out;
}

/// Parses the query into `opts`. Returns "" or an error message (no client text in it).
inline std::string parseQuery(const std::string& target, SessionOptions& opts) {
    opts.partials = false;
    const auto q = target.find('?');
    if (q == std::string::npos) return opts.check();
    std::string query = target.substr(q + 1);
    size_t pos = 0;
    while (pos <= query.size()) {
        size_t amp = query.find('&', pos);
        if (amp == std::string::npos) amp = query.size();
        const std::string pair = query.substr(pos, amp - pos);
        pos = amp + 1;
        if (pair.empty()) continue;
        const auto eq = pair.find('=');
        const std::string key = urlDecode(pair.substr(0, eq));
        const std::string value = eq == std::string::npos ? "" : urlDecode(pair.substr(eq + 1));
        if (key == "language") {
            opts.language = value;
        } else if (key == "prompt") {
            opts.prompt = value;
        } else if (key == "endpointing_silence_ms") {
            if (value.empty() || value.size() > 6 || value.find_first_not_of("0123456789") != std::string::npos) {
                return "'endpointing_silence_ms' must be an integer, 200-10000";
            }
            opts.endpoint_ms = std::stoi(value);
            if (opts.endpoint_ms < SessionOptions::MIN_ENDPOINT_MS) return "'endpointing_silence_ms' must be 200-10000";
        } else {
            return "Unknown query parameter";
        }
    }
    return opts.check();
}

inline http::response<http::string_body> jsonResponse(http::status status, const json& body, unsigned version) {
    http::response<http::string_body> res{status, version};
    res.set(http::field::content_type, "application/json");
    res.keep_alive(false);   // the request body may not have been read to its end
    res.body() = body.dump(-1, ' ', false, json::error_handler_t::replace);
    res.prepare_payload();
    return res;
}

inline http::response<http::string_body> error(http::status status, const std::string& message,
                                               const std::string& code, unsigned version) {
    return jsonResponse(status, {{"error", {{"message", message}, {"code", code}}}}, version);
}

/// Test-only knobs, like StreamingSession::setTimingsForTesting.
struct Timings {
    int max_silence_ms = SessionOptions::MAX_SILENCE_SEC * 1000;
    std::chrono::milliseconds chunk_slot_timeout{10000};
};
inline Timings& timings() {
    static Timings t;
    return t;
}

/**
 * Handles the request whose header `header` has already been read from `stream`
 * (the body has not). `fd` is the socket, for the no-data deadline. Writes the
 * response. Never throws.
 */
template <class Stream, class NativeHandle>
void handle(Stream& stream, boost::beast::flat_buffer& buffer, http::request_parser<http::empty_body>& header,
            const ServerConfig& cfg, const std::shared_ptr<AuthManager>& auth, ConnectionGuard& guard,
            NativeHandle fd) {
    const auto& req = header.get();
    const unsigned ver = req.version();
    auto send = [&](http::response<http::string_body> res) {
        boost::system::error_code ec;
        http::write(stream, res, ec);
    };

    // ── Who, and may they start a session now? ─────────────────────────────
    std::string token;
    const std::string authz(req[http::field::authorization]);
    if (authz.rfind("Bearer ", 0) == 0) token = authz.substr(7);
    if (auth->isAuthEnabled() && !auth->validate(token)) {
        send(error(http::status::unauthorized, "Invalid or missing authorization token", "AUTH_FAILED", ver));
        return;
    }
    const std::string credential = auth->isAuthEnabled() ? std::to_string(std::hash<std::string>{}(token)) : "";
    if (!guard.authenticate(credential)) {
        send(error(http::status::too_many_requests, "Too many sessions for this credential", "TOO_MANY_SESSIONS", ver));
        return;
    }
    if (InferenceStats::instance().queuedAudioSeconds() >= cfg.max_queued_audio_sec) {
        InferenceStats::instance().addRejected("queue_full");
        auto res = error(http::status::service_unavailable, "The server is busy, try again later", "QUEUE_FULL", ver);
        res.set(http::field::retry_after, "5");
        send(std::move(res));
        return;
    }
    if (std::string(req[http::field::content_type]).rfind("audio/pcm", 0) != 0) {
        send(error(http::status::unsupported_media_type,
                   "Content-Type must be audio/pcm (float32 little-endian, 16 kHz, mono)", "UNSUPPORTED_MEDIA", ver));
        return;
    }
    SessionOptions opts;
    if (const std::string err = parseQuery(std::string(req.target()), opts); !err.empty()) {
        send(error(http::status::bad_request, err, "INVALID_CONFIG", ver));
        return;
    }

    // ── The pipeline, fed while the body arrives ───────────────────────────
    std::mutex m;
    std::condition_variable cv;
    std::optional<TranscriptionPipeline::Final> final;
    json segments = json::array();
    TranscriptionPipeline::Callbacks cb;
    cb.onSegment = [&](int utterance, int, const std::string& text, int64_t start_ms, int64_t end_ms) {
        if (utterance != 1) return;   // audio after an endpoint belongs to nobody
        std::lock_guard<std::mutex> l(m);
        segments.push_back({{"start_ms", start_ms}, {"end_ms", end_ms}, {"text", text}});
    };
    std::atomic<bool> reading{true};
    cb.onFinal = [&](const TranscriptionPipeline::Final& f) {
        {
            std::lock_guard<std::mutex> l(m);
            if (final) return;   // only the first utterance is answered
            final = f;
        }
        // Ended by endpointing or the safety net while the client still sends: wake the
        // body read so the answer goes out now, not when the body ends.
        if (reading) stopSocketReads(fd);
        cv.notify_all();
    };

    std::optional<ModelCache::Guard> model;
    std::unique_ptr<TranscriptionPipeline> pipeline;
    try {
        model.emplace(cfg.model_path);
        pipeline = makePipeline(cfg, model->ctx(), opts, cb, timings().max_silence_ms, timings().chunk_slot_timeout);
    } catch (const std::exception& e) {
        Log::error(std::string("HandleStream: start failed: ") + e.what());
        send(error(http::status::internal_server_error, "Configuration failed", "CONFIG_ERROR", ver));
        return;
    }

    // No-data deadline: SO_RCVTIMEO does not work with Asio's synchronous reads (#68).
    std::atomic<std::chrono::steady_clock::time_point> last_data{std::chrono::steady_clock::now()};
    std::atomic<bool> timed_out{false};
    std::thread watchdog([&] {
        while (reading) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (cfg.session_timeout_sec > 0 &&
                std::chrono::steady_clock::now() - last_data.load() > std::chrono::seconds(cfg.session_timeout_sec)) {
                timed_out = true;
                forceSocketShutdown(fd);
                return;
            }
        }
    });

    // Beast checks body_limit against a Content-Length only while parsing the header.
    if (auto len = header.content_length(); len && *len > cfg.max_upload_bytes) {
        reading = false;
        watchdog.join();
        send(error(http::status::payload_too_large, "Request body too large", "TOO_LARGE", ver));
        return;
    }
    http::request_parser<http::buffer_body> body(std::move(header));
    body.body_limit(cfg.max_upload_bytes);
    std::vector<char> raw(64 * 1024);
    std::vector<char> carry;   // bytes of a float split between reads
    std::vector<float> pcm;
    int64_t samples = 0;
    const int64_t max_samples = static_cast<int64_t>(cfg.max_audio_duration_sec) * 16000;
    std::optional<http::response<http::string_body>> failure;
    bool ended_early = false;

    while (!body.is_done()) {
        body.get().body().data = raw.data();
        body.get().body().size = raw.size();
        boost::system::error_code ec;
        http::read(stream, buffer, body, ec);
        if (ec == http::error::need_buffer) ec = {};
        if (ec == http::error::body_limit) {
            failure = error(http::status::payload_too_large, "Request body too large", "TOO_LARGE", ver);
            break;
        }
        if (ec) break;   // the client left, or the no-data deadline shut the socket
        last_data = std::chrono::steady_clock::now();

        const size_t n = raw.size() - body.get().body().size;
        carry.insert(carry.end(), raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(n));
        const size_t whole = carry.size() / sizeof(float);
        if (whole == 0) continue;
        pcm.resize(whole);
        std::memcpy(pcm.data(), carry.data(), whole * sizeof(float));
        carry.erase(carry.begin(), carry.begin() + static_cast<std::ptrdiff_t>(whole * sizeof(float)));

        samples += static_cast<int64_t>(whole);
        InferenceStats::instance().addReceived(whole);
        if (samples > max_samples) {
            failure = error(http::status::payload_too_large, "Audio longer than the maximum duration", "TOO_LONG", ver);
            break;
        }
        // Back-pressure is TCP: while this request's queue is long, stop reading for a bit.
        while (pipeline->queuedAudioSeconds() >= 20.0 && !timed_out) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            last_data = std::chrono::steady_clock::now();
        }
        if (InferenceStats::instance().queuedAudioSeconds() >= cfg.max_queued_audio_sec) {
            if (pipeline->markAudioLost("queue_full")) InferenceStats::instance().addRejected("queue_full_audio");
            continue;
        }
        pipeline->feed(pcm.data(), pcm.size());

        std::lock_guard<std::mutex> l(m);
        if (final) break;   // endpointing or the silence safety net ended it already
    }
    reading = false;
    watchdog.join();
    {
        std::lock_guard<std::mutex> l(m);
        ended_early = final.has_value();
    }

    if (timed_out) {
        Log::warn("HandleStream: no data within the session timeout, closing");
        return;   // the socket is already shut: nothing can be written
    }
    if (failure) {
        send(std::move(*failure));
        return;
    }
    if (!body.is_done() && !ended_early) {
        Log::info("HandleStream: client left before the end of the body");
        return;
    }
    if (!ended_early) pipeline->commit();

    std::unique_lock<std::mutex> l(m);
    // The pipeline always ends an utterance (its GPU waits are bounded): this is a backstop.
    if (!cv.wait_for(l, std::chrono::minutes(5), [&] { return final.has_value(); })) {
        l.unlock();
        send(error(http::status::internal_server_error, "Transcription did not finish", "TIMEOUT", ver));
        return;
    }
    json out = {{"text", final->text}, {"segments", segments}, {"complete", final->complete}};
    if (!final->reason.empty()) out["reason"] = final->reason;
    const size_t len = final->text.size();
    l.unlock();
    pipeline.reset();   // before the model reference goes
    Log::info("HandleStream: final (len=" + std::to_string(len) + ")");
    send(jsonResponse(http::status::ok, out, ver));
}

}  // namespace HandleStream
