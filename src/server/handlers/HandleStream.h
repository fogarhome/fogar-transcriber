#pragma once
#include <boost/asio/ssl.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <nlohmann/json.hpp>
#include <poll.h>

#include <sys/socket.h>

#include <algorithm>
#include <cerrno>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "log/Log.h"
#include "server/AuthManager.h"
#include "server/ConnectionGuard.h"
#include "server/HandshakeWatchdog.h"
#include "server/ServerConfig.h"
#include "server/SessionOptions.h"
#include "server/SocketUtil.h"
#include "whisper/InferenceStats.h"
#include "whisper/ModelCache.h"

/**
 * POST /v1/audio/stream: raw float32 16 kHz mono audio in the body (chunked or with
 * a Content-Length), transcribed WHILE it arrives by the same pipeline as the
 * WebSocket, so that when the body ends only the last chunk is left. The response
 * comes once, at the end: {text, raw_text, edits?, segments, complete, reason?}.
 *
 * Query: language, prompt, text_mode (clean | literal), endpointing_silence_ms (ends the
 * response at the first pause that long). Same token (Bearer), limits and switch (ENABLE_HTTP_API) as the
 * rest of the HTTP API. No partials: an HTTP client cannot read while it uploads.
 */
namespace HandleStream {

namespace http = boost::beast::http;
using json = nlohmann::json;

constexpr const char* kPath = "/v1/audio/stream";
constexpr double kHighWaterSec = 20.0;                  // this request's queue: stop reading above it
constexpr auto kLingerAfterReply = std::chrono::seconds(2);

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
    const std::string query = target.substr(q + 1);
    std::set<std::string> seen;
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
        if (!seen.insert(key).second) return "Repeated query parameter";
        if (key == "language") {
            opts.language = value;
        } else if (key == "prompt") {
            if (value.find('\0') != std::string::npos) return "'prompt' must not contain NUL";
            opts.prompt = value;
        } else if (key == "text_mode") {
            opts.text_mode = value;   // checked by opts.check()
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

/// audio/pcm with, if given, rate=16000, encoding=float32 and channels=1.
inline bool isAcceptedContentType(std::string ct) {
    std::transform(ct.begin(), ct.end(), ct.begin(), [](unsigned char c) { return std::tolower(c); });
    ct.erase(std::remove(ct.begin(), ct.end(), ' '), ct.end());
    const auto semi = ct.find(';');
    if (ct.substr(0, semi) != "audio/pcm") return false;
    for (size_t pos = semi; pos != std::string::npos && pos < ct.size();) {
        const size_t next = ct.find(';', pos + 1);
        const std::string param = ct.substr(pos + 1, next == std::string::npos ? std::string::npos : next - pos - 1);
        pos = next;
        if (param.empty()) continue;
        const auto eq = param.find('=');
        const std::string k = param.substr(0, eq), v = eq == std::string::npos ? "" : param.substr(eq + 1);
        if ((k == "rate" && v != "16000") || (k == "encoding" && v != "float32" && v != "f32le") ||
            (k == "channels" && v != "1")) {
            return false;
        }
    }
    return true;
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

// Bytes already decrypted inside a TLS stream: poll() on the socket cannot see them.
template <class Stream>
size_t pendingInStream(Stream&) { return 0; }
template <class Next>
size_t pendingInStream(boost::asio::ssl::stream<Next>& s) {
    return static_cast<size_t>(SSL_pending(s.native_handle()));
}

/// Waits until the socket has data, `stop()` holds or `wait` passes. True if readable.
template <class NativeHandle, class Stop>
bool waitReadable(NativeHandle fd, std::chrono::milliseconds wait, Stop stop) {
    const auto end = std::chrono::steady_clock::now() + wait;
    while (!stop()) {
        pollfd p{fd, POLLIN, 0};
        if (::poll(&p, 1, 100) > 0) return true;
        if (std::chrono::steady_clock::now() >= end) return false;
    }
    return false;
}

/// Writes the response, then closes gracefully: FIN, and a short drain of whatever the
/// client still sends, so the kernel does not answer it with a reset that would make
/// the client lose the response (it may still be uploading).
template <class Stream, class NativeHandle>
void replyAndClose(Stream& stream, NativeHandle fd, http::response<http::string_body> res, int write_timeout_sec) {
    boost::system::error_code ec;
    try {
        // A client that does not read must not hold the session (SO_SNDTIMEO does not work with Asio).
        HandshakeWatchdog write_deadline(fd, responseWriteTimeoutSec(write_timeout_sec, res.body().size()));
        http::write(stream, res, ec);
    } catch (const std::exception&) {   // no thread for the deadline: do not write without one
        return;
    }
    if (ec) return;
    ::shutdown(fd, SHUT_WR);
    // Raw, non-blocking reads that discard: a TLS read could block forever on half a
    // record, and nothing read now matters. Bounded by kLingerAfterReply in total.
    char scratch[16 * 1024];
    const auto end = std::chrono::steady_clock::now() + kLingerAfterReply;
    while (std::chrono::steady_clock::now() < end) {
        if (!waitReadable(fd, std::chrono::milliseconds(100), [] { return false; })) continue;
        const auto n = ::recv(fd, scratch, sizeof scratch, MSG_DONTWAIT);
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) return;
    }
}

/**
 * Handles the request whose header `header` has already been read from `stream`
 * (the body has not). `fd` is the socket. Writes the response. Never throws.
 */
template <class Stream, class NativeHandle>
void handle(Stream& stream, boost::beast::flat_buffer& buffer, http::request_parser<http::empty_body>& header,
            const ServerConfig& cfg, const std::shared_ptr<AuthManager>& auth, ConnectionGuard& guard,
            NativeHandle fd) {
    const auto& req = header.get();
    const unsigned ver = req.version();
    auto reply = [&](http::response<http::string_body> res) {
        replyAndClose(stream, fd, std::move(res), cfg.handshake_timeout_sec);
    };

    // ── Who, may they start a session now, and is the request well formed? ─
    const std::string token = AuthManager::bearerToken(std::string(req[http::field::authorization]));
    if (auth->isAuthEnabled() && !auth->validate(token)) {
        reply(error(http::status::unauthorized, "Invalid or missing authorization token", "AUTH_FAILED", ver));
        return;
    }
    if (!isAcceptedContentType(std::string(req[http::field::content_type]))) {
        reply(error(http::status::unsupported_media_type,
                    "Content-Type must be audio/pcm (float32 little-endian, 16 kHz, mono)", "UNSUPPORTED_MEDIA", ver));
        return;
    }
    SessionOptions opts;
    if (const std::string err = parseQuery(std::string(req.target()), opts); !err.empty()) {
        reply(error(http::status::bad_request, err, "INVALID_CONFIG", ver));
        return;
    }
    const int64_t max_samples = static_cast<int64_t>(cfg.max_audio_duration_sec) * 16000;
    if (auto len = header.content_length(); len && *len > cfg.max_upload_bytes) {
        reply(error(http::status::payload_too_large, "Request body too large", "TOO_LARGE", ver));
        return;
    } else if (len && static_cast<int64_t>(*len / sizeof(float)) > max_samples) {
        reply(error(http::status::payload_too_large, "Audio longer than the maximum duration", "TOO_LONG", ver));
        return;
    }
    const std::string credential = auth->isAuthEnabled() ? std::to_string(std::hash<std::string>{}(token)) : "";
    if (!guard.authenticate(credential)) {
        reply(error(http::status::too_many_requests, "Too many sessions for this credential", "TOO_MANY_SESSIONS", ver));
        return;
    }
    if (InferenceStats::instance().queuedAudioSeconds() >= cfg.max_queued_audio_sec) {
        InferenceStats::instance().addRejected("queue_full");
        auto res = error(http::status::service_unavailable, "The server is busy, try again later", "QUEUE_FULL", ver);
        res.set(http::field::retry_after, "5");
        reply(std::move(res));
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
    cb.onFinal = [&](const TranscriptionPipeline::Final& f) {
        {
            std::lock_guard<std::mutex> l(m);
            if (final) return;   // only the first utterance is answered
            final = f;
        }
        cv.notify_all();
    };
    auto finished = [&] { std::lock_guard<std::mutex> l(m); return final.has_value(); };

    std::optional<ModelCache::Guard> model;
    std::unique_ptr<TranscriptionPipeline> pipeline;
    try {
        model.emplace(cfg.model_path);
        pipeline = makePipeline(cfg, model->ctx(), opts, cb, timings().max_silence_ms, timings().chunk_slot_timeout);
    } catch (const std::exception& e) {
        Log::error(std::string("HandleStream: start failed: ") + e.what());
        reply(error(http::status::internal_server_error, "Configuration failed", "CONFIG_ERROR", ver));
        return;
    }

    if (boost::beast::iequals(req[http::field::expect], "100-continue")) {
        boost::system::error_code ec;
        boost::asio::write(stream, boost::asio::buffer(std::string("HTTP/1.1 100 Continue\r\n\r\n")), ec);
    }

    // Deadlines: no data for session_timeout_sec, and a total cap so a client cannot hold
    // a session (and the model) for hours by trickling bytes. SO_RCVTIMEO does not work
    // with Asio's synchronous reads (#68), so a watchdog shuts the socket instead.
    const auto started = std::chrono::steady_clock::now();
    const auto total_cap = std::chrono::seconds(2 * static_cast<int64_t>(cfg.max_audio_duration_sec) + 30);
    std::atomic<std::chrono::steady_clock::time_point> last_data{started};
    std::atomic<bool> reading{true};
    std::atomic<bool> timed_out{false};
    std::thread watchdog([&] {
        while (reading) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const auto now = std::chrono::steady_clock::now();
            const bool idle = cfg.session_timeout_sec > 0 &&
                              now - last_data.load() > std::chrono::seconds(cfg.session_timeout_sec);
            if (reading && (idle || now - started > total_cap)) {
                timed_out = true;
                forceSocketShutdown(fd);
                return;
            }
        }
    });
    // Joined on every path, exceptions included: a joinable std::thread would terminate.
    struct StopWatchdog {
        std::atomic<bool>& reading;
        std::thread& t;
        ~StopWatchdog() { reading = false; if (t.joinable()) t.join(); }
    } stop_watchdog{reading, watchdog};

    std::optional<http::response<http::string_body>> failure;
    try {
        http::request_parser<http::buffer_body> body(std::move(header));
        body.body_limit(cfg.max_upload_bytes);
        std::vector<char> raw(64 * 1024);
        std::vector<char> carry;   // bytes of a float split between reads
        std::vector<float> pcm;
        int64_t samples = 0;

        // Non-blocking reads: an endpoint may end the request while the client sends
        // nothing (it waits for the answer), and a blocked read could not notice.
        boost::system::error_code nb_ec;
        boost::beast::get_lowest_layer(stream).non_blocking(true, nb_ec);
        struct Blocking {
            Stream& s;
            ~Blocking() { boost::system::error_code e; boost::beast::get_lowest_layer(s).non_blocking(false, e); }
        } restore_blocking{stream};

        while (!body.is_done() && !finished()) {
            body.get().body().data = raw.data();
            body.get().body().size = raw.size();
            boost::system::error_code ec;
            http::read_some(stream, buffer, body, ec);   // whatever arrived, not a full buffer
            if (ec == boost::asio::error::would_block) {
                if (pendingInStream(stream) == 0 &&
                    !waitReadable(fd, std::chrono::hours(24), [&] { return finished() || timed_out.load(); })) {
                    break;
                }
                continue;
            }
            if (ec == http::error::need_buffer) ec = {};
            if (ec == http::error::body_limit) {
                failure = error(http::status::payload_too_large, "Request body too large", "TOO_LARGE", ver);
                break;
            }
            if (ec) break;   // the client left, or a deadline shut the socket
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
            // Back-pressure is TCP: while this request's queue is long, stop reading for a
            // bit. The total cap still applies.
            while (pipeline->queuedAudioSeconds() >= kHighWaterSec && !timed_out) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                last_data = std::chrono::steady_clock::now();
            }
            if (InferenceStats::instance().queuedAudioSeconds() >= cfg.max_queued_audio_sec) {
                if (pipeline->markAudioLost("queue_full")) InferenceStats::instance().addRejected("queue_full_audio");
                continue;
            }
            pipeline->feed(pcm.data(), pcm.size());
        }

        reading = false;
        if (watchdog.joinable()) watchdog.join();   // before timed_out is read: no late shutdown
        boost::beast::get_lowest_layer(stream).non_blocking(false, nb_ec);   // replies are blocking writes
        if (timed_out) {
            Log::warn("HandleStream: deadline reached (no data or total duration), closing");
            return;   // the socket is already shut: nothing can be written
        }
        if (failure) {
            pipeline.reset();
            reply(std::move(*failure));
            return;
        }
        const bool ended_early = finished();
        if (!body.is_done() && !ended_early) {
            Log::info("HandleStream: client left before the end of the body");
            return;
        }
        // 1-3 bytes left over are not a whole sample: audio was lost, the answer says so.
        if (!ended_early && !carry.empty() && pipeline->markAudioLost("invalid_audio")) {
            InferenceStats::instance().addRejected("invalid_audio");
        }
        if (!ended_early) pipeline->commit();
    } catch (const std::exception& e) {
        Log::error(std::string("HandleStream: ") + e.what());
        reading = false;
        pipeline.reset();
        reply(error(http::status::internal_server_error, "Transcription failed", "SERVER_ERROR", ver));
        return;
    }

    std::unique_lock<std::mutex> l(m);
    // The pipeline always ends an utterance (its GPU waits are bounded): this is a backstop.
    if (!cv.wait_for(l, std::chrono::minutes(5), [&] { return final.has_value(); })) {
        l.unlock();
        pipeline.reset();
        reply(error(http::status::internal_server_error, "Transcription did not finish", "TIMEOUT", ver));
        return;
    }
    json out = {{"text", final->text}, {"raw_text", final->raw_text}, {"segments", segments},
                {"complete", final->complete}};
    if (!final->reason.empty()) out["reason"] = final->reason;
    if (!final->edits.empty()) {
        json edits = json::array();
        for (const auto& kind : final->edits) edits.push_back({{"kind", kind}});   // kinds only
        out["edits"] = std::move(edits);
    }
    if (!final->uncertain.empty()) out["uncertain"] = uncertainJson(final->uncertain);
    const size_t len = final->text.size();
    l.unlock();
    pipeline.reset();   // before the model reference goes
    Log::info("HandleStream: final (len=" + std::to_string(len) + ")");
    reply(jsonResponse(http::status::ok, out, ver));
}

}  // namespace HandleStream
