#pragma once
#include <boost/beast/websocket.hpp>
#include <boost/beast/websocket/ssl.hpp>
#include <boost/asio.hpp>
#include <boost/asio/ssl.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <nlohmann/json.hpp>
#include <whisper.h>
#include "whisper/ModelCache.h"
#include "whisper/ChunkDecoder.h"
#include "whisper/SpeechSegmenter.h"
#include "whisper/TranscriptionPipeline.h"
#include "whisper/InferenceStats.h"
#include "data/UsageStore.h"
#include "server/SessionTracker.h"
#include "server/ServerConfig.h"
#include "server/SessionOptions.h"
#include "AuthManager.h"
#include "log/Log.h"
#include "server/SocketUtil.h"

namespace beast = boost::beast;
namespace websocket = beast::websocket;
namespace net = boost::asio;
using tcp = net::ip::tcp;
using json = nlohmann::json;

/**
 * @brief One WebSocket connection speaking protocol v2 (see clients/API_GUIDE.md).
 *
 * start -> ready, then binary audio and any number of utterances, each ended by
 * the client (commit), by endpointing (opt-in) or by the silence safety net.
 * Audio goes into a TranscriptionPipeline: the VAD cuts it at pauses and each
 * chunk is decoded once; segments, partials and finals are written from the
 * pipeline's worker thread. The read loop never waits for inference.
 */
template <class StreamType>
class StreamingSession : public std::enable_shared_from_this<StreamingSession<StreamType>>, public SessionTracker::SessionBase {
public:
    static constexpr int kProtocol = 2;

    StreamingSession(StreamType&& ws, const ServerConfig& config, std::shared_ptr<AuthManager> auth_manager,
                     std::shared_ptr<UsageStore> usage_store = nullptr)
        : ws_(std::move(ws)), cfg_(config), auth_manager_(std::move(auth_manager)),
          usage_store_(std::move(usage_store)) {
        session_id_ = generateSessionId();
        Log::info("Session created", session_id_);
        SessionTracker::instance().add(this);
    }

    ~StreamingSession() override {
        stopWatchdog();
        SessionTracker::instance().remove(this);
        releasePipeline();
    }

    /// Called once a start passes the token check, with a key for the credential
    /// ("" when auth is off). False = no session slot left for it. Set before run().
    void setOnAuthenticated(std::function<bool(const std::string&)> f) { on_authenticated_ = std::move(f); }

    /// Test-only: shorter safety net and GPU wait than in production.
    void setTimingsForTesting(int max_silence_ms, std::chrono::milliseconds chunk_slot_timeout) {
        max_silence_ms_ = max_silence_ms;
        chunk_slot_timeout_ = chunk_slot_timeout;
    }

    void shutdown() override {
        // From the signal handler's thread. cancel() alone does not interrupt a
        // synchronous read (jota-transcriber#68): force-shut the native socket too.
        boost::system::error_code ec;
        beast::get_lowest_layer(ws_).cancel(ec);
        forceSocketShutdown(beast::get_lowest_layer(ws_).native_handle());
    }

    template <class Req>
    void run(const Req& req) {
        try {
            // Beast rejects larger messages while reading, before buffering them.
            ws_.read_message_max(MAX_MESSAGE_BYTES);
            ws_.accept(req);
            Log::info("WebSocket handshake accepted", session_id_);

            watchdog_running_ = true;
            watchdog_ = std::thread([this] { watchdogLoop(); });

            while (true) {
                beast::flat_buffer buffer;
                ws_.read(buffer);
                last_activity_ = std::chrono::steady_clock::now();
                if (ws_.got_text()) {
                    handleJsonMessage(std::string(net::buffers_begin(buffer.data()), net::buffers_end(buffer.data())));
                } else {
                    handleBinaryMessage(buffer);
                }
            }
        } catch (beast::system_error const& se) {
            if (se.code() == websocket::error::closed) {
                Log::info("Session closed by client", session_id_);
            } else {
                Log::info("Session ended [" + std::to_string(se.code().value()) + "]: " + se.code().message(), session_id_);
            }
        } catch (std::exception const&) {
            // Fixed text: an unexpected exception's message may carry the client's bytes.
            Log::error("Unexpected exception, session closed", session_id_);
        }
        stopWatchdog();
        releasePipeline();
    }

private:
    // ── Messages ────────────────────────────────────────────────────────────

    // Every write has a deadline enforced by the watchdog: SO_SNDTIMEO does not work with
    // Asio's synchronous writes (it retries on EWOULDBLOCK), the same as reads (#68).
    void sendMessage(const json& msg) {
        // Whisper can split a UTF-8 character between segments: replace, never throw.
        const std::string str = msg.dump(-1, ' ', false, json::error_handler_t::replace);
        std::lock_guard<std::mutex> lock(write_mutex_);
        if (write_failed_) return;
        try {
            io_deadline_ = std::chrono::steady_clock::now() + WRITE_TIMEOUT;
            ws_.text(true);
            ws_.write(net::buffer(str));
            io_deadline_ = NO_DEADLINE;
        } catch (std::exception&) {
            // A client that cannot take our messages is gone: end the session.
            io_deadline_ = NO_DEADLINE;
            write_failed_ = true;
            Log::warn("Failed to send a message, closing the session", session_id_);
            forceSocketShutdown(beast::get_lowest_layer(ws_).native_handle());
        }
    }

    void sendError(const std::string& message, const std::string& code) {
        sendMessage({{"type", "error"}, {"message", message}, {"code", code}});
    }

    // A graceful close waits for the peer's close frame: bounded by the watchdog too.
    void closeWith(websocket::close_code code, const std::string& reason) {
        std::lock_guard<std::mutex> lock(write_mutex_);
        if (write_failed_) return;
        io_deadline_ = std::chrono::steady_clock::now() + CLOSE_TIMEOUT;
        boost::system::error_code ec;
        ws_.close(websocket::close_reason(code, reason), ec);
        io_deadline_ = NO_DEADLINE;
        write_failed_ = true;   // nothing else goes out after a close
    }

    // Malformed traffic before start: a few errors are fine, a flood is not.
    bool tooManyErrorsBeforeStart() {
        if (pipeline_ || ++errors_before_start_ < MAX_ERRORS_BEFORE_START) return false;
        Log::warn("Too many invalid messages before start, closing", session_id_);
        closeWith(websocket::close_code::policy_error, "Too many invalid messages");
        return true;
    }

    // Deeper or wider than any valid message ("start" nests 3 levels and holds about a
    // thousand values). Checked before parsing: 1 MB of "[[[[..." or "[{},{},..." would
    // otherwise build hundreds of thousands of values, without a token.
    static constexpr int MAX_JSON_DEPTH = 16;
    static constexpr int MAX_JSON_VALUES = 4096;
    static bool tooDeep(const std::string& message) {
        int depth = 0, values = 0;
        bool in_string = false, escaped = false;
        for (char c : message) {
            if (in_string) {
                if (escaped) escaped = false;
                else if (c == '\\') escaped = true;
                else if (c == '"') in_string = false;
            } else if (c == '"') {
                in_string = true;
            } else if (c == '[' || c == '{') {
                if (++depth > MAX_JSON_DEPTH || ++values > MAX_JSON_VALUES) return true;
            } else if (c == ',') {
                if (++values > MAX_JSON_VALUES) return true;
            } else if (c == ']' || c == '}') {
                --depth;
            }
        }
        return false;
    }

    void handleJsonMessage(const std::string& message) {
        json msg;
        try {
            if (tooDeep(message)) throw json::parse_error::create(101, 0, "nesting too deep", nullptr);
            msg = json::parse(message);
        } catch (json::exception& e) {   // parse_error, and out_of_range for a number too large
            if (tooManyErrorsBeforeStart()) return;
            // e.what() echoes the client's bytes (possibly a token): log only the error id.
            Log::warn("JSON parse error (id=" + std::to_string(e.id) + ")", session_id_);
            sendError("Invalid JSON", "PARSE_ERROR");
            return;
        }
        if (!msg.is_object() || !msg.contains("type") || !msg["type"].is_string()) {
            if (tooManyErrorsBeforeStart()) return;
            Log::warn("Received JSON without a string 'type' field", session_id_);
            sendError("Missing 'type' field", "INVALID_MESSAGE");
            return;
        }
        // `type` is client-controlled: it may be echoed back to the client, never logged.
        const std::string type = msg["type"];

        if (type == "start") {
            handleStart(msg);
        } else if (type == "config") {
            // Protocol v1. Explicit, never half-working.
            Log::warn("Protocol v1 client rejected", session_id_);
            sendError("Protocol v1 is no longer supported: send {\"type\":\"start\",\"protocol\":2}", "PROTOCOL_UNSUPPORTED");
            closeWith(websocket::close_code::policy_error, "Protocol unsupported");
        } else if (!pipeline_) {
            if (tooManyErrorsBeforeStart()) return;
            Log::warn("Message received before start", session_id_);
            sendError("Session not started. Send 'start' first.", "NOT_STARTED");
        } else if (type == "commit") {
            // Each commit queues a final: a client that floods commits and never reads
            // them must not grow the queue without bound.
            if (pipeline_->queuedJobs() >= MAX_QUEUED_JOBS) {
                Log::warn("Too many pending utterances, closing", session_id_);
                closeWith(websocket::close_code::policy_error, "Too many pending utterances");
                return;
            }
            pipeline_->commit();
        } else {
            Log::warn("Unknown message type", session_id_);
            sendError("Unknown message type: " + type, "UNKNOWN_TYPE");
        }
    }

    // Returns an error message, or "" if the start message is valid. Fills `opts`.
    static std::string parseStart(const json& msg, SessionOptions& opts) {
        if (msg.contains("language")) {
            if (!msg["language"].is_string()) return "'language' must be a string";
            opts.language = msg["language"];
        }
        if (msg.contains("partials")) {
            if (!msg["partials"].is_boolean()) return "'partials' must be true or false";
            opts.partials = msg["partials"];
        }
        if (msg.contains("prompt")) {
            if (!msg["prompt"].is_string()) return "'prompt' must be a string";
            opts.prompt = msg["prompt"];
        }
        if (msg.contains("text_mode")) {
            if (!msg["text_mode"].is_string()) return "'text_mode' must be \"clean\" or \"literal\"";
            opts.text_mode = msg["text_mode"];
        }
        // Strict on purpose, with or without consent or a store: a malformed subject is a gateway bug.
        if (msg.contains("subject")) {
            if (!msg["subject"].is_string() || !UsageStore::isValidSubject(msg["subject"].get_ref<const std::string&>())) {
                return "'subject' must be 16-128 characters of A-Z a-z 0-9 _ -";
            }
            opts.subject = msg["subject"];
        }
        if (msg.contains("data_consent")) {
            if (!msg["data_consent"].is_boolean()) return "'data_consent' must be true or false";
            opts.data_consent = msg["data_consent"];
        }
        if (msg.contains("endpointing") && !msg["endpointing"].is_null()) {
            const json& e = msg["endpointing"];
            if (!e.is_object() || !e.contains("silence_ms") || !e["silence_ms"].is_number_integer()) {
                return "'endpointing' must be {\"silence_ms\": integer}";
            }
            const int64_t v = e["silence_ms"];
            if (v < SessionOptions::MIN_ENDPOINT_MS || v > SessionOptions::MAX_ENDPOINT_MS) {
                return "'endpointing.silence_ms' must be 200-10000";
            }
            opts.endpoint_ms = static_cast<int>(v);
        }
        // Sizes are checked before copying anything (and again in check()).
        if (msg.contains("vocabulary") && !msg["vocabulary"].is_null()) {
            const json& v = msg["vocabulary"];
            if (!v.is_array()) return "'vocabulary' must be an array of strings";
            if (v.size() > SessionOptions::MAX_VOCABULARY_TERMS) return "'vocabulary' holds more than 100 terms";
            for (const auto& t : v) {
                if (!t.is_string()) return "'vocabulary' must be an array of strings";
                opts.vocabulary.push_back(t.get<std::string>());
            }
        }
        if (msg.contains("replacements") && !msg["replacements"].is_null()) {
            const json& v = msg["replacements"];
            if (!v.is_array()) return "'replacements' must be an array of {id, from, to}";
            if (v.size() > SessionOptions::MAX_REPLACEMENTS) return "'replacements' holds more than 200 rules";
            for (const auto& r : v) {
                if (!r.is_object() || !r.contains("id") || !r["id"].is_string() || !r.contains("from") ||
                    !r["from"].is_string() || !r.contains("to") || !r["to"].is_string()) {
                    return "'replacements' must be an array of {id, from, to}";
                }
                opts.replacements.push_back({r["id"], r["from"], r["to"]});
            }
        }
        return opts.check();
    }

    void handleStart(const json& msg) {
        if (pipeline_) {
            sendError("Session already started", "ALREADY_STARTED");
            return;
        }
        if (!msg.contains("protocol") || !msg["protocol"].is_number_integer() || msg["protocol"] != kProtocol) {
            Log::warn("Unsupported protocol in start", session_id_);
            sendError("Unsupported protocol: this server speaks protocol 2", "PROTOCOL_UNSUPPORTED");
            closeWith(websocket::close_code::policy_error, "Protocol unsupported");
            return;
        }
        if (auth_manager_->isAuthEnabled()) {
            if (!msg.contains("token") || !msg["token"].is_string()) {
                Log::warn("Auth failed: missing or invalid 'token' field", session_id_);
                sendError("Missing or invalid 'token'", "AUTH_REQUIRED");
                closeWith(websocket::close_code::policy_error, "Auth required");
                return;
            }
            // Never log any part of the token.
            if (!auth_manager_->validate(msg["token"].get<std::string>())) {
                Log::warn("Auth failed: token rejected", session_id_);
                sendError("Invalid token", "AUTH_FAILED");
                closeWith(websocket::close_code::policy_error, "Auth failed");
                return;
            }
        }
        // Stops the auth deadline now: loading the model below can take longer than it.
        authenticated_ = true;

        // One key per token, never the token itself (the limiter keeps it in a map).
        const std::string credential = auth_manager_->isAuthEnabled()
            ? std::to_string(std::hash<std::string>{}(msg["token"].get<std::string>()))
            : std::string();
        if (on_authenticated_ && !on_authenticated_(credential)) {
            Log::warn("Session limit reached for this credential", session_id_);
            sendError("Too many sessions for this credential", "TOO_MANY_SESSIONS");
            closeWith(websocket::close_code::try_again_later, "Too many sessions");
            return;
        }
        on_authenticated_ = nullptr;   // the slot is held until the connection closes

        // The GPU is the shared resource: no new sessions while its queue is full.
        if (InferenceStats::instance().queueFull(cfg_.max_queued_audio_sec)) {
            InferenceStats::instance().addRejected("queue_full");
            Log::warn("Decode queue full, start rejected", session_id_);
            sendError("The server is busy, try again later", "QUEUE_FULL");
            // Close: an idle connection must not keep one of the credential's session slots.
            closeWith(websocket::close_code::try_again_later, "Queue full");
            return;
        }

        SessionOptions opts;
        int vocabulary_used = 0;
        if (const std::string err = parseStart(msg, opts); !err.empty()) {
            Log::warn("Invalid start message", session_id_);
            sendError(err, "INVALID_CONFIG");
            return;
        }

        // Records are kept only with consent and a subject and a store: all three, else nothing.
        collect_ = shouldCollect(opts, usage_store_.get());
        if (collect_) {
            subject_ = opts.subject;
            usage_session_start_ms_ = UsageStore::nowMs();
        }

        try {
            if (cfg_.vad_model_path.empty()) throw std::runtime_error("no VAD model configured (--vad-model)");
            ModelCache::instance().acquire(cfg_.model_path);
            model_acquired_ = true;
            // Valid while this session holds the model (released after the pipeline stops).
            WhisperStatePool* pool = ModelCache::instance().statePool();
            if (!pool) throw std::runtime_error("no whisper state pool");
            auto pipeline = makePipeline(cfg_, *pool, opts, pipelineCallbacks(), max_silence_ms_, chunk_slot_timeout_,
                                         &vocabulary_used);
            vocabulary_used_ = vocabulary_used;   // before any audio: the worker reads it at the first final
            {
                std::lock_guard<std::mutex> lock(pipeline_mutex_);
                pipeline_ = std::move(pipeline);
            }
        } catch (std::exception& e) {
            Log::error(std::string("Start failed: ") + e.what(), session_id_);
            releasePipeline();
            sendError("Configuration failed", "CONFIG_ERROR");
            // A server-side failure: retrying on this connection only reloads the models.
            closeWith(websocket::close_code::internal_error, "Configuration failed");
            return;
        }

        // language is client-controlled: not logged (the client gets it back in "ready").
        Log::info("Session ready (beam=" + std::to_string(cfg_.whisper_beam_size) +
                  ", partials=" + (opts.partials ? "on" : "off") +
                  ", endpointing_ms=" + std::to_string(opts.endpoint_ms) +
                  ", text_mode=" + opts.text_mode +   // validated: "clean" or "literal"
                  ", vocabulary=" + std::to_string(vocabulary_used) +
                  ", replacements=" + std::to_string(opts.replacements.size()) +
                  ", data_collection=" + (collect_ ? "on" : "off") + ")", session_id_);
        json config = {{"language", opts.language},
                       {"sample_rate", 16000},
                       {"partials", opts.partials},
                       {"beam_size", cfg_.whisper_beam_size},
                       {"text_mode", opts.text_mode},
                       {"endpointing", opts.endpoint_ms > 0 ? json{{"silence_ms", opts.endpoint_ms}} : json(nullptr)},
                       // Tell the client what was applied: an older server ignores unknown fields.
                       {"vocabulary_used", vocabulary_used},
                       {"replacements_used", opts.replacements.size()},
                       // Whether this session's texts are being stored (never the subject itself).
                       {"data_collection", collect_}};
        sendMessage({{"type", "ready"}, {"protocol", kProtocol}, {"session_id", session_id_}, {"config", config}});
    }

    TranscriptionPipeline::Callbacks pipelineCallbacks() {
        TranscriptionPipeline::Callbacks cb;
        cb.onSegment = [this](int utterance, int index, const std::string& text, int64_t start_ms, int64_t end_ms) {
            sendMessage({{"type", "segment"}, {"utterance", utterance}, {"index", index}, {"text", text},
                         {"start_ms", start_ms}, {"end_ms", end_ms}});
        };
        cb.onPartial = [this](int utterance, const std::string& text) {
            sendMessage({{"type", "partial"}, {"utterance", utterance}, {"text", text}});
        };
        cb.onFinal = [this](const TranscriptionPipeline::Final& f) {
            // Transcripts are personal data: log only sizes and the number of edits.
            Log::info("Final (utterance=" + std::to_string(f.utterance) + ", len=" +
                      std::to_string(f.text.size()) + ", raw_len=" + std::to_string(f.raw_text.size()) +
                      ", edits=" + std::to_string(f.edits.size()) +
                      ", uncertain=" + std::to_string(f.uncertain.size()) +
                      (f.reason.empty() ? "" : ", reason=" + f.reason) + ")",
                      session_id_);
            json msg = {{"type", "final"}, {"utterance", f.utterance}, {"text", f.text},
                        {"raw_text", f.raw_text}, {"complete", f.complete}};
            if (!f.reason.empty()) msg["reason"] = f.reason;
            if (!f.edits.empty()) {
                json edits = json::array();
                for (const auto& kind : f.edits) edits.push_back({{"kind", kind}});   // kinds only: no user text
                msg["edits"] = std::move(edits);
            }
            if (!f.applied_replacements.empty()) msg["applied_replacements"] = f.applied_replacements;
            if (!f.uncertain.empty()) msg["uncertain"] = uncertainJson(f.uncertain);
            sendMessage(msg);
            if (collect_ && !f.raw_text.empty()) storeUsage(f);
        };
        cb.onBusy = [this](bool busy) {
            if (busy) sendMessage({{"type", "status"}, {"state", "busy"}, {"reason", "gpu_saturated"}});
            else sendMessage({{"type", "status"}, {"state", "ok"}});
        };
        return cb;
    }

    /// One text pair into the usage store (consent given: see handleStart). Worker thread. Never
    /// audio, never logged: a full store or an error only moves a counter.
    void storeUsage(const TranscriptionPipeline::Final& f) {
        UsageStore::Record r;
        r.subject = subject_;
        r.timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        r.raw_text = f.raw_text;
        r.text = f.text;
        r.edits = f.edits;
        r.vocabulary_used = vocabulary_used_;
        r.complete = f.complete;
        r.session_start_ms = usage_session_start_ms_;
        switch (usage_store_->append(r)) {
            case UsageStore::AppendResult::Stored: break;
            case UsageStore::AppendResult::Full: InferenceStats::instance().addRejected("usage_store_full"); break;
            case UsageStore::AppendResult::Erased: InferenceStats::instance().addRejected("usage_store_erased"); break;
            case UsageStore::AppendResult::Error:
                InferenceStats::instance().addRejected("usage_store_error");
                Log::warn("Usage record not stored (write error)", session_id_);
                break;
        }
    }

    void handleBinaryMessage(const beast::flat_buffer& buffer) {
        // Messages over MAX_MESSAGE_BYTES never get here: read_message_max() in run().
        const size_t size = buffer.size();
        if (!pipeline_) {
            if (tooManyErrorsBeforeStart()) return;
            Log::warn("Binary frame received before start (" + std::to_string(size) + " bytes)", session_id_);
            sendError("Session not started. Send 'start' first.", "NOT_STARTED");
            return;
        }
        if (size == 0) return;   // nothing sent, nothing lost
        if (size % sizeof(float) != 0) {
            Log::warn("Binary frame not aligned to float32 (" + std::to_string(size) + " bytes), ignoring", session_id_);
            // The final must not look whole; one count per utterance, like the other losses.
            if (pipeline_->markAudioLost("invalid_audio")) InferenceStats::instance().addRejected("invalid_audio");
            return;
        }

        // Rate limit: fixed 3-second window, at most 600 KB (~200 KB/s, 3x real time).
        const auto now = std::chrono::steady_clock::now();
        bytes_received_in_window_ += size;
        if (now - rate_limit_start_ >= std::chrono::seconds(3)) {
            if (bytes_received_in_window_ > cfg_.max_input_bytes_per_window) {
                Log::warn("Rate limit exceeded (" + std::to_string(bytes_received_in_window_) + " bytes)", session_id_);
                closeWith(websocket::close_code::policy_error, "Rate limit exceeded");
                return;
            }
            rate_limit_start_ = now;
            bytes_received_in_window_ = 0;
        }

        std::vector<float> pcm(size / sizeof(float));
        net::buffer_copy(net::buffer(pcm.data(), size), buffer.data());
        InferenceStats::instance().addReceived(pcm.size());

        // Back-pressure: this session's queue, or every session's, is behind the GPU.
        const double queued = pipeline_->queuedAudioSeconds();
        const bool global_full = InferenceStats::instance().queueFull(cfg_.max_queued_audio_sec);
        if (flow_paused_ && queued < LOW_WATER_SEC && !global_full) {
            // Sent with the next frame after the queue drains (the watchdog never writes).
            const size_t dropped = dropped_chunks_;
            dropped_chunks_ = 0;
            flow_paused_ = false;
            Log::info("Decode queue drained (dropped=" + std::to_string(dropped) + ")", session_id_);
            if (dropped % WARNING_INTERVAL_CHUNKS != 0) {
                sendMessage({{"type", "warning"}, {"code", "buffer_full"}, {"dropped_chunks", dropped},
                             {"message", "Decode queue full, dropping incoming audio"}});
            }
            sendMessage({{"type", "flow_control"}, {"action", "resume"}});
        }
        if (queued >= HIGH_WATER_SEC || global_full) {
            const char* why = global_full ? "queue_full" : "buffer_full";
            // One count per utterance that lost audio, not per dropped frame.
            if (pipeline_->markAudioLost(why)) InferenceStats::instance().addRejected(std::string(why) + "_audio");
            const size_t dropped = ++dropped_chunks_;
            if (!flow_paused_) {
                flow_paused_ = true;
                Log::warn("Decode queue full, pausing the client", session_id_);
                sendMessage({{"type", "flow_control"}, {"action", "pause"}});
            }
            if (dropped % WARNING_INTERVAL_CHUNKS == 0) {
                sendMessage({{"type", "warning"}, {"code", "buffer_full"}, {"dropped_chunks", dropped},
                             {"message", "Decode queue full, dropping incoming audio"}});
            }
            return;
        }

        // Per-utterance cap (MAX_SESSION_SEC): a client that never ends an utterance.
        // Counted on this thread only: the utterance number tells when a new one began.
        const int utterance = pipeline_->currentUtterance();
        if (utterance != counted_utterance_) {
            counted_utterance_ = utterance;
            utterance_samples_ = 0;
        }
        utterance_samples_ += pcm.size();
        if (cfg_.max_session_sec > 0 &&
            utterance_samples_ > static_cast<int64_t>(cfg_.max_session_sec) * 16000) {
            Log::warn("Utterance longer than " + std::to_string(cfg_.max_session_sec) + "s, closing", session_id_);
            sendError("Utterance exceeded the maximum duration of " + std::to_string(cfg_.max_session_sec) +
                      " seconds", "UTTERANCE_TOO_LONG");
            closeWith(websocket::close_code::policy_error, "Utterance too long");
            return;
        }

        try {
            pipeline_->feed(pcm.data(), pcm.size());
        } catch (std::exception& e) {
            Log::error(std::string("Audio processing failed: ") + e.what(), session_id_);
            pipeline_->markAudioLost("decode_error");   // that audio is not in the final
            sendError("Audio processing failed", "AUDIO_ERROR");
        }
    }

    // ── Watchdog: deadlines only. It never writes and never takes a lock that a ──
    // ── write holds, so a client that stops reading cannot stall it.            ──

    void watchdogLoop() {
        std::unique_lock<std::mutex> lk(watchdog_mutex_);
        while (watchdog_running_) {
            watchdog_cv_.wait_for(lk, std::chrono::milliseconds(200), [this] { return !watchdog_running_.load(); });
            if (!watchdog_running_) break;
            const auto now = std::chrono::steady_clock::now();

            // A client that goes quiet without closing must not hold the connection
            // forever (jota-transcriber#68); an unauthenticated one gets a short deadline;
            // a write or close that the client never lets finish has its own deadline.
            const char* why = nullptr;
            if (cfg_.session_timeout_sec > 0 &&
                now - last_activity_.load() >= std::chrono::seconds(cfg_.session_timeout_sec)) {
                why = "Idle timeout";
            } else if (cfg_.auth_timeout_sec > 0 && !authenticated_ &&
                       now - started_at_ >= std::chrono::seconds(cfg_.auth_timeout_sec)) {
                why = "No valid start within the auth timeout";
            } else if (now > io_deadline_.load()) {
                why = "Client stopped reading";
            }
            if (why) {
                Log::warn(std::string(why) + ", forcing socket shutdown", session_id_);
                forceSocketShutdown(beast::get_lowest_layer(ws_).native_handle());
                break;
            }
        }
    }

    void stopWatchdog() {
        {
            std::lock_guard<std::mutex> lk(watchdog_mutex_);
            watchdog_running_ = false;
        }
        watchdog_cv_.notify_all();
        if (watchdog_.joinable() && watchdog_.get_id() != std::this_thread::get_id()) watchdog_.join();
    }

    void releasePipeline() {
        std::unique_ptr<TranscriptionPipeline> p;
        {
            std::lock_guard<std::mutex> lock(pipeline_mutex_);
            p = std::move(pipeline_);
        }
        p.reset();   // stops the worker (queued audio discarded) before the model goes
        if (model_acquired_.exchange(false)) {
            ModelCache::instance().release();
            Log::info("Model reference released", session_id_);
        }
    }

    static std::string generateSessionId() {
        const auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        static thread_local std::mt19937 gen(std::random_device{}());
        std::uniform_int_distribution<> dis(1000, 9999);
        std::ostringstream oss;
        oss << "session-" << ts << "-" << dis(gen);
        return oss.str();
    }

    // 1 MB = ~16 s of float32 audio @ 16 kHz, far beyond any legitimate chunk or JSON message.
    static constexpr size_t MAX_MESSAGE_BYTES = 1 * 1024 * 1024;
    // Twice the longest chunk (segmenterConfig: 20 s): one chunk and the next may wait while the worker
    // ends a decode. At 20 s, dictation without pauses lost audio.
    static constexpr double HIGH_WATER_SEC = 40.0;   // queued audio before dropping
    static constexpr double LOW_WATER_SEC = 20.0;    // queued audio to resume
    static constexpr size_t WARNING_INTERVAL_CHUNKS = 10;
    static constexpr size_t MAX_QUEUED_JOBS = 256;          // pending chunks + finals per session
    static constexpr int MAX_ERRORS_BEFORE_START = 20;
    static constexpr std::chrono::seconds WRITE_TIMEOUT{10};
    static constexpr std::chrono::seconds CLOSE_TIMEOUT{2};
    static constexpr std::chrono::steady_clock::time_point NO_DEADLINE = std::chrono::steady_clock::time_point::max();

    StreamType ws_;
    const ServerConfig cfg_;
    std::shared_ptr<AuthManager> auth_manager_;
    std::string session_id_;

    // Usage data: set by handleStart before the pipeline exists, read by the worker thread.
    std::shared_ptr<UsageStore> usage_store_;
    bool collect_ = false;
    std::string subject_;              // personal data: never logged
    int64_t usage_session_start_ms_ = 0;
    int vocabulary_used_ = 0;

    // The read thread writes pipeline_ once (start) and the watchdog reads it: guarded.
    std::mutex pipeline_mutex_;
    std::unique_ptr<TranscriptionPipeline> pipeline_;
    std::atomic<bool> model_acquired_{false};
    std::atomic<bool> authenticated_{false};

    // shortcut: ws_.read() answers pings and closes itself, outside write_mutex_, so the
    // stream can be written from two threads (inherited from v1; matters on TLS). Fix with
    // async I/O on a strand or a single writer queue if TLS sessions show corruption.
    std::mutex write_mutex_;
    bool write_failed_ = false;                    // guarded by write_mutex_
    std::atomic<std::chrono::steady_clock::time_point> io_deadline_{NO_DEADLINE};
    int errors_before_start_ = 0;                  // read thread only
    int counted_utterance_ = 0;                    // read thread only
    size_t bytes_received_in_window_ = 0;
    std::chrono::steady_clock::time_point rate_limit_start_ = std::chrono::steady_clock::now();
    std::atomic<int64_t> utterance_samples_{0};
    std::atomic<bool> flow_paused_{false};
    std::atomic<size_t> dropped_chunks_{0};

    std::function<bool(const std::string&)> on_authenticated_;   // read thread only
    int max_silence_ms_ = SessionOptions::MAX_SILENCE_SEC * 1000;
    std::chrono::milliseconds chunk_slot_timeout_{10000};

    std::thread watchdog_;
    std::atomic<bool> watchdog_running_{false};
    std::mutex watchdog_mutex_;
    std::condition_variable watchdog_cv_;
    const std::chrono::steady_clock::time_point started_at_ = std::chrono::steady_clock::now();
    std::atomic<std::chrono::steady_clock::time_point> last_activity_{std::chrono::steady_clock::now()};
};
