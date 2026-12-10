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
#include "server/SessionTracker.h"
#include "server/ServerConfig.h"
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
    /// The silence safety net: an utterance with speech and then this long without
    /// any closes on its own (reason "silence_timeout"), keeping what was said.
    static constexpr int MAX_SILENCE_SEC = 60;

    StreamingSession(StreamType&& ws, const ServerConfig& config, std::shared_ptr<AuthManager> auth_manager)
        : ws_(std::move(ws)), cfg_(config), auth_manager_(std::move(auth_manager)) {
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
        } catch (std::exception const& e) {
            Log::error(std::string("Unexpected exception: ") + e.what(), session_id_);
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

    void handleJsonMessage(const std::string& message) {
        json msg;
        try {
            msg = json::parse(message);
        } catch (json::parse_error& e) {
            if (tooManyErrorsBeforeStart()) return;
            // e.what() echoes the bytes it last read (possibly a token): log only id and position.
            Log::warn("JSON parse error (id=" + std::to_string(e.id) + ", byte=" + std::to_string(e.byte) + ")", session_id_);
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

    // Returns an error message, or "" if the start message is valid. Fills the outputs.
    std::string validateStart(const json& msg, std::string& language, bool& partials,
                              std::string& prompt, int& endpoint_ms) {
        if (msg.contains("language")) {
            if (!msg["language"].is_string()) return "'language' must be a string";
            language = msg["language"];
            if (!isKnownLanguage(language)) return "Unknown 'language'";
        }
        if (msg.contains("partials")) {
            if (!msg["partials"].is_boolean()) return "'partials' must be true or false";
            partials = msg["partials"];
        }
        if (msg.contains("prompt")) {
            if (!msg["prompt"].is_string()) return "'prompt' must be a string";
            prompt = msg["prompt"];
            if (prompt.size() > MAX_PROMPT_BYTES) return "'prompt' is longer than 1000 bytes";
        }
        if (msg.contains("endpointing") && !msg["endpointing"].is_null()) {
            const json& e = msg["endpointing"];
            if (!e.is_object() || !e.contains("silence_ms") || !e["silence_ms"].is_number_integer()) {
                return "'endpointing' must be {\"silence_ms\": integer}";
            }
            const int64_t v = e["silence_ms"];
            if (v < MIN_ENDPOINT_MS || v > MAX_ENDPOINT_MS) return "'endpointing.silence_ms' must be 200-10000";
            endpoint_ms = static_cast<int>(v);
        }
        return "";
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
        if (InferenceStats::instance().queuedAudioSeconds() >= cfg_.max_queued_audio_sec) {
            InferenceStats::instance().addRejected("queue_full");
            Log::warn("Decode queue full, start rejected", session_id_);
            sendError("The server is busy, try again later", "QUEUE_FULL");
            // Close: an idle connection must not keep one of the credential's session slots.
            closeWith(websocket::close_code::try_again_later, "Queue full");
            return;
        }

        std::string language = "es";
        bool partials = true;
        std::string prompt;
        int endpoint_ms = 0;
        if (const std::string err = validateStart(msg, language, partials, prompt, endpoint_ms); !err.empty()) {
            Log::warn("Invalid start message", session_id_);
            sendError(err, "INVALID_CONFIG");
            return;
        }

        try {
            if (cfg_.vad_model_path.empty()) throw std::runtime_error("no VAD model configured (--vad-model)");
            whisper_context* ctx = ModelCache::instance().acquire(cfg_.model_path);
            model_acquired_ = true;

            WhisperChunkDecoder::Params dp;
            dp.language = language;
            dp.n_threads = cfg_.whisper_threads;
            dp.beam_size = cfg_.whisper_beam_size;
            dp.temperature = cfg_.whisper_temperature;
            dp.temperature_inc = cfg_.whisper_temperature_inc;
            dp.no_speech_thold = cfg_.whisper_no_speech_thold;
            dp.logprob_thold = cfg_.whisper_logprob_thold;
            dp.initial_prompt = cfg_.whisper_initial_prompt;
            if (!prompt.empty()) {
                if (!dp.initial_prompt.empty()) dp.initial_prompt += ' ';
                dp.initial_prompt += prompt;
            }

            SpeechSegmenter::Config sc;
            sc.threshold = cfg_.vad_threshold;
            sc.max_chunk_ms = partials ? 10000 : 20000;   // a partial never decodes more than 10 s
            sc.endpoint_silence_ms = endpoint_ms;
            sc.max_silence_ms = max_silence_ms_;

            TranscriptionPipeline::Config pc;
            pc.partials = partials;
            pc.chunk_slot_timeout = chunk_slot_timeout_;

            auto pipeline = std::make_unique<TranscriptionPipeline>(
                std::make_unique<SpeechSegmenter>(
                    std::make_unique<SileroFrameVad>(cfg_.vad_model_path, cfg_.whisper_threads), sc),
                std::make_unique<WhisperChunkDecoder>(ctx, dp), pc, pipelineCallbacks());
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
                  ", partials=" + (partials ? "on" : "off") +
                  ", endpointing_ms=" + std::to_string(endpoint_ms) + ")", session_id_);
        json config = {{"language", language},
                       {"sample_rate", 16000},
                       {"partials", partials},
                       {"beam_size", cfg_.whisper_beam_size},
                       {"endpointing", endpoint_ms > 0 ? json{{"silence_ms", endpoint_ms}} : json(nullptr)}};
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
            // Transcripts are personal data: log only their size.
            Log::info("Final (utterance=" + std::to_string(f.utterance) + ", len=" +
                      std::to_string(f.text.size()) + (f.reason.empty() ? "" : ", reason=" + f.reason) + ")",
                      session_id_);
            json msg = {{"type", "final"}, {"utterance", f.utterance}, {"text", f.text}, {"complete", f.complete}};
            if (!f.reason.empty()) msg["reason"] = f.reason;
            sendMessage(msg);
        };
        cb.onBusy = [this](bool busy) {
            if (busy) sendMessage({{"type", "status"}, {"state", "busy"}, {"reason", "gpu_saturated"}});
            else sendMessage({{"type", "status"}, {"state", "ok"}});
        };
        return cb;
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
        if (size < sizeof(float) || size % sizeof(float) != 0) {
            Log::warn("Binary frame not aligned to float32 (" + std::to_string(size) + " bytes), ignoring", session_id_);
            return;
        }

        // Rate limit: fixed 3-second window, at most 600 KB (~200 KB/s, 3x real time).
        const auto now = std::chrono::steady_clock::now();
        bytes_received_in_window_ += size;
        if (now - rate_limit_start_ >= std::chrono::seconds(3)) {
            if (bytes_received_in_window_ > MAX_BYTES_PER_WINDOW) {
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
        const bool global_full = InferenceStats::instance().queuedAudioSeconds() >= cfg_.max_queued_audio_sec;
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

    // ISO 639-1 code known to Whisper, or "auto". Checked without whisper_lang_id(),
    // which logs unknown codes: client text must not reach the logs.
    static bool isKnownLanguage(const std::string& lang) {
        if (lang == "auto") return true;
        if (lang.size() < 2 || lang.size() > 3) return false;
        for (char c : lang) if (c < 'a' || c > 'z') return false;
        for (int i = 0; i <= whisper_lang_max_id(); ++i) {
            if (lang == whisper_lang_str(i)) return true;
        }
        return false;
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
    static constexpr size_t MAX_BYTES_PER_WINDOW = 200 * 1024 * 3;
    static constexpr size_t MAX_PROMPT_BYTES = 1000;
    static constexpr int MIN_ENDPOINT_MS = 200;
    static constexpr int MAX_ENDPOINT_MS = 10000;
    static constexpr double HIGH_WATER_SEC = 20.0;   // queued audio before dropping
    static constexpr double LOW_WATER_SEC = 10.0;    // queued audio to resume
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
    int max_silence_ms_ = MAX_SILENCE_SEC * 1000;
    std::chrono::milliseconds chunk_slot_timeout_{10000};

    std::thread watchdog_;
    std::atomic<bool> watchdog_running_{false};
    std::mutex watchdog_mutex_;
    std::condition_variable watchdog_cv_;
    const std::chrono::steady_clock::time_point started_at_ = std::chrono::steady_clock::now();
    std::atomic<std::chrono::steady_clock::time_point> last_activity_{std::chrono::steady_clock::now()};
};
