#include "HandleReady.h"
#include "server/ServerConfig.h"
#include "whisper/InferenceStats.h"
#include <boost/beast/version.hpp>

namespace http = boost::beast::http;

void HandleReady::handle(const http::request<http::string_body>& req,
                         SendFn send,
                         const ServerConfig& cfg,
                         const std::shared_ptr<AuthManager>&) {
    // Busy only when a new session would be refused (QUEUE_FULL): the global queue of audio
    // waiting for the GPU is at MAX_QUEUED_AUDIO_SEC. Taken inference slots alone are not busy.
    const bool busy = InferenceStats::instance().queueFull(cfg.max_queued_audio_sec);
    http::response<http::string_body> res;
    res.version(req.version());
    res.result(busy ? http::status::service_unavailable : http::status::ok);
    res.set(http::field::server, BOOST_BEAST_VERSION_STRING);
    res.set(http::field::content_type, "application/json");
    res.body() = busy ? "{\"status\": \"busy\"}" : "{\"status\": \"ready\"}";
    res.prepare_payload();
    send(std::move(res));
}