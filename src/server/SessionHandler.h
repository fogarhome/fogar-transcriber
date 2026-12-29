#pragma once
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/ssl.hpp>
#include <memory>
#include <optional>
#include <string>
#include "server/HttpRouter.h"

class ConnectionLimiter;
class UsageStore;

namespace SessionHandler {
    // Request body cap when POST /v1/audio/transcriptions is off: no other route takes a body.
    constexpr size_t kMaxBodyWithoutHttpApi = 8 * 1024;
    // POST /v1/vocabulary/candidates: two 2 KB texts and 10 rules, JSON-escaped
    // (\uXXXX can triple non-ASCII text).
    constexpr size_t kMaxBodyWithVocabularyApi = 24 * 1024;

    // Reads one HTTP request from `socket` and either dispatches it to a
    // matching route in `router` (health/ready/metrics/transcribe — all
    // synchronous) or, if it's a WebSocket upgrade, hands the connection
    // off to a long-lived StreamingSession. `router` is built once by the
    // caller and shared read-only across connections. Catches and logs all
    // exceptions; never throws.
    void handleSession(boost::asio::ip::tcp::socket socket,
                       const std::shared_ptr<ConnectionLimiter>& limiter,
                       const std::string& client_ip,
                       const ServerConfig& config,
                       const std::shared_ptr<AuthManager>& auth_manager,
                       std::shared_ptr<boost::asio::ssl::context> ssl_ctx,
                       const HttpRouter& router,
                       const std::shared_ptr<UsageStore>& usage_store = nullptr);

    // The IP of an accepted socket's peer, or nothing (and the socket closed) if the
    // peer is already gone: a client may reset the connection before it is served.
    // Never throws.
    std::optional<std::string> peerAddress(boost::asio::ip::tcp::socket& socket);
}
