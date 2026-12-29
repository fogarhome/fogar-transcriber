#include "server/SessionHandler.h"
#include <cstdint>
#include <limits>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>
#include "server/StreamingSession.h"
#include "server/ConnectionGuard.h"
#include "server/ConnectionLimiter.h"
#include "server/HandshakeWatchdog.h"
#include "server/AuthManager.h"
#include "server/ServerConfig.h"
#include "server/handlers/HandleStream.h"
#include "log/Log.h"

using tcp = boost::asio::ip::tcp;
namespace websocket = boost::beast::websocket;
namespace ssl = boost::asio::ssl;

namespace SessionHandler {

namespace {

// One request on `stream` (a TCP socket or a TLS stream over it). The header is read
// first, so the body can be read as a stream when the route wants it that way.
template <class Stream>
void serve(Stream& stream, int fd, HandshakeWatchdog& handshake_watchdog, ConnectionGuard& guard,
           const ServerConfig& config, const std::shared_ptr<AuthManager>& auth_manager,
           const HttpRouter& router, const std::shared_ptr<UsageStore>& usage_store) {
    boost::beast::flat_buffer buffer;
    http::request_parser<http::empty_body> header;
    // Each route enforces its own body limit below; Beast's default (1 MiB, checked
    // against Content-Length while parsing the header) would drop larger uploads.
    // A number, not boost::none: with Boost 1.74 (the image's) "none" compares below any
    // Content-Length, 0 included, so every such request failed here.
    header.body_limit(std::numeric_limits<std::uint64_t>::max());
    http::read_header(stream, buffer, header);

    if (websocket::is_upgrade(header.get())) {
        // From here the session's own watchdog takes over (#68, #81).
        handshake_watchdog.disarm();
        websocket::stream<Stream> ws(std::move(stream));
        auto session = std::make_shared<StreamingSession<websocket::stream<Stream>>>(std::move(ws), config, auth_manager, usage_store);
        session->setOnAuthenticated([&guard](const std::string& c) { return guard.authenticate(c); });
        session->run(header.get());
        return;
    }

    const auto& h = header.get();
    const std::string target(h.target());
    const std::string path = target.substr(0, target.find('?'));
    if (config.enable_http_api && h.method() == http::verb::post && path == HandleStream::kPath) {
        // The stream has its own deadlines (no data, total duration) from here.
        handshake_watchdog.disarm();
        // Not released here: the request authenticates and takes a session slot itself.
        HandleStream::handle(stream, buffer, header, config, auth_manager, guard, fd);
        return;
    }

    // Every other route takes a small body, read whole. Only the opt-in OpenAI-style
    // endpoint takes an upload; otherwise no unauthenticated client makes us buffer 25 MB.
    const size_t limit = config.enable_http_api         ? config.max_upload_bytes
                         : config.enable_vocabulary_api ? kMaxBodyWithVocabularyApi
                                                        : kMaxBodyWithoutHttpApi;
    // Beast checks body_limit against a Content-Length only while parsing the header,
    // which used a parser without this limit: check it here, before reading the body.
    if (auto len = header.content_length(); len && *len > limit) {
        Log::warn("Request body over the limit, closing");
        return;
    }
    http::request_parser<http::string_body> parser(std::move(header));
    parser.body_limit(limit);
    http::read(stream, buffer, parser);
    auto req = parser.release();
    // The whole request is in hand: the handler's own work is not a client trickling
    // bytes, so the deadline ends here and not before the body (#81).
    handshake_watchdog.disarm();
    // Only now is it a plain HTTP request and not a pending connection: until the body
    // is in, it counts against the pre-auth limits like any unauthenticated client.
    guard.releasePreauth();

    // The response gets a deadline of its own: a client that does not read must not hold
    // this thread and its connection slot (SO_SNDTIMEO does not work with Asio, #68).
    SendFn send = [&](http::response<http::string_body> res) {
        HandshakeWatchdog write_deadline(fd, responseWriteTimeoutSec(config.handshake_timeout_sec, res.body().size()));
        http::write(stream, res);
    };
    if (!router.dispatch(req, send, config, auth_manager)) {
        http::response<http::string_body> res{http::status::not_found, req.version()};
        res.set(http::field::content_type, "application/json");
        res.body() = R"({"error":{"message":"Not found","type":"not_found"}})";
        res.prepare_payload();
        send(std::move(res));
    }
}

}  // namespace

void handleSession(tcp::socket socket,
                   const std::shared_ptr<ConnectionLimiter>& limiter,
                   const std::string& client_ip,
                   const ServerConfig& config,
                   const std::shared_ptr<AuthManager>& auth_manager,
                   std::shared_ptr<ssl::context> ssl_ctx,
                   const HttpRouter& router,
                   const std::shared_ptr<UsageStore>& usage_store) {
    ConnectionGuard guard(limiter, client_ip);

    // The ConnectionGuard slot above is held from here on. Before the
    // StreamingSession exists (and takes over via its own idle watchdog,
    // jota-transcriber#68), the TLS handshake and the initial HTTP header
    // read below have no timeout at all otherwise: a client that opens a
    // TCP connection and sends nothing (or trickles data arbitrarily
    // slowly) would hold this slot forever. native_handle() is captured
    // before any std::move below — it's the same OS-level fd regardless of
    // which C++ wrapper currently owns it.
    const int fd = socket.native_handle();

    try {
        // Declared before the watchdog so it is destroyed (closing the fd) after it: a
        // late shutdown must never hit a number already given to another connection.
        std::optional<ssl::stream<tcp::socket>> ssl_stream;
        // Inside the try: without a thread for the deadline (e.g. a thread limit) the
        // connection is dropped; an exception out of this thread would end the process.
        HandshakeWatchdog handshake_watchdog(fd, config.handshake_timeout_sec);
        if (ssl_ctx) {
            ssl_stream.emplace(std::move(socket), *ssl_ctx);
            ssl_stream->handshake(ssl::stream_base::server);
            serve(*ssl_stream, fd, handshake_watchdog, guard, config, auth_manager, router, usage_store);
        } else {
            serve(socket, fd, handshake_watchdog, guard, config, auth_manager, router, usage_store);
        }
    } catch (std::exception& e) {
        Log::error("Session exception from " + client_ip + ": " + e.what());
    }
}

std::optional<std::string> peerAddress(tcp::socket& socket) {
    boost::system::error_code ec;
    const auto peer = socket.remote_endpoint(ec);
    if (ec) {
        socket.close(ec);
        return std::nullopt;
    }
    return peer.address().to_string();
}

} // namespace SessionHandler
