#include <gtest/gtest.h>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>
#include <boost/asio/connect.hpp>
#include <boost/asio/ip/tcp.hpp>
#include "server/SessionHandler.h"
#include "server/HttpRouter.h"
#include "server/ConnectionLimiter.h"
#include "server/AuthManager.h"
#include "server/ServerConfig.h"
#include <chrono>
#include <future>
#include <thread>
#include <sys/resource.h>
#include <sys/wait.h>
#include <pthread.h>
#include <unistd.h>
#include <nlohmann/json.hpp>

namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = boost::beast::websocket;
namespace net = boost::asio;
using tcp = boost::asio::ip::tcp;

namespace {

// A router with a single POST /slow route whose handler sleeps past the
// configured handshake timeout before responding — standing in for a
// legitimately slow synchronous HTTP handler (e.g. a long whisper
// transcription in HandleTranscribe).
HttpRouter buildSlowRouter(std::chrono::milliseconds handler_delay) {
    HttpRouter router;
    router.add(http::verb::post, "/slow",
        [handler_delay](const http::request<http::string_body>& req, SendFn send,
                        const ServerConfig&, const std::shared_ptr<AuthManager>&) {
            std::this_thread::sleep_for(handler_delay);
            http::response<http::string_body> res{http::status::ok, req.version()};
            res.set(http::field::content_type, "text/plain");
            res.body() = "done";
            res.prepare_payload();
            send(res);
        });
    return router;
}

} // namespace

// jota-transcriber#81: HandshakeWatchdog is meant to bound only the TLS
// handshake + initial HTTP read (a client trickling data slowly), but it
// stayed armed through synchronous handler execution too. Any request whose
// handler takes longer than --handshake-timeout-sec got its socket force-
// shut mid-response, and the client received nothing.
TEST(SessionHandler, SlowHandlerSurvivesHandshakeTimeout) {
    net::io_context ioc;
    tcp::acceptor acceptor(ioc, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
    uint16_t port = acceptor.local_endpoint().port();

    ServerConfig config;
    config.handshake_timeout_sec = 1;                       // watchdog deadline
    const auto handler_delay = std::chrono::milliseconds(2000); // exceeds it

    HttpRouter router = buildSlowRouter(handler_delay);
    auto limiter = std::make_shared<ConnectionLimiter>(8, 2, 8);
    ASSERT_TRUE(limiter->tryAcquireConnection("127.0.0.1"));
    // handleSession() requires a non-null AuthManager; the /slow route never
    // consults it, so its enabled/disabled state is irrelevant here
    auto auth_manager = std::make_shared<AuthManager>("");

    std::thread server_thread([&]() {
        tcp::socket socket(ioc);
        acceptor.accept(socket);
        SessionHandler::handleSession(std::move(socket), limiter, "127.0.0.1",
                                       config, auth_manager, /*ssl_ctx=*/nullptr, router);
    });

    tcp::resolver resolver(ioc);
    auto const results = resolver.resolve("127.0.0.1", std::to_string(port));
    tcp::socket client_socket(ioc);
    net::connect(client_socket, results.begin(), results.end());

    http::request<http::string_body> req{http::verb::post, "/slow", 11};
    req.set(http::field::host, "127.0.0.1");
    req.set(http::field::content_type, "text/plain");
    req.body() = "x";
    req.prepare_payload();

    auto start = std::chrono::steady_clock::now();
    http::write(client_socket, req);

    beast::flat_buffer buffer;
    http::response<http::string_body> res;
    boost::system::error_code ec;
    http::read(client_socket, buffer, res, ec);
    auto elapsed = std::chrono::steady_clock::now() - start;

    server_thread.join();

    ASSERT_FALSE(ec) << "client never received a response (ec=" << ec.message()
                      << ") — the handshake watchdog likely force-closed the "
                         "socket while the handler was still running";
    EXPECT_EQ(res.result(), http::status::ok);
    EXPECT_EQ(res.body(), "done");
    EXPECT_GE(elapsed, handler_delay)
        << "response arrived before the handler's artificial delay finished";
}

// With the HTTP API off, an unauthenticated client must not make the server
// buffer a large body (it used to read up to max_upload_bytes, 25 MB).
TEST(SessionHandler, LargeBodyRejectedWhenHttpApiDisabled) {
    net::io_context ioc;
    tcp::acceptor acceptor(ioc, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
    uint16_t port = acceptor.local_endpoint().port();

    ServerConfig config; // enable_http_api = false
    HttpRouter router = buildSlowRouter(std::chrono::milliseconds(0));
    auto limiter = std::make_shared<ConnectionLimiter>(8, 2, 8);
    ASSERT_TRUE(limiter->tryAcquireConnection("127.0.0.1"));
    auto auth_manager = std::make_shared<AuthManager>("");

    std::thread server_thread([&]() {
        tcp::socket socket(ioc);
        acceptor.accept(socket);
        SessionHandler::handleSession(std::move(socket), limiter, "127.0.0.1",
                                       config, auth_manager, /*ssl_ctx=*/nullptr, router);
    });

    tcp::socket client_socket(ioc);
    client_socket.connect(acceptor.local_endpoint());
    http::request<http::string_body> req{http::verb::post, "/slow", 11};
    req.set(http::field::host, "127.0.0.1");
    req.body() = std::string(SessionHandler::kMaxBodyWithoutHttpApi + 1, 'x');
    req.prepare_payload();

    boost::system::error_code ec;
    http::write(client_socket, req, ec); // may fail if the server already closed
    beast::flat_buffer buffer;
    http::response<http::string_body> res;
    if (!ec) http::read(client_socket, buffer, res, ec);
    server_thread.join();

    EXPECT_TRUE(ec) << "server answered " << res.result_int() << " instead of dropping the oversized request";
}

// jota-transcriber#81 follow-up: the refactor made handleSession()'s
// WebSocket-upgrade branch reachable from a test for the first time, but
// only the non-upgrading HTTP path got one (above). This exercises the
// is_upgrade branch itself: a real WS handshake through handleSession(),
// followed by a wait past handshake_timeout_sec with no application traffic
// (mirroring a client that's slow to send its first "config" message) to
// prove the watchdog stays disarmed after handoff into StreamingSession —
// not just for the synchronous-HTTP case.
TEST(SessionHandler, WebSocketUpgradeSurvivesHandshakeTimeoutAfterHandoff) {
    net::io_context ioc;
    tcp::acceptor acceptor(ioc, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
    uint16_t port = acceptor.local_endpoint().port();

    ServerConfig config;
    config.handshake_timeout_sec = 1;                          // watchdog deadline
    const auto post_upgrade_idle = std::chrono::milliseconds(1500); // exceeds it

    HttpRouter router; // no HTTP routes registered — this request must fall through to WS upgrade
    auto limiter = std::make_shared<ConnectionLimiter>(8, 2, 8);
    ASSERT_TRUE(limiter->tryAcquireConnection("127.0.0.1"));
    // handleSession() requires a non-null AuthManager; no "config" message is
    // ever sent in this test, so its enabled/disabled state is irrelevant
    auto auth_manager = std::make_shared<AuthManager>("");

    std::thread server_thread([&]() {
        tcp::socket socket(ioc);
        acceptor.accept(socket);
        SessionHandler::handleSession(std::move(socket), limiter, "127.0.0.1",
                                       config, auth_manager, /*ssl_ctx=*/nullptr, router);
    });

    tcp::resolver resolver(ioc);
    auto const results = resolver.resolve("127.0.0.1", std::to_string(port));
    websocket::stream<tcp::socket> client_ws(ioc);
    net::connect(client_ws.next_layer(), results.begin(), results.end());

    boost::system::error_code ec;
    client_ws.handshake("127.0.0.1", "/", ec);
    ASSERT_FALSE(ec) << "WS handshake through handleSession() failed: " << ec.message();

    // No "config", no audio — just sit on the open connection past the
    // watchdog's deadline. If handleSession() ever regressed to disarming
    // only after router.dispatch() (the pre-#81 behavior) or re-armed the
    // watchdog anywhere on this branch, the fd would be force-shut here and
    // the close handshake below would fail with a reset/broken-pipe error.
    std::this_thread::sleep_for(post_upgrade_idle);

    client_ws.close(websocket::close_code::normal, ec);

    server_thread.join();

    EXPECT_FALSE(ec) << "clean WS close failed (ec=" << ec.message()
                      << ") — the handshake watchdog likely force-closed the "
                         "socket after upgrade, before the idle client could "
                         "send anything";
}

// C23: health checks never wait for, nor hold, a session or pre-auth slot.
TEST(SessionHandler, HealthIsServedWithEverySessionSlotTakenAndHoldsNoPreauthSlot) {
    net::io_context ioc;
    tcp::acceptor acceptor(ioc, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
    ServerConfig config;
    HttpRouter router;
    auto limiter = std::make_shared<ConnectionLimiter>(8, 1, 1);
    bool slot_free_while_serving = false;
    router.add(http::verb::get, "/health",
        [&](const http::request<http::string_body>& req, SendFn send, const ServerConfig&,
           const std::shared_ptr<AuthManager>&) {
            // The per-IP pre-auth limit is 1: free only if this request gave its slot back.
            slot_free_while_serving = limiter->tryAcquireConnection("127.0.0.1");
            if (slot_free_while_serving) { limiter->releasePreauth("127.0.0.1"); limiter->releaseConnection(); }
            http::response<http::string_body> res{http::status::ok, req.version()};
            res.body() = "ok";
            res.prepare_payload();
            send(res);
        });
    ASSERT_TRUE(limiter->tryAcquireSession(""));        // the only session slot is taken
    ASSERT_TRUE(limiter->tryAcquireConnection("127.0.0.1"));
    auto auth_manager = std::make_shared<AuthManager>("");

    std::thread server_thread([&]() {
        tcp::socket socket(ioc);
        acceptor.accept(socket);
        SessionHandler::handleSession(std::move(socket), limiter, "127.0.0.1",
                                       config, auth_manager, nullptr, router);
    });
    tcp::socket client(ioc);
    client.connect(acceptor.local_endpoint());
    http::request<http::string_body> req{http::verb::get, "/health", 11};
    req.set(http::field::host, "127.0.0.1");
    http::write(client, req);
    beast::flat_buffer buffer;
    http::response<http::string_body> res;
    http::read(client, buffer, res);
    server_thread.join();

    EXPECT_EQ(res.result(), http::status::ok);
    EXPECT_TRUE(slot_free_while_serving) << "the health check held its pre-auth slot while being served";
}

TEST(SessionHandler, StartBeyondTheCredentialsSessionLimitIsRejected) {
    net::io_context ioc;
    tcp::acceptor acceptor(ioc, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
    ServerConfig config;
    HttpRouter router;
    auto limiter = std::make_shared<ConnectionLimiter>(8, 4, 1);
    ASSERT_TRUE(limiter->tryAcquireSession(""));        // auth off: one credential, already in use
    ASSERT_TRUE(limiter->tryAcquireConnection("127.0.0.1"));
    auto auth_manager = std::make_shared<AuthManager>("");

    std::thread server_thread([&]() {
        tcp::socket socket(ioc);
        acceptor.accept(socket);
        SessionHandler::handleSession(std::move(socket), limiter, "127.0.0.1",
                                       config, auth_manager, nullptr, router);
    });
    websocket::stream<tcp::socket> ws(ioc);
    ws.next_layer().connect(acceptor.local_endpoint());
    ws.handshake("127.0.0.1", "/");
    ws.text(true);
    ws.write(net::buffer(std::string(R"({"type":"start","protocol":2})")));
    beast::flat_buffer buffer;
    ws.read(buffer);
    auto msg = nlohmann::json::parse(beast::buffers_to_string(buffer.data()));
    EXPECT_EQ(msg["code"], "TOO_MANY_SESSIONS");
    boost::system::error_code ec;
    for (int i = 0; i < 3 && !ec; ++i) { buffer.clear(); ws.read(buffer, ec); }   // the server closes
    EXPECT_TRUE(ec);
    server_thread.join();
}

namespace {

// Opens one connection from 127.0.0.1, has handleSession() serve it and sends `head`
// (a request header whose body never comes). Returns false if the limiter refused it.
struct PendingRequests {
    net::io_context ioc;
    tcp::acceptor acceptor{ioc, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0)};
    ServerConfig config;
    HttpRouter router;
    std::shared_ptr<ConnectionLimiter> limiter;
    std::shared_ptr<AuthManager> auth = std::make_shared<AuthManager>(std::string(40, 'k'));
    std::vector<std::unique_ptr<tcp::socket>> clients;
    std::vector<std::thread> sessions;

    explicit PendingRequests(std::shared_ptr<ConnectionLimiter> l) : limiter(std::move(l)) {
        config.handshake_timeout_sec = 2;
    }
    ~PendingRequests() {
        boost::system::error_code ec;
        for (auto& c : clients) c->close(ec);
        for (auto& t : sessions) t.join();
    }
    bool open(const std::string& ip, const std::string& head) {
        clients.push_back(std::make_unique<tcp::socket>(ioc));
        clients.back()->connect(acceptor.local_endpoint());
        tcp::socket s(ioc);
        acceptor.accept(s);
        if (!limiter->tryAcquireConnection(ip)) return false;
        sessions.emplace_back([this, ip, s = std::move(s)]() mutable {
            SessionHandler::handleSession(std::move(s), limiter, ip, config, auth, nullptr, router);
        });
        if (!head.empty()) net::write(*clients.back(), net::buffer(head));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));   // the header is read
        return true;
    }
};

void expectPendingBodyKeepsPreauthSlot(const std::string& head) {
    // 1 unauthenticated connection per IP, 2 in total, 4 connections.
    PendingRequests p(std::make_shared<ConnectionLimiter>(4, 1, 8));
    ASSERT_TRUE(p.open("127.0.0.1", head));
    EXPECT_FALSE(p.open("127.0.0.1", head))
        << "a request still waiting for its body no longer counts as unauthenticated";
    EXPECT_TRUE(p.open("10.0.0.2", ""))   // the gateway, from elsewhere
        << "one IP filled the connection slots";
}

} // namespace

// The pre-auth limits hold until the whole request is in hand: a client that sends a
// header and then trickles (or never sends) the body is still unauthenticated.
TEST(SessionHandler, ChunkedBodyNotYetSentKeepsThePreauthSlot) {
    expectPendingBodyKeepsPreauthSlot(
        "POST /anything HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n");
}

// Content-Length bodies are read like chunked ones: the header parser must not reject
// them before the route's own limit applies (with Boost 1.74, body_limit(none) made
// every Content-Length, 0 included, "over the limit"; CI's newer Boost does not).
TEST(SessionHandler, ContentLengthBodyNotYetSentKeepsThePreauthSlot) {
    expectPendingBodyKeepsPreauthSlot("POST /anything HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n");
}

TEST(SessionHandler, BodyWithContentLengthReachesTheRoute) {
    net::io_context ioc;
    tcp::acceptor acceptor(ioc, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
    ServerConfig config;   // HTTP API off: the smallest body limit
    HttpRouter router;
    router.add(http::verb::post, "/echo",
        [](const http::request<http::string_body>& req, SendFn send, const ServerConfig&,
           const std::shared_ptr<AuthManager>&) {
            http::response<http::string_body> res{http::status::ok, req.version()};
            res.body() = std::to_string(req.body().size());
            res.prepare_payload();
            send(res);
        });
    auto limiter = std::make_shared<ConnectionLimiter>(8, 2, 8);
    auto auth_manager = std::make_shared<AuthManager>("");
    for (size_t size : {size_t{0}, size_t{1}, size_t{4096}, SessionHandler::kMaxBodyWithoutHttpApi}) {
        ASSERT_TRUE(limiter->tryAcquireConnection("127.0.0.1"));
        std::thread server_thread([&]() {
            tcp::socket socket(ioc);
            acceptor.accept(socket);
            SessionHandler::handleSession(std::move(socket), limiter, "127.0.0.1", config, auth_manager, nullptr, router);
        });
        tcp::socket client(ioc);
        client.connect(acceptor.local_endpoint());
        http::request<http::string_body> req{http::verb::post, "/echo", 11};
        req.set(http::field::host, "127.0.0.1");
        req.body() = std::string(size, 'x');
        req.prepare_payload();
        boost::system::error_code ec;
        http::write(client, req, ec);
        beast::flat_buffer buffer;
        http::response<http::string_body> res;
        if (!ec) http::read(client, buffer, res, ec);
        server_thread.join();
        EXPECT_FALSE(ec) << size << " bytes: " << ec.message();
        EXPECT_EQ(res.body(), std::to_string(size));
    }
}

namespace {
// True if RLIMIT_NPROC refuses new threads here (it does not for a privileged user).
bool threadLimitApplies() {
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::alarm(10);   // never hang the suite
        rlimit one{1, 1};
        ::setrlimit(RLIMIT_NPROC, &one);
        pthread_t t;
        const int rc = ::pthread_create(&t, nullptr, [](void*) -> void* { return nullptr; }, nullptr);
        ::_exit(rc == 0 ? 1 : 0);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

// The death-test child: serves one connection with no thread allowed. Exits 0 if
// handleSession returned, 3 if it threw.
[[noreturn]] void serveWithoutThreads() {
    net::io_context ioc;
    tcp::acceptor acceptor(ioc, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
    tcp::socket client(ioc);
    client.connect(acceptor.local_endpoint());
    tcp::socket server(ioc);
    acceptor.accept(server);
    auto limiter = std::make_shared<ConnectionLimiter>(8, 2, 8);
    limiter->tryAcquireConnection("127.0.0.1");
    ServerConfig config;
    HttpRouter router;
    auto auth_manager = std::make_shared<AuthManager>("");
    rlimit one{1, 1};
    ::setrlimit(RLIMIT_NPROC, &one);
    try {
        SessionHandler::handleSession(std::move(server), limiter, "127.0.0.1", config, auth_manager,
                                      nullptr, router);
    } catch (...) {
        std::_Exit(3);   // out of a session thread this would be std::terminate
    }
    std::_Exit(0);
}
}  // namespace

// handleSession never throws: if the thread for the handshake deadline cannot be
// created, the connection is dropped (an exception out of a session thread would
// terminate the whole server). RLIMIT_NPROC in the death-test child refuses new threads.
TEST(SessionHandler, NoThreadForTheHandshakeDeadlineDropsTheConnection) {
    if (!threadLimitApplies()) GTEST_SKIP() << "RLIMIT_NPROC does not apply to this user";
    GTEST_FLAG_SET(death_test_style, "threadsafe");   // the child runs this test alone
    EXPECT_EXIT(serveWithoutThreads(), ::testing::ExitedWithCode(0), "");
}

// A response is written under a deadline too: a client that sends a request and then
// never reads cannot hold the thread and the connection slot for ever.
TEST(SessionHandler, ResponseToAClientThatNeverReadsIsCut) {
    net::io_context ioc;
    tcp::acceptor acceptor(ioc, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
    ServerConfig config;
    config.handshake_timeout_sec = 1;
    HttpRouter router;
    router.add(http::verb::get, "/big",
        [](const http::request<http::string_body>& req, SendFn send, const ServerConfig&,
           const std::shared_ptr<AuthManager>&) {
            http::response<http::string_body> res{http::status::ok, req.version()};
            res.body() = std::string(256 << 10, 'x');   // far more than the socket buffers: deadline 1 + 1 s
            res.prepare_payload();
            send(res);
        });
    auto limiter = std::make_shared<ConnectionLimiter>(8, 2, 8);
    ASSERT_TRUE(limiter->tryAcquireConnection("127.0.0.1"));
    auto auth_manager = std::make_shared<AuthManager>("");

    tcp::socket client(ioc);
    client.open(tcp::v4());
    client.set_option(net::socket_base::receive_buffer_size(4096));
    client.connect(acceptor.local_endpoint());
    std::promise<void> returned;
    auto done = returned.get_future();
    std::thread server_thread([&]() {
        tcp::socket socket(ioc);
        acceptor.accept(socket);
        socket.set_option(net::socket_base::send_buffer_size(4096));
        SessionHandler::handleSession(std::move(socket), limiter, "127.0.0.1", config, auth_manager, nullptr, router);
        returned.set_value();
    });
    net::write(client, net::buffer(std::string("GET /big HTTP/1.1\r\nHost: x\r\n\r\n")));
    const bool cut = done.wait_for(std::chrono::seconds(6)) == std::future_status::ready;
    boost::system::error_code ec;
    client.close(ec);   // unblocks the server if it was not cut
    server_thread.join();
    EXPECT_TRUE(cut) << "the server waited for ever on a client that does not read";
}

// A client may reset the connection between the TCP handshake and the moment the server
// asks for its address. That costs this one connection, never the accept loop (asking
// with the throwing overload ended the whole process).
TEST(SessionHandler, PeerThatResetBeforeBeingServedIsDroppedWithoutThrowing) {
    net::io_context ioc;
    tcp::acceptor acceptor(ioc, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
    {
        tcp::socket client(ioc);
        client.connect(acceptor.local_endpoint());
        client.set_option(net::socket_base::linger(true, 0));   // close() sends a reset
        client.close();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    tcp::socket reset(ioc);
    acceptor.accept(reset);   // still handed over by the kernel
    boost::system::error_code ec;
    reset.remote_endpoint(ec);
    ASSERT_TRUE(ec) << "the kernel still knows the peer: this test cannot tell anything";
    std::optional<std::string> ip;
    EXPECT_NO_THROW(ip = SessionHandler::peerAddress(reset));
    EXPECT_FALSE(ip.has_value());
    EXPECT_FALSE(reset.is_open());

    tcp::socket client(ioc);
    client.connect(acceptor.local_endpoint());
    tcp::socket live(ioc);
    acceptor.accept(live);
    EXPECT_EQ(SessionHandler::peerAddress(live), std::optional<std::string>("127.0.0.1"));
}
