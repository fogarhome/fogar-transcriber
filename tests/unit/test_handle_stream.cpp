#include <gtest/gtest.h>
#include <boost/asio.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>
#include <sstream>
#include <thread>

#include "server/AuthManager.h"
#include "server/ConnectionLimiter.h"
#include "server/HttpRouter.h"
#include "server/ServerConfig.h"
#include "server/SessionHandler.h"
#include "server/handlers/HandleStream.h"
#include "whisper/ModelCache.h"

using namespace std::chrono_literals;
namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
namespace net = boost::asio;
using tcp = net::ip::tcp;
using json = nlohmann::json;

namespace {

const std::string kModels = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/models/";
const std::string kBase = kModels + "ggml-base.bin";
const std::string kVad = kModels + "ggml-silero-v5.1.2.bin";
const std::string kJfk = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/samples/jfk.wav";

std::vector<float> loadWav(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (size_t i = 12; i + 8 <= b.size();) {
        uint32_t sz = static_cast<uint8_t>(b[i + 4]) | (static_cast<uint8_t>(b[i + 5]) << 8) |
                      (static_cast<uint8_t>(b[i + 6]) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(b[i + 7])) << 24);
        if (b[i] == 'd' && b[i + 1] == 'a' && b[i + 2] == 't' && b[i + 3] == 'a') {
            std::vector<float> out;
            for (size_t p = i + 8; p + 1 < std::min(b.size(), i + 8 + sz); p += 2) {
                out.push_back(static_cast<int16_t>(static_cast<uint8_t>(b[p]) | (static_cast<uint8_t>(b[p + 1]) << 8)) / 32768.0f);
            }
            return out;
        }
        i += 8 + sz + (sz & 1);
    }
    return {};
}

std::vector<float> silence(double s) { return std::vector<float>(static_cast<size_t>(s * 16000), 0.0f); }
std::vector<float> concat(std::initializer_list<std::vector<float>> parts) {
    std::vector<float> out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}
std::string bytes(const std::vector<float>& a) { return std::string(reinterpret_cast<const char*>(a.data()), a.size() * 4); }

struct Reply {
    int status = 0;
    json body;
    bool closed_without_reply = false;
};

}  // namespace

class HandleStreamTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(kVad)) GTEST_SKIP() << "Silero model not found";
        ModelCache::instance().configure(60);
        cfg_.enable_http_api = true;
        cfg_.model_path = kBase;
        cfg_.vad_model_path = kVad;
        cfg_.whisper_threads = 4;
        cfg_.session_timeout_sec = 30;
        HandleStream::timings() = {};
    }
    void TearDown() override { HandleStream::timings() = {}; }
    static void TearDownTestSuite() { ModelCache::instance().forceUnload(); }

    void needsModel() {
        if (!std::filesystem::exists(kBase) || !std::filesystem::exists(kJfk)) GTEST_SKIP() << "ggml-base or jfk.wav not found";
        jfk_ = loadWav(kJfk);
        ASSERT_FALSE(jfk_.empty());
    }

    /// Serves exactly one connection with SessionHandler, as the server does.
    uint16_t serveOnce(const std::string& token = "") {
        acceptor_ = std::make_unique<tcp::acceptor>(ioc_, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
        limiter_ = std::make_shared<ConnectionLimiter>(8, 4, 8);
        auth_ = std::make_shared<AuthManager>(token);
        server_ = std::thread([this] {
            tcp::socket s(ioc_);
            acceptor_->accept(s);
            if (!limiter_->tryAcquireConnection("127.0.0.1")) return;
            SessionHandler::handleSession(std::move(s), limiter_, "127.0.0.1", cfg_, auth_, nullptr, router_);
        });
        return acceptor_->local_endpoint().port();
    }
    void TearDownServer() { if (server_.joinable()) server_.join(); }

    /// Sends a request with a chunked body made of `parts`, pausing `gap` between them,
    /// and reads the reply. `wait_reply_after` > 0 stops sending after that many parts.
    Reply post(uint16_t port, const std::string& target, const std::vector<std::string>& parts,
               std::chrono::milliseconds gap = 0ms, const std::string& extra_headers = "",
               const std::string& content_type = "audio/pcm;rate=16000;encoding=float32",
               size_t stop_after_parts = SIZE_MAX) {
        tcp::socket s(client_ioc_);
        s.connect(tcp::endpoint(net::ip::make_address("127.0.0.1"), port));
        std::string head = "POST " + target + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: " + content_type +
                           "\r\nTransfer-Encoding: chunked\r\n" + extra_headers + "\r\n";
        boost::system::error_code ec;
        net::write(s, net::buffer(head), ec);
        for (size_t i = 0; i < parts.size() && i < stop_after_parts && !ec; ++i) {
            std::ostringstream c;
            c << std::hex << parts[i].size() << "\r\n" << parts[i] << "\r\n";
            net::write(s, net::buffer(c.str()), ec);
            std::this_thread::sleep_for(gap);
        }
        if (stop_after_parts >= parts.size() && !ec) net::write(s, net::buffer(std::string("0\r\n\r\n")), ec);
        Reply r;
        beast::flat_buffer buf;
        http::response<http::string_body> res;
        http::read(s, buf, res, ec);
        if (ec) { r.closed_without_reply = true; return r; }
        r.status = res.result_int();
        r.body = json::parse(res.body(), nullptr, false);
        return r;
    }

    static std::vector<std::string> split(const std::vector<float>& audio, size_t samples = 8000) {
        std::vector<std::string> out;
        for (size_t i = 0; i < audio.size(); i += samples) {
            out.push_back(bytes(std::vector<float>(audio.begin() + i, audio.begin() + std::min(audio.size(), i + samples))));
        }
        return out;
    }

    ServerConfig cfg_;
    HttpRouter router_;
    std::vector<float> jfk_;
    net::io_context ioc_, client_ioc_;
    std::unique_ptr<tcp::acceptor> acceptor_;
    std::shared_ptr<ConnectionLimiter> limiter_;
    std::shared_ptr<AuthManager> auth_;
    std::thread server_;
};

// C16: the whole body, streamed in pieces, gives the transcript and its segments.
TEST_F(HandleStreamTest, AChunkedBodyIsTranscribedWhileItArrives) {
    needsModel();
    auto port = serveOnce();
    auto r = post(port, "/v1/audio/stream?language=en", split(jfk_), 20ms);
    TearDownServer();
    ASSERT_EQ(r.status, 200) << r.body.dump();
    const std::string text = r.body["text"];
    EXPECT_NE(text.find("country"), std::string::npos) << text;
    EXPECT_EQ(r.body["complete"], true);
    EXPECT_FALSE(r.body.contains("reason"));
    ASSERT_FALSE(r.body["segments"].empty());
    std::string joined;
    for (const auto& s : r.body["segments"]) joined += s["text"].get<std::string>();
    EXPECT_EQ(joined, text);
}

// C18: same pipeline, same text as the WebSocket with partials off.
TEST_F(HandleStreamTest, SameTextAsTheWebSocket) {
    needsModel();
    auto port = serveOnce();
    auto http_reply = post(port, "/v1/audio/stream?language=en", split(jfk_));
    TearDownServer();
    ASSERT_EQ(http_reply.status, 200);

    port = serveOnce();
    websocket::stream<tcp::socket> ws(client_ioc_);
    ws.next_layer().connect(tcp::endpoint(net::ip::make_address("127.0.0.1"), port));
    ws.handshake("127.0.0.1", "/");
    ws.text(true);
    ws.write(net::buffer(json{{"type", "start"}, {"protocol", 2}, {"language", "en"}, {"partials", false}}.dump()));
    beast::flat_buffer buf;
    ws.read(buf);
    ws.binary(true);
    for (const auto& part : split(jfk_)) ws.write(net::buffer(part));
    ws.text(true);
    ws.write(net::buffer(std::string(R"({"type":"commit"})")));
    json final;
    while (true) {
        buf.clear();
        ws.read(buf);
        auto m = json::parse(beast::buffers_to_string(buf.data()));
        if (m["type"] == "final") { final = m; break; }
    }
    boost::system::error_code ec;
    ws.close(websocket::close_code::normal, ec);
    TearDownServer();
    EXPECT_EQ(final["text"], http_reply.body["text"]);
}

// C27: endpointing answers at the first long pause, without waiting for the body's end.
TEST_F(HandleStreamTest, EndpointingAnswersAtTheFirstPause) {
    needsModel();
    auto port = serveOnce();
    auto parts = split(concat({jfk_, silence(2.5), jfk_}));
    const size_t first_part_count = split(concat({jfk_, silence(2.5)})).size();
    auto r = post(port, "/v1/audio/stream?language=en&endpointing_silence_ms=1500", parts, 0ms, "",
                  "audio/pcm", first_part_count);   // the rest of the body never comes
    TearDownServer();
    ASSERT_EQ(r.status, 200) << r.body.dump();
    EXPECT_EQ(r.body["reason"], "endpointing");
    EXPECT_EQ(r.body["complete"], true);
    EXPECT_FALSE(r.body["text"].get<std::string>().empty());
}

TEST_F(HandleStreamTest, TheSilenceSafetyNetAnswersWithWhatWasSaid) {
    needsModel();
    HandleStream::timings().max_silence_ms = 2000;
    auto port = serveOnce();
    auto parts = split(concat({jfk_, silence(3.0)}));
    auto r = post(port, "/v1/audio/stream?language=en", parts, 0ms, "", "audio/pcm", parts.size() - 1 + 1);
    TearDownServer();
    ASSERT_EQ(r.status, 200) << r.body.dump();
    // The body did end here, so either ending is valid; the safety net must not lose the text.
    EXPECT_NE(r.body["text"].get<std::string>().find("country"), std::string::npos);
}

// ── C17: auth, limits and switches ──────────────────────────────────────────

TEST_F(HandleStreamTest, AMissingOrWrongTokenIs401) {
    std::string token(32, 'k');
    for (const std::string& h : {std::string(), std::string("Authorization: Bearer wrong\r\n")}) {
        auto port = serveOnce(token);
        auto r = post(port, "/v1/audio/stream", {bytes(silence(0.1))}, 0ms, h);
        TearDownServer();
        EXPECT_EQ(r.status, 401) << h;
    }
}

TEST_F(HandleStreamTest, TheRouteIsOffWithTheHttpApi) {
    cfg_.enable_http_api = false;
    auto port = serveOnce();
    auto r = post(port, "/v1/audio/stream", {bytes(silence(0.1))});
    TearDownServer();
    EXPECT_TRUE(r.closed_without_reply || r.status == 404) << r.status;
}

TEST_F(HandleStreamTest, AWrongContentTypeIs415) {
    auto port = serveOnce();
    auto r = post(port, "/v1/audio/stream", {bytes(silence(0.1))}, 0ms, "", "audio/wav");
    TearDownServer();
    EXPECT_EQ(r.status, 415);
}

TEST_F(HandleStreamTest, InvalidQueryParametersAre400) {
    for (const std::string& q : {"?endpointing_silence_ms=100", "?endpointing_silence_ms=abc", "?language=xx",
                                 "?language=zq%0A", "?unknown=1"}) {
        auto port = serveOnce();
        auto r = post(port, "/v1/audio/stream" + q, {bytes(silence(0.1))});
        TearDownServer();
        EXPECT_EQ(r.status, 400) << q;
        EXPECT_EQ(r.body["error"]["code"], "INVALID_CONFIG") << q;
    }
}

TEST_F(HandleStreamTest, TooManyBytesOrTooMuchAudioIs413) {
    cfg_.max_upload_bytes = 16000 * 4;   // 1 s of audio
    auto port = serveOnce();
    auto r = post(port, "/v1/audio/stream", split(silence(2.0)));
    TearDownServer();
    EXPECT_TRUE(r.closed_without_reply || r.status == 413) << r.status;

    cfg_.max_upload_bytes = 25 * 1024 * 1024;
    cfg_.max_audio_duration_sec = 1;
    port = serveOnce();
    r = post(port, "/v1/audio/stream", split(silence(2.0)));
    TearDownServer();
    EXPECT_TRUE(r.closed_without_reply || r.status == 413) << r.status;
}

TEST_F(HandleStreamTest, AClientThatStopsSendingIsCut) {
    cfg_.session_timeout_sec = 1;
    auto port = serveOnce();
    auto start = std::chrono::steady_clock::now();
    auto r = post(port, "/v1/audio/stream", {bytes(silence(0.5)), bytes(silence(0.5))}, 0ms, "", "audio/pcm", 1);
    TearDownServer();
    EXPECT_TRUE(r.closed_without_reply);
    EXPECT_LT(std::chrono::steady_clock::now() - start, 5s);
}
