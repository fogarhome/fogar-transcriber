#include <gtest/gtest.h>
#include <boost/beast/core.hpp>
#include <boost/beast/websocket.hpp>
#include <boost/asio/connect.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <nlohmann/json.hpp>
#include "server/StreamingSession.h"
#include "data/UsageStore.h"
#include "server/AuthManager.h"
#include "server/ServerConfig.h"
#include "server/SessionTracker.h"
#include "whisper/ModelCache.h"
#include "whisper/InferenceLimiter.h"
#include "whisper/InferenceStats.h"
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>
#include <random>
#include <thread>
#include <unistd.h>

using namespace std::chrono_literals;

namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
namespace net = boost::asio;
using tcp = boost::asio::ip::tcp;
using json = nlohmann::json;

namespace {

const std::string kModels = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/models/";
const std::string kStubModel = kModels + "for-tests-ggml-tiny.bin";   // zero tensors: protocol tests only
const std::string kBaseModel = kModels + "ggml-base.bin";
const std::string kVadModel = kModels + "ggml-silero-v5.1.2.bin";
const std::string kJfk = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/samples/jfk.wav";

std::vector<unsigned char> toBytes(const std::vector<float>& samples) {
    std::vector<unsigned char> bytes(samples.size() * sizeof(float));
    std::memcpy(bytes.data(), samples.data(), bytes.size());
    return bytes;
}

std::vector<float> loadWavMono16k(const std::string& path) {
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

}  // namespace

class WsTestClient {
public:
    WsTestClient(net::io_context& ioc, uint16_t port) : resolver_(ioc), ws_(ioc) {
        auto const results = resolver_.resolve("127.0.0.1", std::to_string(port));
        net::connect(ws_.next_layer(), results.begin(), results.end());
        ws_.handshake("127.0.0.1:" + std::to_string(port), "/");
    }

    void sendJson(const json& msg) { ws_.text(true); ws_.write(net::buffer(msg.dump())); }
    void sendText(const std::string& raw) { ws_.text(true); ws_.write(net::buffer(raw)); }
    void sendBinary(const std::vector<unsigned char>& data) { ws_.binary(true); ws_.write(net::buffer(data)); }

    /// Audio in 0.5 s frames, as fast as possible.
    void sendAudio(const std::vector<float>& audio) {
        for (size_t i = 0; i < audio.size(); i += 8000) {
            std::vector<float> part(audio.begin() + i, audio.begin() + std::min(audio.size(), i + 8000));
            sendBinary(toBytes(part));
        }
    }

    json recvJson() {
        beast::flat_buffer buffer;
        ws_.read(buffer);
        return json::parse(std::string(net::buffers_begin(buffer.data()), net::buffers_end(buffer.data())));
    }

    /// All messages up to and including the n-th final.
    std::vector<json> recvUntilFinals(int n) {
        std::vector<json> out;
        int finals = 0;
        while (finals < n) {
            out.push_back(recvJson());
            if (out.back()["type"] == "final") ++finals;
        }
        return out;
    }

    void start(json extra = json::object()) {
        json msg = {{"type", "start"}, {"protocol", 2}, {"language", "es"}};
        msg.update(extra);
        sendJson(msg);
        auto ready = recvJson();
        ASSERT_EQ(ready["type"], "ready") << ready.dump();
    }

    void close() { boost::system::error_code ec; ws_.close(websocket::close_code::normal, ec); }
    std::string closeReason() const { return std::string(ws_.reason().reason.c_str()); }
    ~WsTestClient() { if (ws_.is_open()) close(); }

private:
    tcp::resolver resolver_;
    websocket::stream<tcp::socket> ws_;
};

std::vector<json> ofType(const std::vector<json>& msgs, const std::string& type) {
    std::vector<json> out;
    for (const auto& m : msgs) if (m["type"] == type) out.push_back(m);
    return out;
}

class StreamingSessionTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(kVadModel)) GTEST_SKIP() << "Silero model not found";
        InferenceLimiter::instance().resetForTesting();
        InferenceLimiter::instance().setMaxConcurrency(4);
        ModelCache::instance().configure(60);
        cfg_.model_path = kStubModel;
        cfg_.vad_model_path = kVadModel;
        cfg_.whisper_threads = 4;
        cfg_.whisper_beam_size = 1;
        cfg_.auth_timeout_sec = 0;
        cfg_.max_session_sec = 0;
        cfg_.session_timeout_sec = 30;
        // Tests send audio faster than real time. Under the 3 s rate limit, whether a
        // later frame trips it depended on how long decoding took (host load), so the
        // limit is out of the way here and has its own test.
        cfg_.max_input_bytes_per_window = 64 * 1024 * 1024;
    }
    static void TearDownTestSuite() { ModelCache::instance().forceUnload(); }

    void TearDown() override {
        if (acceptor_ && acceptor_->is_open()) { boost::system::error_code ec; acceptor_->close(ec); }
        ioc_.stop();
        if (server_thread_.joinable()) server_thread_.join();
        for (auto& t : session_threads_) if (t.joinable()) t.join();
        InferenceLimiter::instance().resetForTesting();
        InferenceLimiter::instance().setMaxConcurrency(4);
    }

    void useRealModel() {
        if (!std::filesystem::exists(kBaseModel) || !std::filesystem::exists(kJfk)) {
            GTEST_SKIP() << "ggml-base or jfk.wav not found";
        }
        cfg_.model_path = kBaseModel;
        jfk_ = loadWavMono16k(kJfk);
        ASSERT_FALSE(jfk_.empty());
    }

    uint16_t startServer(bool require_auth = false) {
        acceptor_ = std::make_unique<tcp::acceptor>(ioc_, tcp::endpoint(net::ip::make_address("127.0.0.1"), 0));
        auth_ = std::make_shared<AuthManager>(require_auth ? "valid-token" : "");
        doAccept();
        server_thread_ = std::thread([this] { ioc_.run(); });
        startServerPortForTests_ = acceptor_->local_endpoint().port();
        return startServerPortForTests_;
    }

    void doAccept() {
        acceptor_->async_accept([this](boost::system::error_code ec, tcp::socket socket) {
            if (ec) return;
            session_threads_.emplace_back([this, s = std::move(socket)]() mutable {
                try {
                    beast::flat_buffer buffer;
                    http::request<http::string_body> req;
                    http::read(s, buffer, req);
                    websocket::stream<tcp::socket> ws(std::move(s));
                    auto session = std::make_shared<StreamingSession<websocket::stream<tcp::socket>>>(std::move(ws), cfg_, auth_, usage_store_);
                    session->setTimingsForTesting(max_silence_ms_, chunk_slot_timeout_);
                    session->run(req);
                } catch (...) {}
            });
            doAccept();
        });
    }

    WsTestClient connect(uint16_t port) { return WsTestClient(client_ioc_, port); }
    std::shared_ptr<WsTestClient> connectShared(uint16_t port) { return std::make_shared<WsTestClient>(client_ioc_, port); }

    // True if the server ends the connection within `limit` (any error/EOF on read).
    static bool serverClosesWithin(const std::shared_ptr<WsTestClient>& client, std::chrono::seconds limit) {
        auto done = std::make_shared<std::promise<void>>();
        auto f = done->get_future();
        std::thread([client, done] { try { for (;;) client->recvJson(); } catch (...) {} done->set_value(); }).detach();
        return f.wait_for(limit) == std::future_status::ready;
    }

    ServerConfig cfg_;
    uint16_t startServerPortForTests_ = 0;   // the running server's port
    int max_silence_ms_ = 60000;
    std::chrono::milliseconds chunk_slot_timeout_{10000};
    std::vector<float> jfk_;
    std::shared_ptr<UsageStore> usage_store_;   // null = the store is off

private:
    std::shared_ptr<AuthManager> auth_;
    net::io_context ioc_;
    net::io_context client_ioc_;
    std::unique_ptr<tcp::acceptor> acceptor_;
    std::thread server_thread_;
    std::vector<std::thread> session_threads_;
};

// ── Handshake (C2, C28) ─────────────────────────────────────────────────────

TEST_F(StreamingSessionTest, ValidStartReturnsReadyWithTheSessionOptions) {
    auto client = connect(startServer());
    client.sendJson({{"type", "start"}, {"protocol", 2}, {"language", "es"}});
    auto msg = client.recvJson();
    EXPECT_EQ(msg["type"], "ready");
    EXPECT_EQ(msg["protocol"], 2);
    EXPECT_TRUE(msg.contains("session_id"));
    EXPECT_EQ(msg["config"]["language"], "es");
    EXPECT_EQ(msg["config"]["partials"], true);   // partials are on by default
    EXPECT_TRUE(msg["config"]["endpointing"].is_null());
}

TEST_F(StreamingSessionTest, EndpointingAndPartialsAreEchoedInReady) {
    auto client = connect(startServer());
    client.sendJson({{"type", "start"}, {"protocol", 2}, {"partials", false}, {"endpointing", {{"silence_ms", 1000}}}});
    auto msg = client.recvJson();
    ASSERT_EQ(msg["type"], "ready");
    EXPECT_EQ(msg["config"]["partials"], false);
    EXPECT_EQ(msg["config"]["endpointing"]["silence_ms"], 1000);
}

TEST_F(StreamingSessionTest, TextModeIsCleanByDefaultAndEchoedInReady) {
    auto client = connect(startServer());
    client.sendJson({{"type", "start"}, {"protocol", 2}});
    auto msg = client.recvJson();
    ASSERT_EQ(msg["type"], "ready") << msg.dump();
    EXPECT_EQ(msg["config"]["text_mode"], "clean");
    auto other = connect(startServerPortForTests_);
    other.sendJson({{"type", "start"}, {"protocol", 2}, {"text_mode", "literal"}});
    msg = other.recvJson();
    ASSERT_EQ(msg["type"], "ready") << msg.dump();
    EXPECT_EQ(msg["config"]["text_mode"], "literal");
}

TEST_F(StreamingSessionTest, VocabularyAndReplacementsAreCountedInReady) {
    auto client = connect(startServer());
    client.sendJson({{"type", "start"}, {"protocol", 2},
                     {"vocabulary", {"Docker", "rebase", "worktree"}},
                     {"replacements", {{{"id", "r1"}, {"from", "mine"}, {"to", "main"}}}}});
    auto msg = client.recvJson();
    ASSERT_EQ(msg["type"], "ready") << msg.dump();
    EXPECT_EQ(msg["config"]["vocabulary_used"], 3);
    EXPECT_EQ(msg["config"]["replacements_used"], 1);

    auto plain = connect(startServerPortForTests_);
    plain.sendJson({{"type", "start"}, {"protocol", 2}});
    auto ready = plain.recvJson();
    EXPECT_EQ(ready["config"]["vocabulary_used"], 0);   // present even when unused: the client can rely on it
    EXPECT_EQ(ready["config"]["replacements_used"], 0);
}

TEST_F(StreamingSessionTest, InvalidVocabularyAndReplacementsAreRejected) {
    auto client = connect(startServer());
    json too_many_terms = json::array();
    for (int i = 0; i < 101; ++i) too_many_terms.push_back("t" + std::to_string(i));
    json too_many_rules = json::array();
    for (int i = 0; i < 201; ++i) too_many_rules.push_back({{"id", "r" + std::to_string(i)}, {"from", "a"}, {"to", "b"}});
    const std::vector<json> bad = {
        {{"vocabulary", "Docker"}},
        {{"vocabulary", {"Docker", 7}}},
        {{"vocabulary", too_many_terms}},
        {{"vocabulary", {std::string(41, 'a')}}},
        {{"vocabulary", {""}}},
        {{"vocabulary", {"line\nbreak"}}},
        {{"replacements", {{{"from", "a"}, {"to", "b"}}}}},
        {{"replacements", {{{"id", "r 1"}, {"from", "a"}, {"to", "b"}}}}},
        {{"replacements", {{{"id", "r1"}, {"from", ""}, {"to", "b"}}}}},
        {{"replacements", {{{"id", "r1"}, {"from", std::string(61, 'a')}, {"to", "b"}}}}},
        {{"replacements", too_many_rules}},
    };
    for (const auto& extra : bad) {
        json msg = {{"type", "start"}, {"protocol", 2}};
        msg.update(extra);
        client.sendJson(msg);
        auto reply = client.recvJson();
        EXPECT_EQ(reply["code"], "INVALID_CONFIG") << extra.dump().substr(0, 120);
    }
    client.start({{"vocabulary", {std::string(40, 'a')}}});   // the edge is valid
}

TEST_F(StreamingSessionTest, ProtocolV1ConfigIsRejectedAndClosed) {
    auto client = connectShared(startServer());
    client->sendJson({{"type", "config"}, {"language", "es"}});
    auto msg = client->recvJson();
    EXPECT_EQ(msg["code"], "PROTOCOL_UNSUPPORTED");
    EXPECT_TRUE(serverClosesWithin(client, 3s));
}

TEST_F(StreamingSessionTest, StartWithoutProtocol2IsRejectedAndClosed) {
    const auto port = startServer();
    for (json protocol : {json(nullptr), json(1), json("2"), json(3)}) {
        auto client = connectShared(port);
        json msg = {{"type", "start"}};
        if (!protocol.is_null()) msg["protocol"] = protocol;
        client->sendJson(msg);
        EXPECT_EQ(client->recvJson()["code"], "PROTOCOL_UNSUPPORTED") << protocol.dump();
        EXPECT_TRUE(serverClosesWithin(client, 3s));
    }
}

TEST_F(StreamingSessionTest, InvalidStartOptionsAreRejectedWithoutReady) {
    auto client = connect(startServer());
    const std::vector<json> bad = {
        {{"endpointing", {{"silence_ms", 100}}}},
        {{"endpointing", {{"silence_ms", 20000}}}},
        {{"endpointing", {{"silence_ms", "800"}}}},
        {{"endpointing", {{"silence_ms", 800.5}}}},
        {{"endpointing", json::object()}},
        {{"endpointing", 800}},
        {{"language", "xx"}},
        {{"language", 7}},
        {{"partials", "yes"}},
        {{"prompt", std::string(1001, 'a')}},
        {{"endpointing", {{"silence_ms", 10001}}}},
        {{"language", "english"}},
        {{"language", "EN"}},
        {{"text_mode", "raw"}},
        {{"text_mode", ""}},
        {{"text_mode", "Clean"}},
        {{"text_mode", true}},
        {{"text_mode", nullptr}},
    };
    for (const auto& extra : bad) {
        json msg = {{"type", "start"}, {"protocol", 2}};
        msg.update(extra);
        client.sendJson(msg);
        auto reply = client.recvJson();
        EXPECT_EQ(reply["type"], "error") << extra.dump();
        EXPECT_EQ(reply["code"], "INVALID_CONFIG") << extra.dump();
    }
    client.start({{"endpointing", {{"silence_ms", 200}}}});  // the lower edge is valid; the session is alive
    auto other = connect(startServerPortForTests_);
    other.start({{"endpointing", {{"silence_ms", 10000}}}, {"language", "auto"}});  // the upper edge too
}

TEST_F(StreamingSessionTest, ProtocolAsAFloatIsRejected) {
    auto client = connectShared(startServer());
    client->sendJson({{"type", "start"}, {"protocol", 2.0}});
    EXPECT_EQ(client->recvJson()["code"], "PROTOCOL_UNSUPPORTED");
}

// An unknown language must be rejected without reaching the logs (whisper.cpp logs
// unknown codes itself, so the server must not ask it).
TEST_F(StreamingSessionTest, UnknownLanguageNeverReachesTheLogs) {
    auto port = startServer();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    {
        auto client = connect(port);
        client.sendJson({{"type", "start"}, {"protocol", 2}, {"language", "zq\n"}});
        EXPECT_EQ(client.recvJson()["code"], "INVALID_CONFIG");
        client.sendJson({{"type", "start"}, {"protocol", 2}, {"language", "zq"}});
        EXPECT_EQ(client.recvJson()["code"], "INVALID_CONFIG");
    }
    std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    EXPECT_NE(logs.find("Invalid start message"), std::string::npos) << "capture did not see the session logs";
    EXPECT_EQ(logs.find("zq"), std::string::npos) << logs;
}

TEST_F(StreamingSessionTest, ConfigErrorClosesTheConnectionAndReleasesTheModel) {
    cfg_.vad_model_path = "";   // the server cannot build the pipeline
    auto client = connectShared(startServer());
    client->sendJson({{"type", "start"}, {"protocol", 2}});
    EXPECT_EQ(client->recvJson()["code"], "CONFIG_ERROR");
    EXPECT_TRUE(serverClosesWithin(client, 3s));
    for (int i = 0; i < 50 && ModelCache::instance().refCount() != 0; ++i) std::this_thread::sleep_for(100ms);
    EXPECT_EQ(ModelCache::instance().refCount(), 0);
}

TEST_F(StreamingSessionTest, AFloodOfInvalidMessagesBeforeStartIsCut) {
    auto client = connectShared(startServer());
    try {
        for (int i = 0; i < 50; ++i) client->sendJson({{"type", "commit"}});
    } catch (...) {}
    EXPECT_TRUE(serverClosesWithin(client, 3s));
}

TEST_F(StreamingSessionTest, SecondStartIsRejectedAndEveryModelReferenceIsReleased) {
    auto port = startServer();
    {
        auto client = connect(port);
        client.start();
        client.sendJson({{"type", "start"}, {"protocol", 2}});
        EXPECT_EQ(client.recvJson()["code"], "ALREADY_STARTED");
        client.sendJson({{"type", "commit"}});
        EXPECT_EQ(client.recvJson()["type"], "final");
    }
    for (int i = 0; i < 50 && ModelCache::instance().refCount() != 0; ++i) std::this_thread::sleep_for(100ms);
    EXPECT_EQ(ModelCache::instance().refCount(), 0);
}

TEST_F(StreamingSessionTest, AudioOrCommitBeforeStartIsRejected) {
    auto client = connect(startServer());
    client.sendBinary({1, 2, 3, 4, 1, 2, 3, 4});
    EXPECT_EQ(client.recvJson()["code"], "NOT_STARTED");
    client.sendJson({{"type", "commit"}});
    EXPECT_EQ(client.recvJson()["code"], "NOT_STARTED");
}

TEST_F(StreamingSessionTest, JsonWithoutTypeAndUnknownType) {
    auto client = connect(startServer());
    client.sendJson({{"foo", "bar"}});
    EXPECT_EQ(client.recvJson()["code"], "INVALID_MESSAGE");
    client.start();
    client.sendJson({{"type", "unknown_foo"}});
    EXPECT_EQ(client.recvJson()["code"], "UNKNOWN_TYPE");
}

// ── Auth ────────────────────────────────────────────────────────────────────

TEST_F(StreamingSessionTest, StartWithoutOrWithAWrongTokenWhenAuthIsOn) {
    auto port = startServer(true);
    {
        auto client = connect(port);
        client.sendJson({{"type", "start"}, {"protocol", 2}});
        EXPECT_EQ(client.recvJson()["code"], "AUTH_REQUIRED");
    }
    {
        auto client = connect(port);
        client.sendJson({{"type", "start"}, {"protocol", 2}, {"token", "wrong-token"}});
        EXPECT_EQ(client.recvJson()["code"], "AUTH_FAILED");
    }
    {
        auto client = connect(port);
        client.start({{"token", "valid-token"}});
    }
}

// Logs must never contain any part of a client token, accepted or rejected.
TEST_F(StreamingSessionTest, LogsNeverContainTokenFragments) {
    auto port = startServer(true);
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    {
        auto rejected = connect(port);
        rejected.sendJson({{"type", "start"}, {"protocol", 2}, {"token", "zq9wrong-token"}});
        EXPECT_EQ(rejected.recvJson()["code"], "AUTH_FAILED");
    }
    {
        auto accepted = connect(port);
        accepted.start({{"token", "valid-token"}});
    }
    std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    EXPECT_NE(logs.find("Session ready"), std::string::npos) << "capture did not see the session logs";
    EXPECT_EQ(logs.find("zq9w"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("valid-"), std::string::npos) << logs;
}

// A malformed start must not leak the token through the JSON parser's error text.
TEST_F(StreamingSessionTest, ParseErrorNeverEchoesTheInput) {
    auto port = startServer(true);
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    {
        auto client = connect(port);
        client.sendText(std::string("{\"type\":\"start\",\"token\":\"zq9wleak") + '\x01');
        auto reply = client.recvJson();
        EXPECT_EQ(reply["code"], "PARSE_ERROR");
        EXPECT_EQ(reply.dump().find("zq9w"), std::string::npos);
    }
    std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    EXPECT_NE(logs.find("JSON parse error"), std::string::npos) << "capture did not see the session logs";
    EXPECT_EQ(logs.find("zq9w"), std::string::npos) << logs;
}

// Every JSON error is a PARSE_ERROR that keeps the session, never an exception that ends
// it; and the client's bytes never reach the logs (a number too large for a double is a
// parse error too, with a different exception type).
TEST_F(StreamingSessionTest, NumberOutOfRangeIsAParseErrorAndNeverLogged) {
    auto port = startServer(true);
    const std::string digits(3000, '7');
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    std::vector<std::string> codes;
    {
        auto client = connect(port);
        for (const std::string& raw : {std::string("1e500"), "1" + digits, R"({"type":"start","x":1)" + digits + "}"}) {
            client.sendText(raw);
            codes.push_back(client.recvJson().value("code", ""));
        }
    }
    std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    EXPECT_EQ(codes, std::vector<std::string>(3, "PARSE_ERROR"));
    EXPECT_EQ(logs.find(digits.substr(0, 40)), std::string::npos) << "the log repeats the client's digits";
    EXPECT_EQ(logs.find("1e500"), std::string::npos);
}

// Nesting deeper than any valid message is refused before it is built in memory.
TEST_F(StreamingSessionTest, NestingDeeperThanAnyMessageIsAParseError) {
    auto client = connect(startServer());
    client.sendText(std::string(100, '[') + std::string(100, ']'));
    EXPECT_EQ(client.recvJson()["code"], "PARSE_ERROR");
    client.sendText(R"({"type":"x","s":"[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[["})");   // inside a string: fine
    EXPECT_EQ(client.recvJson()["code"], "NOT_STARTED");
    client.sendText(R"({"type":"x","s":"\\\"[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[["})");   // escapes do not end it
    EXPECT_EQ(client.recvJson()["code"], "NOT_STARTED");
    std::string wide = "[";
    for (int i = 0; i < 5000; ++i) wide += "{},";
    client.sendText(wide + "{}]");   // shallow, but more values than any message holds
    EXPECT_EQ(client.recvJson()["code"], "PARSE_ERROR");
    client.start({{"replacements", {{{"id", "r1"}, {"from", "a"}, {"to", "b"}}}}});
}

TEST_F(StreamingSessionTest, NumberOutOfRangeAfterStartKeepsTheSession) {
    auto client = connect(startServer());
    client.start();
    client.sendText(R"({"type":"commit","n":1e500})");
    EXPECT_EQ(client.recvJson()["code"], "PARSE_ERROR");
    client.sendJson({{"type", "commit"}});
    EXPECT_EQ(client.recvJson()["type"], "final");
}

// `type` is client-controlled: it must never reach the logs, and a non-string
// `type` is an INVALID_MESSAGE, not a dead session.
TEST_F(StreamingSessionTest, MessageTypeNeverLoggedAndNonStringTypeRejected) {
    auto port = startServer();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    {
        auto client = connect(port);
        client.sendJson({{"type", "zq9w\n[ERROR] forged"}});
        EXPECT_EQ(client.recvJson()["code"], "NOT_STARTED");
        client.start();
        client.sendJson({{"type", "zq9w-unknown"}});
        EXPECT_EQ(client.recvJson()["code"], "UNKNOWN_TYPE");
        client.sendJson({{"type", 42}});
        EXPECT_EQ(client.recvJson()["code"], "INVALID_MESSAGE");
        client.sendJson({{"type", "commit"}});
        EXPECT_EQ(client.recvJson()["type"], "final");
    }
    std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    EXPECT_NE(logs.find("Unknown message type"), std::string::npos) << "capture did not see the session logs";
    EXPECT_EQ(logs.find("zq9w"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("forged"), std::string::npos) << logs;
}

// ── Limits and deadlines ────────────────────────────────────────────────────

TEST_F(StreamingSessionTest, BinaryFrameTooLargeClosesTheConnection) {
    auto client = connect(startServer());
    client.start();
    client.sendBinary(std::vector<unsigned char>(1 * 1024 * 1024 + 4, 0));
    EXPECT_ANY_THROW(client.recvJson());
}

TEST_F(StreamingSessionTest, OversizedTextBeforeStartClosesTheConnection) {
    auto client = connect(startServer(true));
    EXPECT_ANY_THROW({
        client.sendText(std::string(1 * 1024 * 1024 + 1, 'a'));
        client.recvJson();
    });
}

// jota-transcriber#68: a client that goes quiet without closing must not hold the connection.
TEST_F(StreamingSessionTest, IdleSessionForceClosedWithinTimeout) {
    cfg_.session_timeout_sec = 1;
    auto client = connectShared(startServer());
    client->start();
    EXPECT_TRUE(serverClosesWithin(client, 5s));
}

TEST_F(StreamingSessionTest, UnauthenticatedSessionClosedAfterAuthTimeout) {
    cfg_.auth_timeout_sec = 1;
    auto client = connectShared(startServer(true));
    EXPECT_TRUE(serverClosesWithin(client, 4s)) << "unauthenticated session outlived the 1 s auth timeout";
}

TEST_F(StreamingSessionTest, AuthenticatedSessionOutlivesAuthTimeout) {
    cfg_.auth_timeout_sec = 1;
    auto client = connect(startServer(true));
    client.start({{"token", "valid-token"}});
    std::this_thread::sleep_for(1800ms);
    client.sendJson({{"type", "commit"}});
    EXPECT_EQ(client.recvJson()["type"], "final");
}

// MAX_SESSION_SEC caps one utterance's audio, not the connection (D-M15).
TEST_F(StreamingSessionTest, AnUtteranceLongerThanTheCapIsRejected) {
    cfg_.max_session_sec = 1;
    auto client = connectShared(startServer());
    client->start();
    client->sendAudio(silence(0.8));
    client->sendJson({{"type", "commit"}});      // the count restarts at each utterance
    EXPECT_EQ(client->recvJson()["type"], "final");
    client->sendAudio(silence(0.8));
    client->sendJson({{"type", "commit"}});
    EXPECT_EQ(client->recvJson()["type"], "final");
    client->sendAudio(silence(1.5));
    std::string code;
    try { for (;;) { auto m = client->recvJson(); if (m["type"] == "error") code = m["code"]; } } catch (...) {}
    EXPECT_EQ(code, "UTTERANCE_TOO_LONG");
}

// ── Utterances (C3, C9, C29) ────────────────────────────────────────────────

TEST_F(StreamingSessionTest, CommitWithoutAudioGivesEmptyCompleteFinalsAndKeepsTheConnection) {
    auto client = connect(startServer());
    client.start();
    for (int u = 1; u <= 2; ++u) {
        client.sendJson({{"type", "commit"}});
        auto f = client.recvJson();
        EXPECT_EQ(f["type"], "final");
        EXPECT_EQ(f["utterance"], u);
        EXPECT_EQ(f["text"], "");
        EXPECT_EQ(f["complete"], true);
        EXPECT_FALSE(f.contains("reason"));
    }
}

TEST_F(StreamingSessionTest, SilenceAndNoiseProduceNothing) {
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.0f, 0.005f);
    std::vector<float> hiss(16000 * 6);
    for (auto& s : hiss) s = noise(rng);
    auto client = connect(startServer());
    client.start();
    client.sendAudio(concat({silence(6.0), hiss}));
    client.sendJson({{"type", "commit"}});
    auto msgs = client.recvUntilFinals(1);
    EXPECT_TRUE(ofType(msgs, "segment").empty());
    EXPECT_TRUE(ofType(msgs, "partial").empty());
    EXPECT_EQ(msgs.back()["text"], "");
}

TEST_F(StreamingSessionTest, TwoUtterancesOnOneConnectionEachAreTheirSegments) {
    useRealModel();
    auto client = connect(startServer());
    client.start({{"language", "en"}, {"partials", false}});
    for (int u = 1; u <= 2; ++u) {
        client.sendAudio(jfk_);
        client.sendJson({{"type", "commit"}});
        auto msgs = client.recvUntilFinals(1);
        std::string joined;
        int index = 0;
        for (const auto& s : ofType(msgs, "segment")) {
            EXPECT_EQ(s["utterance"], u);
            EXPECT_EQ(s["index"], index++);
            EXPECT_LT(s["start_ms"].get<int64_t>(), s["end_ms"].get<int64_t>());
            joined += s["text"].get<std::string>();
        }
        const auto& f = msgs.back();
        EXPECT_EQ(f["utterance"], u);
        EXPECT_EQ(f["complete"], true);
        // The segments never change; the final's `raw_text` is what they add up to.
        ASSERT_TRUE(f.contains("raw_text")) << f.dump();
        EXPECT_EQ(f["raw_text"], joined);
        const std::string text = f["text"];
        EXPECT_NE(text.find("country"), std::string::npos) << f.dump();
        // Said once, transcribed once: a cut encoder context made Whisper repeat chunks.
        EXPECT_EQ(text.find("Americans"), text.rfind("Americans")) << f.dump();
        EXPECT_NE(text.find("fellow"), std::string::npos) << f.dump();   // and the first words are there
        EXPECT_TRUE(ofType(msgs, "partial").empty());
    }
}

TEST_F(StreamingSessionTest, PartialsArriveWhileSpeakingAndNeverAfterTheFinal) {
    useRealModel();
    auto client = connect(startServer());
    client.start({{"language", "en"}});
    for (size_t i = 0; i < 16000 * 5; i += 1600) {   // 5 s at real-time pace
        std::vector<float> part(jfk_.begin() + i, jfk_.begin() + i + 1600);
        client.sendBinary(toBytes(part));
        std::this_thread::sleep_for(100ms);
    }
    client.sendJson({{"type", "commit"}});
    auto msgs = client.recvUntilFinals(1);
    EXPECT_FALSE(ofType(msgs, "partial").empty());
    for (const auto& p : ofType(msgs, "partial")) EXPECT_EQ(p["utterance"], 1);
    EXPECT_EQ(msgs.back()["type"], "final");
}

// ── Server-decided ends (C25, C26) ──────────────────────────────────────────

TEST_F(StreamingSessionTest, EndpointingEndsUtterancesWithoutACommit) {
    useRealModel();
    auto client = connect(startServer());
    client.start({{"language", "en"}, {"partials", false}, {"endpointing", {{"silence_ms", 1500}}}});
    client.sendAudio(concat({jfk_, silence(2.5), jfk_, silence(2.5)}));
    std::vector<json> finals;
    std::string text;
    while (text.find("country") == std::string::npos || finals.size() < 2) {
        auto msgs = client.recvUntilFinals(1);
        finals.push_back(msgs.back());
        text += msgs.back()["text"].get<std::string>();
        ASSERT_LT(finals.size(), 8u);
    }
    for (size_t i = 0; i < finals.size(); ++i) {
        EXPECT_EQ(finals[i]["reason"], "endpointing");
        EXPECT_EQ(finals[i]["complete"], true);
        EXPECT_EQ(finals[i]["utterance"], static_cast<int>(i) + 1);
    }
    client.sendJson({{"type", "commit"}});   // racing the last endpoint: empty, complete, no error
    auto last = client.recvJson();
    EXPECT_EQ(last["type"], "final");
    EXPECT_EQ(last["complete"], true);
}

TEST_F(StreamingSessionTest, SilenceSafetyNetClosesTheUtteranceAndKeepsItsText) {
    useRealModel();
    max_silence_ms_ = 2000;   // MAX_SILENCE_SEC, shortened for the test
    auto client = connect(startServer());
    client.start({{"language", "en"}, {"partials", false}});
    client.sendAudio(concat({jfk_, silence(3.0)}));
    auto msgs = client.recvUntilFinals(1);
    const auto& f = msgs.back();
    EXPECT_EQ(f["reason"], "silence_timeout");
    EXPECT_EQ(f["complete"], true);
    EXPECT_NE(f["text"].get<std::string>().find("country"), std::string::npos) << f.dump();
    client.sendJson({{"type", "commit"}});   // the connection is still open
    EXPECT_EQ(client.recvJson()["utterance"], 2);
}

// ── GPU pressure (C11, C12) ─────────────────────────────────────────────────

TEST_F(StreamingSessionTest, ReadingNeverWaitsForInferenceAndBusyIsReported) {
    useRealModel();
    InferenceLimiter::instance().setMaxConcurrency(1);
    auto held = std::make_unique<InferenceLimiter::Guard>();   // the GPU is taken
    auto client = connect(startServer());
    client.start({{"language", "en"}, {"partials", false}});
    client.sendAudio(jfk_);
    const auto t0 = std::chrono::steady_clock::now();
    client.sendJson({{"type", "zq-unknown"}});
    std::vector<json> msgs;
    for (;;) {
        msgs.push_back(client.recvJson());
        if (msgs.back()["type"] == "error") break;
    }
    EXPECT_LT(std::chrono::steady_clock::now() - t0, 1s) << "the read loop waited for inference";
    EXPECT_EQ(msgs.back()["code"], "UNKNOWN_TYPE");
    held.reset();
    client.sendJson({{"type", "commit"}});
    auto rest = client.recvUntilFinals(1);
    msgs.insert(msgs.end(), rest.begin(), rest.end());
    auto status = ofType(msgs, "status");
    ASSERT_GE(status.size(), 2u);
    EXPECT_EQ(status.front()["state"], "busy");
    EXPECT_EQ(status.back()["state"], "ok");
    EXPECT_EQ(msgs.back()["complete"], true);
}

// A frame that is not whole float32 samples cannot be used: it is dropped, and the
// utterance says so (complete:false), never a final that looks whole.
TEST_F(StreamingSessionTest, AFrameNotMadeOfWholeSamplesMakesTheFinalIncomplete) {
    auto client = connect(startServer());
    client.start({{"partials", false}});
    client.sendBinary({});   // an empty frame loses nothing
    client.sendJson({{"type", "commit"}});
    EXPECT_EQ(client.recvUntilFinals(1).back()["complete"], true);
    std::vector<unsigned char> frame = toBytes(silence(1.0));
    frame.resize(frame.size() + 2);   // 2 bytes over: not a multiple of 4
    client.sendBinary(frame);
    client.sendJson({{"type", "commit"}});
    auto f = client.recvUntilFinals(1).back();
    EXPECT_EQ(f["complete"], false) << f.dump();
    EXPECT_EQ(f["reason"], "invalid_audio") << f.dump();
    client.sendJson({{"type", "commit"}});   // the next utterance starts whole again
    EXPECT_EQ(client.recvUntilFinals(1).back()["complete"], true);
}

TEST_F(StreamingSessionTest, NoGpuInTimeGivesAnIncompleteFinal) {
    useRealModel();
    chunk_slot_timeout_ = 300ms;
    InferenceLimiter::instance().setMaxConcurrency(1);
    InferenceLimiter::Guard held;
    auto client = connect(startServer());
    client.start({{"language", "en"}, {"partials", false}});
    client.sendAudio(jfk_);
    client.sendJson({{"type", "commit"}});
    auto f = client.recvUntilFinals(1).back();
    EXPECT_EQ(f["complete"], false);
    EXPECT_EQ(f["reason"], "gpu_timeout");
}

// A chunk cut at its longest (20 s) plus the few seconds after it wait while the worker ends what it
// was doing: that is normal dictation without pauses, not a client to stop.
TEST_F(StreamingSessionTest, ALongChunkAndTheNextOneWaitWithoutLosingAudio) {
    useRealModel();
    InferenceLimiter::instance().setMaxConcurrency(1);
    auto held = std::make_unique<InferenceLimiter::Guard>();
    auto client = connect(startServer());
    client.start({{"language", "en"}, {"partials", false}});
    client.sendAudio(concat({jfk_, jfk_, jfk_}));   // ~33 s of speech, nothing decoded yet
    std::this_thread::sleep_for(1s);                // all of it read before the GPU frees up
    held.reset();
    client.sendJson({{"type", "commit"}});
    const auto msgs = client.recvUntilFinals(1);
    EXPECT_TRUE(ofType(msgs, "flow_control").empty());
    EXPECT_TRUE(ofType(msgs, "warning").empty());
    EXPECT_EQ(msgs.back()["complete"], true);
}

TEST_F(StreamingSessionTest, BackPressurePausesThenResumesWhenTheQueueDrains) {
    useRealModel();
    InferenceLimiter::instance().setMaxConcurrency(1);
    auto held = std::make_unique<InferenceLimiter::Guard>();
    auto client = connect(startServer());
    client.start({{"language", "en"}, {"partials", false}});
    client.sendAudio(concat({jfk_, jfk_, jfk_, jfk_, jfk_, jfk_}));   // ~66 s of speech, nothing decoded yet
    std::vector<json> msgs;
    while (ofType(msgs, "flow_control").empty()) msgs.push_back(client.recvJson());
    EXPECT_EQ(ofType(msgs, "flow_control").front()["action"], "pause");
    held.reset();                                          // the GPU frees up
    // resume comes with the next audio frame once the queue has drained below 20 s.
    std::atomic<bool> resumed{false};
    std::thread keep_sending([&] {
        try {
            for (int i = 0; i < 300 && !resumed; ++i) {
                client.sendAudio(silence(0.1));
                std::this_thread::sleep_for(100ms);
            }
        } catch (const std::exception&) {}   // the server closed: the reads below report it
    });
    // Joined on every path: a read that throws must not destroy a joinable thread
    // (std::terminate, which aborted the whole test binary).
    struct JoinOnExit {
        std::thread& t;
        std::atomic<bool>& stop;
        ~JoinOnExit() { stop = true; if (t.joinable()) t.join(); }
    } join_on_exit{keep_sending, resumed};
    while (ofType(msgs, "flow_control").size() < 2) msgs.push_back(client.recvJson());
    resumed = true;
    EXPECT_EQ(ofType(msgs, "flow_control").back()["action"], "resume");
    EXPECT_FALSE(ofType(msgs, "warning").empty());
    EXPECT_EQ(ofType(msgs, "warning").back()["code"], "buffer_full");
    client.sendJson({{"type", "commit"}});
    auto rest = client.recvUntilFinals(1);
    EXPECT_EQ(rest.back()["complete"], false);          // dropped audio is reported as lost
    EXPECT_EQ(rest.back()["reason"], "buffer_full");
}

// The limit is checked when a frame arrives after the 3 s window: sleeping past it
// makes the check happen, whatever the host load.
TEST_F(StreamingSessionTest, InputRateLimitClosesAClientThatSendsTooFast) {
    cfg_.max_input_bytes_per_window = 64 * 1024;
    auto client = connect(startServer());
    client.start({{"partials", false}});
    client.sendAudio(silence(2.0));          // 128 KB, twice the limit
    std::this_thread::sleep_for(3100ms);
    client.sendAudio(silence(0.1));
    EXPECT_THROW({ for (;;) client.recvJson(); }, std::exception);
    EXPECT_EQ(client.closeReason(), "Rate limit exceeded");
}

TEST_F(StreamingSessionTest, FloodingCommitsWhileTheGpuIsBusyClosesTheConnection) {
    useRealModel();
    InferenceLimiter::instance().setMaxConcurrency(1);
    InferenceLimiter::Guard held;                          // the worker waits on the first chunk
    auto client = connectShared(startServer());
    client->start({{"language", "en"}, {"partials", false}});
    client->sendAudio(jfk_);
    try {
        for (int i = 0; i < 400; ++i) client->sendJson({{"type", "commit"}});
    } catch (...) {}   // the server may cut the connection mid-flood
    EXPECT_TRUE(serverClosesWithin(client, 5s)) << "pending finals grew without bound";
}

// C22: the decode queue of every session together protects the GPU.
TEST_F(StreamingSessionTest, AFullGlobalQueueRejectsStartsAndDropsAudioExplicitly) {
    useRealModel();
    cfg_.max_queued_audio_sec = 30;
    auto port = startServer();
    auto started = connect(port);
    started.start({{"language", "en"}, {"partials", false}});

    InferenceStats::instance().addQueued(16000 * 60);      // other sessions fill the queue
    struct Drain { ~Drain() { InferenceStats::instance().addQueued(-16000 * 60); } } drain;

    auto late = connect(port);
    late.sendJson({{"type", "start"}, {"protocol", 2}});
    EXPECT_EQ(late.recvJson()["code"], "QUEUE_FULL");

    started.sendAudio(jfk_);
    started.sendJson({{"type", "commit"}});
    auto msgs = started.recvUntilFinals(1);
    EXPECT_EQ(ofType(msgs, "flow_control").front()["action"], "pause");
    EXPECT_EQ(msgs.back()["complete"], false);
    EXPECT_EQ(msgs.back()["reason"], "queue_full");
    const std::string m = InferenceStats::instance().getMetrics();
    EXPECT_NE(m.find("transcription_rejected_total{reason=\"queue_full\"}"), std::string::npos) << m;
}

TEST_F(StreamingSessionTest, ReplacementsChangeSegmentsAndFinalAndAreReported) {
    useRealModel();
    auto client = connect(startServer());
    client.start({{"language", "en"}, {"partials", false},
                  {"replacements", {{{"id", "r-country"}, {"from", "country"}, {"to", "patria"}}}}});
    client.sendAudio(jfk_);
    client.sendJson({{"type", "commit"}});
    auto msgs = client.recvUntilFinals(1);
    const auto& f = msgs.back();
    const std::string text = f["text"];
    EXPECT_NE(text.find("patria"), std::string::npos) << text;
    EXPECT_EQ(text.find("country"), std::string::npos) << text;
    EXPECT_EQ(f["applied_replacements"], json({"r-country"}));
    for (const auto& s : ofType(msgs, "segment")) {
        EXPECT_EQ(s["text"].get<std::string>().find("country"), std::string::npos) << s.dump();
    }
}

// literal mode: the text is the raw text, nothing is edited.
TEST_F(StreamingSessionTest, LiteralModeKeepsTheFinalTextEqualToRawText) {
    useRealModel();
    auto client = connect(startServer());
    client.start({{"language", "en"}, {"partials", false}, {"text_mode", "literal"}});
    client.sendAudio(jfk_);
    client.sendJson({{"type", "commit"}});
    auto msgs = client.recvUntilFinals(1);
    const auto& f = msgs.back();
    ASSERT_TRUE(f.contains("raw_text")) << f.dump();
    EXPECT_EQ(f["text"], f["raw_text"]);
    EXPECT_FALSE(f.contains("edits"));
    std::string joined;
    for (const auto& s : ofType(msgs, "segment")) joined += s["text"].get<std::string>();
    EXPECT_EQ(f["text"], joined);
}

// Vocabulary and replacements are personal data: never in the logs.
TEST_F(StreamingSessionTest, LogsNeverContainVocabularyOrReplacements) {
    useRealModel();
    auto port = startServer();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    {
        auto client = connect(port);
        client.start({{"language", "en"}, {"partials", false}, {"vocabulary", {"Zqxvocabterm"}},
                      {"replacements", {{{"id", "r1"}, {"from", "country"}, {"to", "Zqxreplaced"}}}}});
        client.sendAudio(jfk_);
        client.sendJson({{"type", "commit"}});
        client.recvUntilFinals(1);
    }
    std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    EXPECT_NE(logs.find("vocabulary=1, replacements=1"), std::string::npos) << "capture did not see the session logs";
    EXPECT_EQ(logs.find("Zqxvocabterm"), std::string::npos);
    EXPECT_EQ(logs.find("Zqxreplaced"), std::string::npos);
}

// Transcripts are personal data: they reach the client but never the logs.
TEST_F(StreamingSessionTest, LogsNeverContainTranscriptText) {
    useRealModel();
    auto port = startServer();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    std::string final_text;
    {
        auto client = connect(port);
        client.start({{"language", "en"}});
        client.sendAudio(jfk_);
        client.sendJson({{"type", "commit"}});
        final_text = client.recvUntilFinals(1).back()["text"];
    }
    std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    ASSERT_NE(final_text.find("country"), std::string::npos) << final_text;
    EXPECT_NE(logs.find("Final (utterance="), std::string::npos) << "capture did not see the session logs";
    EXPECT_EQ(logs.find("country"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("Americans"), std::string::npos) << logs;
}

// The text clean-up works on personal data: the logs get counts, never raw_text, text or edits.
TEST_F(StreamingSessionTest, LogsNeverContainRawTextOrEditsInCleanMode) {
    useRealModel();
    auto port = startServer();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    json final_msg;
    {
        auto client = connect(port);
        client.start({{"language", "en"}, {"partials", false}, {"text_mode", "clean"},
                      {"vocabulary", {"Zqxvocabterm"}}});
        client.sendAudio(jfk_);
        client.sendJson({{"type", "commit"}});
        final_msg = client.recvUntilFinals(1).back();
    }
    std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    ASSERT_TRUE(final_msg.contains("raw_text")) << final_msg.dump();
    EXPECT_NE(logs.find("text_mode=clean"), std::string::npos) << "capture did not see the session logs";
    EXPECT_NE(logs.find("raw_len="), std::string::npos) << logs;
    EXPECT_NE(logs.find("edits="), std::string::npos) << logs;
    EXPECT_EQ(logs.find("country"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("fellow"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("Zqxvocabterm"), std::string::npos) << logs;
}

// ── Segmenter configuration ─────────────────────────────────────────────────

// Partials must not shorten the forced cut (10 s chunks lost words at their edges).
TEST(SegmenterConfig, ForcedCutIs20sWithOrWithoutPartials) {
    for (bool partials : {true, false}) {
        ServerConfig cfg;
        cfg.vad_threshold = 0.6f;
        SessionOptions opts;
        opts.partials = partials;
        opts.endpoint_ms = 1000;
        const auto sc = segmenterConfig(cfg, opts, 45000);   // not the Config defaults
        EXPECT_EQ(sc.max_chunk_ms, 20000) << "partials=" << partials;
        EXPECT_FLOAT_EQ(sc.threshold, 0.6f);
        EXPECT_EQ(sc.endpoint_silence_ms, 1000);
        EXPECT_EQ(sc.max_silence_ms, 45000);
    }
}

// X3 (C5): the style prompt only goes in with a vocabulary, between the server's and the
// client's prompts; the vocabulary stays last so a long prompt never cuts it.
TEST(InitialPrompt, StylePromptOnlyWithAVocabulary) {
    EXPECT_EQ(composeInitialPrompt("", "Estilo.", "", ""), "");
    EXPECT_EQ(composeInitialPrompt("Srv.", "Estilo.", "Cli.", ""), "Srv. Cli.");
    EXPECT_EQ(composeInitialPrompt("", "Estilo.", "", "Glosario: a."), "Estilo. Glosario: a.");
    EXPECT_EQ(composeInitialPrompt("Srv.", "Estilo.", "Cli.", "Glosario: a."), "Srv. Estilo. Cli. Glosario: a.");
}

TEST(InitialPrompt, WithoutAStylePromptNothingChanges) {
    EXPECT_EQ(composeInitialPrompt("Srv.", "", "Cli.", "Glosario: a."), "Srv. Cli. Glosario: a.");
    EXPECT_EQ(composeInitialPrompt("", "", "", "Glosario: a."), "Glosario: a.");
    EXPECT_EQ(composeInitialPrompt("Srv.", "", "", ""), "Srv.");
}

// ── Usage data (X5): text pairs kept only with consent ──────────────────────

namespace {
const std::string kSubject = "zq7subject_0123456789ABCDEF-xyz";   // 31 chars, unmistakable in a log

std::vector<std::filesystem::path> storedFiles(const std::filesystem::path& root) {
    std::vector<std::filesystem::path> out;
    if (!std::filesystem::exists(root)) return out;
    for (const auto& e : std::filesystem::recursive_directory_iterator(root)) {
        if (e.is_regular_file()) out.push_back(e.path());
    }
    return out;
}
}  // namespace

class UsageDataSessionTest : public StreamingSessionTest {
protected:
    void SetUp() override {
        StreamingSessionTest::SetUp();
        static int n = 0;
        dir_ = std::filesystem::temp_directory_path() / ("x5-session-" + std::to_string(::getpid()) + "-" + std::to_string(n++));
        std::filesystem::remove_all(dir_);
    }
    void TearDown() override {
        StreamingSessionTest::TearDown();
        usage_store_.reset();
        std::filesystem::remove_all(dir_);
    }
    void openStore(uint64_t max_bytes = 1ull << 30) {
        UsageStore::Config c;
        c.dir = dir_.string();
        c.max_bytes = max_bytes;
        usage_store_ = std::make_shared<UsageStore>(c);
    }
    /// One utterance of jfk.wav, committed; returns the final.
    json dictate(WsTestClient& client) {
        client.sendAudio(jfk_);
        client.sendJson({{"type", "commit"}});
        return client.recvUntilFinals(1).back();
    }
    /// Waits for the worker thread to write the record that follows the final.
    bool waitForRecords(size_t n) {
        for (int i = 0; i < 50; ++i) {
            if (storedFiles(dir_).size() >= n) return true;
            std::this_thread::sleep_for(100ms);
        }
        return false;
    }
    std::filesystem::path dir_;
};

TEST_F(UsageDataSessionTest, ConsentAndSubjectStoreOneRecordPerFinalWithoutAudio) {
    useRealModel();
    openStore();
    auto client = connect(startServer());
    client.sendJson({{"type", "start"}, {"protocol", 2}, {"language", "en"}, {"partials", false},
                     {"subject", kSubject}, {"data_consent", true}, {"vocabulary", {"Zorbalux"}}});
    const auto ready = client.recvJson();
    ASSERT_EQ(ready["type"], "ready") << ready.dump();
    EXPECT_EQ(ready["config"]["data_collection"], true);
    EXPECT_EQ(ready.dump().find(kSubject), std::string::npos);   // the subject is never echoed

    const json f1 = dictate(client);
    ASSERT_FALSE(f1["raw_text"].get<std::string>().empty());
    const json f2 = dictate(client);
    ASSERT_TRUE(waitForRecords(2));
    std::this_thread::sleep_for(200ms);
    EXPECT_EQ(storedFiles(dir_).size(), 2u);

    const auto out = usage_store_->exportSubject(kSubject);
    ASSERT_TRUE(out.has_value());
    ASSERT_EQ((*out)["records"].size(), 2u);
    const auto& r = (*out)["records"][0];
    EXPECT_EQ(r["raw_text"], f1["raw_text"]);
    EXPECT_EQ(r["text"], f1["text"]);
    EXPECT_EQ(r["vocabulary_used"], 1);
    EXPECT_EQ(r["subject"], kSubject);
    EXPECT_GT(r["timestamp_ms"].get<int64_t>(), 1'700'000'000'000);
    EXPECT_EQ(r["complete"], true);
    EXPECT_TRUE(r["edits"].is_array());
    for (const char* key : {"audio", "pcm", "wav", "samples", "vocabulary"}) EXPECT_FALSE(r.contains(key)) << key;
    EXPECT_EQ((*out)["records"][1]["raw_text"], f2["raw_text"]);
}

TEST_F(UsageDataSessionTest, NothingIsStoredWithoutConsentSubjectOrStore) {
    useRealModel();
    openStore();
    const auto port = startServer();
    const std::vector<json> variants = {
        {{"subject", kSubject}},                                   // no consent
        {{"subject", kSubject}, {"data_consent", false}},          // consent refused
        {{"data_consent", true}},                                  // consent but no subject
    };
    for (const auto& extra : variants) {
        auto client = connect(port);
        json start = {{"language", "en"}, {"partials", false}};
        start.update(extra);
        client.start(start);
        dictate(client);
    }
    std::this_thread::sleep_for(500ms);
    EXPECT_TRUE(storedFiles(dir_).empty());

    // Store off: consent and subject alone do nothing, and ready says so.
    usage_store_.reset();
    auto client = connect(port);
    client.sendJson({{"type", "start"}, {"protocol", 2}, {"language", "en"}, {"partials", false},
                     {"subject", kSubject}, {"data_consent", true}});
    const auto ready = client.recvJson();
    ASSERT_EQ(ready["type"], "ready");
    EXPECT_EQ(ready["config"]["data_collection"], false);
    dictate(client);
    std::this_thread::sleep_for(300ms);
    EXPECT_TRUE(storedFiles(dir_).empty());
}

TEST_F(UsageDataSessionTest, ReadyEchoesFalseByDefault) {
    openStore();
    auto client = connect(startServer());
    client.sendJson({{"type", "start"}, {"protocol", 2}, {"subject", kSubject}});
    const auto ready = client.recvJson();
    ASSERT_EQ(ready["type"], "ready") << ready.dump();
    EXPECT_EQ(ready["config"]["data_collection"], false);
}

TEST_F(UsageDataSessionTest, InvalidSubjectOrConsentIsRejectedAndNothingIsCreated) {
    openStore();
    auto client = connect(startServer());
    const std::vector<json> bad = {
        {{"subject", "../../../../etc/passwd"}, {"data_consent", true}},
        {{"subject", "../" + std::string(20, 'a')}, {"data_consent", true}},
        {{"subject", std::string(20, 'a') + "/" + std::string(20, 'b')}},
        {{"subject", "short"}},
        {{"subject", ""}},
        {{"subject", std::string(129, 'a')}},
        {{"subject", std::string(15, 'a')}},
        {{"subject", 12345678901234567LL}},
        {{"subject", nullptr}},
        {{"subject", {std::string(20, 'a')}}},
        {{"subject", std::string(20, 'a') + "\n"}},
        {{"subject", std::string(20, 'a') + ".json"}},
        {{"subject", kSubject}, {"data_consent", "true"}},
        {{"subject", kSubject}, {"data_consent", 1}},
        {{"subject", kSubject}, {"data_consent", nullptr}},
    };
    for (const auto& extra : bad) {
        json msg = {{"type", "start"}, {"protocol", 2}};
        msg.update(extra);
        client.sendJson(msg);
        const auto reply = client.recvJson();
        EXPECT_EQ(reply["code"], "INVALID_CONFIG") << extra.dump();
    }
    EXPECT_TRUE(storedFiles(dir_).empty());
    EXPECT_FALSE(std::filesystem::exists(dir_.parent_path() / "etc"));
    client.start({{"subject", std::string(16, 'a')}, {"data_consent", true}});   // the edge is valid
}

// C7: neither the subject, nor the texts, nor the vocabulary or the replacements reach the logs.
TEST_F(UsageDataSessionTest, LogsNeverContainSubjectTextsVocabularyOrReplacements) {
    useRealModel();
    openStore();
    const auto port = startServer();
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    json final_msg;
    {
        auto client = connect(port);
        client.sendJson({{"type", "start"}, {"protocol", 2}, {"language", "en"}, {"partials", false},
                         {"subject", kSubject}, {"data_consent", true},
                         {"vocabulary", {"Zorbalux"}},
                         {"replacements", {{{"id", "r1"}, {"from", "Americans"}, {"to", "Qwertyuiops"}}}}});
        ASSERT_EQ(client.recvJson()["type"], "ready");
        final_msg = dictate(client);
        ASSERT_TRUE(waitForRecords(1));
    }
    std::this_thread::sleep_for(200ms);
    // A rejected subject too: the error and the log must not echo it.
    {
        auto client = connect(port);
        client.sendJson({{"type", "start"}, {"protocol", 2}, {"subject", "zq9bad/../subject-with-more-text"}});
        EXPECT_EQ(client.recvJson()["code"], "INVALID_CONFIG");
    }
    const std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    EXPECT_NE(logs.find("Final ("), std::string::npos) << "capture did not see the session logs";
    EXPECT_NE(logs.find("data_collection=on"), std::string::npos);
    EXPECT_EQ(logs.find(kSubject), std::string::npos) << logs;
    EXPECT_EQ(logs.find("zq7subject"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("zq9bad"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("Zorbalux"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("Qwertyuiops"), std::string::npos) << logs;
    ASSERT_FALSE(final_msg["raw_text"].get<std::string>().empty());
    for (const char* word : {"fellow", "country", "Qwerty"}) {
        if (final_msg["raw_text"].get<std::string>().find(word) != std::string::npos) {
            EXPECT_EQ(logs.find(word), std::string::npos) << word << "\n" << logs;
        }
    }
    EXPECT_EQ(logs.find(final_msg["raw_text"].get<std::string>().substr(0, 20)), std::string::npos) << logs;
}

TEST_F(UsageDataSessionTest, FullStoreDropsTheRecordAndCountsItWithoutTheSubject) {
    useRealModel();
    openStore(/*max_bytes=*/10);   // nothing fits
    auto client = connect(startServer());
    client.start({{"language", "en"}, {"partials", false}, {"subject", kSubject}, {"data_consent", true}});
    const std::string before = InferenceStats::instance().getMetrics();
    dictate(client);
    std::string metrics;
    for (int i = 0; i < 50; ++i) {
        metrics = InferenceStats::instance().getMetrics();
        if (metrics != before && metrics.find("usage_store_full") != std::string::npos) break;
        std::this_thread::sleep_for(100ms);
    }
    EXPECT_NE(metrics.find("transcription_rejected_total{reason=\"usage_store_full\"}"), std::string::npos) << metrics;
    EXPECT_EQ(metrics.find(kSubject), std::string::npos);
    EXPECT_TRUE(storedFiles(dir_).empty());
}

TEST_F(UsageDataSessionTest, AnEraseWhileTheSessionIsOpenStopsItsRecordsAndANewSessionStoresAgain) {
    useRealModel();
    openStore();
    const auto port = startServer();
    auto client = connect(port);
    client.start({{"language", "en"}, {"partials", false}, {"subject", kSubject}, {"data_consent", true}});
    dictate(client);
    ASSERT_TRUE(waitForRecords(1));

    usage_store_->eraseSubject(kSubject);   // what DELETE /v1/data/{subject} does
    EXPECT_TRUE(storedFiles(dir_).empty());
    const std::string before = InferenceStats::instance().getMetrics();
    dictate(client);                         // the same open session, consent still on
    for (int i = 0; i < 50 && InferenceStats::instance().getMetrics() == before; ++i) std::this_thread::sleep_for(100ms);
    EXPECT_TRUE(storedFiles(dir_).empty());
    const std::string metrics = InferenceStats::instance().getMetrics();
    EXPECT_NE(metrics.find("transcription_rejected_total{reason=\"usage_store_erased\"}"), std::string::npos) << metrics;
    EXPECT_EQ(metrics.find(kSubject), std::string::npos);

    std::this_thread::sleep_for(20ms);
    auto fresh = connect(port);
    fresh.start({{"language", "en"}, {"partials", false}, {"subject", kSubject}, {"data_consent", true}});
    dictate(fresh);
    EXPECT_TRUE(waitForRecords(1));
}
