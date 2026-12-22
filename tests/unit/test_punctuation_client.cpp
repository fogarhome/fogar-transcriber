#include <gtest/gtest.h>

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <boost/asio.hpp>

#include "server/PunctuationClient.h"
#include "server/SessionOptions.h"

using namespace std::chrono_literals;
using boost::asio::ip::tcp;

namespace {

std::string words(int n, const std::string& word = "palabra") {
    std::string s;
    for (int i = 0; i < n; ++i) s += (i ? " " : "") + word;
    return s;
}

std::string ok(const std::string& body) {
    return "HTTP/1.1 200 OK\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

/// Accepts `connections` clients on a free loopback port and gives each one to `serve`.
class FakeService {
public:
    FakeService(int connections, std::function<void(tcp::socket&)> serve)
        : acceptor_(io_, {boost::asio::ip::address_v4::loopback(), 0}) {
        port = acceptor_.local_endpoint().port();
        for (int i = 0; i < connections; ++i) {
            threads_.emplace_back([this, serve] {
                boost::system::error_code ec;
                tcp::socket s(io_);
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    acceptor_.accept(s, ec);
                }
                if (!ec) serve(s);
            });
        }
    }
    ~FakeService() { for (auto& t : threads_) t.join(); }
    uint16_t port;

private:
    boost::asio::io_context io_;
    tcp::acceptor acceptor_;
    std::mutex mutex_;
    std::vector<std::thread> threads_;
};

void answer(tcp::socket& s, const std::string& response) {
    boost::system::error_code ec;
    boost::asio::streambuf in;
    boost::asio::read_until(s, in, "\r\n\r\n", ec);
    boost::asio::write(s, boost::asio::buffer(response), ec);
    s.shutdown(tcp::socket::shutdown_send, ec);
    char rest[4096];
    while (!ec) s.read_some(boost::asio::buffer(rest), ec);   // until the client closes
}

std::string refineWith(const std::string& text, const std::string& response) {
    FakeService service(1, [&](tcp::socket& s) { answer(s, response); });
    return PunctuationClient(service.port).refine(text, {});
}

}  // namespace

TEST(PunctuationClient, OnlyLongAndAlmostBareTextsNeedIt) {
    EXPECT_TRUE(PunctuationClient::needsPunctuation(words(30)));
    EXPECT_FALSE(PunctuationClient::needsPunctuation(words(29)));
    EXPECT_TRUE(PunctuationClient::needsPunctuation(words(39) + " fin."));    // 1 of 40
    EXPECT_FALSE(PunctuationClient::needsPunctuation(words(19) + ", " + words(20) + " fin."));   // 2 of 40 = 5 %
    EXPECT_FALSE(PunctuationClient::needsPunctuation(words(2000)));           // too long: it would be late
    EXPECT_FALSE(PunctuationClient::needsPunctuation(""));
    EXPECT_FALSE(PunctuationClient::needsPunctuation(words(29) + " - -"));    // dashes are no words
}

TEST(PunctuationClient, MergeTakesMarksAndCapitalsOnly) {
    const auto merge = PunctuationClient::merge;
    EXPECT_EQ(merge("vale y qué hacemos", "Vale. ¿Y qué hacemos?", {}), "Vale. ¿Y qué hacemos?");
    EXPECT_EQ(merge("ánimo «ya» sigue", "Ánimo, «ya», sigue.", {}), "Ánimo, «ya», sigue.");
    // spaces and line breaks are the original's, whatever the answer does with them
    EXPECT_EQ(merge("- pan\n- leche  fría ", "- pan - leche fría.", {}), "- pan\n- leche  fría. ");
    // a one-word vocabulary term keeps its form; the words of a longer one are ordinary words
    EXPECT_EQ(merge("pues usa npm", "Pues usa Npm.", {"npm", "pues nada"}), "Pues usa npm.");
    EXPECT_EQ(merge("", "", {}), "");
}

TEST(PunctuationClient, MergeRejectsAnythingElse) {
    for (const char* bad : {"Hola qué", "Hola qué tal vas", "Hola que tal.", "HOLA qué tal", "Hola qué tal...",
                            "Hola qué tal!", "«Hola qué tal", "", "Hola quétal"}) {
        EXPECT_EQ(PunctuationClient::merge("hola qué tal", bad, {}), std::nullopt) << bad;
    }
    EXPECT_EQ(PunctuationClient::merge("Hola, qué tal", "Hola qué tal", {}), std::nullopt);   // a mark was removed
    EXPECT_EQ(PunctuationClient::merge("Hola", "hola", {}), std::nullopt);                    // a capital was removed
}

TEST(PunctuationClient, AppliesTheAnswer) {
    const std::string text = words(30);
    EXPECT_EQ(refineWith(text, ok("Palabra, " + words(29) + ".")), "Palabra, " + words(29) + ".");
}

TEST(PunctuationClient, KeepsTheTextOnABadAnswer) {
    const std::string text = words(30);
    EXPECT_EQ(refineWith(text, ok("otra cosa")), text);
    EXPECT_EQ(refineWith(text, "HTTP/1.1 500 Error\r\nContent-Length: 0\r\n\r\n"), text);
    EXPECT_EQ(refineWith(text, "garbage\r\n\r\n"), text);
    EXPECT_EQ(refineWith(text, ok(std::string(PunctuationClient::MAX_BYTES * 3 + 1, 'a'))), text);
    EXPECT_EQ(refineWith(text, ""), text);   // closed without an answer
}

TEST(PunctuationClient, KeepsTheTextWhenNobodyListens) {
    boost::asio::io_context io;
    tcp::acceptor closed(io, {boost::asio::ip::address_v4::loopback(), 0});
    const uint16_t port = closed.local_endpoint().port();
    closed.close();
    EXPECT_EQ(PunctuationClient(port).refine(words(30), {}), words(30));
}

// A service that accepts and never answers: the deadline ends the request, the slots come back,
// and a third request at the same time does not wait at all.
TEST(PunctuationClient, AHungServiceIsBoundedAndGivesTheSlotsBack) {
    using clock = std::chrono::steady_clock;
    {
        FakeService hung(2, [](tcp::socket& s) {
            boost::system::error_code ec;
            char rest[4096];
            while (!ec) s.read_some(boost::asio::buffer(rest), ec);
        });
        PunctuationClient client(hung.port);
        const auto start = clock::now();
        std::thread a([&] { EXPECT_EQ(client.refine(words(30), {}), words(30)); });
        std::thread b([&] { EXPECT_EQ(client.refine(words(30), {}), words(30)); });
        std::this_thread::sleep_for(300ms);
        const auto third = clock::now();
        EXPECT_EQ(client.refine(words(30), {}), words(30));
        EXPECT_LT(clock::now() - third, 500ms);
        a.join();
        b.join();
        EXPECT_GE(clock::now() - start, PunctuationClient::TIMEOUT - 100ms);
        EXPECT_LT(clock::now() - start, PunctuationClient::TIMEOUT + 1500ms);
    }
    EXPECT_EQ(refineWith(words(30), ok("Palabra " + words(29))), "Palabra " + words(29));
}

TEST(PunctuationClient, OnlyForSpanishAndOnlyWhenConfigured) {
    ServerConfig cfg;
    EXPECT_EQ(makeTextRefiner(cfg, "es"), nullptr);
    cfg.punctuation_port = 8007;
    EXPECT_NE(makeTextRefiner(cfg, "es"), nullptr);
    EXPECT_EQ(makeTextRefiner(cfg, "en"), nullptr);
    EXPECT_EQ(makeTextRefiner(cfg, "auto"), nullptr);
}
