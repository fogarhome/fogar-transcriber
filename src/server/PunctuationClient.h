#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <boost/asio.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>

#include "log/Log.h"
#include "text/TextPipeline.h"
#include "text/TextRefiner.h"

/// Punctuates the finals that Whisper left almost bare (long run-on dictation), with the local
/// service in punctuation/. It only ever talks to 127.0.0.1, and it takes marks and capitals from
/// the answer, never words. The texts are personal data: only counts are logged.
class PunctuationClient : public text::TextRefiner {
public:
    static constexpr std::chrono::milliseconds TIMEOUT{1500};
    static constexpr size_t MIN_WORDS = 30;
    static constexpr size_t MIN_MARKED_PERCENT = 5;   // real dictations: bare ones had 0-3.5, good ones 7 or more
    static constexpr size_t MAX_BYTES = 6 * 1024;     // ~7 min of speech, about 0.8 s of work
    static constexpr int MAX_IN_FLIGHT = 2;           // all sessions: each one holds a detached thread

    explicit PunctuationClient(uint16_t port) : port_(port) {}

    std::string refine(const std::string& text, const std::vector<std::string>& vocabulary) override {
        if (!needsPunctuation(text)) return text;
        Slot slot;
        if (!slot.taken) {
            Log::warn("Punctuation skipped: too many in flight");
            return text;
        }
        std::string answer;
        try {
            answer = post(text);
        } catch (const std::exception&) {
            Log::warn("Punctuation unavailable: the final keeps its text");
            return text;
        }
        const auto merged = merge(text, answer, vocabulary);
        if (!merged) {
            Log::warn("Punctuation rejected: the answer changed more than marks and capitals");
            return text;
        }
        Log::info("Punctuation applied: " + std::to_string(text.size()) + " -> " +
                  std::to_string(merged->size()) + " bytes");
        return *merged;
    }

    /// Long enough, and with too few words that carry a mark.
    static bool needsPunctuation(const std::string& text) {
        if (text.size() > MAX_BYTES) return false;
        size_t words = 0, marked = 0;
        for (const auto& t : text::pipeline_detail::tokens(text)) {
            size_t b, e;
            text::pipeline_detail::bodyRange(t, b, e);
            if (std::none_of(t.begin(), t.end(), text::isWordByte)) continue;   // a lone "-" is no word
            ++words;
            marked += b > 0 || e < t.size();
        }
        return words >= MIN_WORDS && marked * 100 < words * MIN_MARKED_PERCENT;
    }

    /// `original` with the marks and capitals of `answer`; nothing if the answer differs in anything
    /// else. Spaces and line breaks are always the original's, and a one-word vocabulary
    /// term keeps its form (the words of longer terms are ordinary ones: "pues nada").
    static std::optional<std::string> merge(const std::string& original, const std::string& answer,
                                            const std::vector<std::string>& vocabulary) {
        namespace d = text::pipeline_detail;
        const auto theirs = d::tokens(answer);
        const d::Set terms(vocabulary.begin(), vocabulary.end());
        std::string out;
        size_t i = 0, n = 0;
        while (i < original.size()) {
            if (const size_t ws = d::wsLen(original, i)) {
                out.append(original, i, ws);
                i += ws;
                continue;
            }
            const size_t start = i;
            while (i < original.size() && !d::wsLen(original, i)) ++i;
            const std::string mine = original.substr(start, i - start);
            if (n == theirs.size()) return std::nullopt;
            const std::string& other = theirs[n++];
            const std::string body = d::bodyOf(mine), lead = d::leadOf(mine), trail = d::trailOf(mine);
            const std::string new_body = d::bodyOf(other), new_lead = d::leadOf(other), new_trail = d::trailOf(other);
            if (new_body != body && new_body != d::upperFirst(body)) return std::nullopt;
            if (new_lead != lead && new_lead != "¿" + lead) return std::nullopt;
            if (new_trail != trail && !(new_trail.size() == trail.size() + 1 && new_trail.rfind(trail, 0) == 0 &&
                                        d::endsWithAny(new_trail, ".,?:")))
                return std::nullopt;
            out += new_lead + (terms.count(body) ? body : new_body) + new_trail;
        }
        if (n != theirs.size()) return std::nullopt;
        return out;
    }

private:
    // Trivially destroyed on purpose: a late refine may still hold it while the process exits.
    static inline std::atomic<int> in_flight_{0};

    struct Slot {
        const bool taken = in_flight_.fetch_add(1) < MAX_IN_FLIGHT;
        ~Slot() { in_flight_.fetch_sub(1); }
    };

    /// One request with one deadline for all of it. Asynchronous inside because Beast ignores
    /// expires_after() in synchronous calls. Throws on any failure.
    std::string post(const std::string& body) const {
        namespace beast = boost::beast;
        namespace http = beast::http;
        using tcp = boost::asio::ip::tcp;
        http::request<http::string_body> req{http::verb::post, "/punctuate", 11};
        req.set(http::field::host, "127.0.0.1");
        req.set(http::field::content_type, "text/plain; charset=utf-8");
        req.keep_alive(false);
        req.body() = body;
        req.prepare_payload();

        boost::asio::io_context io;
        beast::tcp_stream stream(io);
        beast::flat_buffer buffer(MAX_BYTES * 4);
        http::response_parser<http::string_body> parser;
        parser.body_limit(MAX_BYTES * 3);
        beast::error_code failed = boost::asio::error::timed_out;
        stream.expires_after(TIMEOUT);
        stream.async_connect(
            tcp::endpoint(boost::asio::ip::address_v4::loopback(), port_), [&](beast::error_code ec) {
                if (ec) { failed = ec; return; }
                http::async_write(stream, req, [&](beast::error_code ec, size_t) {
                    if (ec) { failed = ec; return; }
                    http::async_read(stream, buffer, parser, [&](beast::error_code ec, size_t) { failed = ec; });
                });
            });
        io.run();
        if (failed) throw beast::system_error(failed);
        if (parser.get().result() != http::status::ok) throw std::runtime_error("status");
        return parser.release().body();
    }

    const uint16_t port_;
};
