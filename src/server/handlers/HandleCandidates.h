#pragma once

#include <boost/beast/version.hpp>
#include <nlohmann/json.hpp>

#include <fstream>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "log/Log.h"
#include "server/AuthManager.h"
#include "server/HttpRouter.h"
#include "server/ServerConfig.h"
#include "text/Candidates.h"

/**
 * POST /v1/vocabulary/candidates (ENABLE_VOCABULARY_API): from what was dictated and
 * what the user finally sent, infer vocabulary and replacement candidates and which
 * applied rules were undone. Stateless and CPU only (no model, no GPU queue). Same
 * token as the rest of the API. The texts are personal data: never logged.
 *
 * Request:  {"dictated": "...", "edited": "...", "applied": [{"id", "from", "to"}]}
 * Response: {"candidates": [{"kind", "heard", "term", "confidence"}], "undone": ["id"]}
 */
namespace HandleCandidates {

constexpr size_t MAX_TEXT_BYTES = 2048;   // fragments with some context, not whole documents
constexpr size_t MAX_APPLIED = 10;

/// One lowercase word per line; empty path or missing file = no list. Read at startup.
inline std::shared_ptr<const std::unordered_set<std::string>> loadCommonWords(const std::string& path) {
    auto words = std::make_shared<std::unordered_set<std::string>>();
    if (path.empty()) return words;
    std::ifstream f(path);
    if (!f) {
        Log::warn("COMMON_WORDS_PATH not readable: no replacement candidates will be proposed");
        return words;
    }
    std::string line;
    while (std::getline(f, line) && words->size() < 200000) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty() && line.size() <= 40) words->insert(text::foldCase(line));
    }
    Log::info("Common words loaded: " + std::to_string(words->size()));
    return words;
}

inline http::response<http::string_body> reply(http::status status, const nlohmann::json& body, unsigned version) {
    http::response<http::string_body> res;
    res.version(version);
    res.result(status);
    res.set(http::field::server, BOOST_BEAST_VERSION_STRING);
    res.set(http::field::content_type, "application/json");
    res.body() = body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    res.prepare_payload();
    return res;
}

inline http::response<http::string_body> error(http::status status, const std::string& message, unsigned version) {
    return reply(status, {{"error", {{"message", message}}}}, version);
}

inline void handle(const http::request<http::string_body>& req, SendFn send, const ServerConfig& config,
                   const std::shared_ptr<AuthManager>& auth,
                   const std::unordered_set<std::string>& common_words) {
    const unsigned v = req.version();
    if (!auth && !config.auth_token.empty()) {
        send(error(http::status::internal_server_error, "Server misconfigured", v));
        return;
    }
    if (auth && auth->isAuthEnabled()) {
        const std::string header(req[http::field::authorization]);
        const std::string token = header.rfind("Bearer ", 0) == 0 ? header.substr(7) : std::string();
        if (!auth->validate(token)) {
            send(error(http::status::unauthorized, "Invalid or missing authorization token", v));
            return;
        }
    }

    const nlohmann::json body = nlohmann::json::parse(req.body(), nullptr, /*allow_exceptions=*/false);
    if (body.is_discarded() || !body.is_object()) {
        send(error(http::status::bad_request, "Body must be a JSON object", v));
        return;
    }
    for (const char* key : {"dictated", "edited"}) {
        if (!body.contains(key) || !body[key].is_string()) {
            send(error(http::status::bad_request, std::string("'") + key + "' must be a string", v));
            return;
        }
        if (body[key].get_ref<const std::string&>().size() > MAX_TEXT_BYTES) {
            send(error(http::status::payload_too_large, std::string("'") + key + "' is longer than 2048 bytes", v));
            return;
        }
    }
    std::vector<text::Replacement> applied;
    if (body.contains("applied") && !body["applied"].is_null()) {
        const auto& arr = body["applied"];
        if (!arr.is_array() || arr.size() > MAX_APPLIED) {
            send(error(http::status::bad_request, "'applied' must be an array of at most 10 {id, from, to}", v));
            return;
        }
        for (const auto& r : arr) {
            if (!r.is_object() || !r.contains("id") || !r["id"].is_string() || !r.contains("from") ||
                !r["from"].is_string() || !r.contains("to") || !r["to"].is_string() ||
                r["from"].get_ref<const std::string&>().size() > 60 || r["to"].get_ref<const std::string&>().size() > 60 ||
                r["id"].get_ref<const std::string&>().size() > 64) {
                send(error(http::status::bad_request, "'applied' must be an array of at most 10 {id, from, to}", v));
                return;
            }
            applied.push_back({r["id"], r["from"], r["to"]});
        }
    }

    const auto result = text::inferCandidates(body["dictated"], body["edited"], applied, common_words);
    nlohmann::json out = {{"candidates", nlohmann::json::array()}, {"undone", result.undone}};
    for (const auto& c : result.candidates) {
        out["candidates"].push_back({{"kind", c.kind}, {"heard", c.heard}, {"term", c.term},
                                     {"confidence", static_cast<double>(static_cast<int>(c.confidence * 100)) / 100}});
    }
    send(reply(http::status::ok, out, v));
}

}  // namespace HandleCandidates
