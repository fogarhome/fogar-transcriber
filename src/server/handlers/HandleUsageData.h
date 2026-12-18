#pragma once

#include <memory>
#include <optional>
#include <string>

#include "data/UsageStore.h"
#include "log/Log.h"
#include "server/AuthManager.h"
#include "server/HttpRouter.h"
#include "server/ServerConfig.h"
#include "server/handlers/HandleCandidates.h"   // reply() / error()

/**
 * GET /v1/data/{subject} and DELETE /v1/data/{subject} (only with USAGE_DATA_DIR): the right of
 * access and of erasure over the texts stored with the user's consent (data/UsageStore.h). They
 * are for the gateway, which maps its users to subjects; there is no other way in.
 *
 * - Their own Bearer token, USAGE_DATA_TOKEN: AUTH_TOKEN (the one clients dictate with) does not
 *   open them, so a leaked client token cannot read or erase anybody's texts. Without a configured
 *   token the routes answer 403 (the server does not start in that case: a second lock). The token
 *   is checked before anything about the subject.
 * - GET: 200 {"subject", "records": [...]}, 404 if nothing is stored, 500 if it cannot be read.
 * - DELETE: 204, or 404 if nothing was stored (so a repeat is a 404, never an error).
 * - A subject that is not 16-128 characters of A-Za-z0-9_- is a 400, and never touches the disk.
 *
 * Every response carries Cache-Control: no-store and X-Content-Type-Options: nosniff.
 * The subject and the texts are never logged: only the number of records.
 */
namespace HandleUsageData {

constexpr const char* kPrefix = "/v1/data/";

/// The store's settings as the operator gave them.
inline UsageStore::Config storeConfig(const ServerConfig& cfg) {
    UsageStore::Config c;
    c.dir = cfg.usage_data_dir;
    c.retention_days = cfg.usage_data_retention_days;
    c.max_bytes = cfg.usage_data_max_bytes;
    return c;
}

/// Why the usage store cannot run with this configuration, or "" if it can (or is off). The token
/// protects the export and erase of every user's texts: required, long, and not the clients' token.
inline std::string startupError(const ServerConfig& cfg) {
    if (cfg.usage_data_dir.empty()) return "";
    if (cfg.usage_data_token.size() < AuthManager::kMinTokenLength) {
        return "USAGE_DATA_DIR needs USAGE_DATA_TOKEN of at least " + std::to_string(AuthManager::kMinTokenLength) +
               " characters (openssl rand -hex 32): it guards the export and erasure of users' texts.";
    }
    if (AuthManager::constantTimeEqual(cfg.usage_data_token, cfg.auth_token)) {
        return "USAGE_DATA_TOKEN must differ from AUTH_TOKEN: the clients' token must not open the data endpoints.";
    }
    return UsageStore::startupError(storeConfig(cfg));
}

inline void handle(const http::request<http::string_body>& req, SendFn plain_send, const ServerConfig& cfg,
                   const std::shared_ptr<AuthManager>&, UsageStore& store) {
    const unsigned v = req.version();
    // Every answer, errors and 204 included: personal data must not be cached or sniffed into another type.
    const auto send = [&plain_send](http::response<http::string_body> res) {
        res.set(http::field::cache_control, "no-store");
        res.set("X-Content-Type-Options", "nosniff");
        plain_send(std::move(res));
    };
    if (cfg.usage_data_token.empty()) {
        send(HandleCandidates::error(http::status::forbidden, "The data endpoints are not configured", v));
        return;
    }
    const std::string token = AuthManager::bearerToken(std::string(req[http::field::authorization]));
    if (!AuthManager::constantTimeEqual(token, cfg.usage_data_token)) {
        send(HandleCandidates::error(http::status::unauthorized, "Invalid or missing authorization token", v));
        return;
    }

    // The target is used whole: a query string, an encoded character or a dot is not in the charset.
    const std::string subject = std::string(req.target()).substr(std::string(kPrefix).size());
    if (!UsageStore::isValidSubject(subject)) {
        send(HandleCandidates::error(http::status::bad_request,
                                     "The subject must be 16-128 characters of A-Z a-z 0-9 _ -", v));
        return;
    }

    if (req.method() == http::verb::get) {
        std::optional<nlohmann::json> data;
        try {
            data = store.exportSubject(subject);
        } catch (const std::exception&) {   // the message is fixed: never the path, which holds the subject
            Log::error("Usage data export failed");
            send(HandleCandidates::error(http::status::internal_server_error, "The data could not be read", v));
            return;
        }
        if (!data) {
            send(HandleCandidates::error(http::status::not_found, "No data for this subject", v));
            return;
        }
        Log::info("Usage data exported (records=" + std::to_string((*data)["records"].size()) + ")");
        send(HandleCandidates::reply(http::status::ok, *data, v));
    } else {   // DELETE: the router only sends these two methods here
        size_t removed = 0;
        try {
            removed = store.eraseSubject(subject);
        } catch (const std::exception&) {   // fixed message, see above
            Log::error("Usage data erase failed");
            send(HandleCandidates::error(http::status::internal_server_error, "The data could not be deleted", v));
            return;
        }
        if (removed == 0) {
            send(HandleCandidates::error(http::status::not_found, "No data for this subject", v));
            return;
        }
        Log::info("Usage data erased (records=" + std::to_string(removed) + ")");
        http::response<http::string_body> res{http::status::no_content, v};
        res.set(http::field::server, BOOST_BEAST_VERSION_STRING);
        res.prepare_payload();
        send(std::move(res));
    }
}

}  // namespace HandleUsageData
