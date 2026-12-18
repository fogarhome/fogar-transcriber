#pragma once

#include <memory>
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
 * - Same Bearer token as the rest of the API, and the token is required: with auth off the
 *   routes answer 403 (the server does not start with the store and no token, so this is a
 *   second lock). Auth is checked before anything about the subject.
 * - GET: 200 {"subject", "records": [...]}, or 404 if nothing is stored.
 * - DELETE: 204, or 404 if nothing was stored (so a repeat is a 404, never an error).
 * - A subject that is not 16-128 characters of A-Za-z0-9_- is a 400, and never touches the disk.
 *
 * The subject and the texts are never logged: only the number of records.
 */
namespace HandleUsageData {

constexpr const char* kPrefix = "/v1/data/";

inline void handle(const http::request<http::string_body>& req, SendFn send, const ServerConfig&,
                   const std::shared_ptr<AuthManager>& auth, UsageStore& store) {
    const unsigned v = req.version();
    if (!auth || !auth->isAuthEnabled()) {
        send(HandleCandidates::error(http::status::forbidden, "The data endpoints require authentication", v));
        return;
    }
    const std::string header(req[http::field::authorization]);
    const std::string token = header.rfind("Bearer ", 0) == 0 ? header.substr(7) : std::string();
    if (!auth->validate(token)) {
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
        const auto data = store.exportSubject(subject);
        if (!data) {
            send(HandleCandidates::error(http::status::not_found, "No data for this subject", v));
            return;
        }
        Log::info("Usage data exported (records=" + std::to_string((*data)["records"].size()) + ")");
        auto res = HandleCandidates::reply(http::status::ok, *data, v);
        res.set(http::field::cache_control, "no-store");
        send(std::move(res));
    } else {   // DELETE: the router only sends these two methods here
        size_t removed = 0;
        try {
            removed = store.eraseSubject(subject);
        } catch (const std::exception&) {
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
