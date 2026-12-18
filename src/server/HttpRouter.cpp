#include "HttpRouter.h"

void HttpRouter::add(http::verb method, std::string path, HttpHandler handler) {
    routes_.push_back({method, std::move(path), std::move(handler), false});
}

void HttpRouter::addPrefix(http::verb method, std::string prefix, HttpHandler handler) {
    routes_.push_back({method, std::move(prefix), std::move(handler), true});
}

bool HttpRouter::dispatch(const http::request<http::string_body>& req,
                          SendFn send,
                          const ServerConfig& config,
                          const std::shared_ptr<AuthManager>& auth) const {
    const std::string target(req.target());
    for (const auto& route : routes_) {
        if (route.method == req.method() &&
            (route.prefix ? target.rfind(route.path, 0) == 0 : target == route.path)) {
            route.handler(req, std::move(send), config, auth);
            return true;
        }
    }
    return false;
}