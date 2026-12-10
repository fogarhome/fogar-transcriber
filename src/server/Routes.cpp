#include "server/Routes.h"
#include "server/ServerConfig.h"
#include "server/handlers/HandleHealth.h"
#include "server/handlers/HandleReady.h"
#include "server/handlers/HandleMetrics.h"
#include "server/handlers/HandleTranscribe.h"

HttpRouter buildRouter(const ServerConfig& config,
                       const std::shared_ptr<ConnectionLimiter>& limiter) {
    HttpRouter router;

    router.add(http::verb::get, "/health",
        [](const auto& req, SendFn send, const ServerConfig& cfg, const std::shared_ptr<AuthManager>& a) {
            HandleHealth::handle(req, send, cfg, a);
        });

    router.add(http::verb::get, "/ready",
        [](const auto& req, SendFn send, const ServerConfig& cfg, const std::shared_ptr<AuthManager>& a) {
            HandleReady::handle(req, send, cfg, a);
        });

    if (config.enable_metrics) {
        router.add(http::verb::get, "/metrics",
            [limiter](const auto& req, SendFn send, const ServerConfig& cfg, const std::shared_ptr<AuthManager>& a) {
                HandleMetrics::handle(req, send, cfg, a, limiter);
            });
    }

    if (config.enable_http_api) {
        router.add(http::verb::post, "/v1/audio/transcriptions",
            [](const auto& req, SendFn send, const ServerConfig& cfg, const std::shared_ptr<AuthManager>& a) {
                HandleTranscribe::handle(req, send, cfg, a);
            });
    }

    return router;
}

std::string enabledEndpoints(const ServerConfig& config) {
    std::string s = "WebSocket, GET /health, GET /ready";
    if (config.enable_metrics)  s += ", GET /metrics";
    if (config.enable_http_api) s += ", POST /v1/audio/transcriptions, POST /v1/audio/stream";
    return s;
}
