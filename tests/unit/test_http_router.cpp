#include <gtest/gtest.h>
#include "server/HttpRouter.h"
#include "server/ServerConfig.h"
#include "server/Routes.h"
#include "server/ConnectionLimiter.h"
#include "whisper/InferenceLimiter.h"
#include "whisper/InferenceStats.h"
#include <optional>

namespace http = boost::beast::http;

TEST(HttpRouterTest, DispatchesMatchingRoute) {
    HttpRouter router;
    bool called = false;
    router.add(http::verb::get, "/health",
        [&](const auto&, SendFn send, const ServerConfig&, const std::shared_ptr<AuthManager>&) {
            called = true;
            http::response<http::string_body> res;
            res.result(http::status::ok);
            res.body() = "ok";
            res.prepare_payload();
            send(std::move(res));
        });

    http::request<http::string_body> req{http::verb::get, "/health", 11};
    bool send_called = false;
    SendFn sendFn = [&](http::response<http::string_body>) { send_called = true; };

    EXPECT_TRUE(router.dispatch(req, sendFn, ServerConfig{}, nullptr));
    EXPECT_TRUE(called);
    EXPECT_TRUE(send_called);
}

TEST(HttpRouterTest, ReturnsFalseForUnknownPath) {
    HttpRouter router;
    http::request<http::string_body> req{http::verb::get, "/unknown", 11};
    EXPECT_FALSE(router.dispatch(req, [](auto){}, ServerConfig{}, nullptr));
}

TEST(HttpRouterTest, DoesNotMatchWrongMethod) {
    HttpRouter router;
    router.add(http::verb::post, "/transcribe",
        [](const auto&, SendFn, const ServerConfig&, const std::shared_ptr<AuthManager>&){});
    http::request<http::string_body> req{http::verb::get, "/transcribe", 11};
    EXPECT_FALSE(router.dispatch(req, [](auto){}, ServerConfig{}, nullptr));
}

namespace {
// Status the server would answer: an unmatched route falls through to the 404 in SessionHandler.
http::status statusFor(const ServerConfig& cfg, http::verb verb, const char* path) {
    auto limiter = std::make_shared<ConnectionLimiter>(8, 2, 8);
    HttpRouter router = buildRouter(cfg, limiter);
    http::request<http::string_body> req{verb, path, 11};
    std::optional<http::status> got;
    if (!router.dispatch(req, [&](http::response<http::string_body> r) { got = r.result(); }, cfg, nullptr))
        return http::status::not_found;
    return got.value_or(http::status::unknown);
}
} // namespace

TEST(RoutesTest, DefaultsKeepHealthReadyMetricsAndHideHttpApi) {
    const ServerConfig cfg;
    EXPECT_EQ(statusFor(cfg, http::verb::get, "/health"), http::status::ok);
    EXPECT_NE(statusFor(cfg, http::verb::get, "/ready"), http::status::not_found);
    EXPECT_EQ(statusFor(cfg, http::verb::get, "/metrics"), http::status::ok);
    EXPECT_EQ(statusFor(cfg, http::verb::post, "/v1/audio/transcriptions"), http::status::not_found);
    EXPECT_EQ(enabledEndpoints(cfg), "WebSocket, GET /health, GET /ready, GET /metrics");
}

TEST(RoutesTest, SwitchesEnableHttpApiAndDisableMetrics) {
    ServerConfig cfg;
    cfg.enable_http_api = true;
    cfg.enable_metrics = false;
    // Reaches HandleTranscribe, which rejects the empty body (not a 404).
    EXPECT_EQ(statusFor(cfg, http::verb::post, "/v1/audio/transcriptions"), http::status::bad_request);
    EXPECT_EQ(statusFor(cfg, http::verb::get, "/metrics"), http::status::not_found);
    EXPECT_EQ(statusFor(cfg, http::verb::get, "/health"), http::status::ok);
    EXPECT_EQ(enabledEndpoints(cfg),
              "WebSocket, GET /health, GET /ready, POST /v1/audio/transcriptions, POST /v1/audio/stream");
}

TEST(HttpRouterTest, MatchesFirstRegisteredRoute) {
    HttpRouter router;
    int call_count = 0;
    auto h = [&](const auto&, SendFn, const ServerConfig&, const std::shared_ptr<AuthManager>&) {
        ++call_count;
    };
    router.add(http::verb::get, "/ping", h);
    router.add(http::verb::get, "/ping", h); // duplicate

    http::request<http::string_body> req{http::verb::get, "/ping", 11};
    router.dispatch(req, [](auto){}, ServerConfig{}, nullptr);
    EXPECT_EQ(call_count, 1); // only first match fires
}
TEST(HttpRouterTest, PrefixRouteMatchesWhatFollowsAndOnlyItsMethod) {
    HttpRouter router;
    int calls = 0;
    router.addPrefix(http::verb::get, "/v1/data/",
        [&](const auto&, SendFn, const ServerConfig&, const std::shared_ptr<AuthManager>&) { ++calls; });

    auto dispatch = [&](http::verb verb, const char* target) {
        http::request<http::string_body> req{verb, target, 11};
        return router.dispatch(req, [](auto) {}, ServerConfig{}, nullptr);
    };
    EXPECT_TRUE(dispatch(http::verb::get, "/v1/data/abc"));
    EXPECT_TRUE(dispatch(http::verb::get, "/v1/data/"));
    EXPECT_FALSE(dispatch(http::verb::delete_, "/v1/data/abc"));
    EXPECT_FALSE(dispatch(http::verb::get, "/v1/data"));
    EXPECT_FALSE(dispatch(http::verb::get, "/v1/dat"));
    EXPECT_EQ(calls, 2);
}

TEST(ServerConfigTest, DefaultsToTwoConcurrentInferences) {
    EXPECT_EQ(ServerConfig{}.max_concurrent_inference, 2);
}

namespace {
http::status readyStatus(const ServerConfig& cfg) {
    return statusFor(cfg, http::verb::get, "/ready");
}
// Puts the global GPU queue at `sec` seconds of audio and takes it back on destruction.
struct QueuedAudio {
    int64_t samples;
    explicit QueuedAudio(double sec) : samples(static_cast<int64_t>(sec * 16000)) {
        InferenceStats::instance().addQueued(samples);
    }
    ~QueuedAudio() { InferenceStats::instance().addQueued(-samples); }
};
} // namespace

TEST(ReadyTest, ReadyWhenAllSlotsTakenButQueueBelowLimit) {
    ServerConfig cfg;
    auto& lim = InferenceLimiter::instance();
    lim.setMaxConcurrency(2);
    lim.acquire();
    lim.acquire();
    ASSERT_FALSE(lim.hasCapacity());
    {
        QueuedAudio q(cfg.max_queued_audio_sec - 1);
        EXPECT_EQ(readyStatus(cfg), http::status::ok);
    }
    lim.release();
    lim.release();
}

TEST(ReadyTest, BusyWhenQueuedAudioReachesLimit) {
    ServerConfig cfg;
    cfg.max_queued_audio_sec = 10;
    {
        QueuedAudio q(9);
        EXPECT_EQ(readyStatus(cfg), http::status::ok);
    }
    {
        QueuedAudio q(10);   // exactly the limit: a new session start is refused too
        EXPECT_EQ(readyStatus(cfg), http::status::service_unavailable);
    }
    EXPECT_EQ(readyStatus(cfg), http::status::ok);
}
