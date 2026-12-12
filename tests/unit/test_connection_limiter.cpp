#include <gtest/gtest.h>
#include "server/ConnectionLimiter.h"
#include "server/ConnectionGuard.h"
#include <memory>
#include <vector>

// ─── ConnectionLimiter ───────────────────────────────────────────────────────

TEST(ConnectionLimiter, ConnectionCapIsGlobal) {
    ConnectionLimiter lim(2, 10, 10);
    EXPECT_TRUE(lim.tryAcquireConnection("1.1.1.1"));
    lim.releasePreauth("1.1.1.1");                       // authenticated: only the socket counts
    EXPECT_TRUE(lim.tryAcquireConnection("1.1.1.2"));
    lim.releasePreauth("1.1.1.2");
    EXPECT_FALSE(lim.tryAcquireConnection("1.1.1.3"));  // 2 open sockets
    lim.releaseConnection();
    EXPECT_TRUE(lim.tryAcquireConnection("1.1.1.3"));
}

TEST(ConnectionLimiter, PreauthLimitIsPerIpAndFreedOnRelease) {
    ConnectionLimiter lim(100, 2, 10);
    EXPECT_TRUE(lim.tryAcquireConnection("1.1.1.1"));
    EXPECT_TRUE(lim.tryAcquireConnection("1.1.1.1"));
    EXPECT_FALSE(lim.tryAcquireConnection("1.1.1.1"));   // 2 unauthenticated from this IP
    EXPECT_TRUE(lim.tryAcquireConnection("1.1.1.2"));    // another IP has its own
    lim.releasePreauth("1.1.1.1");                       // one of them authenticated
    EXPECT_TRUE(lim.tryAcquireConnection("1.1.1.1"));
}

TEST(ConnectionLimiter, SessionLimitIsPerCredential) {
    ConnectionLimiter lim(100, 4, 2);
    EXPECT_TRUE(lim.tryAcquireSession("gateway"));
    EXPECT_TRUE(lim.tryAcquireSession("gateway"));
    EXPECT_FALSE(lim.tryAcquireSession("gateway"));
    EXPECT_TRUE(lim.tryAcquireSession("other"));
    lim.releaseSession("gateway");
    EXPECT_TRUE(lim.tryAcquireSession("gateway"));
}

TEST(ConnectionLimiter, UnauthenticatedConnectionsTakeAtMostHalfOfTheSlots) {
    ConnectionLimiter lim(8, 100, 10);
    for (int i = 0; i < 4; ++i) EXPECT_TRUE(lim.tryAcquireConnection("10.0.0." + std::to_string(i)));
    EXPECT_FALSE(lim.tryAcquireConnection("10.0.0.99"));  // 4 of 8 pending from other IPs
    lim.releasePreauth("10.0.0.0");                       // one authenticates
    EXPECT_TRUE(lim.tryAcquireConnection("10.0.0.99"));
}

TEST(ConnectionLimiter, MetricsReportConnectionsSessionsAndRejections) {
    ConnectionLimiter lim(1, 1, 1);
    lim.tryAcquireConnection("1.1.1.1");
    lim.tryAcquireConnection("1.1.1.1");
    lim.tryAcquireSession("k");
    const std::string m = lim.getMetrics();
    EXPECT_NE(m.find("transcription_active_connections 1"), std::string::npos) << m;
    EXPECT_NE(m.find("transcription_active_sessions 1"), std::string::npos) << m;
}

// ─── ConnectionGuard ─────────────────────────────────────────────────────────

// C20: the gateway is one credential with many sessions from one IP; once
// authenticated they stop counting against the per-IP pre-auth limit.
TEST(ConnectionGuard, ManyAuthenticatedSessionsFromOneIpAreAccepted) {
    auto lim = std::make_shared<ConnectionLimiter>(256, 32, 64);
    std::vector<std::unique_ptr<ConnectionGuard>> sessions;
    for (int i = 0; i < 20; ++i) {
        ASSERT_TRUE(lim->tryAcquireConnection("127.0.0.1")) << "connection " << i;
        sessions.push_back(std::make_unique<ConnectionGuard>(lim, "127.0.0.1"));
        ASSERT_TRUE(sessions.back()->authenticate("gateway-token-key")) << "session " << i;
    }
}

// C20, burst: a gateway reconnecting 20 sessions at once opens them all before any start.
TEST(ConnectionGuard, AGatewayReconnectBurstFitsTheDefaultLimits) {
    auto lim = std::make_shared<ConnectionLimiter>(256, 32, 64);   // the ServerConfig defaults
    std::vector<std::unique_ptr<ConnectionGuard>> sessions;
    for (int i = 0; i < 20; ++i) {
        ASSERT_TRUE(lim->tryAcquireConnection("127.0.0.1")) << "connection " << i;
        sessions.push_back(std::make_unique<ConnectionGuard>(lim, "127.0.0.1"));
    }
    for (auto& s : sessions) EXPECT_TRUE(s->authenticate("gateway-token-key"));
}

// C21: a client without a token is limited per IP while it has not authenticated.
TEST(ConnectionGuard, UnauthenticatedConnectionsAreLimitedPerIp) {
    auto lim = std::make_shared<ConnectionLimiter>(256, 4, 64);
    std::vector<std::unique_ptr<ConnectionGuard>> pending;
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(lim->tryAcquireConnection("10.0.0.9"));
        pending.push_back(std::make_unique<ConnectionGuard>(lim, "10.0.0.9"));
    }
    EXPECT_FALSE(lim->tryAcquireConnection("10.0.0.9"));
    pending.pop_back();                                   // one closes
    EXPECT_TRUE(lim->tryAcquireConnection("10.0.0.9"));
}

TEST(ConnectionGuard, ReleasesEverythingItHoldsOnDestruction) {
    auto lim = std::make_shared<ConnectionLimiter>(1, 1, 1);
    ASSERT_TRUE(lim->tryAcquireConnection("1.1.1.1"));
    {
        ConnectionGuard guard(lim, "1.1.1.1");
        EXPECT_TRUE(guard.authenticate("k"));
        EXPECT_FALSE(lim->tryAcquireConnection("1.1.1.2"));   // connection cap 1
        EXPECT_FALSE(lim->tryAcquireSession("k"));            // session cap 1
    }
    EXPECT_TRUE(lim->tryAcquireConnection("1.1.1.2"));
    EXPECT_TRUE(lim->tryAcquireSession("k"));
}

TEST(ConnectionGuard, AFullCredentialKeepsThePreauthSlot) {
    auto lim = std::make_shared<ConnectionLimiter>(10, 1, 1);
    ASSERT_TRUE(lim->tryAcquireSession("k"));             // someone else holds the only slot
    ASSERT_TRUE(lim->tryAcquireConnection("1.1.1.1"));
    ConnectionGuard guard(lim, "1.1.1.1");
    EXPECT_FALSE(guard.authenticate("k"));
    EXPECT_FALSE(lim->tryAcquireConnection("1.1.1.1"));   // still pending: counts per IP
}
