#include <gtest/gtest.h>
#include "server/AuthManager.h"
#include "server/ServerConfig.h"
#include "server/TlsConfig.h"

// Removing the external auth API must leave the two remaining modes unchanged:
// no token = auth disabled (any token accepted), static token = exact match only.

TEST(AuthManagerTest, NoTokenDisablesAuthAndAcceptsAnything) {
    AuthManager auth("");
    EXPECT_FALSE(auth.isAuthEnabled());
    EXPECT_TRUE(auth.validate(""));
    EXPECT_TRUE(auth.validate("anything"));
}

TEST(AuthManagerTest, StaticTokenAcceptsOnlyExactMatch) {
    AuthManager auth("valid-token");
    EXPECT_TRUE(auth.isAuthEnabled());
    EXPECT_TRUE(auth.validate("valid-token"));
    EXPECT_FALSE(auth.validate("wrong-token"));   // same length, different bytes
    EXPECT_FALSE(auth.validate(""));              // missing token
    EXPECT_FALSE(auth.validate("valid-token-x")); // longer
    EXPECT_FALSE(auth.validate("valid"));         // prefix
}

TEST(AuthManagerTest, FindRemovedAuthVarFlagsAnyNonEmptyAuthApiVariable) {
    char a[] = "PATH=/usr/bin", b[] = "AUTH_TOKEN=t", c[] = "AUTH_API_TIMEOUT=5";
    char* with_removed[] = {a, b, c, nullptr};
    EXPECT_EQ(AuthManager::findRemovedAuthVar(with_removed), "AUTH_API_TIMEOUT");

    char d[] = "AUTH_API_URL=", e[] = "XAUTH_API_URL=http://x";
    char* clean[] = {a, b, d, e, nullptr};                     // empty value and non-prefix are fine
    EXPECT_EQ(AuthManager::findRemovedAuthVar(clean), "");
    EXPECT_EQ(AuthManager::findRemovedAuthVar(nullptr), "");
}

TEST(AuthManagerTest, IsLoopbackOnlyForLoopbackAddresses) {
    EXPECT_TRUE(AuthManager::isLoopback("127.0.0.1"));
    EXPECT_TRUE(AuthManager::isLoopback("127.1.2.3"));
    EXPECT_TRUE(AuthManager::isLoopback("::1"));
    EXPECT_TRUE(AuthManager::isLoopback("::ffff:127.0.0.1"));
    EXPECT_FALSE(AuthManager::isLoopback("0.0.0.0"));
    EXPECT_FALSE(AuthManager::isLoopback("::"));
    EXPECT_FALSE(AuthManager::isLoopback("192.168.1.10"));
    EXPECT_FALSE(AuthManager::isLoopback("localhost"));   // not an address: fail closed
    EXPECT_FALSE(AuthManager::isLoopback(""));
}

TEST(AuthManagerTest, DefaultConfigListensOnLoopbackAndMayStart) {
    const ServerConfig cfg;
    EXPECT_EQ(cfg.bind_address, "127.0.0.1");
    EXPECT_FALSE(cfg.allow_no_auth);
    EXPECT_EQ(AuthManager::startupError(cfg.bind_address, cfg.auth_token, cfg.allow_no_auth), "");
}

TEST(AuthManagerTest, StartupRefusesExposedBindWithoutTokenUnlessAllowed) {
    const std::string token(AuthManager::kMinTokenLength, 'x');
    EXPECT_EQ(AuthManager::startupError("127.0.0.1", "", false), "");
    EXPECT_EQ(AuthManager::startupError("0.0.0.0", token, false), "");
    EXPECT_EQ(AuthManager::startupError("0.0.0.0", "", true), "");
    EXPECT_NE(AuthManager::startupError("0.0.0.0", "", false), "");
    EXPECT_NE(AuthManager::startupError("::", "", false), "");
    EXPECT_NE(AuthManager::startupError("192.168.1.10", "", false), "");
}

TEST(AuthManagerTest, StartupRefusesShortTokenWithoutEchoingIt) {
    const std::string short_token = "zq9w" + std::string(AuthManager::kMinTokenLength - 5, 'x');
    const std::string err = AuthManager::startupError("127.0.0.1", short_token, false);
    EXPECT_NE(err, "");
    EXPECT_EQ(err.find("zq9w"), std::string::npos) << err;
    // ALLOW_NO_AUTH does not excuse a weak token
    EXPECT_NE(AuthManager::startupError("127.0.0.1", short_token, true), "");
    EXPECT_EQ(AuthManager::startupError("127.0.0.1", short_token + "x", false), "");
}

TEST(AuthManagerTest, ConstantTimeEqualComparesWholeStrings) {
    EXPECT_TRUE(AuthManager::constantTimeEqual("", ""));
    EXPECT_TRUE(AuthManager::constantTimeEqual("abc", "abc"));
    EXPECT_FALSE(AuthManager::constantTimeEqual("abc", "abd"));
    EXPECT_FALSE(AuthManager::constantTimeEqual("abc", "ab"));
}

TEST(AuthManagerTest, BearerTokenIsWhatFollowsTheSchemeAndNothingElse) {
    EXPECT_EQ(AuthManager::bearerToken("Bearer abc"), "abc");
    EXPECT_EQ(AuthManager::bearerToken("Bearer "), "");
    EXPECT_EQ(AuthManager::bearerToken("Bearer  abc"), " abc");   // not trimmed: the token must match exactly
    for (const char* other : {"", "Bearer", "bearer abc", "Basic abc", "Token Bearer abc", " Bearer abc"}) {
        EXPECT_EQ(AuthManager::bearerToken(other), "") << other;
    }
}

// Half a TLS setup refuses to start instead of serving plain ws:// (the operator meant TLS).
TEST(TlsConfig, OnlyCertOrOnlyKeyIsAnError) {
    EXPECT_EQ(tlsConfigError("", ""), "");
    EXPECT_NE(tlsConfigError("server.crt", ""), "");
    EXPECT_NE(tlsConfigError("", "server.key"), "");
    EXPECT_EQ(tlsConfigError("server.crt", "server.key"), "");
}
