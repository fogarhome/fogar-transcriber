#include <gtest/gtest.h>
#include "server/AuthManager.h"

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

TEST(AuthManagerTest, ConstantTimeEqualComparesWholeStrings) {
    EXPECT_TRUE(AuthManager::constantTimeEqual("", ""));
    EXPECT_TRUE(AuthManager::constantTimeEqual("abc", "abc"));
    EXPECT_FALSE(AuthManager::constantTimeEqual("abc", "abd"));
    EXPECT_FALSE(AuthManager::constantTimeEqual("abc", "ab"));
}
