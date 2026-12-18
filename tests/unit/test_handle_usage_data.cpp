#include <gtest/gtest.h>

#include <sys/stat.h>
#include <unistd.h>

#include <filesystem>
#include <optional>

#include "data/UsageStore.h"
#include "server/AuthManager.h"
#include "server/ConnectionLimiter.h"
#include "server/Routes.h"
#include "server/ServerConfig.h"
#include "server/handlers/HandleUsageData.h"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

const std::string kToken = "0123456789abcdef0123456789abcdef-token";          // USAGE_DATA_TOKEN: the gateway's
const std::string kClientToken = "fedcba9876543210fedcba9876543210-client";   // AUTH_TOKEN: what clients dictate with
const std::string kAlice = "alice_subject_0123456789abcdef";
const std::string kBob = "bob-subject-0123456789abcdefghij";

class HandleUsageDataTest : public ::testing::Test {
protected:
    void SetUp() override {
        static int n = 0;
        dir_ = fs::temp_directory_path() / ("x5-http-" + std::to_string(::getpid()) + "-" + std::to_string(n++));
        fs::remove_all(dir_);
        UsageStore::Config c;
        c.dir = dir_.string();
        store_ = std::make_shared<UsageStore>(c);
        cfg_.usage_data_dir = c.dir;
        cfg_.usage_data_token = kToken;
        cfg_.auth_token = kClientToken;
        auth_ = std::make_shared<AuthManager>(kClientToken);
        router_ = buildRouter(cfg_, std::make_shared<ConnectionLimiter>(8, 2, 8), store_);
        put(kAlice, "hello raw", "hello");
        put(kBob, "other raw", "other");
    }
    void TearDown() override {
        store_.reset();
        fs::remove_all(dir_);
    }

    void put(const std::string& subject, const std::string& raw, const std::string& text) {
        UsageStore::Record r;
        r.subject = subject;
        r.timestamp_ms = 1'800'000'000'000;
        r.raw_text = raw;
        r.text = text;
        ASSERT_EQ(store_->append(r), UsageStore::AppendResult::Stored);
    }

    /// Goes through the router, as in the server. nullopt = no route (the server answers 404).
    std::optional<http::response<http::string_body>> call(http::verb verb, const std::string& target,
                                                          const std::string& bearer = kToken,
                                                          std::shared_ptr<AuthManager> auth = nullptr) {
        http::request<http::string_body> req{verb, target, 11};
        if (!bearer.empty()) req.set(http::field::authorization, "Bearer " + bearer);
        std::optional<http::response<http::string_body>> out;
        if (!router_.dispatch(req, [&](http::response<http::string_body> r) { out = std::move(r); }, cfg_,
                              auth ? auth : auth_)) {
            return std::nullopt;
        }
        return out;
    }

    fs::path dir_;
    std::shared_ptr<UsageStore> store_;
    ServerConfig cfg_;
    std::shared_ptr<AuthManager> auth_;
    HttpRouter router_;
};

}  // namespace

TEST_F(HandleUsageDataTest, EndpointsRequireTheToken) {
    for (auto verb : {http::verb::get, http::verb::delete_}) {
        EXPECT_EQ(call(verb, "/v1/data/" + kAlice, "")->result(), http::status::unauthorized);
        EXPECT_EQ(call(verb, "/v1/data/" + kAlice, "wrong-token")->result(), http::status::unauthorized);
        EXPECT_EQ(call(verb, "/v1/data/" + kAlice, kToken.substr(0, kToken.size() - 1))->result(),
                  http::status::unauthorized);
    }
    // Nothing was exported or deleted by the refused requests.
    EXPECT_TRUE(store_->exportSubject(kAlice).has_value());
}

TEST_F(HandleUsageDataTest, AuthIsCheckedBeforeTheSubject) {
    // An unauthenticated caller learns nothing about what a subject looks like or whether it exists.
    EXPECT_EQ(call(http::verb::get, "/v1/data/../../etc", "")->result(), http::status::unauthorized);
    EXPECT_EQ(call(http::verb::get, "/v1/data/" + kBob + "x", "")->result(), http::status::unauthorized);
}

TEST_F(HandleUsageDataTest, TheClientsTokenDoesNotOpenTheDataEndpoints) {
    for (auto verb : {http::verb::get, http::verb::delete_}) {
        EXPECT_EQ(call(verb, "/v1/data/" + kAlice, kClientToken)->result(), http::status::unauthorized);
    }
    EXPECT_TRUE(store_->exportSubject(kAlice).has_value());
}

TEST_F(HandleUsageDataTest, WithoutAConfiguredTokenTheEndpointsRefuseEvenAnEmptyOne) {
    cfg_.usage_data_token.clear();
    for (const char* bearer : {"", "x"}) {
        for (auto verb : {http::verb::get, http::verb::delete_}) {
            EXPECT_EQ(call(verb, "/v1/data/" + kAlice, bearer)->result(), http::status::forbidden);
        }
    }
    EXPECT_TRUE(store_->exportSubject(kAlice).has_value());
}

TEST(HandleUsageDataStartup, NeedsItsOwnLongTokenDifferentFromTheClientsOne) {
    ServerConfig cfg;
    EXPECT_EQ(HandleUsageData::startupError(cfg), "");   // store off: nothing to check
    cfg.usage_data_dir = "/tmp/x";
    cfg.auth_token = kClientToken;
    EXPECT_NE(HandleUsageData::startupError(cfg), "");   // no token
    cfg.usage_data_token = std::string(AuthManager::kMinTokenLength - 1, 'a');
    EXPECT_NE(HandleUsageData::startupError(cfg), "");   // too short
    cfg.usage_data_token = kClientToken;
    EXPECT_NE(HandleUsageData::startupError(cfg), "");   // the same as AUTH_TOKEN
    cfg.usage_data_token = kToken;
    EXPECT_EQ(HandleUsageData::startupError(cfg), "");
    cfg.auth_token.clear();                              // clients without a token: the data token still stands alone
    EXPECT_EQ(HandleUsageData::startupError(cfg), "");
    cfg.usage_data_max_bytes = 5;                        // and the store's own settings are checked too
    EXPECT_NE(HandleUsageData::startupError(cfg), "");
}

TEST_F(HandleUsageDataTest, ExportReturnsTheSubjectsRecordsOnly) {
    const auto res = call(http::verb::get, "/v1/data/" + kAlice);
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result(), http::status::ok);
    EXPECT_EQ((*res)[http::field::content_type], "application/json");
    EXPECT_EQ((*res)[http::field::cache_control], "no-store");
    const json body = json::parse(res->body());
    EXPECT_EQ(body["subject"], kAlice);
    ASSERT_EQ(body["records"].size(), 1u);
    EXPECT_EQ(body["records"][0]["raw_text"], "hello raw");
    EXPECT_EQ(res->body().find("other"), std::string::npos);
}

TEST_F(HandleUsageDataTest, EveryResponseIsUncachedAndNotSniffable) {
    const std::vector<std::pair<http::verb, std::string>> requests = {
        {http::verb::get, "/v1/data/" + kAlice},                  // 200
        {http::verb::get, "/v1/data/" + std::string(30, 'z')},    // 404
        {http::verb::get, "/v1/data/short"},                      // 400
        {http::verb::delete_, "/v1/data/" + kBob},                // 204
    };
    for (const auto& [verb, target] : requests) {
        const auto res = call(verb, target);
        ASSERT_TRUE(res.has_value()) << target;
        EXPECT_EQ((*res)[http::field::cache_control], "no-store") << target;
        EXPECT_EQ((*res)["X-Content-Type-Options"], "nosniff") << target;
    }
    const auto unauthorized = call(http::verb::get, "/v1/data/" + kAlice, "wrong");
    EXPECT_EQ(unauthorized->result(), http::status::unauthorized);
    EXPECT_EQ((*unauthorized)[http::field::cache_control], "no-store");
    EXPECT_EQ((*unauthorized)["X-Content-Type-Options"], "nosniff");
}

TEST_F(HandleUsageDataTest, ExportOfAnUnknownSubjectIs404) {
    EXPECT_EQ(call(http::verb::get, "/v1/data/" + std::string(30, 'z'))->result(), http::status::not_found);
}

TEST_F(HandleUsageDataTest, DeleteRemovesOnlyThatSubjectAndAnswers204ThenFourOhFour) {
    const auto res = call(http::verb::delete_, "/v1/data/" + kAlice);
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result(), http::status::no_content);
    EXPECT_TRUE(res->body().empty());
    EXPECT_EQ(call(http::verb::get, "/v1/data/" + kAlice)->result(), http::status::not_found);
    EXPECT_EQ(call(http::verb::delete_, "/v1/data/" + kAlice)->result(), http::status::not_found);
    EXPECT_EQ(call(http::verb::get, "/v1/data/" + kBob)->result(), http::status::ok);
}

TEST_F(HandleUsageDataTest, InvalidSubjectsAreRejectedBeforeTouchingTheDisk) {
    std::error_code ec;
    fs::create_directories(dir_.parent_path() / "x5-outside", ec);
    for (const char* bad : {"", "short", "..", "../x5-outside", "..%2f..%2fetc%2fpasswd0000", "%2e%2e%2f%2e%2e%2f0000000000",
                            "aaaaaaaaaaaaaaaa/bbbbbbbb", "aaaaaaaaaaaaaaaa?x=1", "aaaaaaaaaaaaaaaa.json",
                            "aaaaaaaaaaaaaaaa/../../x"}) {
        for (auto verb : {http::verb::get, http::verb::delete_}) {
            const auto res = call(verb, std::string("/v1/data/") + bad);
            ASSERT_TRUE(res.has_value()) << bad;
            EXPECT_EQ(res->result(), http::status::bad_request) << bad;
        }
    }
    fs::remove_all(dir_.parent_path() / "x5-outside", ec);
    EXPECT_TRUE(store_->exportSubject(kAlice).has_value());
    EXPECT_TRUE(store_->exportSubject(kBob).has_value());
}

TEST_F(HandleUsageDataTest, OnlyGetAndDeleteAreRouted) {
    EXPECT_FALSE(call(http::verb::post, "/v1/data/" + kAlice).has_value());
    EXPECT_FALSE(call(http::verb::put, "/v1/data/" + kAlice).has_value());
    EXPECT_FALSE(call(http::verb::get, "/v1/data").has_value());
}

TEST_F(HandleUsageDataTest, NoStoreNoRoutes) {
    ServerConfig off;
    HttpRouter router = buildRouter(off, std::make_shared<ConnectionLimiter>(8, 2, 8));
    http::request<http::string_body> req{http::verb::get, "/v1/data/" + kAlice, 11};
    EXPECT_FALSE(router.dispatch(req, [](auto) {}, off, nullptr));
    EXPECT_EQ(enabledEndpoints(off).find("/v1/data"), std::string::npos);
    EXPECT_NE(enabledEndpoints(cfg_).find("GET /v1/data/{subject}, DELETE /v1/data/{subject}"), std::string::npos);
}

TEST_F(HandleUsageDataTest, HandlerLogsNeverContainSubjectOrTexts) {
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    call(http::verb::get, "/v1/data/" + kAlice);
    call(http::verb::delete_, "/v1/data/" + kAlice);
    call(http::verb::get, "/v1/data/../../etc/passwd-xxxx");
    const std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    EXPECT_NE(logs.find("Usage data exported"), std::string::npos) << "capture did not see the logs";
    EXPECT_NE(logs.find("Usage data erased"), std::string::npos);
    EXPECT_EQ(logs.find("alice_subject"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("passwd"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("hello"), std::string::npos) << logs;
}

TEST_F(HandleUsageDataTest, AnUnreadableSubjectDirectoryIsA500AndNeverReachesTheLogs) {
    if (::geteuid() == 0) GTEST_SKIP() << "root reads any directory";
    const fs::path subject_dir = dir_ / kAlice;
    ASSERT_EQ(::chmod(subject_dir.c_str(), 0), 0);
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    const auto get = call(http::verb::get, "/v1/data/" + kAlice);
    const auto del = call(http::verb::delete_, "/v1/data/" + kAlice);
    const std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    ::chmod(subject_dir.c_str(), 0700);   // before any assertion: TearDown must be able to delete it

    ASSERT_TRUE(get.has_value());
    EXPECT_EQ(get->result(), http::status::internal_server_error);
    EXPECT_EQ(get->body().find("alice"), std::string::npos);
    ASSERT_TRUE(del.has_value());
    EXPECT_EQ(del->result(), http::status::internal_server_error);   // a failed erase is not a 404
    EXPECT_NE(logs.find("Usage data export failed"), std::string::npos) << "capture did not see the logs";
    EXPECT_EQ(logs.find("alice"), std::string::npos) << logs;
    EXPECT_EQ(logs.find(dir_.string()), std::string::npos) << logs;
    EXPECT_TRUE(store_->exportSubject(kAlice).has_value());   // readable again, and nothing was lost
}
