#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <memory>
#include <string>
#include <unordered_set>

#include "server/AuthManager.h"
#include "server/ServerConfig.h"
#include "server/handlers/HandleCandidates.h"
#include "text/Candidates.h"

using nlohmann::json;
using text::inferCandidates;

namespace {
const std::unordered_set<std::string> kNoList;
const std::unordered_set<std::string> kCommon = {"mina", "sobre", "haz", "un", "rebase", "el", "martes", "jueves"};
}  // namespace

// C-G7: a misheard word is a candidate; a changed word is not.
TEST(Candidates, MisheardWordsAreCandidatesChangedWordsAreNot) {
    auto r = inferCandidates("haz un rebase sobre Mine", "haz un rebase sobre main", {}, kCommon);
    ASSERT_EQ(r.candidates.size(), 2u);
    EXPECT_EQ(r.candidates[0].kind, "vocabulary");
    EXPECT_EQ(r.candidates[0].heard, "Mine");
    EXPECT_EQ(r.candidates[0].term, "main");
    EXPECT_GE(r.candidates[0].confidence, 0.5);
    EXPECT_EQ(r.candidates[1].kind, "replacement");

    EXPECT_TRUE(inferCandidates("nos vemos el martes", "nos vemos el jueves", {}, kCommon).candidates.empty());
}

TEST(Candidates, SpanishSoundsMatch) {
    auto r = inferCandidates("antes de mergiar la rama", "antes de mergear la rama", {}, kNoList);
    ASSERT_EQ(r.candidates.size(), 1u);
    EXPECT_EQ(r.candidates[0].term, "mergear");
    EXPECT_GT(r.candidates[0].confidence, 0.8);
}

// D-V16: without a common-word list, never a replacement.
TEST(Candidates, WithoutACommonWordListOnlyVocabulary) {
    auto r = inferCandidates("haz un rebase sobre Mine", "haz un rebase sobre main", {}, kNoList);
    ASSERT_EQ(r.candidates.size(), 1u);
    EXPECT_EQ(r.candidates[0].kind, "vocabulary");
}

// C-G9: a heard common word may become vocabulary, never a replacement rule.
TEST(Candidates, ACommonHeardWordNeverBecomesAReplacement) {
    auto r = inferCandidates("abre la mina ahora", "abre la main ahora", {}, kCommon);
    for (const auto& c : r.candidates) EXPECT_NE(c.kind, "replacement") << c.heard;
}

TEST(Candidates, OnlyCaseAccentsOrPunctuationIsNoCandidate) {
    EXPECT_TRUE(inferCandidates("abre docker ya", "abre Docker ya", {}, kNoList).candidates.empty());
    EXPECT_TRUE(inferCandidates("la accion es", "la acción es", {}, kNoList).candidates.empty());
    EXPECT_TRUE(inferCandidates("hola que tal", "hola, ¿qué tal?", {}, kNoList).candidates.empty());
}

TEST(Candidates, ARewriteGivesNothing) {
    EXPECT_TRUE(inferCandidates("uno dos tres cuatro cinco", "seis siete ocho nueve diez", {}, kNoList).candidates.empty());
}

TEST(Candidates, InsertionsAndDeletionsAreEditsNotMishearings) {
    EXPECT_TRUE(inferCandidates("abre la pull request ya mismo por favor", "abre la pull request ya", {}, kNoList)
                    .candidates.empty());
}

TEST(Candidates, LongPhrasesAreNotLearned) {
    EXPECT_TRUE(inferCandidates("dijo uno dos tres cuatro y se fue lejos de aqui hoy mismo por la tarde",
                                "dijo uno doce tres cuatro cinco y se fue lejos de aqui hoy mismo por la tarde",
                                {}, kNoList).candidates.size() <= 1u);
}

TEST(Candidates, AnUndoneReplacementIsReportedNotRelearned) {
    std::vector<text::Replacement> applied = {{"r1", "mina", "main"}};
    auto r = inferCandidates("la main de oro", "la mina de oro", applied, kCommon);
    EXPECT_EQ(r.undone, (std::vector<std::string>{"r1"}));
    EXPECT_TRUE(r.candidates.empty());
}

TEST(Candidates, EmptyOrHugeInputGivesNothing) {
    EXPECT_TRUE(inferCandidates("", "algo", {}, kNoList).candidates.empty());
    std::string big;
    for (int i = 0; i < 600; ++i) big += "palabra ";
    EXPECT_TRUE(inferCandidates(big, big + "x", {}, kNoList).candidates.empty());
}

// ── Handler ─────────────────────────────────────────────────────────────────

namespace {
http::response<http::string_body> call(const std::string& body, const std::string& token = "",
                                       const std::string& server_token = "") {
    ServerConfig cfg;
    cfg.auth_token = server_token;
    auto auth = std::make_shared<AuthManager>(server_token);
    http::request<http::string_body> req{http::verb::post, "/v1/vocabulary/candidates", 11};
    if (!token.empty()) req.set(http::field::authorization, "Bearer " + token);
    req.body() = body;
    req.prepare_payload();
    http::response<http::string_body> res;
    HandleCandidates::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); }, cfg, auth, kNoList);
    return res;
}
}  // namespace

TEST(HandleCandidates, ReturnsCandidatesAndUndone) {
    auto res = call(json{{"dictated", "antes de mergiar la rama"}, {"edited", "antes de mergear la rama"},
                         {"applied", json::array()}}.dump());
    ASSERT_EQ(res.result(), http::status::ok) << res.body();
    auto j = json::parse(res.body());
    ASSERT_EQ(j["candidates"].size(), 1u);
    EXPECT_EQ(j["candidates"][0]["term"], "mergear");
    EXPECT_TRUE(j["undone"].is_array());
}

TEST(HandleCandidates, RequiresTheToken) {
    const std::string tok = std::string(40, 'k');
    const std::string body = json{{"dictated", "a"}, {"edited", "b"}}.dump();
    EXPECT_EQ(call(body, "", tok).result(), http::status::unauthorized);
    EXPECT_EQ(call(body, "wrong", tok).result(), http::status::unauthorized);
    EXPECT_EQ(call(body, tok, tok).result(), http::status::ok);
}

TEST(HandleCandidates, RejectsBadInput) {
    EXPECT_EQ(call("not json").result(), http::status::bad_request);
    EXPECT_EQ(call("[1,2]").result(), http::status::bad_request);
    EXPECT_EQ(call(json{{"dictated", 1}, {"edited", "b"}}.dump()).result(), http::status::bad_request);
    EXPECT_EQ(call(json{{"dictated", std::string(2049, 'a')}, {"edited", "b"}}.dump()).result(),
              http::status::payload_too_large);
    json many = json::array();
    for (int i = 0; i < 11; ++i) many.push_back({{"id", "r"}, {"from", "a"}, {"to", "b"}});
    EXPECT_EQ(call(json{{"dictated", "a"}, {"edited", "b"}, {"applied", many}}.dump()).result(),
              http::status::bad_request);
    // Error messages never echo the client's text.
    auto res = call(json{{"dictated", "Zqxsecret"}, {"edited", 5}}.dump());
    EXPECT_EQ(res.body().find("Zqxsecret"), std::string::npos);
}

// The texts are personal data: never in the logs.
TEST(HandleCandidates, LogsNeverContainTheTexts) {
    testing::internal::CaptureStdout();
    testing::internal::CaptureStderr();
    call(json{{"dictated", "sobre Zqxheard ya"}, {"edited", "sobre Zqxterm ya"}}.dump());
    const std::string logs = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
    EXPECT_EQ(logs.find("Zqx"), std::string::npos) << logs;
}
