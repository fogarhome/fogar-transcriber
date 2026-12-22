#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "server/SessionOptions.h"
#include "text/TextRefiner.h"

using namespace std::chrono_literals;

namespace {

struct FakeRefiner : text::TextRefiner {
    std::function<std::string(const std::string&)> fn;
    std::atomic<int> calls{0};
    std::string refine(const std::string& t, const std::vector<std::string>&) override {
        ++calls;
        return fn ? fn(t) : t;
    }
};

const std::string kSpoken = "Quedamos el lunes, no, no, el miércoles.";
const std::string kRules = "Quedamos el miércoles.";

}  // namespace

// (a) no refiner: the rules' output, and nothing to call
TEST(TextRefiner, WithoutARefinerTheFinalIsTheRulesOutput) {
    auto f = text::buildFinalText(kSpoken, "clean", {}, nullptr, 800ms);
    EXPECT_EQ(f.text, kRules);
    EXPECT_EQ(f.raw, kSpoken);
    EXPECT_EQ(f.kinds, (std::vector<std::string>{"self_correction"}));
}

// (b) slower than the timeout: the rules' output, in about the timeout
TEST(TextRefiner, ASlowRefinerCostsAtMostTheTimeout) {
    auto r = std::make_shared<FakeRefiner>();
    r->fn = [](const std::string&) { std::this_thread::sleep_for(1500ms); return std::string("late"); };
    const auto t0 = std::chrono::steady_clock::now();
    auto f = text::buildFinalText(kSpoken, "clean", {}, r, 100ms);
    const auto took = std::chrono::steady_clock::now() - t0;
    EXPECT_EQ(f.text, kRules);
    EXPECT_GE(took, 100ms);
    EXPECT_LT(took, 1200ms);   // only proves the 1500 ms refiner was not awaited (slack for loaded CI)
    EXPECT_EQ(r->calls, 1);
}

// (c) throws: the rules' output
TEST(TextRefiner, AThrowingRefinerLeavesTheRulesOutput) {
    auto r = std::make_shared<FakeRefiner>();
    r->fn = [](const std::string&) -> std::string { throw std::runtime_error("down"); };
    auto f = text::buildFinalText(kSpoken, "clean", {}, r, 800ms);
    EXPECT_EQ(f.text, kRules);
    EXPECT_EQ(f.raw, kSpoken);
}

// (d) answers in time: its text is the final's, raw stays
TEST(TextRefiner, ARefinersTextReplacesTheRulesOutputAndRawStays) {
    auto r = std::make_shared<FakeRefiner>();
    r->fn = [](const std::string& t) { return t + " Gracias."; };
    auto f = text::buildFinalText(kSpoken, "clean", {}, r, 800ms);
    EXPECT_EQ(f.text, kRules + " Gracias.");
    EXPECT_EQ(f.raw, kSpoken);
}

TEST(TextRefiner, AnEmptyAnswerOrAnEmptyTextKeepsTheRulesOutput) {
    auto r = std::make_shared<FakeRefiner>();
    r->fn = [](const std::string&) { return std::string(); };
    EXPECT_EQ(text::buildFinalText(kSpoken, "clean", {}, r, 800ms).text, kRules);
    EXPECT_EQ(text::buildFinalText("", "clean", {}, r, 800ms).text, "");
    EXPECT_EQ(r->calls, 1);   // nothing to refine in an empty text
}

TEST(TextRefiner, LiteralModeSkipsTheRulesAndTheRefiner) {
    auto r = std::make_shared<FakeRefiner>();
    r->fn = [](const std::string&) { return std::string("changed"); };
    auto f = text::buildFinalText(kSpoken, "literal", {}, r, 800ms);
    EXPECT_EQ(f.text, kSpoken);
    EXPECT_EQ(f.raw, kSpoken);
    EXPECT_TRUE(f.kinds.empty());
    EXPECT_EQ(r->calls, 0);
}

// An empty TEXT_LLM_URL builds nothing: no object, so no network call can happen.
TEST(TextRefiner, AnEmptyUrlBuildsNoRefiner) {
    ServerConfig cfg;
    EXPECT_TRUE(cfg.text_llm_url.empty());
    EXPECT_EQ(cfg.text_llm_timeout_ms, 800);
    EXPECT_EQ(makeTextRefiner(cfg, "es"), nullptr);
    // No LLM client yet: a configured URL must not build a refiner either (no network,
    // no held worker thread). The PR that adds it changes this expectation.
    cfg.text_llm_url = "http://llm.invalid/refine";
    EXPECT_EQ(makeTextRefiner(cfg, "es"), nullptr);
}

TEST(TextRefiner, TextModeValidation) {
    SessionOptions o;
    EXPECT_EQ(o.text_mode, "clean");
    EXPECT_EQ(o.check(), "");
    o.text_mode = "literal";
    EXPECT_EQ(o.check(), "");
    for (const char* bad : {"", "raw", "Clean", "literal "}) {
        o.text_mode = bad;
        EXPECT_NE(o.check(), "") << bad;
    }
}
