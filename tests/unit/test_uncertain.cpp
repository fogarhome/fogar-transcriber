#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "server/SessionOptions.h"
#include "text/TextRefiner.h"
#include "text/Uncertain.h"

using text::UncertainWord;
using text::WordProb;
using text::markUncertain;

namespace {

std::string slice(const std::string& text, const UncertainWord& w) {
    // ASCII-only helper: offsets are code points, which equal bytes only without multibyte characters.
    return text.substr(w.start, w.end - w.start);
}

}  // namespace

TEST(UncertainTest, ThresholdZeroMarksNothing) {
    EXPECT_TRUE(markUncertain("hola mundo", {{" hola", 0.01f}, {" mundo", 0.02f}}, 0.0, {}).empty());
}

TEST(UncertainTest, NoWordsMarksNothing) {
    EXPECT_TRUE(markUncertain("hola mundo", {}, 0.5, {}).empty());
}

TEST(UncertainTest, MarksOnlyWordsBelowTheThresholdWithoutTheirPunctuation) {
    const std::string text = "Hola, (mundo) cruel.";
    const auto u = markUncertain(text, {{" Hola,", 0.9f}, {" (mundo)", 0.2f}, {" cruel.", 0.5f}, }, 0.5, {});
    ASSERT_EQ(u.size(), 1u);   // 0.5 is not below 0.5
    EXPECT_EQ(slice(text, u[0]), "mundo");
    EXPECT_FLOAT_EQ(u[0].p, 0.2f);
    EXPECT_TRUE(u[0].suggestion.empty());
}

TEST(UncertainTest, OffsetsAreUnicodeCodePointsNotBytes) {
    // "Está aquí, " is 11 code points but 13 bytes; "ñandú" is 5 code points and 7 bytes.
    const std::string text = "Está aquí, ñandú también";
    const auto u = markUncertain(text, {{" Está", 0.9f}, {" aquí,", 0.9f}, {" ñandú", 0.1f}, {" también", 0.9f}}, 0.3, {});
    ASSERT_EQ(u.size(), 1u);
    EXPECT_EQ(u[0].start, 11u);
    EXPECT_EQ(u[0].end, 16u);
    EXPECT_EQ(text.substr(13, 7), "ñandú");   // the byte range differs from the reported one
}

TEST(UncertainTest, AWordTheRulesRewroteLosesItsFlagAndOneThatSurvivesKeepsIt) {
    const std::string text = "puerto 8003 hoy";
    const std::vector<WordProb> words = {{" puerto", 0.1f}, {" ocho", 0.1f}, {" mil", 0.1f}, {" tres", 0.1f}, {" hoy", 0.9f}};
    const auto u = markUncertain(text, words, 0.5, {});
    ASSERT_EQ(u.size(), 1u);
    EXPECT_EQ(slice(text, u[0]), "puerto");
}

TEST(UncertainTest, ARepeatedWordMapsToItsOwnOccurrence) {
    const std::string text = "de casa de campo";
    const auto u = markUncertain(text, {{" de", 0.9f}, {" casa", 0.9f}, {" de", 0.1f}, {" campo", 0.9f}}, 0.5, {});
    ASSERT_EQ(u.size(), 1u);
    EXPECT_EQ(u[0].start, 8u);
}

TEST(UncertainTest, WordsOnlyPunctuationAreIgnored) {
    const std::string text = "hola - mundo";
    const auto u = markUncertain(text, {{" hola", 0.9f}, {" -", 0.0f}, {" mundo", 0.1f}}, 0.5, {});
    ASSERT_EQ(u.size(), 1u);
    EXPECT_EQ(slice(text, u[0]), "mundo");
}

TEST(UncertainTest, SuggestsAVocabularyTermThatSoundsTheSame) {
    const std::vector<std::string> vocab = {"Kubernetes", "Backup", "pull request", "Docker"};
    const std::string text = "lanza cubernetes y el vacup";
    const auto u = markUncertain(text, {{" lanza", 0.9f}, {" cubernetes", 0.2f}, {" y", 0.9f}, {" el", 0.9f}, {" vacup", 0.2f}}, 0.5, vocab);
    ASSERT_EQ(u.size(), 2u);
    EXPECT_EQ(u[0].suggestion, "Kubernetes");
    EXPECT_EQ(u[1].suggestion, "Backup");
}

TEST(UncertainTest, NoSuggestionForTheTermItselfOrAnUnrelatedWordOrAMultiWordTerm) {
    const std::vector<std::string> vocab = {"Docker", "pull request"};
    const auto u = markUncertain("docker pul rekest otra", {{" docker", 0.1f}, {" pul", 0.1f}, {" rekest", 0.1f}, {" otra", 0.1f}}, 0.5, vocab);
    ASSERT_EQ(u.size(), 4u);
    for (const auto& w : u) EXPECT_TRUE(w.suggestion.empty());
}

TEST(UncertainTest, PhoneticKeyJoinsSpanishSpellings) {
    using text::uncertain_detail::phoneticKey;
    EXPECT_EQ(phoneticKey("hasta"), phoneticKey("asta"));
    EXPECT_EQ(phoneticKey("llave"), phoneticKey("yabe"));
    EXPECT_EQ(phoneticKey("cine"), phoneticKey("sine"));
    EXPECT_EQ(phoneticKey("zine"), phoneticKey("cine"));
    EXPECT_EQ(phoneticKey("queso"), phoneticKey("keso"));
    EXPECT_EQ(phoneticKey("gente"), phoneticKey("jente"));
    EXPECT_EQ(phoneticKey("guerra"), "gera");   // gue: the u is silent
    EXPECT_NE(phoneticKey("guerra"), phoneticKey("gerra"));   // ge = je
    EXPECT_EQ(phoneticKey("Árbol"), phoneticKey("arbol"));
    EXPECT_NE(phoneticKey("casa"), phoneticKey("cosa"));
}

// C6: layer 5 only marks. Whatever the words and the threshold, the text, the raw text and the
// edits are the ones the rules alone give, in both modes.
TEST(UncertainTest, NeverChangesTheText) {
    const std::string replaced = "Quedamos el lunes, no, no, el miércoles. Primero uno dos tres.";
    const std::vector<WordProb> words = {{" Quedamos", 0.01f}, {" el", 0.01f}, {" lunes,", 0.01f}, {" no,", 0.01f},
                                         {" no,", 0.01f}, {" el", 0.01f}, {" miércoles.", 0.01f}, {" Primero", 0.01f}};
    for (const char* mode : {"clean", "literal"}) {
        const auto plain = text::buildFinalText(replaced, mode, {"miércoles"}, nullptr, std::chrono::milliseconds(50));
        const auto marked = text::buildFinalText(replaced, mode, {"miércoles"}, nullptr, std::chrono::milliseconds(50), words, 0.99);
        EXPECT_EQ(marked.text, plain.text) << mode;
        EXPECT_EQ(marked.raw, plain.raw) << mode;
        EXPECT_EQ(marked.kinds, plain.kinds) << mode;
        EXPECT_TRUE(plain.uncertain.empty()) << mode;
        EXPECT_FALSE(marked.uncertain.empty()) << mode;
    }
}

TEST(UncertainTest, CleanModeMarksOverTheCleanedTextAndLiteralOverTheRawOne) {
    const std::string replaced = "Quedamos el lunes, no, no, el miércoles.";
    const std::vector<WordProb> words = {{" Quedamos", 0.9f}, {" el", 0.9f}, {" lunes,", 0.1f}, {" no,", 0.9f},
                                         {" no,", 0.9f}, {" el", 0.9f}, {" miércoles.", 0.1f}};
    const auto clean = text::buildFinalText(replaced, "clean", {}, nullptr, std::chrono::milliseconds(50), words, 0.5);
    EXPECT_EQ(clean.text, "Quedamos el miércoles.");
    ASSERT_EQ(clean.uncertain.size(), 1u);   // "lunes" was rewritten away: its flag is dropped
    EXPECT_EQ(clean.uncertain[0].start, 12u);
    EXPECT_EQ(clean.uncertain[0].end, 21u);

    const auto literal = text::buildFinalText(replaced, "literal", {}, nullptr, std::chrono::milliseconds(50), words, 0.5);
    EXPECT_EQ(literal.text, replaced);
    ASSERT_EQ(literal.uncertain.size(), 2u);
    EXPECT_EQ(slice(literal.text, literal.uncertain[0]), "lunes");
    EXPECT_EQ(literal.uncertain[1].start, 30u);   // code points; "miércoles" is 9 of them but 10 bytes
    EXPECT_EQ(literal.uncertain[1].end, 39u);
}

TEST(UncertainTest, ATextFarFromTheWordsKeepsNoFlagsInsteadOfGuessingThem) {
    // A refiner (or anything else) that rewrote the whole text leaves nothing to map the words onto.
    EXPECT_TRUE(markUncertain("otra cosa distinta", {{" uno", 0.1f}, {" dos", 0.1f}}, 0.5, {}).empty());
}

TEST(UncertainTest, GroupWordsCutsAtTokensThatStartWithASpace) {
    // " con" "fig" "ur" "ación" " nueva": a word spread over four tokens, then another.
    const auto w = text::groupWords({{" con", 0.9f}, {"fig", 0.8f}, {"ur", 0.7f}, {"ación", 0.95f}, {" nueva", 0.6f}});
    ASSERT_EQ(w.size(), 2u);
    EXPECT_EQ(w[0].text, " configuración");
    EXPECT_EQ(w[1].text, " nueva");
    EXPECT_FLOAT_EQ(w[1].p, 0.6f);
    EXPECT_TRUE(text::groupWords({}).empty());
}

TEST(UncertainTest, GroupWordsTakesTheMinimumOverTheLettersAndDigits) {
    const auto w = text::groupWords({{" ser", 0.9f}, {"ver", 0.3f}, {"5", 0.6f}});
    ASSERT_EQ(w.size(), 1u);
    EXPECT_FLOAT_EQ(w[0].p, 0.3f);
    const auto n = text::groupWords({{" ñ", 0.5f}, {"á", 0.4f}});   // non-ASCII letters count
    EXPECT_FLOAT_EQ(n[0].p, 0.4f);
}

TEST(UncertainTest, GroupWordsIgnoresPunctuationTokensWhenTakingTheMinimum) {
    const auto w = text::groupWords({{" hola", 0.9f}, {",", 0.01f}, {" mundo", 0.8f}, {".", 0.02f}, {" -", 0.05f}});
    ASSERT_EQ(w.size(), 3u);
    EXPECT_EQ(w[0].text, " hola,");
    EXPECT_FLOAT_EQ(w[0].p, 0.9f);   // the comma's 0.01 does not lower "hola"
    EXPECT_FLOAT_EQ(w[1].p, 0.8f);
    EXPECT_FLOAT_EQ(w[2].p, 1.0f);   // a word of only punctuation keeps 1: nothing to flag
}

TEST(UncertainTest, JsonHasOffsetsRoundedProbabilityAndSuggestionOnlyWhenThereIsOne) {
    std::vector<UncertainWord> v(2);
    v[0].start = 1; v[0].end = 4; v[0].p = 0.123456f;
    v[1].start = 5; v[1].end = 9; v[1].p = 0.5f; v[1].suggestion = "Kubernetes";
    const auto j = uncertainJson(v);
    ASSERT_EQ(j.size(), 2u);
    EXPECT_EQ(j[0]["start"], 1);
    EXPECT_EQ(j[0]["end"], 4);
    EXPECT_DOUBLE_EQ(j[0]["p"].get<double>(), 0.123);
    EXPECT_FALSE(j[0].contains("suggestion"));
    EXPECT_EQ(j[1]["suggestion"], "Kubernetes");
}
