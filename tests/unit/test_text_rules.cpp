#include <gtest/gtest.h>
#include <whisper.h>

#include <filesystem>
#include <string>
#include <vector>

#include "text/TextRules.h"

using text::Replacements;

TEST(Replacements, WholeWordsOnlyAndCaseInsensitive) {
    Replacements r({{"r1", "mine", "main"}});
    EXPECT_EQ(r.apply("haz rebase sobre Mine.").text, "haz rebase sobre main.");
    EXPECT_EQ(r.apply("MINE y mine").text, "main y main");
    EXPECT_EQ(r.apply("Minecraft y examine").text, "Minecraft y examine");   // not inside words
    EXPECT_EQ(r.apply("mine").applied, (std::vector<std::string>{"r1"}));
    EXPECT_TRUE(r.apply("nada").applied.empty());
}

TEST(Replacements, AccentedCapitalsFoldAndAccentedLettersAreWordCharacters) {
    Replacements r({{"r1", "ñu", "Ñu"}, {"r2", "mergiar", "mergear"}});
    EXPECT_EQ(r.apply("un ÑU pasa").text, "un Ñu pasa");
    EXPECT_EQ(r.apply("Mergiar ya").text, "mergear ya");
    EXPECT_EQ(r.apply("piñu").text, "piñu");                 // ñ is a letter: no boundary before "u"
    EXPECT_EQ(r.apply("acción mergiaré").text, "acción mergiaré");
}

TEST(Replacements, TheLongestRuleWinsAndTextIsLiteral) {
    Replacements r({{"short", "pull", "PULL"}, {"long", "pull request", "pull request"}, {"re", "a.b", "x"}});
    EXPECT_EQ(r.apply("abre una pull request").text, "abre una pull request");
    EXPECT_TRUE(r.apply("abre una pull request").applied.empty());   // matched, but changed nothing
    EXPECT_EQ(r.apply("abre una Pull Request").applied, (std::vector<std::string>{"long"}));
    EXPECT_EQ(r.apply("haz pull").text, "haz PULL");
    EXPECT_EQ(r.apply("aXb a.b").text, "aXb x");               // no regular expressions
}

TEST(Replacements, MalformedUtf8NeverSkipsTheNextByte) {
    EXPECT_EQ(text::foldCase(std::string("\xC3" "A")), std::string("\xC3" "a"));
    EXPECT_EQ(text::foldCase(std::string("\xC3")), std::string("\xC3"));   // truncated at the end
}

TEST(Replacements, EachIdIsReportedOnce) {
    Replacements r({{"a", "uno", "1"}, {"b", "dos", "2"}});
    EXPECT_EQ(r.apply("dos uno dos").applied, (std::vector<std::string>{"b", "a"}));
}

TEST(VocabularyPrompt, KeepsThePrefixOfTheListThatFitsTheBudget) {
    auto words = [](const std::string& s) {   // fake tokenizer: one token per space-separated word
        int n = 0;
        bool in = false;
        for (char c : s) { if (c != ' ' && !in) ++n; in = c != ' '; }
        return n;
    };
    const auto p = text::buildVocabularyPrompt({"Docker", "rebase", "pull request", "worktree"}, 5, words);
    EXPECT_EQ(p.prompt, "Glosario: Docker, rebase, pull request.");
    EXPECT_EQ(p.used, 3);
    EXPECT_EQ(text::buildVocabularyPrompt({"Docker"}, 1, words).used, 0);   // "Glosario:" alone is a token
    EXPECT_EQ(text::buildVocabularyPrompt({}, 150, words).prompt, "");
}

TEST(VocabularyPrompt, RealTokenizerNeverExceedsTheBudget) {
    const std::string model = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/models/ggml-base.bin";
    if (!std::filesystem::exists(model)) GTEST_SKIP() << "ggml-base not found";
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context* ctx = whisper_init_from_file_with_params(model.c_str(), cp);
    ASSERT_NE(ctx, nullptr);
    auto count = [ctx](const std::string& s) {
        std::vector<whisper_token> t(512);
        const int n = whisper_tokenize(ctx, s.c_str(), t.data(), static_cast<int>(t.size()));
        return n < 0 ? -n : n;
    };
    std::vector<std::string> terms;
    for (int i = 0; i < 100; ++i) terms.push_back("Kubernetes" + std::to_string(i));
    const auto p = text::buildVocabularyPrompt(terms, 140, count);
    EXPECT_GT(p.used, 5);
    EXPECT_LT(p.used, 100);
    EXPECT_LE(count(p.prompt), 140);
    // What whisper.cpp keeps: the last 223 tokens of prompt + per-chunk tail. The
    // vocabulary goes last, right before a 200-char tail, and must survive whole.
    const std::string tail =
        " Según Daniel Lantagne, especialista en la enfermedad que trabaja para la ONU, es probable "
        "que el brote haya sido provocado por las fuerzas de paz. Atleta integral, el tigre trepa, nada "
        "y salta muy lejos.";
    ASSERT_GE(tail.size(), 200u);
    EXPECT_LE(count(p.prompt + " " + tail.substr(0, 200)), 223);
    whisper_free(ctx);
}

TEST(TextRules, ControlCharactersAreDetected) {
    EXPECT_FALSE(text::hasControlChar("pull request ñ"));
    EXPECT_TRUE(text::hasControlChar(std::string("a\nb")));
    EXPECT_TRUE(text::hasControlChar(std::string("a\x7f")));
    EXPECT_TRUE(text::hasControlChar("main\xE2\x80\xAE"));   // U+202E right-to-left override (bytes, no bidi in source)
    EXPECT_TRUE(text::hasControlChar("ma​in"));    // zero-width space
    EXPECT_TRUE(text::hasControlChar("a b"));      // line separator
    EXPECT_TRUE(text::hasControlChar("﻿main"));    // BOM
    EXPECT_FALSE(text::hasControlChar("señal — «main» €"));
}
