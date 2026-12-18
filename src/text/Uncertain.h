#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "text/TextPipeline.h"

// Layer 5: words Whisper was unsure about. Marks them, never changes the text.
// Pure, no I/O, nothing logged: the texts and the vocabulary are personal data.
namespace text {

/// One word as Whisper wrote it: its text (leading space and attached punctuation allowed)
/// and the lowest probability among its letter/digit tokens.
struct WordProb {
    std::string text;
    float p = 1.0f;
};

/// One decoded token: its text (a word's first token starts with a space) and Whisper's probability.
struct TokenProb {
    std::string text;
    float p = 1.0f;
};

struct UncertainWord {
    size_t start = 0;         // offsets in the final text, in Unicode code points (not bytes)
    size_t end = 0;           // exclusive
    float p = 0.0f;
    std::string suggestion;   // a session vocabulary term that sounds like the word; may be empty
};

namespace uncertain_detail {

namespace d = pipeline_detail;

// shortcut: the key is Spanish-only. English terms get false suggestions (a flagged "vas" suggests
// "Bash": both give "bas") and some are never matched ("Git": "guit" gives "git", "Git" gives "jit").
// A suggestion is only a hint for the UI, so no per-language table until real dictations show it matters.
/// A rough Spanish phonetic key: words that sound alike share it ("kubernetes"/"cubernetes",
/// "bacup"/"vacup", "hasta"/"asta"). Lowercase, no accents, silent h, v = b, ll = y,
/// c(e,i) and z = s, qu/k/c = k, g(e,i) = j, gu(e,i) = g, doubled letters collapsed.
inline std::string phoneticKey(const std::string& word) {
    std::string s;
    for (char c : d::fold(word)) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) s += c;
    }
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        const char next = i + 1 < s.size() ? s[i + 1] : '\0';
        const bool soft = next == 'e' || next == 'i';
        char m = c;
        if (c == 'c' && next == 'h') { m = 'x'; ++i; }                 // ch
        else if (c == 'h') continue;                                  // silent
        else if (c == 'l' && next == 'l') { m = 'y'; ++i; }           // ll
        else if (c == 'v' || c == 'w') m = 'b';
        else if (c == 'z') m = 's';
        else if (c == 'c') m = soft ? 's' : 'k';
        else if (c == 'q') { m = 'k'; if (next == 'u') ++i; }         // qu
        else if (c == 'k') m = 'k';
        else if (c == 'g' && soft) m = 'j';
        else if (c == 'g' && next == 'u' && i + 2 < s.size() && (s[i + 2] == 'e' || s[i + 2] == 'i')) ++i;   // gue, gui
        if (out.empty() || out.back() != m) out += m;
    }
    return out;
}

// Letters and digits only: a lone ASCII dash or symbol is no word to flag. shortcut: non-ASCII
// punctuation ("¿", "—") passes as a letter here (isWordByte); see groupWords.
inline bool hasWordChar(const std::string& s) {
    return std::any_of(s.begin(), s.end(), [](char c) { return isWordByte(c); });
}

struct Token {
    std::string key;      // the word without punctuation, lowercase (accents kept)
    size_t begin, end;    // byte range of the word in the text
};

inline std::vector<Token> wordTokens(const std::string& s) {
    std::vector<Token> out;
    size_t i = 0;
    while (i < s.size()) {
        if (const size_t n = d::wsLen(s, i)) { i += n; continue; }
        const size_t b = i;
        while (i < s.size() && !d::wsLen(s, i)) ++i;
        const std::string piece = s.substr(b, i - b);
        size_t pb, pe;
        d::bodyRange(piece, pb, pe);
        std::string key = foldCase(piece.substr(pb, pe - pb));
        if (hasWordChar(key)) out.push_back({std::move(key), b + pb, b + pe});
    }
    return out;
}

/// Pairs (index in a, index in b) of a longest common subsequence of equal keys. A common
/// prefix and suffix are matched first (the rules touch few places); the middle uses a
/// table capped at ~4M cells, and past that cap it is left unmatched (no flags there).
inline std::vector<std::pair<size_t, size_t>> alignKeys(const std::vector<std::string>& a,
                                                        const std::vector<std::string>& b) {
    std::vector<std::pair<size_t, size_t>> out;
    size_t lo = 0;
    while (lo < a.size() && lo < b.size() && a[lo] == b[lo]) { out.push_back({lo, lo}); ++lo; }
    size_t ea = a.size(), eb = b.size();
    std::vector<std::pair<size_t, size_t>> tail;
    while (ea > lo && eb > lo && a[ea - 1] == b[eb - 1]) { --ea; --eb; tail.push_back({ea, eb}); }
    const size_t n = ea - lo, m = eb - lo;
    if (n && m && n * m <= (4u << 20)) {
        std::vector<uint16_t> t((n + 1) * (m + 1), 0);   // min(n, m) <= 2048 under the cap
        auto at = [&](size_t i, size_t j) -> uint16_t& { return t[i * (m + 1) + j]; };
        for (size_t i = n; i-- > 0;) {
            for (size_t j = m; j-- > 0;) {
                at(i, j) = a[lo + i] == b[lo + j] ? at(i + 1, j + 1) + 1 : std::max(at(i + 1, j), at(i, j + 1));
            }
        }
        for (size_t i = 0, j = 0; i < n && j < m;) {
            if (a[lo + i] == b[lo + j]) { out.push_back({lo + i, lo + j}); ++i; ++j; }
            else if (at(i + 1, j) >= at(i, j + 1)) ++i;
            else ++j;
        }
    }
    out.insert(out.end(), tail.rbegin(), tail.rend());
    return out;
}

inline size_t codePoints(const std::string& s, size_t from, size_t to) {
    size_t n = 0;
    for (size_t i = from; i < to; ++i) n += (static_cast<unsigned char>(s[i]) & 0xC0) != 0x80;
    return n;
}

}  // namespace uncertain_detail

/// Groups tokens into words: a word runs up to the next token that starts with a space, and its
/// probability is the lowest among its tokens that hold a letter or a digit (a doubtful comma must not
/// flag the word before it; a word with no such token keeps 1). Pure; the caller skips special tokens.
// shortcut: a token with any non-ASCII byte counts as holding a letter (isWordByte), so non-ASCII
// punctuation ("¿", "—", "€") can lower a word's probability or make a lone symbol a word. E3 used the
// same rule, so the threshold matches it; revisit both together when E3 is repeated with real dictations.
inline std::vector<WordProb> groupWords(const std::vector<TokenProb>& tokens) {
    std::vector<WordProb> words;
    for (const auto& t : tokens) {
        if (t.text.empty()) continue;
        if (words.empty() || t.text[0] == ' ') words.push_back({"", 1.0f});
        WordProb& w = words.back();
        w.text += t.text;
        if (std::any_of(t.text.begin(), t.text.end(), [](char c) { return isWordByte(c); })) w.p = std::min(w.p, t.p);
    }
    return words;
}

/// Marks the words of `text` whose probability is below `threshold` (0 = off). `words` are
/// Whisper's words for the same utterance; `text` is what the client gets, after replacements,
/// rules and refiner. A flagged word is mapped onto `text` only if it survives there unchanged
/// (same word, found by aligning both word lists): one the rules rewrote, merged or dropped
/// loses its flag. If a flagged word sounds like a single-word term of `vocabulary` (and is not
/// that term already), the term goes in `suggestion`. Never modifies or returns text.
// shortcut: multi-word vocabulary terms are not suggested (the key compares one word to one term).
inline std::vector<UncertainWord> markUncertain(const std::string& text, const std::vector<WordProb>& words,
                                                double threshold, const std::vector<std::string>& vocabulary) {
    namespace u = uncertain_detail;
    std::vector<UncertainWord> out;
    if (!(threshold > 0.0) || words.empty() || text.empty()) return out;

    // Whisper's words without the ones that are only punctuation, which the text has no token for.
    std::vector<std::string> wkeys;
    std::vector<float> wp;
    for (const auto& w : words) {
        const std::string k = pipeline_detail::core(pipeline_detail::stripWs(w.text));   // Whisper words start with a space
        if (!u::hasWordChar(k)) continue;
        wkeys.push_back(k);
        wp.push_back(w.p);
    }
    const std::vector<u::Token> toks = u::wordTokens(text);
    std::vector<std::string> tkeys;
    for (const auto& t : toks) tkeys.push_back(t.key);

    std::vector<std::pair<std::string, std::string>> terms;   // phonetic key, term
    for (const auto& term : vocabulary) {
        if (term.empty() || term.find(' ') != std::string::npos) continue;
        if (std::string k = u::phoneticKey(term); k.size() >= 3) terms.emplace_back(std::move(k), term);
    }

    for (const auto& [wi, ti] : u::alignKeys(wkeys, tkeys)) {
        if (!(wp[wi] < threshold)) continue;
        const u::Token& t = toks[ti];
        UncertainWord uw;
        uw.start = u::codePoints(text, 0, t.begin);
        uw.end = uw.start + u::codePoints(text, t.begin, t.end);
        uw.p = wp[wi];
        const std::string k = u::phoneticKey(t.key);
        if (k.size() >= 3) {
            for (const auto& [tk, term] : terms) {
                if (tk == k && foldCase(term) != t.key) { uw.suggestion = term; break; }
            }
        }
        out.push_back(std::move(uw));
    }
    return out;
}

}  // namespace text
