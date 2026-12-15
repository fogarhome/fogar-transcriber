#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "text/TextRules.h"

// Infers vocabulary and replacement candidates from what was dictated and what the
// user finally sent, without asking the user. Stateless: the gateway counts how
// often each candidate shows up and applies the thresholds. Pure and model-free.
// The texts are personal data: callers must never log them.
namespace text {

struct Candidate {
    std::string kind;     // "vocabulary" or "replacement"
    std::string heard;    // what the transcript said
    std::string term;     // what the user wrote instead
    double confidence = 0.0;
};

struct CandidatesResult {
    std::vector<Candidate> candidates;
    std::vector<std::string> undone;   // ids of applied rules the user reverted
};

/// Lowercase and without Spanish accents (á é í ó ú ü ñ → a e i o u u n).
inline std::string foldAccents(const std::string& s) {
    const std::string f = foldCase(s);
    std::string out;
    out.reserve(f.size());
    for (size_t i = 0; i < f.size(); ++i) {
        if (static_cast<unsigned char>(f[i]) == 0xC3 && i + 1 < f.size()) {
            switch (static_cast<unsigned char>(f[i + 1])) {
                case 0xA1: out += 'a'; ++i; continue;
                case 0xA9: out += 'e'; ++i; continue;
                case 0xAD: out += 'i'; ++i; continue;
                case 0xB3: out += 'o'; ++i; continue;
                case 0xBA: case 0xBC: out += 'u'; ++i; continue;
                case 0xB1: out += 'n'; ++i; continue;
                default: break;
            }
        }
        out += f[i];
    }
    return out;
}

/// A rough Spanish sound key: letters only, c/z/s and b/v merged, silent h dropped,
/// doubled letters collapsed. Good enough to tell a misheard word ("Mine" / "main",
/// "mergiar" / "mergear") from a changed one ("martes" / "jueves").
inline std::string soundKey(const std::string& s) {
    const std::string a = foldAccents(s);
    std::string k;
    for (size_t i = 0; i < a.size(); ++i) {
        const char c = a[i];
        const char next = i + 1 < a.size() ? a[i + 1] : '\0';
        char out;
        if (c >= '0' && c <= '9') out = c;
        else if (c < 'a' || c > 'z') continue;
        else if (c == 'h') continue;
        else if (c == 'q' && next == 'u') { out = 'k'; ++i; }
        else if (c == 'c') out = (next == 'e' || next == 'i') ? 's' : 'k';
        else if (c == 'g' && (next == 'e' || next == 'i')) out = 'j';
        else if (c == 'z') out = 's';
        else if (c == 'v' || c == 'w') out = 'b';
        else if (c == 'l' && next == 'l') { out = 'y'; ++i; }
        else out = c;
        if (k.empty() || k.back() != out) k += out;
    }
    return k;
}

inline size_t editDistance(const std::string& a, const std::string& b) {
    std::vector<size_t> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) prev[j] = j;
    for (size_t i = 1; i <= a.size(); ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= b.size(); ++j) {
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1)});
        }
        std::swap(prev, cur);
    }
    return prev[b.size()];
}

/// 1 = same sound key, 0 = nothing in common.
inline double soundSimilarity(const std::string& a, const std::string& b) {
    const std::string ka = soundKey(a), kb = soundKey(b);
    const size_t n = std::max(ka.size(), kb.size());
    if (n == 0) return 0.0;
    return 1.0 - static_cast<double>(editDistance(ka, kb)) / static_cast<double>(n);
}

namespace detail {

/// Strips punctuation around a word: ASCII and the usual Spanish/typographic marks.
inline std::string trimPunctuation(std::string w) {
    static const char* const marks[] = {"\xC2\xA1", "\xC2\xBF", "\xC2\xAB", "\xC2\xBB",        // ¡ ¿ « »
                                        "\xE2\x80\x9C", "\xE2\x80\x9D", "\xE2\x80\x98",      // “ ” ‘
                                        "\xE2\x80\x99", "\xE2\x80\xA6", "\xE2\x80\x94",      // ’ … —
                                        "\xE2\x80\x93"};                                     // –
    auto isPunct = [](unsigned char c) { return c < 0x80 && !isWordByte(static_cast<char>(c)); };
    for (bool changed = true; changed && !w.empty();) {
        changed = false;
        while (!w.empty() && isPunct(static_cast<unsigned char>(w.front()))) { w.erase(0, 1); changed = true; }
        while (!w.empty() && isPunct(static_cast<unsigned char>(w.back()))) { w.pop_back(); changed = true; }
        for (const char* m : marks) {
            const std::string mark(m);
            if (w.size() >= mark.size() && w.compare(0, mark.size(), mark) == 0) { w.erase(0, mark.size()); changed = true; }
            if (w.size() >= mark.size() && w.compare(w.size() - mark.size(), mark.size(), mark) == 0) {
                w.erase(w.size() - mark.size()); changed = true;
            }
        }
    }
    return w;
}

/// `phrase` appears in `text` as whole words, case-insensitively.
inline bool containsPhrase(const std::string& text, const std::string& phrase) {
    if (phrase.empty()) return false;
    return !Replacements({{"_", phrase, "\x01"}}).apply(text).applied.empty();
}

/// Words split on whitespace, with surrounding punctuation removed.
inline std::vector<std::string> words(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i;
        size_t j = i;
        while (j < s.size() && !(s[j] == ' ' || s[j] == '\n' || s[j] == '\t' || s[j] == '\r')) ++j;
        if (j > i) {
            std::string w = trimPunctuation(s.substr(i, j - i));
            if (!w.empty()) out.push_back(w);
        }
        i = j;
    }
    return out;
}

inline std::string join(const std::vector<std::string>& w, size_t from, size_t to) {
    std::string out;
    for (size_t i = from; i < to; ++i) out += (i > from ? " " : "") + w[i];
    return out;
}

}  // namespace detail

struct CandidateLimits {
    size_t max_words = 512;             // per text; longer texts give nothing
    double max_changed_ratio = 0.3;     // more than this is a rewrite, not a correction
    size_t max_phrase_words = 3;
    size_t max_term_bytes = 40;
    double min_similarity = 0.5;
    size_t max_candidates = 10;
};

/// `applied` are the replacements the server applied to `dictated` (from
/// final.applied_replacements). `common` is a lowercase word list: a heard word in
/// it never becomes a replacement. An empty list means no replacement candidates at
/// all (the safe default: a wrong rule would rewrite correct text).
inline CandidatesResult inferCandidates(const std::string& dictated, const std::string& edited,
                                        const std::vector<Replacement>& applied,
                                        const std::unordered_set<std::string>& common,
                                        const CandidateLimits& lim = {}) {
    CandidatesResult res;

    // Undone rules are judged on the whole texts, before any other filter: the rule's
    // `to` was shown and is gone, and its `from` is back (a multi-word rule partly
    // shares words with its revert, so word hunks alone miss it).
    for (const auto& r : applied) {
        if (foldCase(r.from) == foldCase(r.to)) continue;
        if (detail::containsPhrase(dictated, r.to) && !detail::containsPhrase(edited, r.to) &&
            detail::containsPhrase(edited, r.from) &&
            std::find(res.undone.begin(), res.undone.end(), r.id) == res.undone.end()) {
            res.undone.push_back(r.id);
        }
    }

    const auto a = detail::words(dictated), b = detail::words(edited);
    if (a.empty() || a.size() > lim.max_words || b.size() > lim.max_words) return res;

    std::vector<std::string> ka, kb;
    for (const auto& w : a) ka.push_back(foldCase(w));
    for (const auto& w : b) kb.push_back(foldCase(w));

    // Longest common subsequence of words, then the unmatched runs ("hunks").
    std::vector<std::vector<uint16_t>> lcs(a.size() + 1, std::vector<uint16_t>(b.size() + 1, 0));
    for (size_t i = a.size(); i-- > 0;) {
        for (size_t j = b.size(); j-- > 0;) {
            lcs[i][j] = ka[i] == kb[j] ? lcs[i + 1][j + 1] + 1 : std::max(lcs[i + 1][j], lcs[i][j + 1]);
        }
    }
    struct Hunk { size_t a0, a1, b0, b1; };
    std::vector<Hunk> hunks;
    size_t i = 0, j = 0, changed = 0;
    while (i < a.size() || j < b.size()) {
        if (i < a.size() && j < b.size() && ka[i] == kb[j]) { ++i; ++j; continue; }
        Hunk h{i, i, j, j};
        while ((i < a.size() || j < b.size()) && !(i < a.size() && j < b.size() && ka[i] == kb[j])) {
            if (j >= b.size() || (i < a.size() && lcs[i + 1][j] >= lcs[i][j + 1])) ++i;
            else ++j;
        }
        h.a1 = i;
        h.b1 = j;
        changed += std::max(h.a1 - h.a0, h.b1 - h.b0);
        hunks.push_back(h);
    }
    // At least 4 words in the denominator, so a short dictation can still teach one word.
    if (static_cast<double>(changed) > lim.max_changed_ratio * static_cast<double>(std::max<size_t>(a.size(), 4))) {
        return res;
    }

    auto add = [&](const char* kind, const std::string& heard, const std::string& term, double sim) {
        if (res.candidates.size() >= lim.max_candidates) return;
        for (const auto& c : res.candidates) {
            if (c.kind == kind && foldCase(c.heard) == foldCase(heard) && c.term == term) return;   // counted once
        }
        res.candidates.push_back({kind, heard, term, sim});
    };

    for (const auto& h : hunks) {
        const size_t na = h.a1 - h.a0, nb = h.b1 - h.b0;
        if (na == 0 || nb == 0) continue;   // pure insertion or deletion: an edit, not a mishearing
        const std::string heard = detail::join(a, h.a0, h.a1), term = detail::join(b, h.b0, h.b1);

        // Part of reverting a rule: never learn the reverse correction.
        bool part_of_undo = false;
        for (const auto& r : applied) {
            if (detail::containsPhrase(r.to, heard) && detail::containsPhrase(r.from, term)) part_of_undo = true;
        }
        if (part_of_undo) continue;

        // Both sides become gateway keys and maybe a rule's from/to: same limits for both.
        if (na > lim.max_phrase_words || nb > lim.max_phrase_words || term.size() > lim.max_term_bytes ||
            heard.size() > lim.max_term_bytes) {
            continue;
        }
        if (hasControlChar(term) || hasControlChar(heard)) continue;
        if (foldAccents(heard) == foldAccents(term)) continue;   // only case or accents changed
        // Very short words ("el"/"en", "mes"/"más") change meaning, not spelling.
        if (std::max(soundKey(heard).size(), soundKey(term).size()) < 4) continue;
        const double sim = soundSimilarity(heard, term);
        if (sim < lim.min_similarity) continue;

        add("vocabulary", heard, term, sim);
        // A rule rewrites text everywhere: only from one heard word that is not a normal
        // word. A heard phrase ("a ver" -> "haber") is made of normal words.
        if (!common.empty() && na == 1 && common.count(foldCase(heard)) == 0) add("replacement", heard, term, sim);
    }
    return res;
}

}  // namespace text
