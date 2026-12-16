#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "text/TextRules.h"

// Deterministic Spanish text clean-up applied to what Whisper wrote: self-corrections
// ("el martes, no, mejor el jueves" -> "el jueves"), fillers, spoken numbers, versions,
// file names, dictated punctuation and spoken lists. Stateless, model-free, no I/O.
//
// Every rule acts on an exact pattern; anything ambiguous is left as it is (a bare "no"
// never resolves a correction). Ported from the E2 prototype, which holds the cases.
// The texts are personal data: this module never logs anything and callers must not
// either.
namespace text {

struct TextInput {
    std::string raw;                      // what Whisper wrote
    std::vector<std::string> vocabulary;  // client terms: a correction between two of them resolves
    std::string mode = "clean";           // "literal" returns `raw` unchanged
};

struct TextEdit {
    std::string kind;   // self_correction | list | number | file | version | filler | punctuation
    std::string from;   // the text before the edit (personal data)
    std::string to;     // the text after the edit
};

struct TextOutput {
    std::string text;
    std::string raw;
    std::vector<TextEdit> edits;
};

namespace pipeline_detail {

using Strs = std::vector<std::string>;
using Set = std::unordered_set<std::string>;
using uchar = unsigned char;

// ── UTF-8 and character classes ────────────────────────────────────────────

/// Bytes taken by a Unicode whitespace character at `i` (what Python's \s matches), else 0.
inline size_t wsLen(const std::string& s, size_t i) {
    const auto c = static_cast<uchar>(s[i]);
    if ((c >= 9 && c <= 13) || (c >= 28 && c <= 32)) return 1;
    if (c == 0xC2 && i + 1 < s.size()) {
        const auto d = static_cast<uchar>(s[i + 1]);
        if (d == 0x85 || d == 0xA0) return 2;
    }
    if (c == 0xE2 && i + 2 < s.size()) {
        const auto d = static_cast<uchar>(s[i + 1]), e = static_cast<uchar>(s[i + 2]);
        if (d == 0x80 && ((e >= 0x80 && e <= 0x8A) || e == 0xA8 || e == 0xA9 || e == 0xAF)) return 3;
        if (d == 0x81 && e == 0x9F) return 3;
    }
    if (c == 0xE3 && i + 2 < s.size() && static_cast<uchar>(s[i + 1]) == 0x80 && static_cast<uchar>(s[i + 2]) == 0x80)
        return 3;
    return 0;
}

/// Decodes the code point at `i`; malformed bytes come back as U+FFFD, one byte long.
inline char32_t decodeAt(const std::string& s, size_t i, size_t& len) {
    const auto c = static_cast<uchar>(s[i]);
    auto cont = [&](size_t k) { return i + k < s.size() && (static_cast<uchar>(s[i + k]) & 0xC0) == 0x80; };
    len = 1;
    if (c < 0x80) return c;
    if (c >= 0xC2 && c <= 0xDF && cont(1)) {
        len = 2;
        return ((c & 0x1Fu) << 6) | (static_cast<uchar>(s[i + 1]) & 0x3Fu);
    }
    if (c >= 0xE0 && c <= 0xEF && cont(1) && cont(2)) {
        len = 3;
        return ((c & 0x0Fu) << 12) | ((static_cast<uchar>(s[i + 1]) & 0x3Fu) << 6) | (static_cast<uchar>(s[i + 2]) & 0x3Fu);
    }
    if (c >= 0xF0 && c <= 0xF4 && cont(1) && cont(2) && cont(3)) {
        len = 4;
        return ((c & 0x07u) << 18) | ((static_cast<uchar>(s[i + 1]) & 0x3Fu) << 12) |
               ((static_cast<uchar>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<uchar>(s[i + 3]) & 0x3Fu);
    }
    return 0xFFFD;
}

/// A letter, approximately Python's str.isalpha for the scripts that show up in dictation.
inline bool isLetterCp(char32_t cp) {
    if (cp < 0x80) return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
    if (cp == 0xAA || cp == 0xB5 || cp == 0xBA) return true;
    if (cp >= 0xC0 && cp <= 0xFF) return cp != 0xD7 && cp != 0xF7;
    if (cp >= 0x100 && cp <= 0x2AF) return true;
    if (cp >= 0x370 && cp <= 0x1FFF) return true;
    if (cp >= 0x2C00 && cp <= 0x2DFF) return true;
    if (cp >= 0x3040 && cp <= 0xD7FF) return true;
    return cp >= 0x20000 && cp <= 0x3FFFF;
}

inline bool isAlpha(const std::string& s) {
    if (s.empty()) return false;
    for (size_t i = 0; i < s.size();) {
        size_t len = 1;
        if (!isLetterCp(decodeAt(s, i, len))) return false;
        i += len;
    }
    return true;
}

inline bool isAsciiDigit(char c) { return c >= '0' && c <= '9'; }

/// First character in upper case (ASCII and Latin-1 letters).
inline std::string upperFirst(std::string s) {
    if (s.empty()) return s;
    const auto c = static_cast<uchar>(s[0]);
    if (c >= 'a' && c <= 'z') {
        s[0] = static_cast<char>(c - 32);
    } else if (c == 0xC3 && s.size() > 1) {
        const auto d = static_cast<uchar>(s[1]);
        if (d >= 0xA0 && d <= 0xBE && d != 0xB7) s[1] = static_cast<char>(d - 0x20);
    }
    return s;
}

/// Lowercase and without accents (á -> a, ñ -> n, ü -> u), like Python's NFD fold.
inline std::string fold(const std::string& in) {
    const std::string s = foldCase(in);
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const auto c = static_cast<uchar>(s[i]);
        if (c == 0xC3 && i + 1 < s.size()) {
            const auto d = static_cast<uchar>(s[i + 1]);
            char base = 0;
            if (d >= 0xA0 && d <= 0xA5) base = 'a';
            else if (d == 0xA7) base = 'c';
            else if (d >= 0xA8 && d <= 0xAB) base = 'e';
            else if (d >= 0xAC && d <= 0xAF) base = 'i';
            else if (d == 0xB1) base = 'n';
            else if (d >= 0xB2 && d <= 0xB6) base = 'o';
            else if (d >= 0xB9 && d <= 0xBC) base = 'u';
            else if (d == 0xBD || d == 0xBF) base = 'y';
            ++i;
            if (base) {
                out += base;
            } else {
                out += s[i - 1];
                out += s[i];
            }
            continue;
        }
        // combining marks U+0300-U+036F (already decomposed input)
        if (c == 0xCC && i + 1 < s.size() && (static_cast<uchar>(s[i + 1]) & 0xC0) == 0x80) {
            ++i;
            continue;
        }
        if (c == 0xCD && i + 1 < s.size() && static_cast<uchar>(s[i + 1]) >= 0x80 && static_cast<uchar>(s[i + 1]) <= 0xAF) {
            ++i;
            continue;
        }
        out += s[i];
    }
    return out;
}

inline size_t stripCharAt(const std::string& s, size_t i) {   // at the start of a run
    const char c = s[i];
    if (c == '.' || c == ',' || c == ';' || c == ':' || c == '!' || c == '?' || c == '"' || c == '\'' || c == '(' || c == ')')
        return 1;
    const auto u = static_cast<uchar>(c);
    if (u == 0xC2 && i + 1 < s.size()) {
        const auto d = static_cast<uchar>(s[i + 1]);
        if (d == 0xA1 || d == 0xBF || d == 0xAB || d == 0xBB) return 2;   // ¡ ¿ « »
    }
    if (u == 0xE2 && i + 2 < s.size() && static_cast<uchar>(s[i + 1]) == 0x80 && static_cast<uchar>(s[i + 2]) == 0xA6)
        return 3;   // …
    return 0;
}

inline size_t stripCharEndingAt(const std::string& s, size_t end) {   // at the end of a run
    const char c = s[end - 1];
    if (c == '.' || c == ',' || c == ';' || c == ':' || c == '!' || c == '?' || c == '"' || c == '\'' || c == '(' || c == ')')
        return 1;
    if (end >= 2 && static_cast<uchar>(s[end - 2]) == 0xC2) {
        const auto d = static_cast<uchar>(s[end - 1]);
        if (d == 0xA1 || d == 0xBF || d == 0xAB || d == 0xBB) return 2;
    }
    if (end >= 3 && static_cast<uchar>(s[end - 3]) == 0xE2 && static_cast<uchar>(s[end - 2]) == 0x80 &&
        static_cast<uchar>(s[end - 1]) == 0xA6)
        return 3;
    return 0;
}

/// The byte range [b, e) of the token without its surrounding punctuation.
inline void bodyRange(const std::string& t, size_t& b, size_t& e) {
    b = 0;
    e = t.size();
    while (b < e) {
        const size_t n = stripCharAt(t, b);
        if (!n || b + n > e) break;
        b += n;
    }
    while (e > b) {
        const size_t n = stripCharEndingAt(t, e);
        if (!n || n > e - b) break;
        e -= n;
    }
}

/// The token without surrounding punctuation, lowercase.
inline std::string core(const std::string& t) {
    size_t b, e;
    bodyRange(t, b, e);
    return foldCase(t.substr(b, e - b));
}

/// The punctuation before the word of a token ('(config' -> '(') and after it ('json)' -> ')').
inline std::string leadOf(const std::string& t) {
    size_t b, e;
    bodyRange(t, b, e);
    return t.substr(0, b);
}
inline std::string trailOf(const std::string& t) {
    size_t b, e;
    bodyRange(t, b, e);
    return t.substr(e);
}
/// The word of a token with its original case.
inline std::string bodyOf(const std::string& t) {
    size_t b, e;
    bodyRange(t, b, e);
    return t.substr(b, e - b);
}

inline Strs tokens(const std::string& s) {
    Strs out;
    size_t i = 0;
    while (i < s.size()) {
        if (const size_t n = wsLen(s, i)) {
            i += n;
            continue;
        }
        const size_t b = i;
        while (i < s.size() && !wsLen(s, i)) ++i;
        out.push_back(s.substr(b, i - b));
    }
    return out;
}

inline std::string join(const Strs& v, size_t from, size_t to) {
    std::string out;
    for (size_t i = from; i < to && i < v.size(); ++i) {
        if (i > from) out += ' ';
        out += v[i];
    }
    return out;
}
inline std::string join(const Strs& v) { return join(v, 0, v.size()); }

inline Strs slice(const Strs& v, size_t from, size_t to) {
    return Strs(v.begin() + static_cast<std::ptrdiff_t>(from), v.begin() + static_cast<std::ptrdiff_t>(to));
}

inline std::string rstripChars(std::string s, const char* chars) {
    while (!s.empty() && std::string(chars).find(s.back()) != std::string::npos) s.pop_back();
    return s;
}

inline char lastChar(const std::string& s) { return s.empty() ? '\0' : s.back(); }
inline bool endsWithAny(const std::string& s, const char* chars) {   // Python: s[-1:] in chars
    return !s.empty() && std::string(chars).find(s.back()) != std::string::npos;
}

/// Python's str.strip() (Unicode whitespace both ends).
inline std::string stripWs(const std::string& s) {
    size_t b = 0;
    while (b < s.size()) {
        const size_t n = wsLen(s, b);
        if (!n) break;
        b += n;
    }
    size_t end = b, i = b;
    while (i < s.size()) {
        const size_t n = wsLen(s, i);
        if (n) {
            i += n;
        } else {
            ++i;
            end = i;
        }
    }
    return s.substr(b, end - b);
}

/// Per-token views kept in step with the token list: punctuation-free lowercase and folded,
/// and whether the token carries punctuation before / after its word.
struct View {
    Strs core, fold;
    std::vector<char> lead, trail;
    View() = default;
    explicit View(const Strs& toks) {
        core.reserve(toks.size());
        fold.reserve(toks.size());
        lead.reserve(toks.size());
        trail.reserve(toks.size());
        for (const auto& t : toks) append(t);
    }
    /// Replaces the entries [from, to) with the ones of `repl` (the token list does the same).
    void replace(size_t from, size_t to, const Strs& repl) {
        View mid;
        for (const auto& t : repl) mid.append(t);
        const auto f = static_cast<std::ptrdiff_t>(from), t = static_cast<std::ptrdiff_t>(to);
        core.erase(core.begin() + f, core.begin() + t);
        core.insert(core.begin() + f, mid.core.begin(), mid.core.end());
        fold.erase(fold.begin() + f, fold.begin() + t);
        fold.insert(fold.begin() + f, mid.fold.begin(), mid.fold.end());
        lead.erase(lead.begin() + f, lead.begin() + t);
        lead.insert(lead.begin() + f, mid.lead.begin(), mid.lead.end());
        trail.erase(trail.begin() + f, trail.begin() + t);
        trail.insert(trail.begin() + f, mid.trail.begin(), mid.trail.end());
    }
    void set(size_t k, const std::string& tok) { replace(k, k + 1, Strs{tok}); }
    /// A phrase cannot continue from token j to j+1: punctuation sits between them (or j is the last).
    bool brk(size_t j) const { return j + 1 >= core.size() || trail[j] || lead[j + 1]; }

private:
    void append(const std::string& t) {
        size_t b, e;
        bodyRange(t, b, e);
        core.push_back(foldCase(t.substr(b, e - b)));
        fold.push_back(pipeline_detail::fold(core.back()));
        const bool onlyPunct = b == e && !t.empty();
        lead.push_back(b > 0 || onlyPunct);
        trail.push_back(e < t.size() || onlyPunct);
    }
};

// ── spoken numbers ──────────────────────────────────────────────────────────

inline const std::unordered_map<std::string, int> kUnits = {
    {"cero", 0}, {"un", 1}, {"uno", 1}, {"una", 1}, {"dos", 2}, {"tres", 3}, {"cuatro", 4}, {"cinco", 5},
    {"seis", 6}, {"siete", 7}, {"ocho", 8}, {"nueve", 9}, {"diez", 10}, {"once", 11}, {"doce", 12},
    {"trece", 13}, {"catorce", 14}, {"quince", 15}, {"dieciseis", 16}, {"diecisiete", 17}, {"dieciocho", 18},
    {"diecinueve", 19}, {"veinte", 20}, {"veintiuno", 21}, {"veintidos", 22}, {"veintitres", 23},
    {"veinticuatro", 24}, {"veinticinco", 25}, {"veintiseis", 26}, {"veintisiete", 27}, {"veintiocho", 28},
    {"veintinueve", 29}};
inline const std::unordered_map<std::string, int> kTens = {{"treinta", 30}, {"cuarenta", 40}, {"cincuenta", 50},
                                                           {"sesenta", 60}, {"setenta", 70}, {"ochenta", 80},
                                                           {"noventa", 90}};
inline const std::unordered_map<std::string, int> kHundreds = {
    {"cien", 100}, {"ciento", 100}, {"doscientos", 200}, {"trescientos", 300}, {"cuatrocientos", 400},
    {"quinientos", 500}, {"seiscientos", 600}, {"setecientos", 700}, {"ochocientos", 800}, {"novecientos", 900}};

/// ^\d+([.,]\d+)*%?$ (ASCII digits).
inline bool isDigitsToken(const std::string& w) {
    size_t i = 0;
    const size_t n = w.size();
    auto digits = [&] {
        const size_t s = i;
        while (i < n && isAsciiDigit(w[i])) ++i;
        return i > s;
    };
    if (!digits()) return false;
    while (i < n && (w[i] == '.' || w[i] == ',')) {
        ++i;
        if (!digits()) return false;
    }
    if (i < n && w[i] == '%') ++i;
    return i == n;
}

struct Num {
    bool ok = false;
    std::string text;
    size_t used = 0;
};

/// Whole number starting at token i: digits, or Spanish words up to "mil" (no decimals).
inline Num parseWholeNumber(const View& v, size_t i) {
    const Strs& w = v.fold;
    Num r;
    if (i >= w.size()) return r;
    if (isDigitsToken(w[i])) {
        r.ok = true;
        r.text = w[i];
        r.used = 1;
        return r;
    }
    long long total = 0;
    size_t j = i;
    bool seen = false;
    while (j < w.size()) {
        if (j > i && v.brk(j - 1)) break;
        const std::string& x = w[j];
        if (x == "mil" && seen) {
            if (total > 1000000000000LL) break;
            total *= 1000;
            ++j;
            continue;
        }
        if (auto it = kHundreds.find(x); it != kHundreds.end() && total % 1000 == 0) {
            total += it->second;
            ++j;
            seen = true;
            continue;
        }
        if (auto it = kTens.find(x); it != kTens.end() && total % 100 == 0) {
            total += it->second;
            ++j;
            seen = true;
            if (j + 1 < w.size() && w[j] == "y" && !v.brk(j - 1) && !v.brk(j)) {
                auto u = kUnits.find(w[j + 1]);
                if (u != kUnits.end() && u->second < 10) {
                    total += u->second;
                    j += 2;
                }
            }
            continue;
        }
        if (auto it = kUnits.find(x);
            it != kUnits.end() && total % 100 == 0 && total % 10 == 0 && !(seen && total % 100 >= 10)) {
            total += it->second;
            ++j;
            seen = true;
            continue;
        }
        break;
    }
    if (!seen) return r;
    r.ok = true;
    r.text = std::to_string(total);
    r.used = j - i;
    return r;
}

/// Number starting at token i (folded tokens): a whole number, optionally followed by one
/// "coma" and another whole number (a decimal; at most one "coma", so no recursion chain).
/// Never spans punctuation between tokens. `used` is the number of tokens.
inline Num parseNumber(const View& v, size_t i) {
    const Strs& w = v.fold;
    Num r = parseWholeNumber(v, i);
    if (!r.ok || isDigitsToken(w[i])) return r;   // digit tokens never took a decimal part
    const size_t j = i + r.used;
    if (j + 1 < w.size() && w[j] == "coma" && !v.brk(j - 1) && !v.brk(j)) {
        const Num dec = parseWholeNumber(v, j + 1);
        if (dec.ok && dec.used) {
            r.text += "," + dec.text;
            r.used = j + 1 + dec.used - i;
        }
    }
    return r;
}

// ── entities for self-corrections ───────────────────────────────────────────

inline const Set kDays = {"lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo", "hoy", "manana", "ayer"};
inline const Set kMonths = {"enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
                            "octubre", "noviembre", "diciembre"};
inline const Set kUnitWords = {"dias", "dia", "segundos", "minutos", "horas", "semanas", "meses", "anos", "veces",
                               "mb", "gb", "ms", "kb", "tokens", "palabras", "usuarios", "sesiones", "euros", "grados"};
inline const Set kDet = {"el", "la", "los", "las", "un", "una", "unos", "unas", "a", "en", "de", "del", "al", "para", "con", "por"};
inline const Set kArticles = {"el", "la", "los", "las", "un", "una", "unos", "unas"};
// Single words that mark a repair on their own. 'quiero decir', 'o sea' and 'mejor dicho' are
// phrases (checked in selfCorrections): 'quiero', 'decir', 'sea' and 'dicho' alone are ordinary
// words ('quiero el martes', 'que sea el lunes').
inline const Set kStrong = {"mejor", "perdon", "perdona", "perdone", "digo", "espera", "espere", "corrijo",
                            "rectifico"};
inline const Set kMarker = {"mejor", "dicho", "perdon", "perdona", "perdone", "digo", "quiero", "decir", "espera",
                            "espere", "corrijo", "rectifico", "sea", "no", "o", "bueno"};
inline const Set kStopAfter = {"tampoco", "tambien", "si", "no", "que", "sino", "pero"};

inline bool has(const Set& s, const std::string& w) { return s.find(w) != s.end(); }

struct Entity {
    std::string type;   // day | month | term | num | num+<unit word> | np; empty = none
    size_t used = 0;
};

inline Entity entityAt(const View& v, size_t i, const Set& vocab) {
    const Strs& w = v.fold;
    Entity e;
    if (i >= w.size()) return e;
    const std::string& x = w[i];
    if (has(kDays, x)) return {"day", 1};
    if (has(kMonths, x)) return {"month", 1};
    if (has(vocab, x)) return {"term", 1};
    if (x == "un" || x == "una" || x == "unos" || x == "unas") return e;   // an article, not the number 1
    const Num n = parseNumber(v, i);
    if (n.ok) {
        const std::string nxt = i + n.used < w.size() && !v.brk(i + n.used - 1) ? w[i + n.used] : std::string();
        if (!nxt.empty() && !has(kMarker, nxt) && !has(kDet, nxt) && !has(kStopAfter, nxt) && isAlpha(nxt))
            return {"num+" + nxt, n.used + 1};   // '3 réplicas', '30 días'
        return {"num", n.used};
    }
    return e;
}

/// Entity that ends at w[end-1]: its type and start (empty type when there is none).
inline std::pair<Entity, size_t> entityEndingAt(const View& v, size_t end, const Set& vocab) {
    for (size_t start = end > 5 ? end - 5 : 0; start < end; ++start) {
        Entity e = entityAt(v, start, vocab);
        if (!e.type.empty() && start + e.used == end) return {e, start};
    }
    return {Entity{}, 0};
}

inline bool startsWith(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

inline bool sameType(const std::string& a, const std::string& b) {
    if (a == b) return true;
    if (startsWith(a, "num") && startsWith(b, "num")) return a == "num" || b == "num";
    return false;
}

/// "X, no, mejor Y" with X and Y of the same type and a clear repair marker -> "Y".
inline std::string selfCorrections(const std::string& text, const Set& vocab, std::vector<TextEdit>& edits) {
    Strs toks = tokens(text);
    View v(toks);   // kept in step with `toks` by splicing both in place after each edit
    size_t i = 0;
    while (i < toks.size()) {
        const Strs& ws = v.core;
        const Strs& fw = v.fold;
        const size_t n = toks.size();
        auto badO = [&](size_t k) { return fw[k] == "o" && (k + 1 >= n || fw[k + 1] != "sea"); };
        if (!has(kMarker, fw[i]) || badO(i)) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < n && has(kMarker, fw[j]) && !badO(j)) ++j;
        bool strong = false;
        int nos = 0;
        size_t lastNo = 0;
        for (size_t k = i; k < j; ++k) {
            if (has(kStrong, fw[k])) strong = true;
            // the phrases 'quiero decir' and 'o sea' ('mejor dicho' starts with the strong 'mejor')
            if (k + 1 < j && ((fw[k] == "quiero" && fw[k + 1] == "decir") || (fw[k] == "o" && fw[k + 1] == "sea")))
                strong = true;
            if (fw[k] == "no") {
                ++nos;
                lastNo = k;
            }
        }
        // two bare 'no' resolve only when the last one closes the clause: 'lunes, no, no, el miércoles'
        // but not 'martes, no, no el jueves' (there the second 'no' negates what follows)
        // ... and never across a sentence end: '¿Es el lunes? No, no. El martes es festivo.'
        if (!strong && (nos < 2 || !endsWithAny(toks[lastNo], ",.") || (i > 0 && endsWithAny(toks[i - 1], ".?!")))) {
            i = j;
            continue;
        }
        auto [ent, lstart] = entityEndingAt(v, i, vocab);
        std::string ltype = ent.type;
        bool lnp = false;
        if (ltype.empty() && i >= 2 && has(kArticles, fw[i - 2]) && isAlpha(ws[i - 1])) {
            ltype = "np";
            lstart = i - 1;
            lnp = true;
        }
        if (ltype.empty()) {
            i = j;
            continue;
        }
        size_t ldet = lstart;
        while (ldet > 0 && has(kDet, fw[ldet - 1])) --ldet;
        // right side: optional determiners, an optional repeat of the word before the left
        // entity ('beam 1, no, no, beam 5'), then the entity
        size_t k = j;
        while (k < n && has(kDet, fw[k])) ++k;
        const size_t rdets = k - j;
        const bool repeat = ldet > 0 && k < n && fw[k] == fw[ldet - 1] && !has(kDet, fw[k]);
        if (repeat) ++k;
        std::string rtype;
        size_t rused = 0;
        if (lnp) {
            if (rdets && has(kArticles, fw[k - 1]) && k < n && isAlpha(ws[k])) {
                rtype = "np";
                rused = 1;
            }
        } else {
            const Entity r = entityAt(v, k, vocab);
            rtype = r.type;
            rused = r.used;
        }
        if (rtype.empty() || !sameType(ltype, rtype)) {
            i = j;
            continue;
        }
        const size_t after = k + rused;
        const bool endsClause = endsWithAny(toks[after - 1], ",.;:!?");
        if (after < n && has(kStopAfter, fw[after]) && !endsClause) {   // 'el lunes no, el martes tampoco'
            i = j;
            continue;
        }
        // What goes away and what replaces it:
        // - the right brings determiners: they replace the left's ('en un fichero' -> 'en una
        //   nota'); if the left had none ('versión 5.1 ... en la 5.2'), don't add them;
        // - the right repeats the word before the left entity ('beam 1 ... beam 5'): that word too;
        // - otherwise only the entity changes ('en 0,5 ... 0,6' -> 'en 0,6').
        Strs right = slice(toks, j, after);
        if (repeat) {
            lstart = ldet - 1;
        } else if (rdets && ldet < lstart) {
            const size_t ndl = lstart - ldet;
            // 'el PR de ayer, no, mejor el de hoy': the right adds a pronoun article ('el de')
            // before the same determiners the left had: keep only the left's.
            if (rdets > ndl) {
                bool same = true;
                for (size_t t = 0; t < ndl; ++t) same = same && fw[k - ndl + t] == fw[ldet + t];
                if (same) right = slice(toks, k - ndl, after);
            }
            lstart = ldet;
        } else if (rdets) {
            right = slice(toks, k, after);
        }
        // a unit on the left and none on the right: keep the unit ('10 segundos, no, 30')
        if (startsWith(ltype, "num+") && rtype == "num") {
            const std::string last = right.back();
            const std::string stripped = rstripChars(last, ",.;:!?");
            right.pop_back();
            right.push_back(stripped);
            right.push_back(rstripChars(toks[i - 1], ",.;:!?") + last.substr(stripped.size()));
        }
        if (lstart > 0 && !toks[lstart - 1].empty() && toks[lstart - 1].back() == ',') {
            toks[lstart - 1].pop_back();
            v.set(lstart - 1, toks[lstart - 1]);
        }
        if (lstart == 0 && !right.empty()) right[0] = upperFirst(right[0]);
        edits.push_back({"self_correction", join(toks, lstart, j), join(right)});
        const auto from = static_cast<std::ptrdiff_t>(lstart), to = static_cast<std::ptrdiff_t>(after);
        toks.erase(toks.begin() + from, toks.begin() + to);
        toks.insert(toks.begin() + from, right.begin(), right.end());
        v.replace(lstart, after, right);
        i = lstart + right.size();
    }
    return join(toks);
}

// ── formatting rules ────────────────────────────────────────────────────────

inline const Set kFileExt = {"cpp", "h", "hpp", "py", "js", "ts", "tsx", "json", "md", "txt", "yml", "yaml", "sh",
                             "toml", "env", "go", "rs", "swift", "kt", "sql", "html", "css", "cfg", "ini", "lock"};
// No "mm": it is the unit ("corta 20 mm"), not a hesitation.
inline const Set kFillers = {"eh", "em", "ehm", "mmm", "ehh", "emm"};
inline const std::unordered_map<std::string, int> kOrd = {{"primero", 1}, {"segundo", 2}, {"tercero", 3},
                                                          {"cuarto", 4}, {"quinto", 5}, {"sexto", 6}};
inline const std::unordered_map<std::string, int> kCard = {{"uno", 1}, {"dos", 2}, {"tres", 3},
                                                           {"cuatro", 4}, {"cinco", 5}, {"seis", 6}};
// Words after which a bare number is a figure ('puerto ocho mil'); 'la'/'las' are handled apart.
inline const Set kFigurePrev = {"puerto", "version", "beam", "release", "v"};
inline const Set kCoord = {"o", "y", "u"};

/// Drops the closed list of fillers (with the punctuation they carried).
inline std::string fillers(const std::string& text, std::vector<TextEdit>& edits) {
    Strs out;
    bool leadingRemoved = false;
    for (const auto& t : tokens(text)) {
        if (has(kFillers, fold(core(t)))) {
            edits.push_back({"filler", t, ""});
            if (out.empty()) leadingRemoved = true;
        } else {
            out.push_back(t);
        }
    }
    if (leadingRemoved && !out.empty()) {   // the text now starts with what followed the filler
        const size_t b = leadOf(out[0]).size();
        out[0] = out[0].substr(0, b) + upperFirst(out[0].substr(b));
    }
    const std::string joined = join(out);
    std::string res;   // re.sub(r"\s+,", ",")
    res.reserve(joined.size());
    for (size_t i = 0; i < joined.size();) {
        if (wsLen(joined, i)) {
            size_t k = i;
            while (k < joined.size() && wsLen(joined, k)) k += wsLen(joined, k);
            if (k < joined.size() && joined[k] == ',') {
                i = k;
                continue;
            }
            res.append(joined, i, k - i);
            i = k;
            continue;
        }
        res += joined[i++];
    }
    return stripWs(res);
}

/// The words after a number that say it is a time: 'en punto', 'y media', 'y cuarto',
/// 'de la mañana/tarde/noche'. `after` is the index of the token following the number.
inline bool clockWordFollows(const View& v, size_t after) {
    const Strs& w = v.fold;
    if (after == 0 || after + 1 >= w.size() || v.brk(after - 1)) return false;
    if (w[after] == "en") return w[after + 1] == "punto";
    if (w[after] == "y") return w[after + 1] == "media" || w[after + 1] == "cuarto";
    if (w[after] == "de")
        return after + 2 < w.size() && w[after + 1] == "la" &&
               (w[after + 2] == "manana" || w[after + 2] == "tarde" || w[after + 2] == "noche");
    return false;
}

/// 'a las N o a las M': the number is followed by 'o a la(s)'.
inline bool alternativeHour(const View& v, size_t after) {
    const Strs& w = v.fold;
    return after > 0 && after + 2 < w.size() && !v.brk(after - 1) && w[after] == "o" && w[after + 1] == "a" &&
           (w[after + 2] == "las" || w[after + 2] == "la");
}

inline std::string versionsFilesNumbers(const std::string& text, std::vector<TextEdit>& edits) {
    const Strs toks = tokens(text);
    const View v(toks);
    const Strs& ws = v.core;
    const Strs& fw = v.fold;
    const size_t n = toks.size();
    // 'un'/'una' are articles: a span holding one is never turned into a figure (except 'a la una')
    auto hasUn = [&](size_t from, size_t used) {
        for (size_t k = from; k < from + used; ++k)
            if (fw[k] == "un" || fw[k] == "una") return true;
        return false;
    };
    Strs out;
    size_t i = 0;
    while (i < n) {
        // file: word "punto" ext, but not after a determiner ('el punto env') nor across punctuation.
        // The name and the extension keep their case; punctuation before the name and after the
        // extension stays ('(config punto json)' -> '(config.json)').
        if (i + 2 < n && fw[i + 1] == "punto" && has(kFileExt, fw[i + 2]) && !ws[i].empty() && !has(kDet, fw[i]) &&
            !v.brk(i) && !v.brk(i + 1)) {
            std::string r = toks[i] + "." + toks[i + 2];
            edits.push_back({"file", join(toks, i, i + 3), r});
            out.push_back(std::move(r));
            i += 3;
            continue;
        }
        const Num num = parseNumber(v, i);
        const bool noComma = num.ok && num.text.find(',') == std::string::npos;
        if (noComma && !hasUn(i, num.used)) {
            // version: N punto N (punto N)*
            Strs parts{num.text};
            size_t j = i + num.used;
            while (j + 1 < n && fw[j] == "punto" && !v.brk(j - 1) && !v.brk(j)) {
                const Num n2 = parseNumber(v, j + 1);
                if (!n2.ok || n2.text.find(',') != std::string::npos || hasUn(j + 1, n2.used)) break;
                parts.push_back(n2.text);
                j += 1 + n2.used;
            }
            if (parts.size() >= 2) {
                std::string r = leadOf(toks[i]);
                for (size_t p = 0; p < parts.size(); ++p) r += (p ? "." : "") + parts[p];
                r += trailOf(toks[j - 1]);
                edits.push_back({"version", join(toks, i, j), r});
                out.push_back(std::move(r));
                i = j;
                continue;
            }
        }
        if (num.ok && num.used && !isDigitsToken(fw[i])) {
            const size_t after = i + num.used;
            // neighbours count only when no punctuation sits between them and the number
            const std::string nxt = after < n && !v.brk(after - 1) ? fw[after] : std::string();
            const std::string prev = i > 0 && !v.brk(i - 1) ? fw[i - 1] : std::string();
            const std::string prev2 = i > 1 && !prev.empty() && !v.brk(i - 2) ? fw[i - 2] : std::string();
            // 'la'/'las' make an hour only after 'a' ('a las cinco'), before a clock word
            // ('las cinco y media') or in 'a las N o a las M'; 'las dos opciones' stays words
            const bool laPrev = prev == "la" || prev == "las";
            // after 'a' it is an hour only if nothing but a clock word or the end follows:
            // 'a las dos chicas' and 'a la una y luego a la otra' stay words
            const bool aHour = prev2 == "a" && (nxt.empty() || after >= n || v.brk(after - 1));
            const bool hourCtx = laPrev && (aHour || clockWordFollows(v, after) || alternativeHour(v, after));
            const bool figureCtx = has(kFigurePrev, prev) || hourCtx;
            const bool coordinated = has(kCoord, prev) || has(kCoord, nxt);   // 'dos o tres días'
            const bool percent = nxt == "por" && after + 1 < n && fw[after + 1] == "ciento" && !v.brk(after);
            bool convert;
            if (hasUn(i, num.used)) {
                convert = num.used == 1 && fw[i] == "una" && prev == "la" && hourCtx;   // 'a la una'
            } else if (coordinated && noComma && !figureCtx) {
                convert = false;
            } else {
                convert = (!noComma || has(kUnitWords, nxt) || figureCtx || percent) && (num.text != "1" || figureCtx);
            }
            if (convert) {
                // 'cincuenta por ciento' becomes '50 %' as a whole, never half of it
                const size_t last = percent ? after + 1 : after - 1;
                const std::string r = leadOf(toks[i]) + num.text + (percent ? " %" : "") + trailOf(toks[last]);
                edits.push_back({"number", join(toks, i, last + 1), r});
                out.push_back(r);
                i = last + 1;
                continue;
            }
        }
        out.push_back(toks[i]);
        ++i;
    }
    return join(out);
}

inline std::string replaceAll(std::string s, const std::string& from, const std::string& to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

/// After whitespace: a letter (ASCII or ÁÉÍÓÚÑ in either case), ¿ or ¡.
inline bool startsClause(const std::string& s, size_t i) {
    if (i >= s.size()) return false;
    const auto c = static_cast<uchar>(s[i]);
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return true;
    if (i + 1 >= s.size()) return false;
    const auto d = static_cast<uchar>(s[i + 1]);
    if (c == 0xC2) return d == 0xBF || d == 0xA1;
    if (c == 0xC3) return d == 0x81 || d == 0x89 || d == 0x8D || d == 0x93 || d == 0x9A || d == 0x91 ||   // ÁÉÍÓÚÑ
                          d == 0xA1 || d == 0xA9 || d == 0xAD || d == 0xB3 || d == 0xBA || d == 0xB1;   // áéíóúñ
    return false;
}

/// Lookahead (?=\s+[letter¿¡]|\s*$) at `i`.
inline bool clauseFollows(const std::string& s, size_t i) {
    size_t k = i;
    while (k < s.size() && wsLen(s, k)) k += wsLen(s, k);
    if (k >= s.size()) return true;
    return k > i && startsClause(s, k);
}

/// "nueva línea", "nuevo párrafo" and "punto y aparte" only as a standalone clause.
inline std::string dictatedPunctuation(const std::string& text, std::vector<TextEdit>& edits) {
    static const char* const kPhrases[] = {"nueva línea", "nuevo párrafo", "punto y aparte"};
    const std::string folded = foldCase(text);
    std::string out;
    out.reserve(text.size());
    size_t p = 0;
    while (p < text.size()) {
        bool done = false;
        // alternative 1: ^ (empty prefix at the start); alternative 2: [.!?]\s+
        for (int alt = 0; alt < 2 && !done; ++alt) {
            size_t q = p;
            if (alt == 0) {
                if (p != 0) continue;
            } else {
                if (!(text[p] == '.' || text[p] == '!' || text[p] == '?')) continue;
                q = p + 1;
                const size_t ws0 = q;
                while (q < text.size() && wsLen(text, q)) q += wsLen(text, q);
                if (q == ws0) continue;
            }
            for (const char* phrase : kPhrases) {
                const size_t len = std::char_traits<char>::length(phrase);
                if (folded.compare(q, len, phrase) != 0) continue;
                size_t e = q + len;
                // the phrase must end its clause: '.' or ',' right after it, or the end of the text.
                // 'Nueva línea de producto' is prose, so a word right after never matches.
                size_t matchEnd = std::string::npos;
                if (e < text.size() && (text[e] == '.' || text[e] == ',') && clauseFollows(text, e + 1)) {
                    matchEnd = e + 1;
                } else if (stripWs(text.substr(e)).empty()) {
                    matchEnd = text.size();
                }
                if (matchEnd == std::string::npos) continue;
                const bool para = std::string(phrase) != "nueva línea";
                if (alt == 1) out += text[p];   // the prefix without its whitespace: keeps the sentence-ending mark
                out += para ? "\n\n" : "\n";
                edits.push_back({"punctuation", text.substr(q, e - q), para ? "\n\n" : "\n"});
                p = matchEnd;
                done = true;
                break;
            }
        }
        if (!done) out += text[p++];
    }
    return replaceAll(replaceAll(out, " \n", "\n"), "\n ", "\n");
}

/// Tokens of `s` plus the whitespace that preceded each one (seps[k] goes before toks[k]).
inline Strs tokensWithSeps(const std::string& s, Strs& seps) {
    Strs out;
    size_t i = 0;
    while (i < s.size()) {
        const size_t w0 = i;
        while (i < s.size() && wsLen(s, i)) i += wsLen(s, i);
        if (i >= s.size()) break;
        const size_t b = i;
        while (i < s.size() && !wsLen(s, i)) ++i;
        seps.push_back(s.substr(w0, b - w0));
        out.push_back(s.substr(b, i - b));
    }
    return out;
}

/// Like join(), but a gap that held line breaks (dictated 'nueva línea') keeps them.
inline std::string joinKeepingBreaks(const Strs& v, const Strs& seps, size_t from, size_t to) {
    std::string out;
    for (size_t i = from; i < to && i < v.size(); ++i) {
        if (i > from) {
            const size_t breaks = static_cast<size_t>(std::count(seps[i].begin(), seps[i].end(), '\n'));
            out += breaks ? std::string(breaks, '\n') : std::string(1, ' ');
        }
        out += v[i];
    }
    return out;
}

/// 'primero ..., segundo ..., tercero ...' or 'uno ..., dos ..., tres ...' at clause starts, at
/// least 2 items in order, each item >= 2 words -> numbered list. A cardinal list needs its first
/// marker followed by a comma or colon, or after 'son' or a colon ('Uno de los niños vino' is prose).
inline std::string lists(const std::string& text, std::vector<TextEdit>& edits) {
    Strs seps;
    const Strs toks = tokensWithSeps(text, seps);
    const View v(toks);
    const Strs& ws = v.fold;
    for (int pass = 0; pass < 2; ++pass) {
        const auto& table = pass == 0 ? kOrd : kCard;
        std::vector<size_t> starts;
        int expected = 1;
        for (size_t i = 0; i < ws.size(); ++i) {
            auto it = table.find(ws[i]);
            if (it == table.end() || it->second != expected) continue;
            const std::string prev = i ? ws[i - 1] : std::string();
            const std::string prev2 = i > 1 ? ws[i - 2] : std::string();
            bool clause = i == 0 || endsWithAny(toks[i - 1], ",.;:") || prev == "y" || prev == "lo" || prev == "son" ||
                          prev == "es" || prev == "luego" || prev == "despues" ||
                          (prev == "lugar" && (prev2 == "primer" || prev2 == "segundo" || prev2 == "tercer"));
            if (pass == 1 && expected == 1)
                clause = clause && endsWithAny(toks[i], ",:");   // 'son uno de cada diez, dos…' stays prose
            if (clause) {
                starts.push_back(i);
                ++expected;
            }
        }
        if (starts.size() < 2) continue;
        Strs items;
        bool bad = false;
        for (size_t s = 0; s < starts.size(); ++s) {
            const size_t e = s + 1 < starts.size() ? starts[s + 1] : toks.size();
            size_t b = starts[s] + 1;
            size_t end = e;
            // drop connectors that belong to the next marker
            while (end > b) {
                const std::string c = fold(core(toks[end - 1]));
                if (c == "y" || c == "lo" || c == "luego") --end;
                else break;
            }
            if (end > b && fold(core(toks[b])) == "es") ++b;
            size_t words = 0;
            for (size_t k = b; k < end; ++k) words += !core(toks[k]).empty();
            if (words < 2) {
                bad = true;
                break;
            }
            items.push_back(rstripChars(stripWs(joinKeepingBreaks(toks, seps, b, end)), ",;"));
        }
        if (bad) continue;
        size_t hend = starts[0];
        while (hend > 0) {
            const std::string c = fold(core(toks[hend - 1]));
            if (c == "lo" || c == "y" || c == "en") --hend;
            else break;
        }
        std::string intro = rstripChars(joinKeepingBreaks(toks, seps, 0, hend), ",;");
        if (!intro.empty() && intro.back() != ':') intro = rstripChars(intro, ".") + ":";
        std::string body;
        for (size_t k = 0; k < items.size(); ++k) {
            if (k) body += '\n';
            body += std::to_string(k + 1) + ". " + upperFirst(items[k]);
        }
        std::string res = (intro.empty() ? std::string() : intro + "\n") + body;
        edits.push_back({"list", text, res});
        return res;
    }
    return text;
}

/// Collapses runs of spaces/tabs and strips the ends.
inline std::string tidy(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool inRun = false;
    for (char c : s) {
        if (c == ' ' || c == '\t') {
            if (!inRun) out += ' ';
            inRun = true;
        } else {
            out += c;
            inRun = false;
        }
    }
    return stripWs(out);
}

}  // namespace pipeline_detail

/// Cleans what Whisper wrote. Pure: the same input gives the same output, nothing is logged.
/// mode "literal" returns the raw text unchanged; anything else cleans.
inline TextOutput cleanText(const TextInput& in) {
    TextOutput out;
    out.raw = in.raw;
    if (in.mode == "literal") {
        out.text = in.raw;
        return out;
    }
    namespace d = pipeline_detail;
    d::Set vocab;
    for (const auto& term : in.vocabulary) vocab.insert(d::fold(term));
    std::string t = d::fillers(in.raw, out.edits);
    t = d::selfCorrections(t, vocab, out.edits);
    t = d::versionsFilesNumbers(t, out.edits);
    t = d::dictatedPunctuation(t, out.edits);
    t = d::lists(t, out.edits);
    out.text = d::tidy(t);
    return out;
}

}  // namespace text
