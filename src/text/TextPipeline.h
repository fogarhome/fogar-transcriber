#pragma once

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

/// Length of the leading run of [\w-] (letters, digits, underscore, hyphen).
inline size_t leadingWordLen(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        size_t len = 1;
        const char32_t cp = decodeAt(s, i, len);
        if (!(isLetterCp(cp) || (cp < 0x80 && (isAsciiDigit(static_cast<char>(cp)) || cp == '_' || cp == '-')))) break;
        i += len;
    }
    return i;
}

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

/// The token without surrounding punctuation, lowercase.
inline std::string core(const std::string& t) {
    size_t b = 0, e = t.size();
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
    return foldCase(t.substr(b, e - b));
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

/// Per-token views kept in step with the token list: punctuation-free lowercase and folded.
struct View {
    Strs core, fold;
    explicit View(const Strs& toks) {
        core.reserve(toks.size());
        fold.reserve(toks.size());
        for (const auto& t : toks) {
            core.push_back(pipeline_detail::core(t));
            fold.push_back(pipeline_detail::fold(core.back()));
        }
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

/// Number starting at w[i] (folded tokens): digits, or Spanish words up to "mil" and
/// "N coma N" decimals. `used` is the number of tokens.
inline Num parseNumber(const Strs& w, size_t i) {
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
            if (j + 1 < w.size() && w[j] == "y") {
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
    if (j + 1 < w.size() && w[j] == "coma") {
        Num dec = parseNumber(w, j + 1);
        if (dec.ok && dec.used) {
            r.ok = true;
            r.text = std::to_string(total) + "," + dec.text;
            r.used = j + 1 + dec.used - i;
            return r;
        }
    }
    r.ok = true;
    r.text = std::to_string(total);
    r.used = j - i;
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
inline const Set kStrong = {"mejor", "dicho", "perdon", "perdona", "perdone", "digo", "quiero", "decir", "espera",
                            "espere", "corrijo", "rectifico", "sea"};
inline const Set kMarker = {"mejor", "dicho", "perdon", "perdona", "perdone", "digo", "quiero", "decir", "espera",
                            "espere", "corrijo", "rectifico", "sea", "no", "o", "bueno"};
inline const Set kStopAfter = {"tampoco", "tambien", "si", "no", "que", "sino", "pero"};

inline bool has(const Set& s, const std::string& w) { return s.find(w) != s.end(); }

struct Entity {
    std::string type;   // day | month | term | num | num+<unit word> | np; empty = none
    size_t used = 0;
};

inline Entity entityAt(const Strs& w, size_t i, const Set& vocab) {
    Entity e;
    if (i >= w.size()) return e;
    const std::string& x = w[i];
    if (has(kDays, x)) return {"day", 1};
    if (has(kMonths, x)) return {"month", 1};
    if (has(vocab, x)) return {"term", 1};
    if (x == "un" || x == "una" || x == "unos" || x == "unas") return e;   // an article, not the number 1
    const Num n = parseNumber(w, i);
    if (n.ok) {
        const std::string nxt = i + n.used < w.size() ? w[i + n.used] : std::string();
        if (!nxt.empty() && !has(kMarker, nxt) && !has(kDet, nxt) && !has(kStopAfter, nxt) && isAlpha(nxt))
            return {"num+" + nxt, n.used + 1};   // '3 réplicas', '30 días'
        return {"num", n.used};
    }
    return e;
}

/// Entity that ends at w[end-1]: its type and start (empty type when there is none).
inline std::pair<Entity, size_t> entityEndingAt(const Strs& w, size_t end, const Set& vocab) {
    for (size_t start = end > 5 ? end - 5 : 0; start < end; ++start) {
        Entity e = entityAt(w, start, vocab);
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
    View v(toks);
    bool dirty = false;
    size_t i = 0;
    while (i < toks.size()) {
        if (dirty) {
            v = View(toks);
            dirty = false;
        }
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
        for (size_t k = i; k < j; ++k) {
            if (has(kStrong, fw[k])) strong = true;
            if (fw[k] == "no") ++nos;
        }
        if (!strong && nos < 2) {
            i = j;
            continue;
        }
        auto [ent, lstart] = entityEndingAt(fw, i, vocab);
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
            const Entity r = entityAt(fw, k, vocab);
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
        if (lstart > 0 && !toks[lstart - 1].empty() && toks[lstart - 1].back() == ',') toks[lstart - 1].pop_back();
        if (lstart == 0 && !right.empty()) right[0] = upperFirst(right[0]);
        edits.push_back({"self_correction", join(toks, lstart, j), join(right)});
        Strs next(toks.begin(), toks.begin() + static_cast<std::ptrdiff_t>(lstart));
        next.insert(next.end(), right.begin(), right.end());
        next.insert(next.end(), toks.begin() + static_cast<std::ptrdiff_t>(after), toks.end());
        toks = std::move(next);
        dirty = true;
        i = lstart + right.size();
    }
    return join(toks);
}

// ── formatting rules ────────────────────────────────────────────────────────

inline const Set kFileExt = {"cpp", "h", "hpp", "py", "js", "ts", "tsx", "json", "md", "txt", "yml", "yaml", "sh",
                             "toml", "env", "go", "rs", "swift", "kt", "sql", "html", "css", "cfg", "ini", "lock"};
inline const Set kFillers = {"eh", "em", "ehm", "mmm", "mm", "ehh", "emm"};
inline const std::unordered_map<std::string, int> kOrd = {{"primero", 1}, {"segundo", 2}, {"tercero", 3},
                                                          {"cuarto", 4}, {"quinto", 5}, {"sexto", 6}};
inline const std::unordered_map<std::string, int> kCard = {{"uno", 1}, {"dos", 2}, {"tres", 3},
                                                           {"cuatro", 4}, {"cinco", 5}, {"seis", 6}};
inline const Set kHourPrev = {"las", "la", "puerto", "version", "beam", "release", "v"};
inline const Set kCoord = {"o", "y", "u"};

/// Drops the closed list of fillers (with the punctuation they carried).
inline std::string fillers(const std::string& text, std::vector<TextEdit>& edits) {
    Strs out;
    for (const auto& t : tokens(text)) {
        if (has(kFillers, fold(core(t)))) {
            edits.push_back({"filler", t, ""});
        } else {
            out.push_back(t);
        }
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

inline std::string versionsFilesNumbers(const std::string& text, std::vector<TextEdit>& edits) {
    const Strs toks = tokens(text);
    const View v(toks);
    const Strs& ws = v.core;
    const Strs& fw = v.fold;
    const size_t n = toks.size();
    Strs out;
    size_t i = 0;
    while (i < n) {
        // file: word "punto" ext, but not after a determiner ('el punto env')
        if (i + 2 < n && fw[i + 1] == "punto" && has(kFileExt, fw[i + 2]) && !ws[i].empty() && !has(kDet, fw[i])) {
            std::string r = ws[i] + "." + fw[i + 2];
            if (foldCase(toks[i + 2]).rfind(ws[i + 2], 0) == 0) r += toks[i + 2].substr(ws[i + 2].size());
            edits.push_back({"file", join(toks, i, i + 3), r});
            out.push_back(std::move(r));
            i += 3;
            continue;
        }
        const Num num = parseNumber(fw, i);
        const bool noComma = num.ok && num.text.find(',') == std::string::npos;
        if (noComma) {
            // version: N punto N (punto N)*
            Strs parts{num.text};
            size_t j = i + num.used;
            while (j + 1 < n && fw[j] == "punto") {
                const Num n2 = parseNumber(fw, j + 1);
                if (!n2.ok || n2.text.find(',') != std::string::npos) break;
                parts.push_back(n2.text);
                j += 1 + n2.used;
            }
            if (parts.size() >= 2) {
                std::string r;
                for (size_t p = 0; p < parts.size(); ++p) r += (p ? "." : "") + parts[p];
                r += toks[j - 1].substr(leadingWordLen(toks[j - 1]));
                edits.push_back({"version", join(toks, i, j), r});
                out.push_back(std::move(r));
                i = j;
                continue;
            }
        }
        if (num.ok && num.used && !isDigitsToken(fw[i])) {
            const std::string nxt = i + num.used < n ? fw[i + num.used] : std::string();
            const std::string prev = i > 0 ? fw[i - 1] : std::string();
            // only in contexts where a figure is clearly meant
            const bool coordinated = has(kCoord, prev) || has(kCoord, nxt);   // 'dos o tres días'
            if (coordinated && noComma && !has(kHourPrev, prev)) {
                out.push_back(toks[i]);
                ++i;
                continue;
            }
            if (!noComma || has(kUnitWords, nxt) || has(kHourPrev, prev) ||
                (nxt == "por" && i + num.used + 1 < n && fw[i + num.used + 1] == "ciento")) {
                if (num.text != "1" || has(kHourPrev, prev)) {
                    const size_t last = i + num.used - 1;
                    std::string r = num.text;
                    if (foldCase(toks[last]).rfind(ws[last], 0) == 0) r += toks[last].substr(ws[last].size());
                    edits.push_back({"number", join(toks, i, i + num.used), r});
                    out.push_back(std::move(r));
                    i += num.used;
                    continue;
                }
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
                size_t matchEnd = std::string::npos;
                if (e < text.size() && (text[e] == '.' || text[e] == ',') && clauseFollows(text, e + 1)) {
                    matchEnd = e + 1;
                } else if (clauseFollows(text, e)) {
                    matchEnd = e;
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

/// 'primero ..., segundo ..., tercero ...' or 'uno ..., dos ..., tres ...' at clause starts, at
/// least 2 items in order, each item >= 2 words -> numbered list.
inline std::string lists(const std::string& text, std::vector<TextEdit>& edits) {
    const Strs toks = tokens(text);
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
            if (pass == 1 && expected == 1 && i > 0 && prev != "son" && prev != ":" && lastChar(toks[i - 1]) != ':')
                clause = clause && prev == "son";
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
            items.push_back(rstripChars(stripWs(join(toks, b, end)), ",;"));
        }
        if (bad) continue;
        size_t hend = starts[0];
        while (hend > 0) {
            const std::string c = fold(core(toks[hend - 1]));
            if (c == "lo" || c == "y" || c == "en") --hend;
            else break;
        }
        std::string intro = rstripChars(join(toks, 0, hend), ",;");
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
