#pragma once

#include <algorithm>
#include <functional>
#include <string>
#include <utility>
#include <vector>

// Per-session text rules sent by the client in `start`: a vocabulary that biases
// Whisper through its prompt, and literal replacements applied to the output.
// Pure and model-free so they can be tested without Whisper. The terms are personal
// data: callers must never log them.
namespace text {

/// Lowercase for matching: ASCII A-Z and the Latin-1 capitals (Á, É, Ñ, Ü...),
/// which stay two bytes in UTF-8. The length never changes, so positions map 1:1.
inline std::string foldCase(const std::string& s) {
    std::string out = s;
    for (size_t i = 0; i < out.size(); ++i) {
        const auto c = static_cast<unsigned char>(out[i]);
        if (c >= 'A' && c <= 'Z') {
            out[i] = static_cast<char>(c + 32);
        } else if (c == 0xC3 && i + 1 < out.size()) {
            const auto d = static_cast<unsigned char>(out[i + 1]);
            if ((d & 0xC0) != 0x80) continue;   // malformed: fold the next byte on its own
            if (d <= 0x9E && d != 0x97) out[i + 1] = static_cast<char>(d + 0x20);   // U+00C0-U+00DE, not ×
            ++i;
        }
    }
    return out;
}

/// Letters and digits, including any non-ASCII byte (part of a UTF-8 letter).
inline bool isWordByte(char ch) {
    const auto c = static_cast<unsigned char>(ch);
    return c >= 0x80 || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

/// Never allowed in client terms: C0 controls and DEL, NEL (U+0085), and the invisible
/// or direction-changing format characters (zero-width U+200B-200F, U+2028-202E,
/// U+2060-2064, BOM U+FEFF) that would make a transcript show something else.
inline bool hasControlChar(const std::string& s) {
    for (size_t i = 0; i < s.size(); ++i) {
        const auto c = static_cast<unsigned char>(s[i]);
        if (c < 0x20 || c == 0x7F) return true;
        if (c == 0xC2 && i + 1 < s.size() && static_cast<unsigned char>(s[i + 1]) == 0x85) return true;
        if (i + 2 < s.size()) {
            const auto d = static_cast<unsigned char>(s[i + 1]), e = static_cast<unsigned char>(s[i + 2]);
            if (c == 0xE2 && d == 0x80 && ((e >= 0x8B && e <= 0x8F) || (e >= 0xA8 && e <= 0xAE))) return true;
            if (c == 0xE2 && d == 0x81 && e >= 0xA0 && e <= 0xA4) return true;
            if (c == 0xEF && d == 0xBB && e == 0xBF) return true;
        }
    }
    return false;
}

/// The vocabulary prompt starts with this. Whisper sometimes reads its prompt back
/// over silence or noise: a chunk containing it is dropped like a hallucination.
inline constexpr const char* kVocabularyPrefix = "Glosario:";

struct Replacement {
    std::string id;     // echoed back in final.applied_replacements
    std::string from;   // matched as whole words, case-insensitively
    std::string to;     // written exactly as given
};

/// Literal replacements: whole words, case-insensitive, the longest `from` wins
/// where rules overlap (equal length: the first in the list). Never regular
/// expressions. Boundaries are checked only outside the match, so a `from` that
/// starts or ends with punctuation ("c+") can match next to more punctuation.
class Replacements {
public:
    Replacements() = default;
    explicit Replacements(std::vector<Replacement> rules) {
        for (auto& r : rules) {
            if (r.from.empty()) continue;
            rules_.push_back({foldCase(r.from), std::move(r)});
        }
        std::stable_sort(rules_.begin(), rules_.end(),
                         [](const Rule& a, const Rule& b) { return a.key.size() > b.key.size(); });
    }

    bool empty() const { return rules_.empty(); }
    size_t size() const { return rules_.size(); }

    struct Result {
        std::string text;
        std::vector<std::string> applied;   // ids that changed the text, in order of first use, no repeats
    };

    Result apply(const std::string& in) const {
        Result r;
        if (rules_.empty()) {
            r.text = in;
            return r;
        }
        const std::string folded = foldCase(in);
        r.text.reserve(in.size());
        size_t i = 0;
        while (i < in.size()) {
            if (i == 0 || !isWordByte(in[i - 1])) {
                const Rule* hit = nullptr;
                for (const auto& rule : rules_) {
                    const size_t end = i + rule.key.size();
                    if (end <= in.size() && folded.compare(i, rule.key.size(), rule.key) == 0 &&
                        (end == in.size() || !isWordByte(in[end]))) {
                        hit = &rule;
                        break;
                    }
                }
                if (hit) {
                    r.text += hit->rule.to;
                    const bool changed = in.compare(i, hit->key.size(), hit->rule.to) != 0;
                    if (changed && std::find(r.applied.begin(), r.applied.end(), hit->rule.id) == r.applied.end()) {
                        r.applied.push_back(hit->rule.id);
                    }
                    i += hit->key.size();
                    continue;
                }
            }
            r.text += in[i++];
        }
        return r;
    }

private:
    struct Rule {
        std::string key;   // folded `from`
        Replacement rule;
    };
    std::vector<Rule> rules_;
};

struct VocabularyPrompt {
    std::string prompt;   // "" when no term fits
    int used = 0;         // terms that fit, from the start of the list
};

/// "Glosario: a, b, c." with as many terms as fit in `max_tokens`, in list order
/// (the client puts the most important first). Whisper keeps only the last 224
/// prompt tokens and drops the rest silently, so the budget is counted in tokens.
inline VocabularyPrompt buildVocabularyPrompt(const std::vector<std::string>& terms, int max_tokens,
                                              const std::function<int(const std::string&)>& count_tokens) {
    VocabularyPrompt best;
    std::string list;
    for (size_t i = 0; i < terms.size(); ++i) {
        const std::string candidate_list = list.empty() ? terms[i] : list + ", " + terms[i];
        const std::string candidate = std::string(kVocabularyPrefix) + " " + candidate_list + ".";
        if (count_tokens(candidate) > max_tokens) break;
        list = candidate_list;
        best.prompt = candidate;
        best.used = static_cast<int>(i) + 1;
    }
    return best;
}

}  // namespace text
