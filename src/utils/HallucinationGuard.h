#pragma once
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

/**
 * Detects transcription hallucination loops in the text of `samples` of 16 kHz audio:
 *   - more text than anyone can say in that time (over 500 bytes and 40 bytes per second);
 *   - the same word, or the same run of words, 4 or more times in a row.
 * A phrase that comes back later in the chunk ("lo que", "a la") is normal speech.
 */
inline bool isHallucination(const std::string& text, size_t samples) {
    if (text.size() > std::max<size_t>(500, samples * 40 / 16000)) return true;

    std::istringstream ss(text);
    std::vector<std::string> words;
    for (std::string w; ss >> w;) words.push_back(w);

    // A loop's last lap often ends in a full stop: a run of words is compared without case or edge
    // punctuation. One word alone is not: "no, no, no, no." is speech.
    std::vector<std::string> bare;
    for (std::string w : words) {
        auto word = [](unsigned char c) { return !std::ispunct(c); };
        w.erase(std::find_if(w.rbegin(), w.rend(), word).base(), w.end());
        w.erase(w.begin(), std::find_if(w.begin(), w.end(), word));
        for (char& c : w) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        bare.push_back(std::move(w));
    }

    // `same` = words in a row equal to the one `period` places before: 3 periods of them = 4 repeats.
    for (size_t period = 1; period * 4 <= words.size(); ++period) {
        const auto& run = period == 1 ? words : bare;
        size_t same = 0;
        for (size_t i = period; i < words.size(); ++i) {
            same = run[i] == run[i - period] ? same + 1 : 0;
            if (same >= period * 3) return true;
        }
    }
    return false;
}
