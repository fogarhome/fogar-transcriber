#pragma once
#include <algorithm>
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

    // `same` = words in a row equal to the one `period` places before: 3 periods of them = 4 repeats.
    for (size_t period = 1; period * 4 <= words.size(); ++period) {
        size_t same = 0;
        for (size_t i = period; i < words.size(); ++i) {
            same = words[i] == words[i - period] ? same + 1 : 0;
            if (same >= period * 3) return true;
        }
    }
    return false;
}
