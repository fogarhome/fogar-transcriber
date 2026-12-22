#pragma once

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "text/TextPipeline.h"
#include "text/Uncertain.h"

// Optional second pass over the rules' output (server/PunctuationClient.h; off by default).
// The contract is what matters here, not the refiner: whatever it does (absent, slower than
// the timeout, throwing, answering nothing) the final keeps the rules output, with no error
// and no wait beyond the timeout. The texts are personal data: nothing in this file logs.
namespace text {

// shortcut: there is no LLM refiner yet (TEXT_LLM_URL is parsed and ignored). The PR that adds
// it must also add, as PunctuationClient does where it applies: a global cap on in-flight refines (skip the refine when full, since
// each one holds a detached thread); a socket connect/read deadline <= the timeout; a cap on the
// refined output size (e.g. 4x the input, else fall back to the rules' text); http/https only and
// no redirects; never logging the URL or curl errors (both can carry credentials or text); and a
// plan for the detached threads at shutdown.
class TextRefiner {
public:
    virtual ~TextRefiner() = default;
    /// Returns the refined `text`. May be slow or throw: the caller bounds it.
    virtual std::string refine(const std::string& text, const std::vector<std::string>& vocabulary) = 0;
};

/// Runs `refiner` for at most `timeout`; returns its text, or `fallback` if it is absent,
/// late, throws or returns an empty string. A late refiner is abandoned on its own thread
/// (it keeps the refiner and its inputs alive; nothing else is shared).
inline std::string refineOrFallback(const std::shared_ptr<TextRefiner>& refiner, const std::string& fallback,
                                    const std::vector<std::string>& vocabulary,
                                    std::chrono::milliseconds timeout) {
    if (!refiner || fallback.empty()) return fallback;
    struct State {
        std::mutex m;
        std::condition_variable cv;
        bool done = false;
        std::string result;
    };
    auto state = std::make_shared<State>();
    try {
        std::thread([state, refiner, fallback, vocabulary] {
            std::string out;
            try {
                out = refiner->refine(fallback, vocabulary);
            } catch (...) {
                out.clear();
            }
            std::lock_guard<std::mutex> l(state->m);
            state->result = std::move(out);
            state->done = true;
            state->cv.notify_all();
        }).detach();
    } catch (...) {
        return fallback;   // no thread to run it on
    }
    std::unique_lock<std::mutex> l(state->m);
    if (!state->cv.wait_for(l, timeout, [&] { return state->done; }) || state->result.empty()) return fallback;
    return state->result;
}

struct FinalText {
    std::string text;                // what the client shows
    std::string raw;                 // before cleaning (Whisper + replacements)
    std::vector<std::string> kinds;  // one per edit; never the user's text
    std::vector<UncertainWord> uncertain;   // layer 5: marks over `text`, which it never changes
};

/// The final's text: `replaced` (Whisper's text after the client's replacements) cleaned
/// by the rules (mode "clean"), then optionally refined. Mode "literal" changes nothing
/// and never reaches the refiner. With `uncertain_threshold` > 0 and the utterance's word
/// probabilities, the doubtful words of the final text are marked (also in "literal": over the
/// replaced text). Pure apart from the refiner's own thread.
inline FinalText buildFinalText(const std::string& replaced, const std::string& mode,
                                const std::vector<std::string>& vocabulary,
                                const std::shared_ptr<TextRefiner>& refiner, std::chrono::milliseconds timeout,
                                const std::vector<WordProb>& words = {}, double uncertain_threshold = 0.0) {
    TextInput in;
    in.raw = replaced;
    in.vocabulary = vocabulary;
    in.mode = mode;
    TextOutput out = cleanText(in);
    FinalText f;
    f.raw = std::move(out.raw);
    f.text = std::move(out.text);
    for (const auto& e : out.edits) f.kinds.push_back(e.kind);
    if (mode != "literal") f.text = refineOrFallback(refiner, f.text, vocabulary, timeout);
    f.uncertain = markUncertain(f.text, words, uncertain_threshold, vocabulary);
    return f;
}

}  // namespace text
