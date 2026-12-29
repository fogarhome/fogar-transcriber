#pragma once
#include <whisper.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/PunctuationClient.h"
#include "server/ServerConfig.h"
#include "text/TextRefiner.h"
#include "text/TextRules.h"
#include "whisper/ChunkDecoder.h"
#include "whisper/SpeechSegmenter.h"
#include "whisper/StatePool.h"
#include "whisper/TranscriptionPipeline.h"

class UsageStore;

/// Options of one streaming session, shared by the WebSocket `start` message and
/// the query of POST /v1/audio/stream, and the one way to build its pipeline.
struct SessionOptions {
    /// The silence safety net: an utterance with speech and then this long without
    /// any closes on its own (reason "silence_timeout"), keeping what was said.
    static constexpr int MAX_SILENCE_SEC = 60;
    static constexpr size_t MAX_PROMPT_BYTES = 1000;
    static constexpr int MIN_ENDPOINT_MS = 200;
    static constexpr int MAX_ENDPOINT_MS = 10000;
    static constexpr size_t MAX_VOCABULARY_TERMS = 100;
    static constexpr size_t MAX_TERM_BYTES = 40;
    static constexpr size_t MAX_REPLACEMENTS = 200;
    static constexpr size_t MAX_REPLACEMENT_BYTES = 60;
    static constexpr size_t MAX_REPLACEMENT_ID_BYTES = 64;
    // whisper.cpp keeps only the last 223 prompt tokens. The vocabulary goes last in the
    // initial prompt, right before the per-chunk tail of the utterance (200 chars,
    // ~50-80 tokens), so 140 + that tail always fit: whatever is cut is the server's, the
    // style and the client's prompts, from the front, never the vocabulary. With a glossary
    // near this cap the style prompt may not fit at all.
    static constexpr int VOCAB_MAX_TOKENS = 140;

    std::string language = "es";
    bool partials = true;
    std::string prompt;
    int endpoint_ms = 0;   // 0 = the client ends utterances
    std::string text_mode = "clean";   // "clean" | "literal": what the final's text goes through
    std::string subject;               // the gateway's opaque pseudonym for the user (a valid UsageStore subject); never logged
    bool data_consent = false;         // the user agreed to keep their text pairs (needs a subject and the store)
    std::vector<std::string> vocabulary;            // most important first; personal data, never logged
    std::vector<text::Replacement> replacements;    // personal data, never logged

    /// ISO 639-1 code known to Whisper, or "auto". Checked without whisper_lang_id(),
    /// which logs unknown codes: client text must not reach the logs.
    static bool isKnownLanguage(const std::string& lang) {
        if (lang == "auto") return true;
        if (lang.size() < 2 || lang.size() > 3) return false;
        for (char c : lang) if (c < 'a' || c > 'z') return false;
        for (int i = 0; i <= whisper_lang_max_id(); ++i) {
            if (lang == whisper_lang_str(i)) return true;
        }
        return false;
    }

    /// Replacement ids are echoed back to the client: keep them to a plain charset.
    static bool isValidId(const std::string& id) {
        if (id.empty() || id.size() > MAX_REPLACEMENT_ID_BYTES) return false;
        return std::all_of(id.begin(), id.end(), [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        });
    }

    /// "" if valid, else an error message safe to send back (no client text in it).
    std::string check() const {
        if (!isKnownLanguage(language)) return "Unknown 'language'";
        if (prompt.size() > MAX_PROMPT_BYTES) return "'prompt' is longer than 1000 bytes";
        if (text_mode != "clean" && text_mode != "literal") return "'text_mode' must be \"clean\" or \"literal\"";
        if (endpoint_ms != 0 && (endpoint_ms < MIN_ENDPOINT_MS || endpoint_ms > MAX_ENDPOINT_MS)) {
            return "endpointing silence must be 200-10000 ms";
        }
        if (vocabulary.size() > MAX_VOCABULARY_TERMS) return "'vocabulary' holds more than 100 terms";
        for (const auto& t : vocabulary) {
            if (t.empty() || t.size() > MAX_TERM_BYTES || text::hasControlChar(t)) {
                return "'vocabulary' terms must be 1-40 bytes without control characters";
            }
        }
        if (replacements.size() > MAX_REPLACEMENTS) return "'replacements' holds more than 200 rules";
        for (const auto& r : replacements) {
            if (r.from.empty() || r.from.size() > MAX_REPLACEMENT_BYTES || text::hasControlChar(r.from) ||
                r.to.empty() || r.to.size() > MAX_REPLACEMENT_BYTES || text::hasControlChar(r.to)) {
                return "'replacements' from/to must be 1-60 bytes without control characters";
            }
            if (!isValidId(r.id)) return "'replacements' ids must be 1-64 characters of A-Z a-z 0-9 _ -";
        }
        return "";
    }
};

/// Whether this session's texts are kept: only with the user's consent, a subject to file them under and a
/// store to put them in (USAGE_DATA_DIR). All three, else nothing is written. Pure: tested without a model.
inline bool shouldCollect(const SessionOptions& opts, const UsageStore* store) {
    return opts.data_consent && !opts.subject.empty() && store != nullptr;
}

/// How the session's audio is cut. The forced cut is 20 s with or without partials:
/// shorter chunks make Whisper drop words at their edges (see whisper-realtime/pipeline.md).
inline SpeechSegmenter::Config segmenterConfig(const ServerConfig& cfg, const SessionOptions& opts,
                                               int max_silence_ms) {
    SpeechSegmenter::Config sc;
    sc.threshold = cfg.vad_threshold;
    sc.max_chunk_ms = 20000;
    sc.endpoint_silence_ms = opts.endpoint_ms;
    sc.max_silence_ms = max_silence_ms;
    return sc;
}

/// The optional pass over the final text: the local punctuation service, only when its port is
/// configured and only for Spanish, the one language it was measured with ("auto" does not say which
/// it was). Else null: no object, no thread, no network.
/// shortcut: there is no LLM client yet, so TEXT_LLM_URL builds nothing.
inline std::shared_ptr<text::TextRefiner> makeTextRefiner(const ServerConfig& cfg, const std::string& language) {
    if (cfg.punctuation_port == 0 || language != "es") return nullptr;
    return std::make_shared<PunctuationClient>(static_cast<uint16_t>(cfg.punctuation_port));
}

/// Whisper's initial prompt: the server's prompt, its style prompt, the client's prompt, then the
/// vocabulary prompt, joined by single spaces. The style prompt goes in only with a vocabulary
/// prompt: alone it changed nothing measurable (bench E1), with the glossary it added +2 terms
/// and kept written forms. The vocabulary stays last (see VOCAB_MAX_TOKENS).
inline std::string composeInitialPrompt(const std::string& server, const std::string& style,
                                        const std::string& client, const std::string& vocabulary) {
    std::string out;
    for (const std::string* part : {&server, vocabulary.empty() ? nullptr : &style, &client, &vocabulary}) {
        if (!part || part->empty()) continue;
        if (!out.empty()) out += ' ';
        out += *part;
    }
    return out;
}

/// final.uncertain: [{start, end, p, suggestion?}], offsets in Unicode code points of final.text.
inline nlohmann::json uncertainJson(const std::vector<text::UncertainWord>& words) {
    nlohmann::json out = nlohmann::json::array();
    for (const auto& w : words) {
        nlohmann::json j = {{"start", w.start}, {"end", w.end}, {"p", std::round(w.p * 1000.0) / 1000.0}};
        if (!w.suggestion.empty()) j["suggestion"] = w.suggestion;
        out.push_back(std::move(j));
    }
    return out;
}

/// The pipeline for one session: Silero segmenter, Whisper decoder with the server's
/// parameters plus the client's prompt. `pool` holds the shared model's states (ModelCache):
/// the session owns none, each decode borrows one.
inline std::unique_ptr<TranscriptionPipeline> makePipeline(const ServerConfig& cfg, WhisperStatePool& pool,
                                                           const SessionOptions& opts,
                                                           TranscriptionPipeline::Callbacks callbacks,
                                                           int max_silence_ms,
                                                           std::chrono::milliseconds chunk_slot_timeout,
                                                           int* vocabulary_used = nullptr) {
    if (cfg.vad_model_path.empty()) throw std::runtime_error("no VAD model configured (--vad-model)");
    whisper_context* ctx = pool.ctx();

    // Counted with the model's own tokenizer: whisper.cpp keeps only the last 224
    // prompt tokens and drops the start silently.
    const text::VocabularyPrompt vocab = text::buildVocabularyPrompt(
        opts.vocabulary, SessionOptions::VOCAB_MAX_TOKENS, [ctx](const std::string& s) {
            std::vector<whisper_token> tokens(512);
            const int n = whisper_tokenize(ctx, s.c_str(), tokens.data(), static_cast<int>(tokens.size()));
            return n < 0 ? -n : n;   // negative: the buffer was too small, -n tokens needed
        });
    if (vocabulary_used) *vocabulary_used = vocab.used;

    WhisperChunkDecoder::Params dp;
    dp.language = opts.language;
    dp.n_threads = cfg.whisper_threads;
    dp.beam_size = cfg.whisper_beam_size;
    dp.temperature = cfg.whisper_temperature;
    dp.temperature_inc = cfg.whisper_temperature_inc;
    dp.no_speech_thold = cfg.whisper_no_speech_thold;
    dp.logprob_thold = cfg.whisper_logprob_thold;
    dp.initial_prompt = composeInitialPrompt(cfg.whisper_initial_prompt, cfg.whisper_style_prompt,
                                             opts.prompt, vocab.prompt);

    TranscriptionPipeline::Config pc;
    pc.partials = opts.partials;
    pc.chunk_slot_timeout = chunk_slot_timeout;
    pc.replacements = text::Replacements(opts.replacements);
    pc.text_mode = opts.text_mode;
    pc.uncertain_threshold = cfg.uncertain_p_threshold;
    pc.vocabulary = opts.vocabulary;
    pc.refiner = makeTextRefiner(cfg, opts.language);
    // A little over the client's own deadline, so it is the one that ends (and logs) a slow request.
    pc.refiner_timeout = PunctuationClient::TIMEOUT + std::chrono::milliseconds(200);

    return std::make_unique<TranscriptionPipeline>(
        std::make_unique<SpeechSegmenter>(std::make_unique<SileroFrameVad>(cfg.vad_model_path, cfg.whisper_threads),
                                          segmenterConfig(cfg, opts, max_silence_ms)),
        std::make_unique<WhisperChunkDecoder>(pool, dp), pc, std::move(callbacks));
}
