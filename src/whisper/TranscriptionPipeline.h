#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "text/TextRefiner.h"
#include "text/TextRules.h"
#include "whisper/ChunkDecoder.h"
#include "whisper/SpeechSegmenter.h"

/**
 * @brief The one transcription pipeline: segment by VAD, decode each chunk once.
 *
 * Independent of the transport (WebSocket or HTTP). The caller feeds audio and
 * ends utterances with commit(); results come back through callbacks:
 *
 * - onSegment: a decoded chunk of the current utterance. Never changes later.
 * - onPartial: a guess for the open chunk only (if partials are on). The next
 *   partial or segment replaces it. Partials never delay a chunk: they run only
 *   when no chunk of any session is waiting or decoding, only if an inference slot
 *   is free right away, and at most once per partial_interval (see below).
 * - onFinal: the utterance is over (commit, endpointing or the silence safety
 *   net). Its raw_text is the concatenation of its segments (with the replacements
 *   applied once over the whole); its text is raw_text after the text rules (and the
 *   optional refiner), so it may differ from the segments, which are never rewritten. complete:false with
 *   reason "gpu_timeout" (a chunk got no inference slot in time),
 *   "decode_error" (Whisper failed on a chunk) or the reason the caller gave
 *   to markAudioLost ("buffer_full", "queue_full", "invalid_audio") when audio was lost.
 *
 * With uncertain_threshold > 0 the final also lists the words Whisper was unsure of (`uncertain`,
 * offsets in the final's text). It only marks: text, segments and partials are the same with it off.
 *
 * Partials yield to confirmed text. They run only with this pipeline's queue empty,
 * never take the last free inference slot (another session's chunk may need it),
 * and do not start while any session's chunk is waiting for a slot or decoding
 * (InferenceLimiter::confirmedPending()). A partial in flight is aborted as soon as
 * it is stale: a chunk or an utterance end is queued here, stop() was called, or a
 * chunk of any session starts waiting. whisper.cpp checks before the encoder, after
 * it and after every decoder step, so a final waits at most for one of those steps
 * instead of the whole partial (at worst one encoder pass). An aborted partial is
 * dropped, as a stale one always was. Chunks and finals are never aborted.
 * The priority is process-wide on purpose (confirmed text first): while any session's
 * chunk waits for or uses the GPU, partials of all sessions pause. A
 * /v1/audio/stream upload with a backlog decodes chunks back to back, so it pauses
 * every WebSocket session's partials until it catches up; so do several people
 * dictating at once whose chunks keep the GPU busy. Only a partial that ran to the end
 * uses up partial_interval: a refused or aborted one starts again as soon as the GPU is
 * free.
 * - onBusy: chunks are waiting for an inference slot (true), or not anymore.
 *
 * One worker thread per pipeline decodes in order; whoever feeds audio never
 * waits for inference. Callbacks run on the worker thread, without the lock and
 * without an inference slot; an exception from a callback is logged and dropped. If the text rules throw, the final
 * still arrives with text == raw_text and no edits.
 * stop() (or the destructor) discards queued audio and returns within ~100 ms
 * plus any decode in progress; it may be called from a callback.
 */
class TranscriptionPipeline {
public:
    struct Config {
        bool partials = true;
        std::chrono::milliseconds partial_interval{1000};
        std::chrono::milliseconds chunk_slot_timeout{10000};   // a chunk waits at most this for the GPU
        size_t prompt_chars = 200;                             // tail of the utterance text used as prompt
        text::Replacements replacements;                       // applied to segments, partials and finals
        // Text clean-up of the final only (segments and partials are never rewritten).
        std::string text_mode = "clean";                       // "clean" | "literal"
        std::vector<std::string> vocabulary;                   // client terms, for the rules (personal data)
        std::shared_ptr<text::TextRefiner> refiner;            // optional pass; null = rules only
        std::chrono::milliseconds refiner_timeout{800};        // past it the final keeps the rules' text
        double uncertain_threshold = 0.0;                      // layer 5: flag words with p below it (0 = off)
        std::function<void()> before_text_rules;               // tests only: runs just before the text rules (may throw)
    };

    /// Why an utterance ended, as sent in the `final` message.
    enum class EndReason { Commit, Endpointing, SilenceTimeout };

    struct Final {
        int utterance = 0;
        std::string text;       // after replacements and the text rules (the segments stay as they were)
        std::string raw_text;   // Whisper's text with the replacements, before the text rules; always set
        std::vector<std::string> edits;   // kind of each edit the rules made (never their text)
        bool complete = true;
        std::string reason;    // "" (commit), "endpointing", "silence_timeout", "gpu_timeout", "decode_error", "buffer_full", "queue_full"
        std::vector<std::string> applied_replacements;   // ids of the rules that changed `raw_text`
        std::vector<text::UncertainWord> uncertain;      // doubtful words of `text` (layer 5); `text` is never changed by it
    };

    struct Callbacks {
        std::function<void(int utterance, int index, const std::string& text, int64_t start_ms, int64_t end_ms)> onSegment;
        std::function<void(int utterance, const std::string& text)> onPartial;
        std::function<void(const Final&)> onFinal;
        std::function<void(bool busy)> onBusy;
    };

    TranscriptionPipeline(std::unique_ptr<SpeechSegmenter> segmenter,
                          std::unique_ptr<ChunkDecoder> decoder,
                          Config config,
                          Callbacks callbacks);
    ~TranscriptionPipeline();

    TranscriptionPipeline(const TranscriptionPipeline&) = delete;
    TranscriptionPipeline& operator=(const TranscriptionPipeline&) = delete;

    /// Feed audio (16 kHz mono float). Runs the VAD (CPU, fast) and queues closed chunks.
    void feed(const float* samples, size_t n);

    /// The client ends the current utterance. A final always follows, possibly empty.
    void commit();

    /// Seconds of closed chunks waiting to be decoded (for back-pressure). Leaves out
    /// the chunk being decoded and the open chunk.
    double queuedAudioSeconds() const;

    /// Jobs (chunks and utterance ends) waiting for the worker.
    size_t queuedJobs() const;

    /// The utterance that the next audio or commit belongs to (starts at 1).
    int currentUtterance() const;

    /// The caller dropped audio of the current utterance (back-pressure): its final
    /// will be complete:false with this reason ("buffer_full", "queue_full").
    /// True the first time for this utterance.
    bool markAudioLost(const std::string& reason);

    /// Stops the worker after the jobs already queued; idempotent.
    void stop();

private:
    struct Job {
        bool is_end = false;
        int utterance = 0;
        SpeechSegmenter::Chunk chunk;   // when !is_end
        EndReason reason = EndReason::Commit;
    };

    void enqueue(std::vector<SpeechSegmenter::Event> events, bool commit);   // holds mutex_
    void workerLoop();
    void decodeChunk(const Job& job);
    void finish(const Job& job);
    void maybePartial(std::unique_lock<std::mutex>& lock);
    bool partialIsStale() const;        // lock-free: runs inside whisper's abort callback
    std::string promptFor() const;
    bool stopping();

    std::unique_ptr<SpeechSegmenter> segmenter_;
    std::unique_ptr<ChunkDecoder> decoder_;
    Config cfg_;
    Callbacks cb_;

    mutable std::mutex mutex_;          // segmenter, queue, counters below
    std::condition_variable cv_;
    std::deque<Job> queue_;
    size_t queued_samples_ = 0;
    int feeding_utterance_ = 1;         // utterance the next audio belongs to
    std::atomic<bool> stopping_{false}; // written under mutex_, read lock-free by partialIsStale()
    std::atomic<bool> has_jobs_{false}; // mirror of !queue_.empty(), kept in sync under mutex_
    size_t open_samples_at_last_partial_ = 0;
    std::chrono::steady_clock::time_point last_partial_{};
    std::map<int, std::string> lost_utterances_;   // utterance -> why its audio was dropped

    // Worker-only state.
    std::string utterance_text_;
    std::vector<text::WordProb> utterance_words_;   // only kept with uncertain_threshold > 0
    int utterance_index_ = 0;           // segments sent in the current utterance
    bool gpu_timeout_ = false;
    bool decode_error_ = false;
    bool busy_ = false;

    std::mutex join_mutex_;             // two threads calling stop() at once
    std::thread worker_;
};
