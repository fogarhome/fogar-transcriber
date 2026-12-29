#include "whisper/TranscriptionPipeline.h"

#include <optional>
#include <stdexcept>
#include <utility>

#include "log/Log.h"
#include "utils/HallucinationGuard.h"
#include "whisper/InferenceLimiter.h"
#include "whisper/InferenceStats.h"

namespace {

// A throwing callback must not reach the worker's thread boundary (std::terminate).
template <class F, class... Args>
void safeCall(const char* name, const F& f, Args&&... args) {
    if (!f) return;
    try {
        f(std::forward<Args>(args)...);
    } catch (const std::exception& e) {
        Log::error(std::string("TranscriptionPipeline: ") + name + " callback threw: " + e.what());
    } catch (...) {
        Log::error(std::string("TranscriptionPipeline: ") + name + " callback threw");
    }
}

bool blank(const std::string& s) { return s.find_first_not_of(" \t\n") == std::string::npos; }

constexpr auto kSlotWaitSlice = std::chrono::milliseconds(100);

}  // namespace

TranscriptionPipeline::TranscriptionPipeline(std::unique_ptr<SpeechSegmenter> segmenter,
                                             std::unique_ptr<ChunkDecoder> decoder,
                                             Config config,
                                             Callbacks callbacks)
    : segmenter_(std::move(segmenter)),
      decoder_(std::move(decoder)),
      cfg_(config),
      cb_(std::move(callbacks)) {
    if (!segmenter_ || !decoder_) throw std::invalid_argument("[TranscriptionPipeline] null segmenter or decoder");
    worker_ = std::thread([this] { workerLoop(); });
}

TranscriptionPipeline::~TranscriptionPipeline() { stop(); }

void TranscriptionPipeline::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        queue_.clear();          // the client is gone: queued audio is not worth the GPU
        has_jobs_.store(false, std::memory_order_release);
        InferenceStats::instance().addQueued(-static_cast<int64_t>(queued_samples_));
        queued_samples_ = 0;
    }
    cv_.notify_all();
    // Called from a callback (worker thread): the worker exits on its own after it returns.
    if (std::this_thread::get_id() == worker_.get_id()) return;
    std::lock_guard<std::mutex> join_lock(join_mutex_);
    if (worker_.joinable()) worker_.join();
}

void TranscriptionPipeline::feed(const float* samples, size_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) return;
    enqueue(segmenter_->feed(samples, n), false);
}

void TranscriptionPipeline::commit() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) return;
    enqueue(segmenter_->flush(), true);
}

double TranscriptionPipeline::queuedAudioSeconds() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<double>(queued_samples_) / 16000.0;
}

size_t TranscriptionPipeline::queuedJobs() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
}

int TranscriptionPipeline::currentUtterance() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return feeding_utterance_;
}

bool TranscriptionPipeline::markAudioLost(const std::string& reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    return lost_utterances_.emplace(feeding_utterance_, reason).second;   // the first reason stays
}

void TranscriptionPipeline::enqueue(std::vector<SpeechSegmenter::Event> events, bool commit) {
    for (auto& e : events) {
        Job job;
        job.utterance = feeding_utterance_;
        if (e.kind == SpeechSegmenter::EventKind::Chunk) {
            queued_samples_ += e.chunk.samples.size();
            InferenceStats::instance().addQueued(static_cast<int64_t>(e.chunk.samples.size()));
            job.chunk = std::move(e.chunk);
        } else {
            job.is_end = true;
            job.reason = e.kind == SpeechSegmenter::EventKind::Endpointing ? EndReason::Endpointing
                                                                           : EndReason::SilenceTimeout;
            ++feeding_utterance_;
        }
        queue_.push_back(std::move(job));
    }
    if (commit) {
        Job job;
        job.is_end = true;
        job.utterance = feeding_utterance_++;
        queue_.push_back(std::move(job));
    }
    if (!queue_.empty()) {
        has_jobs_.store(true, std::memory_order_release);   // a partial in flight is stale now
        cv_.notify_one();
    }
}

void TranscriptionPipeline::workerLoop() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stopping_) {
        if (!queue_.empty()) {
            Job job = std::move(queue_.front());
            queue_.pop_front();
            has_jobs_.store(!queue_.empty(), std::memory_order_release);
            if (!job.is_end) {
                queued_samples_ -= job.chunk.samples.size();
                InferenceStats::instance().addQueued(-static_cast<int64_t>(job.chunk.samples.size()));
            }
            lock.unlock();
            if (job.is_end) finish(job);
            else decodeChunk(job);
            lock.lock();
            continue;
        }
        if (cfg_.partials) {
            maybePartial(lock);
            if (!queue_.empty() || stopping_) continue;
            cv_.wait_for(lock, std::chrono::milliseconds(100));
        } else {
            cv_.wait(lock, [this] { return !queue_.empty() || stopping_; });
        }
    }
}

bool TranscriptionPipeline::stopping() {
    std::lock_guard<std::mutex> lock(mutex_);
    return stopping_;
}

void TranscriptionPipeline::decodeChunk(const Job& job) {
    // Confirmed text goes first: while this chunk waits or decodes, no partial of any
    // session starts, and one in flight aborts.
    std::optional<InferenceLimiter::ConfirmedDecode> confirmed;
    confirmed.emplace();
    // Chunks never skip their turn: wait for a slot, in short slices so stop() is not held up.
    std::optional<InferenceLimiter::TryGuard> slot;
    slot.emplace();
    bool acquired = slot->acquired();
    if (!acquired) {
        slot.reset();
        if (!busy_) {
            // onBusy may block on a socket write: partials elsewhere need not wait for it.
            confirmed.reset();
            safeCall("onBusy", cb_.onBusy, true);
            confirmed.emplace();
        }
        busy_ = true;
        const auto deadline = std::chrono::steady_clock::now() + cfg_.chunk_slot_timeout;
        while (!acquired && !stopping() && std::chrono::steady_clock::now() < deadline) {
            slot.emplace(std::min<std::chrono::milliseconds>(
                kSlotWaitSlice, std::chrono::duration_cast<std::chrono::milliseconds>(
                                    deadline - std::chrono::steady_clock::now())));
            acquired = slot->acquired();
            if (!acquired) slot.reset();
        }
    }
    if (!acquired) {
        if (!stopping()) {
            gpu_timeout_ = true;
            Log::warn("Chunk dropped: no inference slot within " +
                      std::to_string(cfg_.chunk_slot_timeout.count()) + " ms");
        }
        return;  // still busy: onBusy(false) only once a slot is really free
    }
    if (busy_) {
        busy_ = false;
        safeCall("onBusy", cb_.onBusy, false);
    }

    std::string text;
    try {
        text = decoder_->decode(job.chunk.samples, promptFor(), false, {});   // never aborted
    } catch (const std::exception& e) {
        decode_error_ = true;
        Log::error(std::string("Chunk decode failed: ") + e.what());
        return;
    }
    slot.reset();  // free the GPU before the callback, which may block on the socket
    confirmed.reset();

    if (blank(text)) return;
    if (isHallucination(text, job.chunk.samples.size()) || text.find(text::kVocabularyPrefix) != std::string::npos) {
        Log::warn("Dropping hallucinated chunk (len=" + std::to_string(text.size()) + ")");
        return;
    }
    // The raw text feeds the prompt and the final; the client sees it with its rules applied.
    utterance_text_ += text;
    if (cfg_.uncertain_threshold > 0.0) {
        const auto& w = decoder_->lastWords();
        utterance_words_.insert(utterance_words_.end(), w.begin(), w.end());
    }
    const std::string shown = cfg_.replacements.apply(text).text;
    safeCall("onSegment", cb_.onSegment, job.utterance, utterance_index_, shown,
             job.chunk.start_sample / 16, job.chunk.end_sample / 16);
    ++utterance_index_;
}

void TranscriptionPipeline::finish(const Job& job) {
    std::string lost;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (auto it = lost_utterances_.find(job.utterance); it != lost_utterances_.end()) {
            lost = it->second;
            lost_utterances_.erase(it);
        }
    }
    Final f;
    f.utterance = job.utterance;
    // Rules run once over the whole raw utterance, so one that spans two segments
    // applies here even though each segment showed it unchanged.
    auto replaced = cfg_.replacements.apply(utterance_text_);
    // The final must always arrive: if the text rules fail, the client gets raw_text as text.
    try {
        if (cfg_.before_text_rules) cfg_.before_text_rules();
        text::FinalText ft = text::buildFinalText(replaced.text, cfg_.text_mode, cfg_.vocabulary, cfg_.refiner,
                                                  cfg_.refiner_timeout, utterance_words_,
                                                  cfg_.uncertain_threshold);
        f.text = std::move(ft.text);
        f.raw_text = std::move(ft.raw);
        f.edits = std::move(ft.kinds);
        f.uncertain = std::move(ft.uncertain);
    } catch (...) {
        Log::warn("Text rules failed");   // fixed string: the text is personal data
        f.text = replaced.text;
        f.raw_text = replaced.text;
        f.edits.clear();
    }
    f.applied_replacements = std::move(replaced.applied);
    f.complete = !gpu_timeout_ && !decode_error_ && lost.empty();
    if (gpu_timeout_) f.reason = "gpu_timeout";
    else if (decode_error_) f.reason = "decode_error";
    else if (!lost.empty()) f.reason = lost;
    else if (job.reason == EndReason::Endpointing) f.reason = "endpointing";
    else if (job.reason == EndReason::SilenceTimeout) f.reason = "silence_timeout";

    utterance_text_.clear();
    utterance_words_.clear();
    utterance_index_ = 0;
    gpu_timeout_ = false;
    decode_error_ = false;
    safeCall("onFinal", cb_.onFinal, f);
}

bool TranscriptionPipeline::partialIsStale() const {
    return has_jobs_.load(std::memory_order_acquire) || stopping_.load(std::memory_order_acquire) ||
           InferenceLimiter::instance().confirmedPending() > 0;
}

// Only a partial that ran to the end uses up partial_interval. One refused (a chunk of some
// session goes first, or no slot to spare) or aborted (stale) tries again on the worker's next
// turn (~100 ms), so it starts as soon as the GPU is free again.
void TranscriptionPipeline::maybePartial(std::unique_lock<std::mutex>& lock) {
    const auto now = std::chrono::steady_clock::now();
    const std::vector<float>& open = segmenter_->openChunk();
    if (segmenter_->openChunkSpeechMs() == 0 || open.size() == open_samples_at_last_partial_ ||
        now - last_partial_ < cfg_.partial_interval || InferenceLimiter::instance().confirmedPending() > 0) {
        return;
    }
    // Never wait for a partial, and never take the last free slot: another session's chunk
    // may need it. Taken before copying the audio, so a refusal costs nothing.
    std::optional<InferenceLimiter::TryGuard> slot;
    slot.emplace();
    if (!slot->acquired() || !InferenceLimiter::instance().hasCapacity() || partialIsStale()) return;
    std::vector<float> audio = open;   // at most max_chunk_ms of audio
    const int utterance = feeding_utterance_;
    lock.unlock();

    // The decode aborts as soon as the guess is stale (checked lock-free: feed() holds
    // mutex_ while it runs the VAD).
    std::string text;
    try {
        text = decoder_->decode(audio, promptFor(), true, [this] { return partialIsStale(); });
    } catch (const std::exception& e) {
        Log::warn(std::string("Partial decode failed: ") + e.what());
    }
    const bool overtaken = partialIsStale();   // aborted, or stale by the time it finished
    slot.reset();

    lock.lock();
    if (!overtaken) {
        open_samples_at_last_partial_ = audio.size();
        last_partial_ = now;
    }
    // A chunk or an end arrived meanwhile: this guess is already stale (an aborted decode
    // returns "" and ends here too).
    if (!queue_.empty() || stopping_ || blank(text) || isHallucination(text, audio.size()) ||
        text.find(text::kVocabularyPrefix) != std::string::npos) {
        return;
    }
    lock.unlock();
    safeCall("onPartial", cb_.onPartial, utterance, cfg_.replacements.apply(text).text);
    lock.lock();
}

std::string TranscriptionPipeline::promptFor() const {
    if (utterance_text_.size() <= cfg_.prompt_chars) return utterance_text_;
    size_t start = utterance_text_.size() - cfg_.prompt_chars;
    // Never start in the middle of a UTF-8 sequence.
    while (start < utterance_text_.size() && (static_cast<unsigned char>(utterance_text_[start]) & 0xC0) == 0x80) ++start;
    return utterance_text_.substr(start);
}
