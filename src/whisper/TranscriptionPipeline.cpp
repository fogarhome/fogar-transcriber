#include "whisper/TranscriptionPipeline.h"

#include <optional>
#include <stdexcept>
#include <utility>

#include "log/Log.h"
#include "utils/HallucinationGuard.h"
#include "whisper/InferenceLimiter.h"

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
    }
    cv_.notify_all();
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

void TranscriptionPipeline::enqueue(std::vector<SpeechSegmenter::Event> events, bool commit) {
    for (auto& e : events) {
        Job job;
        job.utterance = feeding_utterance_;
        if (e.kind == SpeechSegmenter::EventKind::Chunk) {
            queued_samples_ += e.chunk.samples.size();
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
    if (!queue_.empty()) cv_.notify_one();
}

void TranscriptionPipeline::workerLoop() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
        if (!queue_.empty()) {
            Job job = std::move(queue_.front());
            queue_.pop_front();
            if (!job.is_end) queued_samples_ -= job.chunk.samples.size();
            lock.unlock();
            if (job.is_end) finish(job);
            else decodeChunk(job);
            lock.lock();
            continue;
        }
        if (stopping_) break;
        if (cfg_.partials) {
            maybePartial(lock);
            if (!queue_.empty() || stopping_) continue;
            cv_.wait_for(lock, std::chrono::milliseconds(100));
        } else {
            cv_.wait(lock, [this] { return !queue_.empty() || stopping_; });
        }
    }
}

void TranscriptionPipeline::decodeChunk(const Job& job) {
    // Chunks never skip their turn: wait for a slot, but not forever.
    std::optional<InferenceLimiter::TryGuard> slot;
    slot.emplace();
    if (!slot->acquired()) {
        if (!busy_ && cb_.onBusy) cb_.onBusy(true);
        busy_ = true;
        slot.reset();
        slot.emplace(cfg_.chunk_slot_timeout);
    }
    if (busy_) {
        busy_ = false;
        if (cb_.onBusy) cb_.onBusy(false);
    }
    if (!slot->acquired()) {
        utterance_incomplete_ = true;
        Log::warn("Chunk dropped: no inference slot within " +
                  std::to_string(cfg_.chunk_slot_timeout.count()) + " ms");
        return;
    }

    std::string text;
    try {
        text = decoder_->decode(job.chunk.samples, promptFor());
    } catch (const std::exception& e) {
        utterance_incomplete_ = true;
        Log::error(std::string("Chunk decode failed: ") + e.what());
        return;
    }
    slot.reset();

    if (text.find_first_not_of(" \t\n") == std::string::npos) return;
    if (isHallucination(text)) {
        Log::warn("Dropping hallucinated chunk (len=" + std::to_string(text.size()) + ")");
        return;
    }
    utterance_text_ += text;
    if (cb_.onSegment) {
        cb_.onSegment(job.utterance, utterance_index_, text,
                      job.chunk.start_sample / 16, job.chunk.end_sample / 16);
    }
    ++utterance_index_;
}

void TranscriptionPipeline::finish(const Job& job) {
    Final f;
    f.utterance = job.utterance;
    f.text = std::move(utterance_text_);
    f.complete = !utterance_incomplete_;
    if (!f.complete) f.reason = "gpu_timeout";
    else if (job.reason == EndReason::Endpointing) f.reason = "endpointing";
    else if (job.reason == EndReason::SilenceTimeout) f.reason = "silence_timeout";

    utterance_text_.clear();
    utterance_index_ = 0;
    utterance_incomplete_ = false;
    if (cb_.onFinal) cb_.onFinal(f);
}

void TranscriptionPipeline::maybePartial(std::unique_lock<std::mutex>& lock) {
    const auto now = std::chrono::steady_clock::now();
    const std::vector<float>& open = segmenter_->openChunk();
    if (segmenter_->openChunkSpeechMs() == 0 || open.size() == open_samples_at_last_partial_ ||
        now - last_partial_ < cfg_.partial_interval) {
        return;
    }
    std::vector<float> audio = open;   // at most max_chunk_ms of audio
    const int utterance = feeding_utterance_;
    open_samples_at_last_partial_ = open.size();
    last_partial_ = now;
    lock.unlock();

    std::string text;
    {
        InferenceLimiter::TryGuard slot;  // never wait for a partial
        if (slot.acquired()) {
            try {
                text = decoder_->decode(audio, promptFor());
            } catch (const std::exception& e) {
                Log::warn(std::string("Partial decode failed: ") + e.what());
            }
        }
    }

    lock.lock();
    // A chunk or an end arrived meanwhile: this guess is already stale.
    if (!queue_.empty() || text.find_first_not_of(" \t\n") == std::string::npos || isHallucination(text)) return;
    lock.unlock();
    if (cb_.onPartial) cb_.onPartial(utterance, text);
    lock.lock();
}

std::string TranscriptionPipeline::promptFor() const {
    if (utterance_text_.size() <= cfg_.prompt_chars) return utterance_text_;
    size_t start = utterance_text_.size() - cfg_.prompt_chars;
    // Never start in the middle of a UTF-8 sequence.
    while (start < utterance_text_.size() && (static_cast<unsigned char>(utterance_text_[start]) & 0xC0) == 0x80) ++start;
    return utterance_text_.substr(start);
}
