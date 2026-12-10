#include "whisper/SpeechSegmenter.h"

#include <whisper.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

// ── SileroFrameVad ──────────────────────────────────────────────────────────

SileroFrameVad::SileroFrameVad(const std::string& model_path, int n_threads) {
    whisper_vad_context_params p = whisper_vad_default_context_params();
    p.n_threads = n_threads;
    p.use_gpu = false;  // Silero is tiny; keep it off the main-model GPU (as VadGate)
    ctx_ = whisper_vad_init_from_file_with_params(model_path.c_str(), p);
    if (!ctx_) {
        throw std::runtime_error("[SileroFrameVad] Failed to load VAD model: " + model_path);
    }
    // The LSTM state buffer is not zeroed on init (whisper_vad_detect_speech resets it on
    // every call; the streaming variant never does): start from a known state.
    whisper_vad_reset_state(ctx_);
}

SileroFrameVad::~SileroFrameVad() {
    if (ctx_) whisper_vad_free(ctx_);
}

std::vector<float> SileroFrameVad::probabilities(const float* samples, int n_frames) {
    if (n_frames <= 0) return {};
    if (!whisper_vad_detect_speech_no_reset(ctx_, samples, n_frames * kFrameSamples)) {
        throw std::runtime_error("[SileroFrameVad] VAD inference failed");
    }
    const float* p = whisper_vad_probs(ctx_);
    const int n = std::min(n_frames, whisper_vad_n_probs(ctx_));
    return std::vector<float>(p, p + n);
}

// ── SpeechSegmenter ─────────────────────────────────────────────────────────

SpeechSegmenter::SpeechSegmenter(std::unique_ptr<FrameVad> vad, Config config)
    : vad_(std::move(vad)), cfg_(config) {
    if (!vad_) throw std::invalid_argument("[SpeechSegmenter] null VAD");
}

std::vector<SpeechSegmenter::Event> SpeechSegmenter::feed(const float* samples, size_t n) {
    std::vector<Event> out;
    pending_.insert(pending_.end(), samples, samples + n);
    const int n_frames = static_cast<int>(pending_.size() / FrameVad::kFrameSamples);
    if (n_frames == 0) return out;

    const std::vector<float> probs = vad_->probabilities(pending_.data(), n_frames);
    if (static_cast<int>(probs.size()) != n_frames) {
        throw std::runtime_error("[SpeechSegmenter] VAD returned a wrong number of probabilities");
    }
    for (int i = 0; i < n_frames; ++i) {
        processFrame(pending_.data() + static_cast<size_t>(i) * FrameVad::kFrameSamples, probs[i], out, true);
    }
    pending_.erase(pending_.begin(), pending_.begin() + static_cast<size_t>(n_frames) * FrameVad::kFrameSamples);
    return out;
}

std::vector<SpeechSegmenter::Event> SpeechSegmenter::flush() {
    std::vector<Event> out;
    if (!pending_.empty()) {
        // Last partial frame: zero-pad it so its audio is not lost (adds < 32 ms of silence).
        std::vector<float> frame(FrameVad::kFrameSamples, 0.0f);
        std::copy(pending_.begin(), pending_.end(), frame.begin());
        pending_.clear();
        const std::vector<float> probs = vad_->probabilities(frame.data(), 1);
        if (probs.size() != 1) {
            throw std::runtime_error("[SpeechSegmenter] VAD returned a wrong number of probabilities");
        }
        processFrame(frame.data(), probs[0], out, false);  // the commit ends this utterance, not the VAD
    }
    closeUtterance(out);
    startUtterance();
    return out;
}

void SpeechSegmenter::processFrame(const float* frame, float prob, std::vector<Event>& out, bool allow_end) {
    if (prob >= cfg_.threshold) in_speech_ = true;
    else if (prob < cfg_.neg_threshold) in_speech_ = false;

    open_.insert(open_.end(), frame, frame + FrameVad::kFrameSamples);
    open_probs_.push_back(prob);
    open_speech_.push_back(in_speech_ ? 1 : 0);

    if (in_speech_) {
        ++open_speech_frames_;
        trailing_silence_frames_ = 0;
        silence_since_speech_frames_ = 0;
        // A click is not speech: only enough of it starts the clock of the end rules.
        if (framesToMs(open_speech_frames_) >= cfg_.min_speech_ms) utterance_had_speech_ = true;
    } else {
        ++trailing_silence_frames_;
        if (utterance_had_speech_) ++silence_since_speech_frames_;
    }

    const size_t frames = open_probs_.size();

    // Nobody has spoken in this chunk yet: keep only a short pre-roll.
    if (open_speech_frames_ == 0 && frames > static_cast<size_t>(msToFrames(cfg_.preroll_ms))) {
        open_.erase(open_.begin(), open_.begin() + FrameVad::kFrameSamples);
        open_probs_.erase(open_probs_.begin());
        open_speech_.erase(open_speech_.begin());
        open_start_sample_ += FrameVad::kFrameSamples;
        trailing_silence_frames_ = static_cast<int>(open_probs_.size());
    }

    // The segmenter ends the utterance: endpointing (if asked for) or the safety net.
    if (allow_end && utterance_had_speech_) {
        const bool endpoint = cfg_.endpoint_silence_ms > 0 &&
                              silence_since_speech_frames_ >= msToFrames(cfg_.endpoint_silence_ms);
        if (endpoint || silence_since_speech_frames_ >= msToFrames(cfg_.max_silence_ms)) {
            closeUtterance(out);
            out.push_back(Event{endpoint ? EventKind::Endpointing : EventKind::SilenceTimeout, {}});
            startUtterance();
            return;
        }
    }

    // Pause after enough speech (or a long pause after any speech): cut in the middle of
    // the pause, keeping at most the pre-roll as tail.
    const int keep_tail = std::min(trailing_silence_frames_ / 2, msToFrames(cfg_.preroll_ms));
    const bool pause_cut =
        open_speech_frames_ > 0 &&
        ((framesToMs(open_speech_frames_) >= cfg_.min_chunk_speech_ms_to_cut &&
          trailing_silence_frames_ >= msToFrames(cfg_.pause_ms)) ||
         trailing_silence_frames_ >= msToFrames(cfg_.long_pause_ms));
    if (pause_cut) {
        cutAt(open_probs_.size() - trailing_silence_frames_ + keep_tail, out);
        return;
    }

    // Nobody paused: force a cut at the least speech-like frame of the last few seconds.
    if (open_probs_.size() >= static_cast<size_t>(msToFrames(cfg_.max_chunk_ms))) {
        const size_t n = open_probs_.size();
        const size_t lookback = std::min(n - 1, static_cast<size_t>(msToFrames(cfg_.forced_cut_lookback_ms)));
        size_t best = n - 1;
        for (size_t i = n - lookback; i < n; ++i) {
            if (open_probs_[i] < open_probs_[best]) best = i;
        }
        cutAt(std::max<size_t>(best, 1), out);  // frame `best` starts the next chunk
    }
}

void SpeechSegmenter::cutAt(size_t frames, std::vector<Event>& out) {
    frames = std::min(frames, open_probs_.size());
    if (frames == 0) return;

    const int speech = static_cast<int>(std::count(open_speech_.begin(), open_speech_.begin() + frames, 1));
    const size_t n_samples = frames * FrameVad::kFrameSamples;
    if (framesToMs(speech) >= cfg_.min_speech_ms) {
        utterance_had_speech_ = true;
        Chunk c;
        c.samples.assign(open_.begin(), open_.begin() + n_samples);
        c.start_sample = open_start_sample_;
        c.end_sample = open_start_sample_ + static_cast<int64_t>(n_samples);
        c.speech_ms = framesToMs(speech);
        out.push_back(Event{EventKind::Chunk, std::move(c)});
    }

    open_.erase(open_.begin(), open_.begin() + n_samples);
    open_probs_.erase(open_probs_.begin(), open_probs_.begin() + frames);
    open_speech_.erase(open_speech_.begin(), open_speech_.begin() + frames);
    open_start_sample_ += static_cast<int64_t>(n_samples);

    open_speech_frames_ = static_cast<int>(std::count(open_speech_.begin(), open_speech_.end(), 1));
    trailing_silence_frames_ = 0;
    for (auto it = open_speech_.rbegin(); it != open_speech_.rend() && !*it; ++it) ++trailing_silence_frames_;
}

void SpeechSegmenter::closeUtterance(std::vector<Event>& out) {
    // Keep a short tail after the last speech; the rest is silence nobody needs to decode.
    const size_t keep_tail = static_cast<size_t>(msToFrames(cfg_.preroll_ms));
    const size_t trailing = static_cast<size_t>(trailing_silence_frames_);
    const size_t frames = open_probs_.size() - (trailing > keep_tail ? trailing - keep_tail : 0);
    cutAt(frames, out);
    open_.clear();
    open_probs_.clear();
    open_speech_.clear();
    open_speech_frames_ = 0;
    trailing_silence_frames_ = 0;
}

void SpeechSegmenter::startUtterance() {
    open_start_sample_ = 0;
    utterance_had_speech_ = false;
    silence_since_speech_frames_ = 0;
}
