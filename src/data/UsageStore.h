#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "data/UsageDefaults.h"

/**
 * @brief On-disk store of dictation text pairs, kept only with the user's explicit consent.
 *
 * One record per final, written when the session's `start` has `data_consent: true` and a valid
 * `subject` and the operator enabled the store (USAGE_DATA_DIR). Text only: never audio.
 * The records are personal data. They go to their own directory (their own volume in Docker)
 * and never to the logs; nothing in this class logs a subject or a text.
 *
 * Layout: <dir>/<subject>/<timestamp_ms, 13 digits>-<16 hex>.json, one JSON record per file,
 *   {"v":1, "subject", "timestamp_ms", "raw_text", "text", "edits":[kinds], "vocabulary_used", "complete"}
 * Files are written atomically (temp file in the subject directory, then rename), mode 0600; the
 * directories are 0700. Unknown fields are kept when exporting, so a later version can add the
 * text the user finally sent ("sent", from the gateway) without a migration.
 *
 * The subject is the gateway's opaque pseudonym (isValidSubject). It becomes a path component
 * only after that check: no separator, no dot, no way out of the store.
 *
 * Thread-safe: one mutex serializes every operation (finals are rare, records small).
 */
class UsageStore {
public:
    struct Config {
        std::string dir;                              // empty = the store is off
        int retention_days = usage_defaults::kRetentionDays;   // records older than this are purged; 0 = keep forever
        uint64_t max_bytes = usage_defaults::kMaxBytes;        // disk size of the records (4 KiB blocks); 0 = unlimited
        std::chrono::seconds purge_interval{3600};    // how often the timer purges
    };

    struct Record {
        std::string subject;
        int64_t timestamp_ms = 0;          // when the final was produced (Unix epoch)
        std::string raw_text;
        std::string text;
        std::vector<std::string> edits;    // kinds of rule edits only
        int vocabulary_used = 0;           // how many session terms went into the prompt (a count, never the terms)
        bool complete = true;
        int64_t session_start_ms = 0;      // when the session that produced it started (Unix epoch)
    };

    enum class AppendResult { Stored, Full, Erased, Error };

    static constexpr size_t kMinSubjectLength = 16;
    static constexpr size_t kMaxSubjectLength = 128;

    /// 16-128 characters of A-Z a-z 0-9 _ - : an HMAC in base64url or hex fits.
    static bool isValidSubject(const std::string& subject);

    /// Why the store cannot run with this configuration, or "" if it can. A store without
    /// authentication would export and delete personal data for anyone who reaches the port.
    static std::string startupError(const Config& config, bool auth_enabled);

    /// Creates the directory (0700), removes leftovers of an interrupted write and counts what is
    /// stored. Throws std::runtime_error if the directory is unusable: an operator who asked for
    /// the store must not run without it.
    explicit UsageStore(Config config);
    ~UsageStore();

    UsageStore(const UsageStore&) = delete;
    UsageStore& operator=(const UsageStore&) = delete;

    /// Purges expired records now and then on a timer, until the destructor. Call once.
    void startPurgeTimer();

    static int64_t nowMs();

    /// Stores one record. Full = it would pass max_bytes (dropped); Erased = the subject was erased at or
    /// after the start of the session that produced it (dropped: an erase is final, even for a session
    /// that was already open); Error = invalid subject or I/O error.
    AppendResult append(const Record& record);

    /// Every record of the subject as {"subject", "records":[...]} (oldest first), or nullopt if none.
    std::optional<nlohmann::json> exportSubject(const std::string& subject);

    /// Deletes the subject's records and remembers when (`now_ms`): from then on, records of sessions that
    /// started before it are refused (AppendResult::Erased), whether or not anything was stored. Returns how
    /// many records were removed (0 = there were none). Throws std::runtime_error if they could not be deleted.
    size_t eraseSubject(const std::string& subject, int64_t now_ms = nowMs());

    /// Deletes the records older than the retention, as of `now_ms`. Returns how many.
    size_t purgeExpired(int64_t now_ms);

    uint64_t totalBytes() const;

private:
    void purgeLoop();

    const Config cfg_;
    mutable std::mutex mutex_;
    uint64_t total_bytes_ = 0;      // guarded by mutex_
    // subject -> when it was erased. Memory only, one entry per erased subject (bounded by the number of
    // erasures); a restart ends every open session, so nothing older than the restart can still append.
    // shortcut: never pruned.
    std::unordered_map<std::string, int64_t> erased_at_ms_;   // guarded by mutex_
    std::mt19937_64 rng_;           // guarded by mutex_

    std::thread purge_thread_;
    std::mutex timer_mutex_;
    std::condition_variable timer_cv_;
    bool timer_stop_ = false;       // guarded by timer_mutex_
};
