#include "data/UsageStore.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "log/Log.h"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr const char* kTempPrefix = ".tmp-";
constexpr size_t kMaxRecordFileBytes = 16u * 1024 * 1024;   // a bigger file is not ours: not read
constexpr int64_t kDayMs = 24ll * 60 * 60 * 1000;
constexpr uint64_t kBlockBytes = 4096;
constexpr uint64_t kMaxBytesLimit = 1ull << 50;   // 1 PiB

/// What a file of `bytes` costs on disk, which is what USAGE_DATA_MAX_BYTES is meant to bound:
/// a 300-byte record still takes a block.
uint64_t accounted(uint64_t bytes) { return (bytes + kBlockBytes - 1) / kBlockBytes * kBlockBytes; }

bool isTempName(const std::string& name) { return name.rfind(kTempPrefix, 0) == 0; }

bool isRecordName(const std::string& name) {
    return name.size() > 5 && name[0] != '.' && name.compare(name.size() - 5, 5, ".json") == 0;
}

/// The timestamp a record file name starts with, or -1.
int64_t timestampOf(const std::string& name) {
    int64_t v = 0;
    size_t digits = 0;
    while (digits < name.size() && name[digits] >= '0' && name[digits] <= '9' && digits < 18) {
        v = v * 10 + (name[digits] - '0');
        ++digits;
    }
    return digits > 0 && digits < name.size() && name[digits] == '-' ? v : -1;
}

/// What a failed filesystem call may say: nothing. fs::filesystem_error::what() carries the path, and
/// the path carries the subject; no message from this class may reach a log or a client with it.
[[noreturn]] void ioError() { throw std::runtime_error("usage store: I/O error"); }

/// Runs `f`, turning anything it throws into the fixed ioError message (a std::runtime_error of this
/// class passes as it is: its text is fixed already).
template <class F>
auto guarded(F&& f) -> decltype(f()) {
    try {
        return f();
    } catch (const fs::filesystem_error&) {
        ioError();
    } catch (const std::runtime_error&) {
        throw;
    } catch (const std::exception&) {
        ioError();
    }
}

/// The entries of `dir`. Iterates with error codes all the way: operator++ throws filesystem_error
/// (path included) when it fails half-way. False = the directory could not be read.
bool listDirectory(const fs::path& dir, std::vector<fs::directory_entry>& out) {
    std::error_code ec;
    fs::directory_iterator it(dir, ec);
    const fs::directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) out.push_back(*it);
    return !ec;
}

/// Size of a file as the accounting sees it; if it cannot be read, the largest record there may be
/// (never 0, never a wrapped-around error value).
uint64_t fileBytes(const fs::path& p) {
    std::error_code ec;
    const auto n = fs::file_size(p, ec);
    return ec ? kMaxRecordFileBytes : static_cast<uint64_t>(n);
}

bool isRealDirectory(const fs::path& p) {
    std::error_code ec;
    const auto st = fs::symlink_status(p, ec);
    return !ec && fs::is_directory(st);
}

bool isRegularFile(const fs::path& p) {
    std::error_code ec;
    const auto st = fs::symlink_status(p, ec);   // a symlink is never one of our records
    return !ec && fs::is_regular_file(st);
}

/// Temp file with mode 0600 in the same directory, then rename: a reader or a crash never sees half a record.
bool writeAtomically(const fs::path& dir, const std::string& name, const std::string& content) {
    const fs::path tmp = dir / (std::string(kTempPrefix) + name);
    const fs::path dst = dir / name;
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    bool ok = true;
    const char* p = content.data();
    size_t left = content.size();
    while (ok && left > 0) {
        const ssize_t n = ::write(fd, p, left);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { ok = false; break; }
        p += n;
        left -= static_cast<size_t>(n);
    }
    ok = ok && ::fsync(fd) == 0;
    ok = (::close(fd) == 0) && ok;
    ok = ok && ::rename(tmp.c_str(), dst.c_str()) == 0;
    if (!ok) ::unlink(tmp.c_str());
    return ok;
}

}  // namespace

// static
bool UsageStore::isValidSubject(const std::string& subject) {
    if (subject.size() < kMinSubjectLength || subject.size() > kMaxSubjectLength) return false;
    return std::all_of(subject.begin(), subject.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    });
}

// static
std::string UsageStore::startupError(const Config& config, bool auth_enabled) {
    if (config.dir.empty()) return "";
    if (!auth_enabled) {
        return "USAGE_DATA_DIR needs AUTH_TOKEN: the data endpoints would export and delete users' "
               "texts for anyone who reaches the port.";
    }
    if (config.retention_days < 0 || config.retention_days > 36500) {
        return "Invalid USAGE_DATA_RETENTION_DAYS: must be 0 (keep forever) to 36500";
    }
    // A negative number parsed as unsigned wraps to something enormous; one below a block holds nothing.
    if (config.max_bytes != 0 && (config.max_bytes < kBlockBytes || config.max_bytes > kMaxBytesLimit)) {
        return "Invalid USAGE_DATA_MAX_BYTES: must be 0 (unlimited) or between 4096 and 1 PiB";
    }
    return "";
}

// static
int64_t UsageStore::nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

UsageStore::UsageStore(Config config) : cfg_(std::move(config)) {
    if (cfg_.dir.empty()) throw std::runtime_error("usage store: no directory");
    std::error_code ec;
    fs::create_directories(cfg_.dir, ec);
    if (ec || !fs::is_directory(cfg_.dir, ec)) {
        throw std::runtime_error("usage store: cannot create the directory");
    }
    // Only the service's user may read the records, whatever the umask or an earlier mkdir said.
    if (::chmod(cfg_.dir.c_str(), 0700) != 0 || ::access(cfg_.dir.c_str(), R_OK | W_OK | X_OK) != 0) {
        throw std::runtime_error("usage store: the directory is not owned by, or not writable for, the service user");
    }
    std::random_device rd;
    rng_.seed((static_cast<uint64_t>(rd()) << 32) ^ rd());

    // Count what is there; a temp file is the leftover of a write that never finished.
    guarded([&] {
        std::vector<fs::directory_entry> subjects;
        if (!listDirectory(cfg_.dir, subjects)) ioError();
        for (const auto& subject_dir : subjects) {
            if (!isRealDirectory(subject_dir.path()) || !isValidSubject(subject_dir.path().filename().string())) continue;
            std::vector<fs::directory_entry> entries;
            if (!listDirectory(subject_dir.path(), entries)) ioError();
            for (const auto& f : entries) {
                const std::string name = f.path().filename().string();
                std::error_code ec2;
                if (isTempName(name)) {
                    fs::remove(f.path(), ec2);
                } else if (isRecordName(name) && isRegularFile(f.path())) {
                    total_bytes_ += accounted(fileBytes(f.path()));
                }
            }
        }
    });
}

UsageStore::~UsageStore() {
    {
        std::lock_guard<std::mutex> lk(timer_mutex_);
        timer_stop_ = true;
    }
    timer_cv_.notify_all();
    if (purge_thread_.joinable()) purge_thread_.join();
}

void UsageStore::startPurgeTimer() {
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    try {
        purgeExpired(now_ms);
    } catch (const std::exception&) {
        Log::error("Usage store purge failed");   // the timer retries
    }
    purge_thread_ = std::thread([this] { purgeLoop(); });
}

void UsageStore::purgeLoop() {
    std::unique_lock<std::mutex> lk(timer_mutex_);
    while (!timer_stop_) {
        if (timer_cv_.wait_for(lk, cfg_.purge_interval, [this] { return timer_stop_; })) break;
        lk.unlock();
        try {
            purgeExpired(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        } catch (const std::exception&) {
            Log::error("Usage store purge failed");
        }
        lk.lock();
    }
}

UsageStore::AppendResult UsageStore::append(const Record& r) {
    if (!isValidSubject(r.subject)) return AppendResult::Error;
    try {
        json edits = json::array();
        for (const auto& kind : r.edits) edits.push_back(kind);
        const json rec = {{"v", 1},
                          {"subject", r.subject},
                          {"timestamp_ms", r.timestamp_ms},
                          {"raw_text", r.raw_text},
                          {"text", r.text},
                          {"edits", std::move(edits)},
                          {"vocabulary_used", r.vocabulary_used},
                          {"complete", r.complete}};
        const std::string content = rec.dump(-1, ' ', false, json::error_handler_t::replace);

        std::lock_guard<std::mutex> lock(mutex_);
        if (const auto erased = erased_at_ms_.find(r.subject);
            erased != erased_at_ms_.end() && r.session_start_ms <= erased->second) {
            return AppendResult::Erased;
        }
        const uint64_t cost = accounted(content.size());
        if (cfg_.max_bytes > 0 && total_bytes_ + cost > cfg_.max_bytes) return AppendResult::Full;

        const fs::path dir = fs::path(cfg_.dir) / r.subject;
        if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return AppendResult::Error;
        if (!isRealDirectory(dir)) return AppendResult::Error;

        char name[48];
        std::snprintf(name, sizeof(name), "%013lld-%016llx.json",
                      static_cast<long long>(std::max<int64_t>(r.timestamp_ms, 0)),
                      static_cast<unsigned long long>(rng_()));
        if (!writeAtomically(dir, name, content)) return AppendResult::Error;
        total_bytes_ += cost;
        return AppendResult::Stored;
    } catch (const std::exception&) {
        return AppendResult::Error;
    }
}

std::optional<json> UsageStore::exportSubject(const std::string& subject) {
    if (!isValidSubject(subject)) return std::nullopt;
    return guarded([&]() -> std::optional<json> {
        std::lock_guard<std::mutex> lock(mutex_);
        const fs::path dir = fs::path(cfg_.dir) / subject;
        if (!isRealDirectory(dir)) return std::nullopt;

        std::vector<fs::directory_entry> entries;
        if (!listDirectory(dir, entries)) ioError();
        std::vector<fs::path> files;
        for (const auto& f : entries) {
            if (isRecordName(f.path().filename().string()) && isRegularFile(f.path())) files.push_back(f.path());
        }
        std::sort(files.begin(), files.end());   // the name starts with the timestamp

        json records = json::array();
        for (const auto& path : files) {
            if (fileBytes(path) >= kMaxRecordFileBytes) continue;
            std::ifstream in(path, std::ios::binary);
            const std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            json rec = json::parse(content, nullptr, /*allow_exceptions=*/false);
            if (rec.is_object()) records.push_back(std::move(rec));
        }
        if (records.empty()) return std::nullopt;
        return json{{"subject", subject}, {"records", std::move(records)}};
    });
}

size_t UsageStore::eraseSubject(const std::string& subject, int64_t now_ms) {
    if (!isValidSubject(subject)) return 0;
    return guarded([&]() -> size_t {
        std::lock_guard<std::mutex> lock(mutex_);
        erased_at_ms_[subject] = now_ms;   // first, and even if nothing is stored: sessions already open must stop too
        const fs::path dir = fs::path(cfg_.dir) / subject;
        if (!isRealDirectory(dir)) return 0;

        std::vector<fs::directory_entry> entries;
        if (!listDirectory(dir, entries)) ioError();   // a failed erase must never look like "nothing stored"
        size_t removed = 0;
        uint64_t bytes = 0;
        for (const auto& f : entries) {
            if (isRecordName(f.path().filename().string()) && isRegularFile(f.path())) {
                ++removed;
                bytes += accounted(fileBytes(f.path()));
            }
        }
        std::error_code ec;
        fs::remove_all(dir, ec);   // does not follow symlinks
        if (ec) ioError();
        total_bytes_ -= std::min(total_bytes_, bytes);
        return removed;
    });
}

size_t UsageStore::purgeExpired(int64_t now_ms) {
    if (cfg_.retention_days <= 0) return 0;
    const int64_t cutoff = now_ms - static_cast<int64_t>(cfg_.retention_days) * kDayMs;
    return guarded([&]() -> size_t {
        std::lock_guard<std::mutex> lock(mutex_);

        size_t removed = 0;
        bool unreadable = false;
        std::vector<fs::directory_entry> subjects;
        if (!listDirectory(cfg_.dir, subjects)) ioError();
        for (const auto& subject_dir : subjects) {
            if (!isRealDirectory(subject_dir.path()) || !isValidSubject(subject_dir.path().filename().string())) continue;
            std::vector<fs::directory_entry> entries;
            if (!listDirectory(subject_dir.path(), entries)) {   // keep purging the others
                unreadable = true;
                continue;
            }
            std::error_code ec;
            for (const auto& f : entries) {
                const std::string name = f.path().filename().string();
                if (isTempName(name)) {            // appends hold the mutex: this one is an orphan
                    fs::remove(f.path(), ec);
                } else if (isRecordName(name) && isRegularFile(f.path())) {
                    const int64_t ts = timestampOf(name);
                    if (ts < 0 || ts >= cutoff) continue;
                    const uint64_t size = accounted(fileBytes(f.path()));
                    if (fs::remove(f.path(), ec)) {
                        total_bytes_ -= std::min(total_bytes_, size);
                        ++removed;
                    }
                }
            }
            if (fs::is_empty(subject_dir.path(), ec)) fs::remove(subject_dir.path(), ec);
        }
        if (removed > 0) Log::info("Usage store: purged " + std::to_string(removed) + " expired record(s)");
        if (unreadable) Log::error("Usage store: a subject's directory could not be read during the purge");
        return removed;
    });
}

uint64_t UsageStore::totalBytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return total_bytes_;
}
