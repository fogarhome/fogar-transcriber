#include <gtest/gtest.h>

#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <thread>

#include "data/UsageStore.h"
#include "server/SessionOptions.h"

namespace fs = std::filesystem;

namespace {

const std::string kAlice = "alice_subject_0123456789abcdef";   // 30 chars
const std::string kBob = "bob-subject-0123456789abcdefghij";
constexpr int64_t kDayMs = 24ll * 60 * 60 * 1000;
constexpr int64_t kNow = 1'800'000'000'000;

class UsageStoreTest : public ::testing::Test {
protected:
    void SetUp() override {
        static int n = 0;
        dir_ = fs::temp_directory_path() / ("x5-usage-" + std::to_string(::getpid()) + "-" + std::to_string(n++));
        fs::remove_all(dir_);
    }
    void TearDown() override { fs::remove_all(dir_); }

    UsageStore::Config config() const {
        UsageStore::Config c;
        c.dir = (dir_ / "store").string();
        return c;
    }

    static UsageStore::Record record(const std::string& subject, int64_t ts = kNow) {
        UsageStore::Record r;
        r.subject = subject;
        r.timestamp_ms = ts;
        r.raw_text = "uh envía el correo, no, el informe";
        r.text = "envía el informe";
        r.edits = {"self_correction", "filler"};
        r.vocabulary_used = 3;
        return r;
    }

    static std::vector<fs::path> files(const fs::path& root) {
        std::vector<fs::path> out;
        if (!fs::exists(root)) return out;
        for (const auto& e : fs::recursive_directory_iterator(root)) {
            if (e.is_regular_file()) out.push_back(e.path());
        }
        return out;
    }

    static mode_t modeOf(const fs::path& p) {
        struct stat st {};
        EXPECT_EQ(::stat(p.c_str(), &st), 0);
        return st.st_mode & 07777;
    }

    fs::path dir_;
};

}  // namespace

TEST(UsageStoreSubject, AcceptsOpaqueIdsOnly) {
    EXPECT_TRUE(UsageStore::isValidSubject(std::string(16, 'a')));
    EXPECT_TRUE(UsageStore::isValidSubject(std::string(128, 'Z')));
    EXPECT_TRUE(UsageStore::isValidSubject("AbC_-0123456789xyz"));

    EXPECT_FALSE(UsageStore::isValidSubject(""));
    EXPECT_FALSE(UsageStore::isValidSubject(std::string(15, 'a')));
    EXPECT_FALSE(UsageStore::isValidSubject(std::string(129, 'a')));
    EXPECT_FALSE(UsageStore::isValidSubject("../../../etc/passwd"));
    EXPECT_FALSE(UsageStore::isValidSubject(".."));
    EXPECT_FALSE(UsageStore::isValidSubject("aaaaaaaaaaaaaaaa/bbbb"));
    EXPECT_FALSE(UsageStore::isValidSubject("aaaaaaaaaaaaaaaa\\bbbb"));
    EXPECT_FALSE(UsageStore::isValidSubject("aaaaaaaaaaaaaaaa.json"));
    EXPECT_FALSE(UsageStore::isValidSubject("aaaaaaaaaaaaaaaa%2e%2e"));
    EXPECT_FALSE(UsageStore::isValidSubject(std::string("aaaaaaaaaaaaaaaa\0bb", 19)));
    EXPECT_FALSE(UsageStore::isValidSubject("aaaaaaaaaaaaaaaa\n"));
    EXPECT_FALSE(UsageStore::isValidSubject("aaaaaaaaaaaaaaañ"));
}

TEST(UsageStoreSubject, OffMeansNothingToCheck) {
    UsageStore::Config off;
    off.retention_days = -1;
    EXPECT_EQ(UsageStore::startupError(off), "");
}

TEST_F(UsageStoreTest, StoresOneRecordPerAppendWithoutAudioAndExportsIt) {
    UsageStore store(config());
    ASSERT_EQ(store.append(record(kAlice, kNow)), UsageStore::AppendResult::Stored);
    ASSERT_EQ(store.append(record(kAlice, kNow + 1000)), UsageStore::AppendResult::Stored);
    EXPECT_EQ(files(config().dir).size(), 2u);
    EXPECT_GT(store.totalBytes(), 0u);

    const auto out = store.exportSubject(kAlice);
    ASSERT_TRUE(out.has_value());
    EXPECT_EQ((*out)["subject"], kAlice);
    ASSERT_EQ((*out)["records"].size(), 2u);
    const auto& r = (*out)["records"][0];
    EXPECT_EQ(r["v"], 1);
    EXPECT_EQ(r["subject"], kAlice);
    EXPECT_EQ(r["timestamp_ms"], kNow);
    EXPECT_EQ(r["raw_text"], "uh envía el correo, no, el informe");
    EXPECT_EQ(r["text"], "envía el informe");
    EXPECT_EQ(r["edits"], (nlohmann::json::array({"self_correction", "filler"})));
    EXPECT_EQ(r["vocabulary_used"], 3);
    EXPECT_EQ((*out)["records"][1]["timestamp_ms"], kNow + 1000);   // oldest first
    // Only these fields: no audio, no vocabulary terms.
    EXPECT_EQ(r.size(), 8u);
    EXPECT_FALSE(store.exportSubject(kBob).has_value());
}

TEST_F(UsageStoreTest, FilesAndDirectoriesArePrivate) {
    UsageStore store(config());
    ASSERT_EQ(store.append(record(kAlice)), UsageStore::AppendResult::Stored);
    EXPECT_EQ(modeOf(config().dir), 0700u);
    EXPECT_EQ(modeOf(fs::path(config().dir) / kAlice), 0700u);
    const auto fs_ = files(config().dir);
    ASSERT_EQ(fs_.size(), 1u);
    EXPECT_EQ(modeOf(fs_[0]), 0600u);
    // No temp file left behind by the atomic write.
    EXPECT_NE(fs_[0].filename().string().rfind(".tmp-", 0), 0u);
}

TEST_F(UsageStoreTest, ExistingDirectoryIsTightenedTo0700) {
    fs::create_directories(config().dir);
    ::chmod(config().dir.c_str(), 0755);
    UsageStore store(config());
    EXPECT_EQ(modeOf(config().dir), 0700u);
}

TEST_F(UsageStoreTest, InvalidSubjectWritesNothingAndNeverLeavesTheStore) {
    UsageStore store(config());
    for (const char* bad : {"../../../etc/passwd", "..", "../escape-escape-escape", "a/b/aaaaaaaaaaaaaaaaaaaa",
                            "", "short", "/absolute/path/aaaaaaaaaaaa"}) {
        EXPECT_EQ(store.append(record(bad)), UsageStore::AppendResult::Error) << bad;
        EXPECT_FALSE(store.exportSubject(bad).has_value()) << bad;
        EXPECT_EQ(store.eraseSubject(bad), 0u) << bad;
    }
    EXPECT_TRUE(files(dir_).empty());
    EXPECT_FALSE(fs::exists(dir_ / "escape-escape-escape"));
}

TEST_F(UsageStoreTest, EraseRemovesOnlyThatSubject) {
    UsageStore store(config());
    store.append(record(kAlice, kNow));
    store.append(record(kAlice, kNow + 1));
    store.append(record(kBob, kNow));
    const uint64_t before = store.totalBytes();

    EXPECT_EQ(store.eraseSubject(kAlice), 2u);
    EXPECT_FALSE(store.exportSubject(kAlice).has_value());
    EXPECT_FALSE(fs::exists(fs::path(config().dir) / kAlice));
    EXPECT_TRUE(store.exportSubject(kBob).has_value());
    EXPECT_LT(store.totalBytes(), before);
    EXPECT_GT(store.totalBytes(), 0u);
    EXPECT_EQ(store.eraseSubject(kAlice), 0u);   // nothing left
}

TEST_F(UsageStoreTest, PurgeDropsRecordsPastRetentionAndEmptyDirectories) {
    auto cfg = config();
    cfg.retention_days = 90;
    UsageStore store(cfg);
    store.append(record(kAlice, kNow - 91 * kDayMs));
    store.append(record(kAlice, kNow - 10 * kDayMs));
    store.append(record(kBob, kNow - 120 * kDayMs));

    EXPECT_EQ(store.purgeExpired(kNow), 2u);
    const auto alice = store.exportSubject(kAlice);
    ASSERT_TRUE(alice.has_value());
    EXPECT_EQ((*alice)["records"].size(), 1u);
    EXPECT_EQ((*alice)["records"][0]["timestamp_ms"], kNow - 10 * kDayMs);
    EXPECT_FALSE(fs::exists(fs::path(cfg.dir) / kBob));   // empty directory gone too
    EXPECT_EQ(store.purgeExpired(kNow), 0u);
}

TEST_F(UsageStoreTest, RetentionZeroKeepsEverything) {
    auto cfg = config();
    cfg.retention_days = 0;
    UsageStore store(cfg);
    store.append(record(kAlice, 1000));
    EXPECT_EQ(store.purgeExpired(kNow), 0u);
    EXPECT_TRUE(store.exportSubject(kAlice).has_value());
}

TEST_F(UsageStoreTest, StartupPurgeAndTimerRemoveExpiredRecords) {
    auto cfg = config();
    cfg.retention_days = 1;
    cfg.purge_interval = std::chrono::seconds(1);
    {
        UsageStore seed(cfg);
        seed.append(record(kAlice, 1000));   // 1970
    }
    UsageStore store(cfg);
    store.startPurgeTimer();   // purges at once
    EXPECT_FALSE(store.exportSubject(kAlice).has_value());

    // A record that expires later is picked up by the timer.
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    store.append(record(kBob, now - 2 * kDayMs));
    for (int i = 0; i < 40 && store.exportSubject(kBob).has_value(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    EXPECT_FALSE(store.exportSubject(kBob).has_value());
}

TEST_F(UsageStoreTest, SizeCapDropsNewRecordsWithoutWritingThem) {
    UsageStore probe(config());
    probe.append(record(kAlice));
    const uint64_t one = probe.totalBytes();
    EXPECT_EQ(one, 4096u);   // a small record still takes a block
    probe.eraseSubject(kAlice);

    auto cfg = config();
    cfg.max_bytes = one * 2 + one / 2;   // room for two
    UsageStore store(cfg);
    EXPECT_EQ(store.append(record(kAlice, kNow)), UsageStore::AppendResult::Stored);
    EXPECT_EQ(store.append(record(kBob, kNow)), UsageStore::AppendResult::Stored);
    EXPECT_EQ(store.append(record(kAlice, kNow + 1)), UsageStore::AppendResult::Full);
    EXPECT_EQ(files(cfg.dir).size(), 2u);
    EXPECT_LE(store.totalBytes(), cfg.max_bytes);

    // Deleting makes room again.
    store.eraseSubject(kBob);
    EXPECT_EQ(store.append(record(kAlice, kNow + 2)), UsageStore::AppendResult::Stored);
}

TEST_F(UsageStoreTest, ReopeningCountsExistingBytesAndRemovesLeftoverTempFiles) {
    uint64_t bytes = 0;
    {
        UsageStore store(config());
        store.append(record(kAlice));
        bytes = store.totalBytes();
    }
    const fs::path orphan = fs::path(config().dir) / kAlice / ".tmp-0000000000001-abc.json";
    std::ofstream(orphan) << "{partial";
    ASSERT_TRUE(fs::exists(orphan));

    UsageStore again(config());
    EXPECT_EQ(again.totalBytes(), bytes);
    EXPECT_FALSE(fs::exists(orphan));
    EXPECT_TRUE(again.exportSubject(kAlice).has_value());
}

TEST_F(UsageStoreTest, ExportSkipsSymlinksAndFilesThatAreNotRecords) {
    UsageStore store(config());
    store.append(record(kAlice));
    const fs::path secret = dir_ / "secret.json";
    fs::create_directories(dir_);
    std::ofstream(secret) << R"({"leak":true})";
    fs::create_symlink(secret, fs::path(config().dir) / kAlice / "0000000000009-ffff.json");
    std::ofstream(fs::path(config().dir) / kAlice / "notes.txt") << "x";

    const auto out = store.exportSubject(kAlice);
    ASSERT_TRUE(out.has_value());
    ASSERT_EQ((*out)["records"].size(), 1u);
    EXPECT_FALSE((*out)["records"][0].contains("leak"));
}

TEST_F(UsageStoreTest, UnusableDirectoryThrows) {
    fs::create_directories(dir_);
    std::ofstream(dir_ / "file") << "x";
    UsageStore::Config c;
    c.dir = (dir_ / "file" / "store").string();
    EXPECT_THROW(UsageStore{c}, std::runtime_error);
}

TEST_F(UsageStoreTest, IoErrorsCarryNoPathAndSoNoSubject) {
    if (::geteuid() == 0) GTEST_SKIP() << "root reads any directory";
    UsageStore store(config());
    ASSERT_EQ(store.append(record(kAlice)), UsageStore::AppendResult::Stored);
    const fs::path subject_dir = fs::path(config().dir) / kAlice;
    ASSERT_EQ(::chmod(subject_dir.c_str(), 0), 0);
    std::string export_what, erase_what, purge_what;
    try { store.exportSubject(kAlice); } catch (const std::exception& e) { export_what = e.what(); }
    try { store.eraseSubject(kAlice); } catch (const std::exception& e) { erase_what = e.what(); }
    EXPECT_NO_THROW(store.purgeExpired(kNow));   // an unreadable subject does not stop the purge
    ::chmod(subject_dir.c_str(), 0700);

    for (const std::string* what : {&export_what, &erase_what}) {
        EXPECT_FALSE(what->empty());
        EXPECT_EQ(what->find(kAlice), std::string::npos) << *what;
        EXPECT_EQ(what->find(config().dir), std::string::npos) << *what;
    }
    EXPECT_TRUE(store.exportSubject(kAlice).has_value());
}

TEST_F(UsageStoreTest, AnEraseIsFinalForSessionsThatWereOpenBeforeIt) {
    UsageStore store(config());
    auto from_session = [&](const std::string& subject, int64_t session_start) {
        auto r = record(subject, kNow + 5000);
        r.session_start_ms = session_start;
        return r;
    };
    ASSERT_EQ(store.append(from_session(kAlice, kNow - 1000)), UsageStore::AppendResult::Stored);

    EXPECT_EQ(store.eraseSubject(kAlice, kNow), 1u);   // the DELETE
    // The same session keeps dictating: refused, and nothing comes back to the disk.
    EXPECT_EQ(store.append(from_session(kAlice, kNow - 1000)), UsageStore::AppendResult::Erased);
    EXPECT_EQ(store.append(from_session(kAlice, kNow)), UsageStore::AppendResult::Erased);   // same millisecond: refused
    EXPECT_FALSE(fs::exists(fs::path(config().dir) / kAlice));
    EXPECT_TRUE(files(config().dir).empty());
    // Another user is not affected, and a session that started after the erase stores again.
    EXPECT_EQ(store.append(from_session(kBob, kNow - 1000)), UsageStore::AppendResult::Stored);
    EXPECT_EQ(store.append(from_session(kAlice, kNow + 1)), UsageStore::AppendResult::Stored);
    EXPECT_TRUE(store.exportSubject(kAlice).has_value());
}

TEST_F(UsageStoreTest, EraseBlocksOpenSessionsEvenWhenNothingWasStored) {
    UsageStore store(config());
    EXPECT_EQ(store.eraseSubject(kAlice, kNow), 0u);
    auto r = record(kAlice);
    r.session_start_ms = kNow - 1;
    EXPECT_EQ(store.append(r), UsageStore::AppendResult::Erased);
    EXPECT_TRUE(files(config().dir).empty());
}

TEST(UsageStoreSubject, AbsurdLimitsAreRefusedAtStartup) {
    UsageStore::Config c;
    c.dir = "/tmp/x";
    for (int days : {-1, 36501}) {
        c.retention_days = days;
        EXPECT_NE(UsageStore::startupError(c), "") << days;
    }
    c.retention_days = 90;
    for (uint64_t bytes : {uint64_t(1), uint64_t(4095), uint64_t(1) << 51, ~uint64_t(0), static_cast<uint64_t>(-5)}) {
        c.max_bytes = bytes;   // the last two are what "-1" and "-5" become when parsed as unsigned
        EXPECT_NE(UsageStore::startupError(c), "") << bytes;
    }
    for (uint64_t bytes : {uint64_t(0), uint64_t(4096), uint64_t(1) << 30, uint64_t(1) << 50}) {
        c.max_bytes = bytes;
        EXPECT_EQ(UsageStore::startupError(c), "") << bytes;
    }
}

// The consent condition, without a model or a socket (the session tests skip without ggml-base.bin).
TEST_F(UsageStoreTest, OnlyConsentSubjectAndStoreTogetherCollect) {
    UsageStore store(config());
    for (const bool consent : {false, true}) {
        for (const bool has_subject : {false, true}) {
            for (const bool has_store : {false, true}) {
                SessionOptions opts;
                opts.data_consent = consent;
                if (has_subject) opts.subject = kAlice;
                const bool expected = consent && has_subject && has_store;
                EXPECT_EQ(shouldCollect(opts, has_store ? &store : nullptr), expected)
                    << "consent=" << consent << " subject=" << has_subject << " store=" << has_store;
            }
        }
    }
    EXPECT_FALSE(SessionOptions{}.data_consent);   // off by default
}

TEST_F(UsageStoreTest, PurgeKeepsTheTempFileOfAnAppendInFlightAndRemovesStaleOnes) {
    UsageStore store(config());
    ASSERT_EQ(store.append(record(kAlice, kNow - 365 * kDayMs)), UsageStore::AppendResult::Stored);   // keeps the directory
    const fs::path fresh = fs::path(config().dir) / kAlice / ".tmp-0000000000001-fresh.json";
    const fs::path stale = fs::path(config().dir) / kAlice / ".tmp-0000000000001-stale.json";
    std::ofstream(fresh) << "{partial";
    std::ofstream(stale) << "{partial";
    fs::last_write_time(stale, fs::file_time_type::clock::now() - std::chrono::hours(2));

    store.purgeExpired(kNow);
    EXPECT_TRUE(fs::exists(fresh));    // an append may be writing it right now
    EXPECT_FALSE(fs::exists(stale));   // nobody is
}

TEST_F(UsageStoreTest, ConcurrentAppendsNeverOvershootTheCap) {
    auto cfg = config();
    cfg.max_bytes = 20 * 4096;   // twenty records
    UsageStore store(cfg);
    std::atomic<int> stored{0}, full{0}, other{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            const std::string subject = "thread-" + std::to_string(t) + "-subject-0123456789";
            for (int i = 0; i < 10; ++i) {
                switch (store.append(record(subject, kNow + i))) {
                    case UsageStore::AppendResult::Stored: ++stored; break;
                    case UsageStore::AppendResult::Full: ++full; break;
                    default: ++other; break;
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_EQ(stored.load(), 20);
    EXPECT_EQ(full.load(), 60);
    EXPECT_EQ(other.load(), 0);
    EXPECT_EQ(files(cfg.dir).size(), 20u);
    EXPECT_EQ(store.totalBytes(), 20u * 4096);
    for (const auto& f : files(cfg.dir)) EXPECT_NE(f.filename().string().rfind(".tmp-", 0), 0u) << f;   // no temp left
}

TEST_F(UsageStoreTest, ExportRunsAlongsideAppendsAndErasesWithoutErrors) {
    UsageStore store(config());
    for (int i = 0; i < 20; ++i) store.append(record(kAlice, kNow + i));
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        for (int i = 0; !stop && i < 300; ++i) {
            auto r = record(kAlice, kNow + 100 + i);
            r.session_start_ms = kNow + 1'000'000;   // later than every erase below: not refused
            store.append(r);
            if (i % 50 == 49) store.eraseSubject(kAlice, kNow + 100 + i);
        }
    });
    int exports = 0;
    for (int i = 0; i < 200; ++i) {
        EXPECT_NO_THROW(store.exportSubject(kAlice));   // a file erased after it was listed is skipped, not an error
        ++exports;
    }
    stop = true;
    writer.join();
    EXPECT_EQ(exports, 200);
    EXPECT_EQ(store.totalBytes(), files(config().dir).size() * 4096u);   // the accounting survived the races
}
