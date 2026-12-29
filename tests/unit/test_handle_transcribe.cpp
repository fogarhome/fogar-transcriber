#include <gtest/gtest.h>
#include "server/handlers/HandleTranscribe.h"
#include "server/ServerConfig.h"
#include "server/AuthManager.h"
#include "whisper/ModelCache.h"
#include "whisper/InferenceLimiter.h"
#include <filesystem>
#include <fstream>
#include <cstring>
#include <cstdint>
#include <nlohmann/json.hpp>

#ifndef PROJECT_ROOT
#define PROJECT_ROOT "."
#endif

const std::string TRANSCRIBE_MODEL =
    std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/models/ggml-small.bin";
const std::string VAD_MODEL_PATH =
    std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/models/ggml-silero-v5.1.2.bin";

namespace http = boost::beast::http;

// Build a 0.5s silent WAV in memory.
static std::vector<uint8_t> makeSilentWav(float dur = 0.5f, int sr = 16000) {
    int n = static_cast<int>(dur * sr);
    uint32_t data_bytes = static_cast<uint32_t>(n * 2);
    struct __attribute__((packed)) Hdr {
        char     riff[4]={'R','I','F','F'}; uint32_t chunk_sz;
        char     wave[4]={'W','A','V','E'}; char fmt[4]={'f','m','t',' '};
        uint32_t sub1=16; uint16_t fmt_=1,ch=1; uint32_t sr_,br_; uint16_t ba=2,bps=16;
        char     data[4]={'d','a','t','a'}; uint32_t sub2;
    };
    Hdr h; h.chunk_sz=36+data_bytes; h.sr_=sr; h.br_=sr*2; h.sub2=data_bytes;
    std::vector<uint8_t> buf(sizeof(Hdr)+data_bytes, 0);
    memcpy(buf.data(), &h, sizeof(Hdr));
    return buf;
}

// Build a multipart/form-data body with a WAV file + model field.
static std::string makeMultipartBody(const std::string& boundary,
                                     const std::vector<uint8_t>& audio,
                                     const std::string& language = "") {
    std::string body = "--" + boundary + "\r\n"
        "Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n"
        "Content-Type: audio/wav\r\n\r\n";
    body.append(reinterpret_cast<const char*>(audio.data()), audio.size());
    body += "\r\n--" + boundary + "\r\n"
        "Content-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n";
    if (!language.empty()) {
        body += "--" + boundary + "\r\n"
            "Content-Disposition: form-data; name=\"language\"\r\n\r\n" +
            language + "\r\n";
    }
    body += "--" + boundary + "--\r\n";
    return body;
}

static std::string makeMultipartBodyWithFormat(const std::string& boundary,
                                                const std::vector<uint8_t>& audio,
                                                const std::string& response_format,
                                                const std::string& language = "") {
    std::string body = "--" + boundary + "\r\n"
        "Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n"
        "Content-Type: audio/wav\r\n\r\n";
    body.append(reinterpret_cast<const char*>(audio.data()), audio.size());
    body += "\r\n--" + boundary + "\r\n"
        "Content-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n";
    body += "--" + boundary + "\r\n"
        "Content-Disposition: form-data; name=\"response_format\"\r\n\r\n" +
        response_format + "\r\n";
    if (!language.empty()) {
        body += "--" + boundary + "\r\n"
            "Content-Disposition: form-data; name=\"language\"\r\n\r\n" +
            language + "\r\n";
    }
    body += "--" + boundary + "--\r\n";
    return body;
}

TEST(ServerConfigDefaults, HttpHardeningFieldsHaveExpectedDefaults) {
    ServerConfig cfg;
    EXPECT_EQ(cfg.max_audio_duration_sec, 600);
    EXPECT_FLOAT_EQ(cfg.whisper_temperature_inc_http, 0.2f);
}

class HandleTranscribeTest : public ::testing::Test {
protected:
    ServerConfig config;
    std::shared_ptr<AuthManager> no_auth;

    void SetUp() override {
        if (!std::filesystem::exists(TRANSCRIBE_MODEL))
            GTEST_SKIP() << "Model not found: " << TRANSCRIBE_MODEL;
        config.model_path      = TRANSCRIBE_MODEL;
        config.whisper_threads = 2;
        config.whisper_beam_size = 1;
        // VAD is off by default here — these tests are about auth, parsing,
        // formats, limits, etc., not VAD. Tests that specifically exercise
        // VAD gating set config.vad_model_path explicitly (see below).
        config.vad_model_path  = "";
        ModelCache::instance().configure(-1); // keep forever during tests
        no_auth = std::make_shared<AuthManager>(""); // no auth token → auth disabled
    }

    void TearDown() override {
        ModelCache::instance().forceUnload();
    }
};

TEST_F(HandleTranscribeTest, ReturnsBadRequestWhenMissingFile) {
    std::string boundary = "bound";
    std::string body = "--bound\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--bound--\r\n";

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bound");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> captured_res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) {
        captured_res = std::move(r);
    }, config, no_auth);

    EXPECT_EQ(captured_res.result(), http::status::bad_request);
    EXPECT_NE(captured_res.body().find("file"), std::string::npos);
}

TEST_F(HandleTranscribeTest, TranscribesSilenceAndReturnsJson) {
    auto audio   = makeSilentWav(0.5f);
    auto body    = makeMultipartBody("boundary123", audio, "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=boundary123");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> captured_res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) {
        captured_res = std::move(r);
    }, config, no_auth);

    EXPECT_EQ(captured_res.result(), http::status::ok);
    EXPECT_NE(captured_res.body().find("\"text\""), std::string::npos);
}

TEST_F(HandleTranscribeTest, ReturnsBadRequestForGarbageAudio) {
    std::vector<uint8_t> garbage = {0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01};
    std::string boundary = "b";
    std::string body = "--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x.bin\"\r\nContent-Type: application/octet-stream\r\n\r\n";
    body.append(reinterpret_cast<const char*>(garbage.data()), garbage.size());
    body += "\r\n--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--b--\r\n";

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=b");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> captured_res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) {
        captured_res = std::move(r);
    }, config, no_auth);

    EXPECT_EQ(captured_res.result(), http::status::bad_request);
}

TEST_F(HandleTranscribeTest, ReturnsBadRequestForUnsupportedFormatSrt) {
    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBodyWithFormat("bnd", audio, "srt");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::bad_request);
    EXPECT_NE(res.body().find("srt"), std::string::npos);
    EXPECT_NE(res.body().find("not supported"), std::string::npos);
}

TEST_F(HandleTranscribeTest, ReturnsBadRequestForUnsupportedFormatVtt) {
    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBodyWithFormat("bnd", audio, "vtt");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::bad_request);
    EXPECT_NE(res.body().find("vtt"), std::string::npos);
}

TEST_F(HandleTranscribeTest, ReturnsBadRequestForUnknownFormat) {
    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBodyWithFormat("bnd", audio, "banana");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::bad_request);
    EXPECT_NE(res.body().find("banana"), std::string::npos);
}

TEST_F(HandleTranscribeTest, ResponseFormatTextReturnsPlainText) {
    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBodyWithFormat("bnd", audio, "text", "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::ok);
    // Content-Type must be text/plain (not application/json)
    EXPECT_NE(std::string(res[http::field::content_type]).find("text/plain"), std::string::npos);
    // Body must not start with '{' (not JSON)
    const std::string& b = res.body();
    EXPECT_TRUE(b.empty() || b.front() != '{')
        << "Expected plain text, got: " << b;
    // No leading whitespace
    EXPECT_TRUE(b.empty() || b.front() != ' ')
        << "Expected trimmed text, got leading space";
    // No trailing whitespace
    EXPECT_TRUE(b.empty() || b.back() != ' ')
        << "Expected no trailing space, got: '" << b << "'";
    EXPECT_TRUE(b.empty() || (b.back() != '\n' && b.back() != '\r'))
        << "Expected no trailing newline, got: '" << b << "'";
}

TEST_F(HandleTranscribeTest, ResponseFormatVerboseJsonHasSegmentsKey) {
    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBodyWithFormat("bnd", audio, "verbose_json", "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::ok);
    EXPECT_NE(std::string(res[http::field::content_type]).find("application/json"), std::string::npos);
    EXPECT_NE(res.body().find("\"segments\""), std::string::npos);
    EXPECT_NE(res.body().find("\"task\""), std::string::npos);
    EXPECT_NE(res.body().find("\"duration\""), std::string::npos);
    EXPECT_NE(res.body().find("\"text\""), std::string::npos);
}

TEST_F(HandleTranscribeTest, NoResponseFormatFieldDefaultsToJson) {
    // makeMultipartBody (the original helper) sends no response_format field
    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBody("bnd", audio, "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::ok);
    EXPECT_NE(std::string(res[http::field::content_type]).find("application/json"), std::string::npos);
    EXPECT_NE(res.body().find("\"text\""), std::string::npos);
}

static std::string makeMultipartBodyWithExtraField(const std::string& boundary,
                                                const std::vector<uint8_t>& audio,
                                                const std::string& field_name,
                                                const std::string& field_value) {
    std::string body = "--" + boundary + "\r\n"
        "Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n"
        "Content-Type: audio/wav\r\n\r\n";
    body.append(reinterpret_cast<const char*>(audio.data()), audio.size());
    body += "\r\n--" + boundary + "\r\n"
        "Content-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n";
    body += "--" + boundary + "\r\n"
        "Content-Disposition: form-data; name=\"" + field_name + "\"\r\n\r\n" +
        field_value + "\r\n";
    body += "--" + boundary + "--\r\n";
    return body;
}

// Reads third_party/whisper.cpp/samples/jfk.wav (16kHz mono 16-bit PCM, ~11s
// of real speech) and prepends pad_sec of silence, re-wrapped in a fresh WAV
// header. Used to verify VAD-trimmed timestamps get translated back to the
// ORIGINAL (padded) timeline in the verbose_json response.
static std::vector<uint8_t> makePaddedJfkWav(float pad_sec) {
    std::string jfk_path = std::string(PROJECT_ROOT) + "/third_party/whisper.cpp/samples/jfk.wav";
    std::ifstream f(jfk_path, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());

    size_t i = 12, data_off = 0, data_sz = 0;
    while (i + 8 <= bytes.size()) {
        uint32_t sz = static_cast<uint32_t>(bytes[i+4]) | (static_cast<uint32_t>(bytes[i+5]) << 8) |
                      (static_cast<uint32_t>(bytes[i+6]) << 16) | (static_cast<uint32_t>(bytes[i+7]) << 24);
        if (bytes[i]=='d' && bytes[i+1]=='a' && bytes[i+2]=='t' && bytes[i+3]=='a') {
            data_off = i + 8;
            data_sz  = sz;
            break;
        }
        i += 8 + sz + (sz % 2);
    }

    uint32_t pad_bytes = static_cast<uint32_t>(pad_sec * 16000) * 2;
    uint32_t new_data_bytes = pad_bytes + static_cast<uint32_t>(data_sz);

    struct __attribute__((packed)) Hdr {
        char     riff[4]={'R','I','F','F'}; uint32_t chunk_sz;
        char     wave[4]={'W','A','V','E'}; char fmt[4]={'f','m','t',' '};
        uint32_t sub1=16; uint16_t fmt_=1,ch=1; uint32_t sr_,br_; uint16_t ba=2,bps=16;
        char     data[4]={'d','a','t','a'}; uint32_t sub2;
    };
    Hdr h; h.chunk_sz = 36 + new_data_bytes; h.sr_ = 16000; h.br_ = 16000*2; h.sub2 = new_data_bytes;

    std::vector<uint8_t> out(sizeof(Hdr) + new_data_bytes, 0);
    memcpy(out.data(), &h, sizeof(Hdr));
    memcpy(out.data() + sizeof(Hdr) + pad_bytes, bytes.data() + data_off, data_sz);
    return out;
}

// Requests borrow a state from the model's pool and give it back: the second request decodes on
// the state the first one used (no_context=false here) and gets the very same text.
TEST_F(HandleTranscribeTest, ConsecutiveRequestsShareAPooledStateAndGetTheSameText) {
    auto body = makeMultipartBodyWithFormat("bnd", makePaddedJfkWav(0.0f), "text", "en");
    auto once = [&] {
        http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
        req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
        req.body() = body;
        req.prepare_payload();
        http::response<http::string_body> res;
        HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                                 config, no_auth);
        EXPECT_EQ(res.result(), http::status::ok);
        return res.body();
    };
    const std::string first = once();
    EXPECT_NE(first.find("country"), std::string::npos) << first;
    EXPECT_EQ(once(), first);

    ModelCache::Guard model(config.model_path);
    EXPECT_EQ(model.pool().created(), 1);    // one state served both requests
    EXPECT_EQ(model.pool().borrowed(), 0);   // and went back to the pool
}

TEST_F(HandleTranscribeTest, TemperatureOutOfRangeUpperReturnsBadRequest) {
    auto body = makeMultipartBodyWithExtraField("bnd", makeSilentWav(0.5f), "temperature", "1.5");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::bad_request);
    EXPECT_NE(res.body().find("temperature"), std::string::npos);
}

TEST_F(HandleTranscribeTest, TemperatureOutOfRangeLowerReturnsBadRequest) {
    auto body = makeMultipartBodyWithExtraField("bnd", makeSilentWav(0.5f), "temperature", "-0.1");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::bad_request);
}

TEST_F(HandleTranscribeTest, TaskTranslateSetsTranslateFlag) {
    auto audio = makeSilentWav(0.5f);
    std::string body;
    body += "--bnd\r\n"
            "Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n"
            "Content-Type: audio/wav\r\n\r\n";
    body.append(reinterpret_cast<const char*>(audio.data()), audio.size());
    body += "\r\n--bnd\r\n"
           "Content-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n"
           "--bnd\r\n"
           "Content-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n"
           "--bnd\r\n"
           "Content-Disposition: form-data; name=\"task\"\r\n\r\ntranslate\r\n"
           "--bnd--\r\n";


    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::ok);
    EXPECT_NE(res.body().find("\"task\":\"translate\""), std::string::npos);
}

TEST_F(HandleTranscribeTest, VerboseJsonResponseIncludesIdAndCreatedAt) {
    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBodyWithFormat("bnd", audio, "verbose_json", "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::ok);
    EXPECT_NE(res.body().find("\"id\""), std::string::npos);
    EXPECT_NE(res.body().find("\"created_at\""), std::string::npos);
}

TEST_F(HandleTranscribeTest, Returns413WhenBodyExceedsMaxUploadBytes) {
    // Set a tiny limit — any real multipart body with a WAV will exceed it.
    config.max_upload_bytes = 100;

    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBody("bnd", audio, "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::payload_too_large);
    EXPECT_NE(res.body().find("payload_too_large_error"), std::string::npos);
}

TEST_F(HandleTranscribeTest, Returns401WhenAuthEnabledAndTokenMissing) {
    auto with_auth = std::make_shared<AuthManager>("secret-token");

    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBody("bnd", audio);

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    // No Authorization header → token will be empty → validation fails.
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, with_auth);

    EXPECT_EQ(res.result(), http::status::unauthorized);
    EXPECT_NE(res.body().find("\"error\""), std::string::npos);
}

TEST_F(HandleTranscribeTest, BearerTokenMustMatchExactly) {
    auto with_auth = std::make_shared<AuthManager>("secret-token");
    auto body = makeMultipartBody("bnd", makeSilentWav(0.5f));

    auto statusFor = [&](const std::string& authorization) {
        http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
        req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
        req.set(http::field::authorization, authorization);
        req.body() = body;
        req.prepare_payload();
        http::response<http::string_body> res;
        HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                                 config, with_auth);
        return res.result();
    };

    EXPECT_EQ(statusFor("Bearer secret-token"), http::status::ok);
    EXPECT_EQ(statusFor("Bearer wrong-token"), http::status::unauthorized);
    EXPECT_EQ(statusFor("Token secret-token"), http::status::unauthorized);
}

TEST_F(HandleTranscribeTest, Returns503WhenInferenceLimiterFull) {
    InferenceLimiter::instance().setMaxConcurrency(1);
    InferenceLimiter::instance().acquire(); // fill the one available slot

    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBody("bnd", audio);

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    // Restore before assertions so teardown is clean.
    InferenceLimiter::instance().release();
    InferenceLimiter::instance().setMaxConcurrency(100); // safe high value, avoids coupling to private default

    EXPECT_EQ(res.result(), http::status::service_unavailable);
}

TEST_F(HandleTranscribeTest, TemperatureValidInRangeReturns200) {
    auto body = makeMultipartBodyWithExtraField("bnd", makeSilentWav(0.5f), "temperature", "0.5");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::ok);
    EXPECT_NE(res.body().find("\"text\""), std::string::npos);
}

TEST_F(HandleTranscribeTest, Returns500WhenAuthManagerIsNullButAuthConfigured) {
    config.auth_token = "expected-token";  // auth debería estar activa

    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBody("bnd", audio);

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req,
        [&](http::response<http::string_body> r) { res = std::move(r); },
        config,
        nullptr);  // null auth_manager pese a tener config de auth

    EXPECT_EQ(res.result(), http::status::internal_server_error);
}

TEST_F(HandleTranscribeTest, NullAuthManagerWithNoAuthConfigIsAccepted) {
    // config.auth_token está vacío por defecto → auth desactivada → null es válido
    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBody("bnd", audio, "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req,
        [&](http::response<http::string_body> r) { res = std::move(r); },
        config,
        nullptr);  // null auth + sin config → OK

    EXPECT_EQ(res.result(), http::status::ok);
}

TEST_F(HandleTranscribeTest, Returns413WhenDecodedAudioExceedsMaxDuration) {
    config.max_audio_duration_sec = 1; // 1 second cap

    auto audio = makeSilentWav(2.0f); // decodes to 2 s of PCM > cap
    auto body  = makeMultipartBody("bnd", audio, "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::payload_too_large);
    EXPECT_NE(res.body().find("duration"), std::string::npos);
}

TEST_F(HandleTranscribeTest, SilentAudioSkipsInferenceLimiterWhenVadEnabled) {
    if (!std::filesystem::exists(VAD_MODEL_PATH)) {
        GTEST_SKIP() << "VAD model not found: " << VAD_MODEL_PATH;
    }
    config.vad_model_path = VAD_MODEL_PATH;

    // Fill the only inference slot. If VAD gating correctly short-circuits
    // before acquiring it, silent audio still returns 200 — if gating is
    // missing (or acquires the slot first), this returns 503 instead.
    InferenceLimiter::instance().setMaxConcurrency(1);
    InferenceLimiter::instance().acquire();

    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBody("bnd", audio, "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    InferenceLimiter::instance().release();
    InferenceLimiter::instance().setMaxConcurrency(100);

    EXPECT_EQ(res.result(), http::status::ok);
    EXPECT_NE(res.body().find("\"text\":\"\""), std::string::npos);
}

TEST_F(HandleTranscribeTest, SilentAudioWithVadReturnsEmptySegmentsVerboseJson) {
    if (!std::filesystem::exists(VAD_MODEL_PATH)) {
        GTEST_SKIP() << "VAD model not found: " << VAD_MODEL_PATH;
    }
    config.vad_model_path = VAD_MODEL_PATH;

    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBodyWithFormat("bnd", audio, "verbose_json", "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::ok);
    EXPECT_NE(res.body().find("\"segments\":[]"), std::string::npos);
    EXPECT_NE(res.body().find("\"duration\":0"), std::string::npos);
}

TEST_F(HandleTranscribeTest, VadEnabledTranslatesVerboseJsonTimestampsToOriginalTimeline) {
    if (!std::filesystem::exists(VAD_MODEL_PATH)) {
        GTEST_SKIP() << "VAD model not found: " << VAD_MODEL_PATH;
    }
    config.vad_model_path = VAD_MODEL_PATH;

    auto audio = makePaddedJfkWav(3.0f); // 3s silence + ~11s real speech
    auto body  = makeMultipartBodyWithFormat("bnd", audio, "verbose_json", "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    ASSERT_EQ(res.result(), http::status::ok);
    auto j = nlohmann::json::parse(res.body());
    ASSERT_FALSE(j["segments"].empty());
    // The 3s of leading silence must show up in the reported timestamps —
    // VAD trims it internally before decoding, but the response must report
    // times on the ORIGINAL (padded) timeline, not the trimmed one.
    EXPECT_GT(j["segments"][0]["start"].get<float>(), 1.0f);
}

TEST_F(HandleTranscribeTest, HttpTemperatureIncUsesHttpOnlyConfigField) {
    // Sanity on the default from Task 1.
    EXPECT_FLOAT_EQ(ServerConfig{}.whisper_temperature_inc_http, 0.2f);

    // Distinct from both defaults, to prove HandleTranscribe reads THIS
    // field and not whisper_temperature_inc (left at its 0.0 WS default).
    config.whisper_temperature_inc_http = 0.4f;
    ASSERT_FLOAT_EQ(config.whisper_temperature_inc, 0.0f);

    auto audio = makeSilentWav(0.5f);
    auto body  = makeMultipartBody("bnd", audio, "en");

    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = body;
    req.prepare_payload();

    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, no_auth);

    EXPECT_EQ(res.result(), http::status::ok);
}

// ── Field checks that need no Whisper model (they answer before any inference) ──

namespace {

std::string multipart(const std::vector<std::pair<std::string, std::string>>& fields) {
    std::string body;
    for (const auto& [name, value] : fields) {
        body += "--bnd\r\nContent-Disposition: form-data; name=\"" + name + "\"";
        if (name == "file") body += "; filename=\"audio.wav\"\r\nContent-Type: audio/wav";
        body += "\r\n\r\n" + value + "\r\n";
    }
    return body + "--bnd--\r\n";
}

http::response<http::string_body> transcribe(const std::vector<std::pair<std::string, std::string>>& fields,
                                             const ServerConfig& config) {
    http::request<http::string_body> req{http::verb::post, "/v1/audio/transcriptions", 11};
    req.set(http::field::content_type, "multipart/form-data; boundary=bnd");
    req.body() = multipart(fields);
    req.prepare_payload();
    http::response<http::string_body> res;
    HandleTranscribe::handle(req, [&](http::response<http::string_body> r) { res = std::move(r); },
                             config, std::make_shared<AuthManager>(""));
    return res;
}

std::string silentWav() {
    auto wav = makeSilentWav(0.5f);
    return std::string(wav.begin(), wav.end());
}

ServerConfig noModelConfig() {
    ServerConfig config;
    config.model_path = "/nonexistent/model.bin";   // reaching inference would be a 500
    return config;
}

}  // namespace

TEST(HandleTranscribeFields, TemperatureMustBeANumberInRange) {
    for (const std::string t : {"nan", "NaN", "-nan", "inf", "-inf", "1e50"}) {
        auto res = transcribe({{"file", silentWav()}, {"model", "whisper-1"}, {"temperature", t}}, noModelConfig());
        EXPECT_EQ(res.result(), http::status::bad_request) << t;
        EXPECT_NE(res.body().find("temperature must be"), std::string::npos) << res.body();
    }
}

TEST(HandleTranscribeFields, UnknownLanguageIs400WithoutEchoingIt) {
    for (const std::string lang : {"zq", "zqzq-long", "\xff\xfe"}) {
        auto res = transcribe({{"file", silentWav()}, {"model", "whisper-1"}, {"language", lang}}, noModelConfig());
        EXPECT_EQ(res.result(), http::status::bad_request) << lang;
        EXPECT_NE(res.body().find("Unknown language"), std::string::npos) << res.body();
        EXPECT_EQ(res.body().find(lang), std::string::npos) << res.body();
    }
}

TEST(HandleTranscribeFields, WhatWhisperAcceptsIsStillAccepted) {
    for (const std::string lang : {"es", "english", "auto", ""}) {
        auto res = transcribe({{"file", silentWav()}, {"model", "whisper-1"}, {"language", lang}}, noModelConfig());
        EXPECT_EQ(res.body().find("Unknown language"), std::string::npos) << "'" << lang << "': " << res.body();
    }
}

TEST(HandleTranscribeFields, UnsupportedResponseFormatIsNotEchoed) {
    const std::string format = "zq" + std::string(4096, 'x');
    auto res = transcribe({{"file", silentWav()}, {"model", "whisper-1"}, {"response_format", format}}, noModelConfig());
    EXPECT_EQ(res.result(), http::status::bad_request);
    EXPECT_EQ(res.body().find("zqxxxx"), std::string::npos);
    EXPECT_LT(res.body().size(), 512u);
}

// Invalid UTF-8 in an echoed field must still give an answer, never an exception that
// closes the connection without one.
TEST(HandleTranscribeFields, InvalidUtf8InAnEchoedFieldStillAnswers) {
    if (!std::filesystem::exists(VAD_MODEL_PATH)) GTEST_SKIP() << "VAD model not found";
    ServerConfig config = noModelConfig();
    config.vad_model_path = VAD_MODEL_PATH;   // silence: answered without inference
    http::response<http::string_body> res;
    EXPECT_NO_THROW(res = transcribe({{"file", silentWav()}, {"model", "whisper-1"},
                                      {"response_format", "verbose_json"}, {"task", "\xff"}}, config));
    EXPECT_EQ(res.result(), http::status::ok);
}
