cmake_minimum_required(VERSION 3.16)

add_executable(unit_tests
    unit/test_hallucination_guard.cpp
    unit/test_audio_pipeline.cpp
    unit/test_inference_limiter.cpp
    unit/test_state_pool.cpp
    unit/test_inference_stats.cpp
    unit/test_connection_limiter.cpp
    unit/test_session_tracker.cpp
    unit/test_model_cache.cpp
    unit/test_vad_gate.cpp
    unit/test_speech_segmenter.cpp
    unit/test_transcription_pipeline.cpp
    unit/test_streaming_session.cpp
    unit/test_audio_decoder.cpp
    unit/test_multipart_parser.cpp
    unit/test_http_router.cpp
    unit/test_handle_transcribe.cpp
    unit/test_socket_util.cpp
    unit/test_handshake_watchdog.cpp
    unit/test_text_rules.cpp
    unit/test_text_pipeline.cpp
    unit/test_text_refiner.cpp
    unit/test_punctuation_client.cpp
    unit/test_uncertain.cpp
    unit/test_candidates.cpp
    unit/test_whisper_log.cpp
    unit/test_session_handler.cpp
    unit/test_handle_stream.cpp
    unit/test_auth_manager.cpp
    unit/test_usage_store.cpp
    unit/test_handle_usage_data.cpp
    # Fuentes del servidor que no tienen dependencias de Boost/OpenSSL
    ${CMAKE_SOURCE_DIR}/src/audio/AudioDecoder.cpp
    ${CMAKE_SOURCE_DIR}/src/server/ConnectionLimiter.cpp
    ${CMAKE_SOURCE_DIR}/src/server/ConnectionGuard.cpp
    ${CMAKE_SOURCE_DIR}/src/server/AuthManager.cpp
    ${CMAKE_SOURCE_DIR}/src/data/UsageStore.cpp
    ${CMAKE_SOURCE_DIR}/src/server/MultipartParser.cpp
    ${CMAKE_SOURCE_DIR}/src/server/HttpRouter.cpp
    ${CMAKE_SOURCE_DIR}/src/server/Routes.cpp
    ${CMAKE_SOURCE_DIR}/src/server/handlers/HandleHealth.cpp
    ${CMAKE_SOURCE_DIR}/src/server/handlers/HandleReady.cpp
    ${CMAKE_SOURCE_DIR}/src/server/handlers/HandleMetrics.cpp
    ${CMAKE_SOURCE_DIR}/src/server/SessionHandler.cpp
    ${CMAKE_SOURCE_DIR}/src/server/handlers/HandleTranscribe.cpp
)

find_package(Boost REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBAV REQUIRED libavformat libavcodec libavutil libswresample)

# nlohmann_json: fetched by BUILD_SERVER when ON; fetch here when OFF
if(NOT TARGET nlohmann_json::nlohmann_json)
    include(FetchContent)
    FetchContent_Declare(json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG v3.11.3
    )
    FetchContent_MakeAvailable(json)
endif()

target_link_libraries(unit_tests
    streaming_whisper
    GTest::gtest_main
    Boost::boost
    nlohmann_json::nlohmann_json
    OpenSSL::SSL
    OpenSSL::Crypto
    pthread
    ${LIBAV_LIBRARIES}
)

target_include_directories(unit_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${LIBAV_INCLUDE_DIRS}
)

target_compile_definitions(unit_tests PRIVATE
    PROJECT_ROOT="${CMAKE_SOURCE_DIR}"
)

include(GoogleTest)
gtest_discover_tests(unit_tests)
