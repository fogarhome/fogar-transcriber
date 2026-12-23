# Changelog

## [5.6.1](https://github.com/fogarhome/fogar-transcriber/compare/v5.6.0...v5.6.1) (2026-12-23)

### Bug Fixes

* **server:** stop losing audio in long dictation without pauses ([#146](https://github.com/fogarhome/fogar-transcriber/issues/146)) ([cc71f32](https://github.com/fogarhome/fogar-transcriber/commit/cc71f3200caee687aebb54df0e6f2c77b1c84971))

## [5.6.0](https://github.com/fogarhome/fogar-transcriber/compare/v5.5.1...v5.6.0) (2026-12-22)

### Features

* **text:** punctuate long dictation that came out almost bare ([#143](https://github.com/fogarhome/fogar-transcriber/issues/143)) ([f747926](https://github.com/fogarhome/fogar-transcriber/commit/f747926b656892a18de018c0d927edb52b3791cc))

## [5.5.1](https://github.com/fogarhome/fogar-transcriber/compare/v5.5.0...v5.5.1) (2026-12-22)

### Bug Fixes

* **pipeline:** stop dropping long chunks of fast speech ([#142](https://github.com/fogarhome/fogar-transcriber/issues/142)) ([f1ebe70](https://github.com/fogarhome/fogar-transcriber/commit/f1ebe70ed345427c0ae29fe63c614487fce04ee7))

## [5.5.0](https://github.com/fogarhome/fogar-transcriber/compare/v5.4.0...v5.5.0) (2026-12-18)

### Features

* **data:** consent-only usage data store with export and erase (X5, transcriber side) ([#141](https://github.com/fogarhome/fogar-transcriber/issues/141)) ([52a3f91](https://github.com/fogarhome/fogar-transcriber/commit/52a3f913df00d40f6f4a5bd5c5c296f6140aae87))

## [5.4.0](https://github.com/fogarhome/fogar-transcriber/compare/v5.3.0...v5.4.0) (2026-12-18)

### Features

* **text:** mark doubtful words in the final (X4, layer 5) ([#140](https://github.com/fogarhome/fogar-transcriber/issues/140)) ([3d0c635](https://github.com/fogarhome/fogar-transcriber/commit/3d0c63513c64d6a9a520bf73338b09855c39b98c))

## [5.3.0](https://github.com/fogarhome/fogar-transcriber/compare/v5.2.0...v5.3.0) (2026-12-18)

### Features

* **text:** deterministic Spanish text pipeline for the final (X1-X3) ([#139](https://github.com/fogarhome/fogar-transcriber/issues/139)) ([c5cf16e](https://github.com/fogarhome/fogar-transcriber/commit/c5cf16ef343ab7a532f29e6abacea3701533429e))

## [5.2.0](https://github.com/fogarhome/fogar-transcriber/compare/v5.1.4...v5.2.0) (2026-12-15)

### Features

* per-session vocabulary and replacements in start ([339d048](https://github.com/fogarhome/fogar-transcriber/commit/339d0480eac96dff11f5f832e5ff57f4f03def3b))
* per-session vocabulary and replacements in start ([#132](https://github.com/fogarhome/fogar-transcriber/issues/132)) ([dd9f248](https://github.com/fogarhome/fogar-transcriber/commit/dd9f24806c47191b942a4fa3641b01ecfb71be6a))
* per-user vocabulary and replacements, and a candidates endpoint ([#134](https://github.com/fogarhome/fogar-transcriber/issues/134)) ([9d427fb](https://github.com/fogarhome/fogar-transcriber/commit/9d427fba01ce25ea8f5c08bb210c90927cde3dc1)), references [#132](https://github.com/fogarhome/fogar-transcriber/issues/132) [#133](https://github.com/fogarhome/fogar-transcriber/issues/133)
* POST /v1/vocabulary/candidates infers vocabulary from corrections ([8eebe08](https://github.com/fogarhome/fogar-transcriber/commit/8eebe08a8af26a0d59cd0446f8a8eedcc5622507))
* POST /v1/vocabulary/candidates infers vocabulary from corrections ([#133](https://github.com/fogarhome/fogar-transcriber/issues/133)) ([c0bc0c4](https://github.com/fogarhome/fogar-transcriber/commit/c0bc0c4c7aefb5928394c74a085c940e10baacac))

### Bug Fixes

* candidates never learn rules from phrases or reverts (review) ([ad6b93c](https://github.com/fogarhome/fogar-transcriber/commit/ad6b93c7e07e156ddb711f9fef951ab45f8b09ee))
* keep the vocabulary inside Whisper's prompt window (review) ([bf1eda5](https://github.com/fogarhome/fogar-transcriber/commit/bf1eda549959731288a691b21c39c5d063e12ec8))

## [5.1.4](https://github.com/fogarhome/fogar-transcriber/compare/v5.1.3...v5.1.4) (2026-12-15)

### Bug Fixes

* keep the 20 s forced cut when partials are on ([9c92438](https://github.com/fogarhome/fogar-transcriber/commit/9c92438261d1d7c2bf556a6888b6d91750b2c5ba))
* keep the 20 s forced cut when partials are on ([#115](https://github.com/fogarhome/fogar-transcriber/issues/115)) ([0e9ff5a](https://github.com/fogarhome/fogar-transcriber/commit/0e9ff5af0c1b072108a415a9ffb0e0a3e29ae575))
* keep the 20 s forced cut when partials are on ([#123](https://github.com/fogarhome/fogar-transcriber/issues/123)) ([de4bc40](https://github.com/fogarhome/fogar-transcriber/commit/de4bc40b7d22dac1998f5cb9fb5e63fea37e58fc))

## [5.1.3](https://github.com/fogarhome/fogar-transcriber/compare/v5.1.2...v5.1.3) (2026-12-15)

### Bug Fixes

* no std::terminate and no timing dependence around the rate limit (tests) ([#121](https://github.com/fogarhome/fogar-transcriber/issues/121)) ([553a906](https://github.com/fogarhome/fogar-transcriber/commit/553a9061898af068c7dc2247d4f8a7b50ca48be2))

## [5.1.2](https://github.com/fogarhome/fogar-transcriber/compare/v5.1.1...v5.1.2) (2026-12-14)

### Bug Fixes

* log which device the model loaded on ([61dd762](https://github.com/fogarhome/fogar-transcriber/commit/61dd762a3df960f2b40dddcba80287187d6233a1)), references [#116](https://github.com/fogarhome/fogar-transcriber/issues/116)
* print only warnings and errors from whisper.cpp and ggml ([df1c703](https://github.com/fogarhome/fogar-transcriber/commit/df1c703c4580fd1dee537e6adda63876b97aa9ca)), references [#116](https://github.com/fogarhome/fogar-transcriber/issues/116)
* print only warnings and errors from whisper.cpp/ggml and rotate container logs ([#117](https://github.com/fogarhome/fogar-transcriber/issues/117)) ([eebbaa1](https://github.com/fogarhome/fogar-transcriber/commit/eebbaa18a1fd693512a81793acca91f52df92c48)), closes [#116](https://github.com/fogarhome/fogar-transcriber/issues/116)
* quiet whisper.cpp/ggml logs and rotate Docker logs ([#118](https://github.com/fogarhome/fogar-transcriber/issues/118)) ([9eb5a67](https://github.com/fogarhome/fogar-transcriber/commit/9eb5a679146deac166194c6cb9fa2c8ccd1a1e8f)), closes [#116](https://github.com/fogarhome/fogar-transcriber/issues/116) [#117](https://github.com/fogarhome/fogar-transcriber/issues/117), references [#117](https://github.com/fogarhome/fogar-transcriber/issues/117)

## [5.1.1](https://github.com/fogarhome/fogar-transcriber/compare/v5.1.0...v5.1.1) (2026-12-14)

### Bug Fixes

* do not free the cached model at process exit ([067d594](https://github.com/fogarhome/fogar-transcriber/commit/067d594c2a128dd97c5fdf29f2b584539c6c70d3))
* exit cleanly on shutdown instead of SIGSEGV after a session ([#114](https://github.com/fogarhome/fogar-transcriber/issues/114)) ([d1f5144](https://github.com/fogarhome/fogar-transcriber/commit/d1f514433cdd28e00c7aa41eda2e39abb49ea4cb)), closes [#113](https://github.com/fogarhome/fogar-transcriber/issues/113) [#112](https://github.com/fogarhome/fogar-transcriber/issues/112)
* force-exit with _Exit when the shutdown timeout fires ([812fb02](https://github.com/fogarhome/fogar-transcriber/commit/812fb02a1b91639240d166150ccad07014401b80))
* no SIGSEGV on shutdown after a session (CUDA freed during static destruction) ([#112](https://github.com/fogarhome/fogar-transcriber/issues/112)) ([b6dc0fb](https://github.com/fogarhome/fogar-transcriber/commit/b6dc0fb60feaeb0c9c2d93bdea9396f094d02329))

## [5.1.0](https://github.com/fogarhome/fogar-transcriber/compare/v5.0.0...v5.1.0) (2026-12-13)

### Features

* POST /v1/audio/stream, a streaming upload on the same pipeline ([#109](https://github.com/fogarhome/fogar-transcriber/issues/109)) ([b3a7d86](https://github.com/fogarhome/fogar-transcriber/commit/b3a7d86dac9c1f54ecfed54cc2836d394349f38f))

## [5.0.0](https://github.com/fogarhome/fogar-transcriber/compare/v4.0.0...v5.0.0) (2026-12-13)

### ⚠ BREAKING CHANGES

* limits per credential and a global decode queue ([#108](https://github.com/fogarhome/fogar-transcriber/issues/108))

### Features

* limits per credential and a global decode queue ([#108](https://github.com/fogarhome/fogar-transcriber/issues/108)) ([86b7505](https://github.com/fogarhome/fogar-transcriber/commit/86b7505e80b9c281b6f4eaae28db99632593414b))

## [4.0.0](https://github.com/fogarhome/fogar-transcriber/compare/v3.2.0...v4.0.0) (2026-12-11)

### ⚠ BREAKING CHANGES

* WebSocket protocol 2 on the one transcription pipeline ([#107](https://github.com/fogarhome/fogar-transcriber/issues/107))

### Features

* WebSocket protocol 2 on the one transcription pipeline ([#107](https://github.com/fogarhome/fogar-transcriber/issues/107)) ([efe2435](https://github.com/fogarhome/fogar-transcriber/commit/efe2435d1594b33822bb82f777ddcfcc0ac345ec))

## [3.2.0](https://github.com/fogarhome/fogar-transcriber/compare/v3.1.1...v3.2.0) (2026-12-11)

### Features

* **whisper:** streaming speech segmenter on Silero VAD ([#105](https://github.com/fogarhome/fogar-transcriber/issues/105)) [skip ci] ([c2d89f0](https://github.com/fogarhome/fogar-transcriber/commit/c2d89f0f89d27d9a5ab70c76ad0c0cc9e14173e2))
* **whisper:** transcription pipeline that decodes each chunk once ([#106](https://github.com/fogarhome/fogar-transcriber/issues/106)) ([866670f](https://github.com/fogarhome/fogar-transcriber/commit/866670f6f45bd99ebdc3b5065a785296cce87aca))

## [3.1.1](https://github.com/fogarhome/fogar-transcriber/compare/v3.1.0...v3.1.1) (2026-12-10)

### Bug Fixes

* **docker:** add Routes.cpp to the dependency-cache stub list ([#104](https://github.com/fogarhome/fogar-transcriber/issues/104)) ([f078e4c](https://github.com/fogarhome/fogar-transcriber/commit/f078e4cc1ed5875dcfba1b4d045a9b2d11086ec8))

## [3.1.0](https://github.com/fogarhome/fogar-transcriber/compare/v3.0.0...v3.1.0) (2026-12-10)

### Features

* benchmark for latency, WER and inference cost ([#101](https://github.com/fogarhome/fogar-transcriber/issues/101)) ([e504e1a](https://github.com/fogarhome/fogar-transcriber/commit/e504e1a839856e4a9e034e9f13f63b460b6fcee6))

## [3.0.0](https://github.com/fogarhome/fogar-transcriber/compare/v2.0.0...v3.0.0) (2026-12-10)

### ⚠ BREAKING CHANGES

* secure defaults (loopback bind, token rules, opt-in HTTP API, WS limits) ([#100](https://github.com/fogarhome/fogar-transcriber/issues/100))

### Features

* secure defaults (loopback bind, token rules, opt-in HTTP API, WS limits) ([#100](https://github.com/fogarhome/fogar-transcriber/issues/100)) ([c70dd74](https://github.com/fogarhome/fogar-transcriber/commit/c70dd749cc865b82fc2648219df06d67fb160496))

# [2.0.0](https://github.com/fogarhome/fogar-transcriber/compare/v1.4.2...v2.0.0) (2026-12-09)

* refactor!: remove the legacy jota-db external auth API ([#94](https://github.com/fogarhome/fogar-transcriber/issues/94)) [skip ci] ([c48c1fe](https://github.com/fogarhome/fogar-transcriber/commit/c48c1feda162720fae98a82cda91b872f6e8636e))
* refactor!: rename the binary and project to fogar-transcriber ([#97](https://github.com/fogarhome/fogar-transcriber/issues/97)) [skip ci] ([d85e26d](https://github.com/fogarhome/fogar-transcriber/commit/d85e26dc11c2a8b900bc6b85ff495cad3fc8aedd))

### Bug Fixes

* keep tokens and transcripts out of the logs ([#95](https://github.com/fogarhome/fogar-transcriber/issues/95)) [skip ci] ([8b39858](https://github.com/fogarhome/fogar-transcriber/commit/8b39858713dd42a02049a4d9367cfddab84ca94f))

### BREAKING CHANGES

* the executable is now fogar-transcriber (the Docker image
  and container keep the jota-transcriber name for now).
* the external auth API is gone. --auth-api-url,
  --auth-api-secret, --auth-api-timeout and --auth-cache-ttl are rejected as
  unknown arguments, and any AUTH_API_* variable in the environment or .env
  stops the server at startup. Use AUTH_TOKEN instead.

## [1.4.2](https://github.com/Jota-project/jota-transcriber/compare/v1.4.1...v1.4.2) (2026-07-17)


### Bug Fixes

* audio duration cap, VAD gating and temperature fallback for /v1/audio/transcriptions ([#84](https://github.com/Jota-project/jota-transcriber/issues/84)) ([5d88c22](https://github.com/Jota-project/jota-transcriber/commit/5d88c2206fd43b539c9753aee10c82fad68b7538)), closes [#52](https://github.com/Jota-project/jota-transcriber/issues/52)

## [1.4.1](https://github.com/Jota-project/jota-transcriber/compare/v1.4.0...v1.4.1) (2026-07-16)


### Bug Fixes

* HandshakeWatchdog kills long-running HTTP requests, not just idle handshakes ([#83](https://github.com/Jota-project/jota-transcriber/issues/83)) ([38adc8e](https://github.com/Jota-project/jota-transcriber/commit/38adc8e22ac167ef078609e494eb24a25232c511)), closes [#81](https://github.com/Jota-project/jota-transcriber/issues/81)

# [1.4.0](https://github.com/Jota-project/jota-transcriber/compare/v1.3.4...v1.4.0) (2026-07-16)


### Features

* WebSocket backpressure — flow_control pause/resume + dropped_chunks warning ([#82](https://github.com/Jota-project/jota-transcriber/issues/82)) ([b462b73](https://github.com/Jota-project/jota-transcriber/commit/b462b7373bc95bea5e05dce400094e1455bda167)), closes [hi#water](https://github.com/hi/issues/water) [hi#water](https://github.com/hi/issues/water) [hi#water](https://github.com/hi/issues/water) [hi#water](https://github.com/hi/issues/water) [hi#water](https://github.com/hi/issues/water)

## [1.3.4](https://github.com/Jota-project/jota-transcriber/compare/v1.3.3...v1.3.4) (2026-07-15)


### Bug Fixes

* restore binary name in docker-compose command override ([#80](https://github.com/Jota-project/jota-transcriber/issues/80)) ([f3e2095](https://github.com/Jota-project/jota-transcriber/commit/f3e20956bbc1cb65552b7b81f694135cfb690209))

## [1.3.3](https://github.com/Jota-project/jota-transcriber/compare/v1.3.2...v1.3.3) (2026-07-15)


### Bug Fixes

* Docker build stub list drift + deploy config/docs audit ([#79](https://github.com/Jota-project/jota-transcriber/issues/79)) ([07e985d](https://github.com/Jota-project/jota-transcriber/commit/07e985daba0c8dca78e2a67e87587eaf6e33181f))

## [1.3.2](https://github.com/Jota-project/jota-transcriber/compare/v1.3.1...v1.3.2) (2026-07-15)


### Bug Fixes

* silenciar warnings deprecated de libavcodec en path legacy de AudioDecoder ([#78](https://github.com/Jota-project/jota-transcriber/issues/78)) ([3b20971](https://github.com/Jota-project/jota-transcriber/commit/3b20971782ec9249c82c7590f06301142c95ae90)), closes [#pragma](https://github.com/Jota-project/jota-transcriber/issues/pragma) [#pragma](https://github.com/Jota-project/jota-transcriber/issues/pragma) [#pragma](https://github.com/Jota-project/jota-transcriber/issues/pragma) [#pragma](https://github.com/Jota-project/jota-transcriber/issues/pragma) [#pragma](https://github.com/Jota-project/jota-transcriber/issues/pragma) [#pragma](https://github.com/Jota-project/jota-transcriber/issues/pragma)

## [1.3.1](https://github.com/Jota-project/jota-transcriber/compare/v1.3.0...v1.3.1) (2026-07-15)


### Bug Fixes

* sessions colgadas y límite por IP ([#68](https://github.com/Jota-project/jota-transcriber/issues/68) [#69](https://github.com/Jota-project/jota-transcriber/issues/69)) ([#70](https://github.com/Jota-project/jota-transcriber/issues/70)) ([62f2352](https://github.com/Jota-project/jota-transcriber/commit/62f23525a570f43916bb9441923a8e8cfd62ce02))

# [1.3.0](https://github.com/Jota-project/jota-transcriber/compare/v1.2.0...v1.3.0) (2026-07-15)


### Features

* **vad:** silence gating real con Silero VAD (whisper.cpp) — Hilo C de [#64](https://github.com/Jota-project/jota-transcriber/issues/64) ([#71](https://github.com/Jota-project/jota-transcriber/issues/71)) ([27e392e](https://github.com/Jota-project/jota-transcriber/commit/27e392e01bde0a8e3c3c4d58069f39c12f8f797d))

# [1.2.0](https://github.com/Jota-project/jota-transcriber/compare/v1.1.7...v1.2.0) (2026-07-09)


### Bug Fixes

* bound handleEnd() final decode wait and surface capacity fallback to client ([fe43a83](https://github.com/Jota-project/jota-transcriber/commit/fe43a8329a3519537029ba2d0375d0fda37a8102))


### Features

* add bounded-wait try_acquire_for to InferenceLimiter ([a80da50](https://github.com/Jota-project/jota-transcriber/commit/a80da50299ddb683b900330b18cfb8e2ce9e8f27))
* emit per-session type:status on GPU saturation transitions ([3d699cd](https://github.com/Jota-project/jota-transcriber/commit/3d699cd10d40511bb77b548f0d8f4ff983bf21ea))
* make flushLoop re-inference cadence configurable (flush_min_new_audio_ms) ([2a01cf8](https://github.com/Jota-project/jota-transcriber/commit/2a01cf8386762009f67948c768ef6b0e489ba3b6))

## [1.1.7](https://github.com/Jota-project/jota-transcriber/compare/v1.1.6...v1.1.7) (2026-07-09)


### Bug Fixes

* downgrade CUDA 12.8 → 12.2 for GTX 1060 (Pascal) GPU compatibility ([#63](https://github.com/Jota-project/jota-transcriber/issues/63)) ([d0b63bd](https://github.com/Jota-project/jota-transcriber/commit/d0b63bd53a7d33b6c1e4a2cb26315eb6621a617e))
* downgrade CUDA toolkit from 12.8 to 12.2 for Pascal GPU compatibility ([339b4ce](https://github.com/Jota-project/jota-transcriber/commit/339b4ce479b3a24248af73fd8374765aa2c74a55))

## [1.1.6](https://github.com/Jota-project/jota-transcriber/compare/v1.1.5...v1.1.6) (2026-05-12)


### Bug Fixes

* minor quality — MultipartParser case-insensitive headers, thread_local mt19937 ([#54](https://github.com/Jota-project/jota-transcriber/issues/54)) ([d2d8713](https://github.com/Jota-project/jota-transcriber/commit/d2d8713bf734f6d0357268ecc8b194dbfad3649f)), closes [#46](https://github.com/Jota-project/jota-transcriber/issues/46)

## [1.1.5](https://github.com/Jota-project/jota-transcriber/compare/v1.1.4...v1.1.5) (2026-05-12)


### Bug Fixes

* release buffer_mutex_ during whisper inference (snapshot-based transcribeSlidingWindow) ([#53](https://github.com/Jota-project/jota-transcriber/issues/53)) ([a91cc79](https://github.com/Jota-project/jota-transcriber/commit/a91cc7933b9896292884225dbfd18cb70d8b282c)), closes [#45](https://github.com/Jota-project/jota-transcriber/issues/45)

## [1.1.4](https://github.com/Jota-project/jota-transcriber/compare/v1.1.3...v1.1.4) (2026-05-12)


### Bug Fixes

* InferenceLimiter::TryGuard — eliminate TOCTOU and exception slot leak ([#50](https://github.com/Jota-project/jota-transcriber/issues/50)) ([9f73bfa](https://github.com/Jota-project/jota-transcriber/commit/9f73bfa6323f41fe4bf3c6da4ad931a0a69c8e6f)), closes [#44](https://github.com/Jota-project/jota-transcriber/issues/44)

## [1.1.3](https://github.com/Jota-project/jota-transcriber/compare/v1.1.2...v1.1.3) (2026-05-11)


### Bug Fixes

* ModelCache stability — RAII guard, cancelable timer, destructor safety ([#49](https://github.com/Jota-project/jota-transcriber/issues/49)) ([8059038](https://github.com/Jota-project/jota-transcriber/commit/8059038438614c19f55ba0151fee34fd4e846b8b)), closes [#43](https://github.com/Jota-project/jota-transcriber/issues/43)

## [1.1.2](https://github.com/Jota-project/jota-transcriber/compare/v1.1.1...v1.1.2) (2026-05-10)


### Bug Fixes

* AudioDecoder robustness — null checks, EAGAIN, swr_init, ch_layout version ([#48](https://github.com/Jota-project/jota-transcriber/issues/48)) ([7e0702b](https://github.com/Jota-project/jota-transcriber/commit/7e0702b4fb0fde062b43acaaa261fd239ece1b9d))

## [1.1.1](https://github.com/Jota-project/jota-transcriber/compare/v1.1.0...v1.1.1) (2026-05-10)


### Bug Fixes

* server quick wins — model arg, auth nullptr, verbose_json thread-safety, text/plain trim ([#47](https://github.com/Jota-project/jota-transcriber/issues/47)) ([4ffe3ec](https://github.com/Jota-project/jota-transcriber/commit/4ffe3ecec6e148b5222fd3e083c2025b12c95d8d)), closes [#41](https://github.com/Jota-project/jota-transcriber/issues/41)

# [1.1.0](https://github.com/Jota-project/jota-transcriber/compare/v1.0.1...v1.1.0) (2026-05-10)


### Features

* add POST /v1/audio/transcriptions (OpenAI-compatible) ([#40](https://github.com/Jota-project/jota-transcriber/issues/40)) ([43c2e47](https://github.com/Jota-project/jota-transcriber/commit/43c2e476e2c5d71017d3e75c80b7934c019aaaba)), closes [#31](https://github.com/Jota-project/jota-transcriber/issues/31) [#32](https://github.com/Jota-project/jota-transcriber/issues/32) [#37](https://github.com/Jota-project/jota-transcriber/issues/37)

## [1.0.1](https://github.com/Jota-project/jota-transcriber/compare/v1.0.0...v1.0.1) (2026-04-06)


### Bug Fixes

* eliminar race condition entre flushLoop y handleEnd ([#28](https://github.com/Jota-project/jota-transcriber/issues/28)) ([5c6091e](https://github.com/Jota-project/jota-transcriber/commit/5c6091eaa525b3037b6bd3238930b86bd0632465)), closes [#27](https://github.com/Jota-project/jota-transcriber/issues/27) [#1](https://github.com/Jota-project/jota-transcriber/issues/1) [#2](https://github.com/Jota-project/jota-transcriber/issues/2) [#3](https://github.com/Jota-project/jota-transcriber/issues/3)

# 1.0.0 (2026-03-15)


### Bug Fixes

* add 1MB max frame size guard + correct rate limit comment ([de611a6](https://github.com/Jota-project/jota-transcriber/commit/de611a6ad882eea03120ed16fe64aa6923735f15))
* **buffer:** corregir desbordamiento de buffer y añadir tests ([83cd0cc](https://github.com/Jota-project/jota-transcriber/commit/83cd0cca00ea374e8a5b17c7604c188cf1b2ccfd))
* correct audio frame minimum size check (float32, not WAV header) ([08f29b1](https://github.com/Jota-project/jota-transcriber/commit/08f29b1ba5e7d833f384bdcbea9b857ebba963b3))
* correct client protocol docs and test client Ctrl+C handling ([5c402ca](https://github.com/Jota-project/jota-transcriber/commit/5c402caffcb427d886ae88dd4d46adfd10eb7677))
* graceful shutdown with explicit thread join and configurable timeout ([25a9654](https://github.com/Jota-project/jota-transcriber/commit/25a9654973ba535fd74c0c47ce9f6d04f85a943c))
* move rate limit accounting after frame validation guards ([a030c52](https://github.com/Jota-project/jota-transcriber/commit/a030c5251574888c19822171dfe125ef6a47372b))
* remove stale nullptr mqtt_publisher from StreamingSession test ([9ab5081](https://github.com/Jota-project/jota-transcriber/commit/9ab50813e69c824a771aebc8f74d6f87014819ff))
* reset buffer_overflowed_ in flushLoop when buffer drains below HWM ([e24b4d3](https://github.com/Jota-project/jota-transcriber/commit/e24b4d31116f39a37ea95b058edacb2d1a451997))
* **tests:** remove protocol_version assertion from ValidConfigReturnsReady ([6249f50](https://github.com/Jota-project/jota-transcriber/commit/6249f504b9ea88ccc8856ac1c2ff7f35c9ce71d7))
* **tests:** resolve nlohmann_json and mosquitto when BUILD_SERVER=OFF ([fc143a0](https://github.com/Jota-project/jota-transcriber/commit/fc143a0af1453c64d7da57a40f8afd22c8e16bd7))
* update auth client, MQTT publisher, and Docker config ([b96e5db](https://github.com/Jota-project/jota-transcriber/commit/b96e5db85ce1b61d619091b67238c12bf5d66760))
* watchdog covers ioc_thread join, handle emplace_back exception without re-throw ([cbd24c9](https://github.com/Jota-project/jota-transcriber/commit/cbd24c93d4d38a745f6860c34dedeb3b731e8429))
* WebSocket handshake timeout bug ([90d516c](https://github.com/Jota-project/jota-transcriber/commit/90d516cad705a5cc8fd8c6dcf49ade23a5a6cdc1))


### Features

* add --auth-token for static local token authentication ([408e252](https://github.com/Jota-project/jota-transcriber/commit/408e2522fdbd41d3ac44969efd80828129366915))
* add ModelCache and refactor engine for shared context ([67d9924](https://github.com/Jota-project/jota-transcriber/commit/67d992404192d2444c51dbbfa2d8ff253335bbf1))
* add MQTT credentials and orchestrator integration guide ([c92169c](https://github.com/Jota-project/jota-transcriber/commit/c92169c40489cc4a18e4237f46a3c416580f1afe))
* add protocol_version to ready message + raw transcription fallback ([7189ff1](https://github.com/Jota-project/jota-transcriber/commit/7189ff1b79fc582d8c550bc4dfd0849cc8e8230d))
* add try_acquire() to InferenceLimiter for non-blocking inference ([aa60805](https://github.com/Jota-project/jota-transcriber/commit/aa608053774967a59e6989428da82d4335edac04))
* Añadir soporte Docker y GPU en Whisper ([dce466a](https://github.com/Jota-project/jota-transcriber/commit/dce466afadc11ef322962282fe34db7c8541c4df))
* async flush thread and write mutexes to fix dead silence ([62cadb4](https://github.com/Jota-project/jota-transcriber/commit/62cadb4387bb31aad62ed9c086ff5317cc97399a))
* audio buffer HWM (20s) with JSON warning to client on overflow ([24b91d8](https://github.com/Jota-project/jota-transcriber/commit/24b91d8d3b97927eec74fbd8edd9ec98b7d428ce))
* **auth:** add API-based authentication module ([f30b222](https://github.com/Jota-project/jota-transcriber/commit/f30b2221719b7250782056fc2453842bd5305883))
* **clients:** añadir cliente de pruebas en Python ([206b867](https://github.com/Jota-project/jota-transcriber/commit/206b867a45ef9f2154ff008bd317bf7812d6408d))
* **config:** add .env file loading and expanded CLI/env config ([5490bac](https://github.com/Jota-project/jota-transcriber/commit/5490bacb00631c5243c0e334b4c1478098a9dd38))
* Enterprise grade enhancements (DevOps/SRE) ([c2bdbd4](https://github.com/Jota-project/jota-transcriber/commit/c2bdbd488a7689c9509ffd7d017d23a90af8965c))
* handle idle timeouts, language caching, and telemetry endpoint ([7137dd5](https://github.com/Jota-project/jota-transcriber/commit/7137dd51eabdc0e6ff406d777a57388f9e4cb005))
* implement global inference limiter and audio preprocessing ([f4fc205](https://github.com/Jota-project/jota-transcriber/commit/f4fc205211f5d7ba7c86eb10f739cd074b916a39))
* implement sliding window and safe VAD for stable realtime performance ([d67f717](https://github.com/Jota-project/jota-transcriber/commit/d67f71739d225f80246c90e628494d713b0e8ba4))
* Implementar StreamingWhisperEngine y SimpleVAD con tests completos ([4f20a15](https://github.com/Jota-project/jota-transcriber/commit/4f20a157bc1045f3447d6bc7fab3430acf278756))
* integrate ModelCache into session/server + add config ([7183a1a](https://github.com/Jota-project/jota-transcriber/commit/7183a1a69757b0c7a17d684a5eee679765b18a23))
* **mqtt:** add MQTT publisher module ([483194f](https://github.com/Jota-project/jota-transcriber/commit/483194ff991358c72b3855aa39ffd81a178e877b))
* non-blocking inference in flushLoop using try_acquire ([89a032e](https://github.com/Jota-project/jota-transcriber/commit/89a032e3b894366c69def406c863c493a4a517bf))
* **perf:** first stable real-time transcription with hallucination guards ([2945547](https://github.com/Jota-project/jota-transcriber/commit/294554778b474940fd967c8ee8ac6af9cb1873a4))
* **perf:** semantic token sliding window and 250ms latency ([e23c624](https://github.com/Jota-project/jota-transcriber/commit/e23c6247a69590866b5b21066ebe063ae1ecec31))
* rename project to jota-transcriber ([bd85ba8](https://github.com/Jota-project/jota-transcriber/commit/bd85ba8cdddc7780b3f1f4c3f0671480d9608aa5))
* switch default model to ggml-small.bin for faster realtime performance ([835f6cd](https://github.com/Jota-project/jota-transcriber/commit/835f6cd9809e72f5ca451fcea2b3a7f116d44225))
* tune audio normalization, add whisper advanced parameters and logging ([74e04de](https://github.com/Jota-project/jota-transcriber/commit/74e04de6fcb2709ac80db6d2f3145609cfba1b6a))


### Performance Improvements

* Docker layer cache para whisper.cpp/CUDA ([#19](https://github.com/Jota-project/jota-transcriber/issues/19)) ([0afd7e8](https://github.com/Jota-project/jota-transcriber/commit/0afd7e84790bec845ac12b105bfa91913b9a13c7))

# Changelog

All notable changes to this project will be documented in this file.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html)

---

## [Unreleased]

### Added
- `--auth-token` flag for static local token authentication — constant-time comparison, no external API required. Also available as `AUTH_TOKEN` env var.
- `protocol_version: 1` field in the `ready` message — clients can use this to detect protocol breaking changes in future releases.

### Fixed
- `buffer_overflowed_` flag now resets deterministically in `flushLoop` when inference drains the buffer below the 20s HWM, instead of waiting for the next client audio chunk.

### Docs
- `clients/README.md`: corrected the Protocol section — config message now shows the actual fields (`token`, `publish_mqtt`, `vad_thold`) and audio is documented as binary WebSocket frames (float32 LE), not JSON/base64.
- `clients/API_GUIDE.md`: `ready` message example now includes `beam_size`, `publish_mqtt`, and `protocol_version` fields that the server actually sends.

---

## [1.0.0] — 2026-03-09

First stable release.

### Added

**Core transcription**
- Real-time WebSocket audio transcription using whisper.cpp
- Sliding window with semantic segment commit — partials flow continuously, committed text is never re-sent
- Hallucination guard: rejects decoder loops (repeated bigrams, word repetitions, oversized output)
- High-pass filter (IIR, ~80 Hz cutoff) and peak normalization per audio chunk
- `StreamingWhisperEngine`: thread-safe wrapper with per-session `whisper_state`, shared `whisper_context`
- `ModelCache`: singleton with reference counting and configurable TTL unload
- `InferenceLimiter`: semaphore with blocking `acquire()` and non-blocking `try_acquire()`
- Audio buffer high-water mark (20s) — drops incoming chunks and sends a JSON `warning` to the client on first overflow
- Non-blocking inference in `flushLoop` via `try_acquire()` — GPU saturation skips the cycle instead of blocking the session thread

**WebSocket server**
- Plain WebSocket (WS) and WebSocket over TLS (WSS) on the same port
- Authentication: external API with in-memory cache (configurable TTL)
- Per-IP and global connection limits with RAII `ConnectionGuard`
- Session timeout for idle connections (configurable)
- Graceful shutdown: SIGINT/SIGTERM triggers `shutdownAll()`, joins all session threads with watchdog timeout
- `SessionTracker` for coordinated shutdown of all active sessions
- `flushLoop`: dedicated inference thread per session, decoupled from the WebSocket receive loop
- Max binary frame size guard (1 MB) and correct float32 frame validation
- Fixed 3-second rate limiting window on binary frames

**Protocol**
- JSON config message: `language`, `token`, `publish_mqtt`, `vad_thold`
- Binary audio: float32 PCM, 16 kHz, mono
- Server messages: `ready`, `transcription` (partial/final), `warning`, `error`
- `{"type": "end"}` triggers force-commit and final transcription

**Operations**
- `/health` — always 200 if the process is alive
- `/ready` — 200 or 503 based on `InferenceLimiter` capacity
- `/metrics` — Prometheus text format (active inferences, connections, model load state)
- MQTT publishing of final transcriptions (optional, per-session via `publish_mqtt` config field)
- `.env` file loading at startup
- Docker with NVIDIA GPU support (`docker-compose.yml`)

### Testing
- 68 unit tests across 7 files, single binary `unit_tests`
- Tests that require a model file auto-skip if absent (`GTEST_SKIP`)
- Extracted `HallucinationGuard.h` and `AudioPreprocessor.h` as standalone testable units

---

[Unreleased]: https://github.com/your-username/transcription-service/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/your-username/transcription-service/releases/tag/v1.0.0
