#pragma once
#include <memory>
#include <string>
#include "server/HttpRouter.h"

class ConnectionLimiter;

// HTTP routes enabled by config. /health and /ready are always on (fogar-gateway
// polls /ready); /metrics is on unless disabled; the OpenAI-style
// POST /v1/audio/transcriptions is opt-in. WebSocket upgrades are handled separately.
HttpRouter buildRouter(const ServerConfig& config,
                       const std::shared_ptr<ConnectionLimiter>& limiter);

// One-line summary of the enabled endpoints for the startup log.
std::string enabledEndpoints(const ServerConfig& config);
