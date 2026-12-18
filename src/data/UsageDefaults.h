#pragma once
#include <cstdint>

/// The usage store's defaults, in one place for ServerConfig (the operator's settings) and
/// UsageStore::Config.
namespace usage_defaults {
constexpr int kRetentionDays = 90;                  // 0 = keep forever
constexpr uint64_t kMaxBytes = 1ull << 30;          // 1 GiB, 0 = unlimited
}  // namespace usage_defaults
