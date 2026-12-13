#include "ConnectionLimiter.h"

#include "whisper/InferenceStats.h"

#include <algorithm>

ConnectionLimiter::ConnectionLimiter(size_t max_connections, size_t max_preauth_per_ip,
                                     size_t max_sessions_per_credential)
    : max_connections_(max_connections),
      max_preauth_per_ip_(max_preauth_per_ip),
      max_sessions_per_credential_(max_sessions_per_credential) {}

bool ConnectionLimiter::tryAcquireConnection(const std::string& ip) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (connections_ >= max_connections_) {
        InferenceStats::instance().addRejected("connections");
        return false;
    }
    // Clients without a token from many IPs must not fill every slot and lock out the gateway.
    if (preauth_total_ >= std::max<size_t>(1, max_connections_ / 2)) {
        InferenceStats::instance().addRejected("preauth");
        return false;
    }
    size_t& preauth = preauth_per_ip_[ip];
    if (preauth >= max_preauth_per_ip_) {
        if (preauth == 0) preauth_per_ip_.erase(ip);
        InferenceStats::instance().addRejected("preauth_per_ip");
        return false;
    }
    ++preauth;
    ++preauth_total_;
    ++connections_;
    return true;
}

void ConnectionLimiter::releasePreauth(const std::string& ip) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = preauth_per_ip_.find(ip);
    if (it == preauth_per_ip_.end()) return;
    if (it->second > 0) {
        --it->second;
        if (preauth_total_ > 0) --preauth_total_;
    }
    if (it->second == 0) preauth_per_ip_.erase(it);
}

void ConnectionLimiter::releaseConnection() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (connections_ > 0) --connections_;
}

bool ConnectionLimiter::tryAcquireSession(const std::string& credential) {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t& n = sessions_per_credential_[credential];
    if (n >= max_sessions_per_credential_) {
        if (n == 0) sessions_per_credential_.erase(credential);
        InferenceStats::instance().addRejected("sessions_per_credential");
        return false;
    }
    ++n;
    ++sessions_;
    return true;
}

void ConnectionLimiter::releaseSession(const std::string& credential) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = sessions_per_credential_.find(credential);
    if (it == sessions_per_credential_.end()) return;
    if (it->second > 0) --it->second;
    if (it->second == 0) sessions_per_credential_.erase(it);
    if (sessions_ > 0) --sessions_;
}

std::string ConnectionLimiter::getMetrics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return "transcription_active_connections " + std::to_string(connections_) + "\n" +
           "transcription_max_connections " + std::to_string(max_connections_) + "\n" +
           "# HELP transcription_active_sessions Authenticated WebSocket sessions\n"
           "# TYPE transcription_active_sessions gauge\n"
           "transcription_active_sessions " + std::to_string(sessions_) + "\n";
}
