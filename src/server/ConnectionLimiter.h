#pragma once
#include <mutex>
#include <string>
#include <unordered_map>

/**
 * @brief Connection and session limits, in three layers.
 *
 * - Connections: a technical cap on open sockets (file descriptors), held from
 *   accept to close.
 * - Before authentication: at most `max_preauth_per_ip` connections per IP that
 *   have not authenticated yet, and at most half of `max_connections` in total, so
 *   clients without a token from many IPs cannot lock out the gateway. It only slows down clients without a token; it is
 *   released as soon as a connection authenticates or turns out to be a plain
 *   HTTP request.
 * - After authentication: at most `max_sessions_per_credential` WebSocket
 *   sessions per credential (one key per token; "" when auth is off). The gateway
 *   is one credential serving many users from one IP: per-user quotas are its job.
 *
 * The GPU is protected by the decode queue, not here.
 */
class ConnectionLimiter {
public:
    ConnectionLimiter(size_t max_connections, size_t max_preauth_per_ip, size_t max_sessions_per_credential);

    /// At accept: a connection slot and a pre-auth slot for `ip`.
    bool tryAcquireConnection(const std::string& ip);
    void releasePreauth(const std::string& ip);
    void releaseConnection();

    /// After a successful start: a session slot for the credential.
    bool tryAcquireSession(const std::string& credential);
    void releaseSession(const std::string& credential);

    std::string getMetrics() const;

private:
    mutable std::mutex mutex_;
    size_t max_connections_;
    size_t max_preauth_per_ip_;
    size_t max_sessions_per_credential_;
    size_t connections_ = 0;
    size_t preauth_total_ = 0;
    std::unordered_map<std::string, size_t> preauth_per_ip_;
    std::unordered_map<std::string, size_t> sessions_per_credential_;
    size_t sessions_ = 0;
};
