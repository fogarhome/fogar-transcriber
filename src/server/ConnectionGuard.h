#pragma once
#include <memory>
#include <string>

class ConnectionLimiter;

/**
 * @brief Owns one connection's slots in the ConnectionLimiter: the connection
 * slot and the pre-auth slot taken at accept, then a session slot once the
 * connection authenticates. Releases whatever it still holds on destruction.
 * Used by one thread (the connection's).
 */
class ConnectionGuard {
public:
    /// Takes over slots already acquired with tryAcquireConnection(ip).
    ConnectionGuard(std::shared_ptr<ConnectionLimiter> limiter, std::string ip);
    ~ConnectionGuard();

    ConnectionGuard(const ConnectionGuard&) = delete;
    ConnectionGuard& operator=(const ConnectionGuard&) = delete;

    /// The connection is a plain HTTP request, or has authenticated: it no longer
    /// counts against the pre-auth limit of its IP. Idempotent.
    void releasePreauth();

    /// After a valid start: a session slot for `credential`, releasing the pre-auth
    /// slot. False if that credential has no session slot left. Called once.
    bool authenticate(const std::string& credential);

private:
    std::shared_ptr<ConnectionLimiter> limiter_;
    std::string ip_;
    bool preauth_held_ = true;
    bool session_held_ = false;
    std::string credential_;
};
