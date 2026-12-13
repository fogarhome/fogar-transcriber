#include "ConnectionGuard.h"
#include "ConnectionLimiter.h"

ConnectionGuard::ConnectionGuard(std::shared_ptr<ConnectionLimiter> limiter, std::string ip)
    : limiter_(std::move(limiter)), ip_(std::move(ip)) {}

ConnectionGuard::~ConnectionGuard() {
    if (!limiter_) return;
    releasePreauth();
    if (session_held_) limiter_->releaseSession(credential_);
    limiter_->releaseConnection();
}

void ConnectionGuard::releasePreauth() {
    if (limiter_ && preauth_held_) {
        limiter_->releasePreauth(ip_);
        preauth_held_ = false;
    }
}

bool ConnectionGuard::authenticate(const std::string& credential) {
    if (!limiter_ || session_held_) return true;
    if (!limiter_->tryAcquireSession(credential)) return false;
    session_held_ = true;
    credential_ = credential;
    releasePreauth();
    return true;
}
