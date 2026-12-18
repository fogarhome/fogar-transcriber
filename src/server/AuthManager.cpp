#include "AuthManager.h"
#include "log/Log.h"

#include <boost/asio/ip/address.hpp>
#include <utility>

AuthManager::AuthManager(std::string static_token)
    : static_token_(std::move(static_token)) {
    Log::info(isAuthEnabled() ? "Auth enabled (static token)" : "Auth disabled");
}

// static
std::string AuthManager::bearerToken(const std::string& header) {
    static const std::string prefix = "Bearer ";
    return header.compare(0, prefix.size(), prefix) == 0 ? header.substr(prefix.size()) : std::string();
}

// static
bool AuthManager::constantTimeEqual(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    volatile int diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]);
    }
    return diff == 0;
}

// static
std::string AuthManager::findRemovedAuthVar(char* const* envp) {
    static const std::string prefix = "AUTH_API_";
    for (; envp && *envp; ++envp) {
        const std::string entry = *envp;
        const auto eq = entry.find('=');
        if (entry.compare(0, prefix.size(), prefix) == 0 && eq != std::string::npos && eq + 1 < entry.size()) {
            return entry.substr(0, eq);
        }
    }
    return "";
}

// static
bool AuthManager::isLoopback(const std::string& address) {
    boost::system::error_code ec;
    const auto addr = boost::asio::ip::make_address(address, ec);
    if (ec) return false;
    if (addr.is_v6() && addr.to_v6().is_v4_mapped()) {
        return boost::asio::ip::make_address_v4(boost::asio::ip::v4_mapped, addr.to_v6()).is_loopback();
    }
    return addr.is_loopback();
}

// static
std::string AuthManager::startupError(const std::string& bind_address,
                                      const std::string& token,
                                      bool allow_no_auth) {
    if (!token.empty() && token.size() < kMinTokenLength) {
        return "AUTH_TOKEN is too short (minimum " + std::to_string(kMinTokenLength) +
               " characters). Generate one with: openssl rand -hex 32";
    }
    if (token.empty() && !allow_no_auth && !isLoopback(bind_address)) {
        return "Refusing to listen on " + bind_address + " without authentication. "
               "Set AUTH_TOKEN (e.g. openssl rand -hex 32), bind to 127.0.0.1, "
               "or set ALLOW_NO_AUTH=true to accept that anyone who reaches this port can use it.";
    }
    return "";
}

bool AuthManager::isAuthEnabled() const {
    return !static_token_.empty();
}

bool AuthManager::validate(const std::string& token) const {
    if (!isAuthEnabled()) {
        return true;
    }
    bool ok = constantTimeEqual(token, static_token_);
    Log::debug(std::string("Static token auth: ") + (ok ? "ok" : "denied"));
    return ok;
}
