#include "AuthManager.h"
#include "log/Log.h"

#include <utility>

AuthManager::AuthManager(std::string static_token)
    : static_token_(std::move(static_token)) {
    Log::info(isAuthEnabled() ? "Auth enabled (static token)" : "Auth disabled");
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
