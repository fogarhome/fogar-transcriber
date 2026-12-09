#pragma once
#include <string>

// Static-token authentication. An empty token disables auth (every token is accepted).
class AuthManager {
public:
    explicit AuthManager(std::string static_token);

    bool isAuthEnabled() const;
    bool validate(const std::string& token) const;

    // Constant-time comparison to resist timing attacks.
    static bool constantTimeEqual(const std::string& a, const std::string& b);

    // Name of the first non-empty AUTH_API_* variable in envp (the removed external
    // auth API), or "" if none. The server refuses to start when one is set.
    static std::string findRemovedAuthVar(char* const* envp);

private:
    std::string static_token_;
};
