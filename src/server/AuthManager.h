#pragma once
#include <string>

// Static-token authentication. An empty token disables auth (every token is accepted).
class AuthManager {
public:
    explicit AuthManager(std::string static_token);

    bool isAuthEnabled() const;
    bool validate(const std::string& token) const;

    // The token of an "Authorization: Bearer <token>" header value, or "" if it is anything else.
    static std::string bearerToken(const std::string& header);

    // Constant-time comparison to resist timing attacks.
    static bool constantTimeEqual(const std::string& a, const std::string& b);

    // Name of the first non-empty AUTH_API_* variable in envp (the removed external
    // auth API), or "" if none. The server refuses to start when one is set.
    static std::string findRemovedAuthVar(char* const* envp);

    // Shortest AUTH_TOKEN the server accepts (e.g. `openssl rand -hex 32` gives 64).
    static constexpr size_t kMinTokenLength = 32;

    // True for 127.0.0.0/8, ::1 and their IPv4-mapped form; false for anything
    // else, including unparseable addresses and wildcards (0.0.0.0, ::).
    static bool isLoopback(const std::string& address);

    // Why the server must refuse to start with this bind/token combination, or ""
    // if it may start. Never includes the token itself.
    static std::string startupError(const std::string& bind_address,
                                    const std::string& token,
                                    bool allow_no_auth);

private:
    std::string static_token_;
};
