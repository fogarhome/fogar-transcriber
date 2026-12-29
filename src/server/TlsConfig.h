#pragma once
#include <string>

/// "" unless only one of the certificate and the key is set: half a TLS setup must
/// not fall back to plain text.
inline std::string tlsConfigError(const std::string& cert_path, const std::string& key_path) {
    if (cert_path.empty() != key_path.empty()) {
        return "TLS needs both TLS_CERT and TLS_KEY (--cert and --key); only one is set";
    }
    return "";
}
