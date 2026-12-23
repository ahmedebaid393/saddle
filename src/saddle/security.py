import ipaddress
import socket
from typing import Any
from urllib.parse import urlparse

from cryptography.fernet import Fernet, MultiFernet

from saddle.exceptions import ConfigurationError

_BLOCKED_HOSTS: frozenset[str] = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "169.254.169.254",
        "169.254.170.2",
        "fd00:ec2::254",
    }
)


def _is_non_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _build_fernet(key_spec: str) -> Fernet | MultiFernet:
    keys = [k.strip() for k in key_spec.split(",") if k.strip()]
    if not keys:
        raise ConfigurationError("ENCRYPTION_KEY must contain at least one Fernet key")
    if len(keys) == 1:
        return Fernet(keys[0].encode())
    return MultiFernet([Fernet(k.encode()) for k in keys])


def encrypt_secret(plaintext: str, key: str) -> str:
    return _build_fernet(key).encrypt(plaintext.encode()).decode()


def decrypt_secret(ciphertext: str, key: str) -> str:
    return _build_fernet(key).decrypt(ciphertext.encode()).decode()


def mask_secret(secret: str | None) -> str | None:
    if secret is None:
        return None

    if len(secret) <= 8:
        return "*****"

    return f"{secret[:4]}...{secret[-4:]}"


def validate_outbound_url(
    url: str,
    *,
    allow_private: bool = False,
    resolve_dns: bool = False,
) -> str:
    """Validate an outbound HTTP(S) URL against SSRF targets (cloud IMDS, private/mapped IPs)."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    allowed_schemes = ("http", "https") if allow_private else ("https",)
    if parsed.scheme not in allowed_schemes:
        raise ConfigurationError(
            f"URL scheme '{parsed.scheme}' not allowed; expected {' or '.join(allowed_schemes)}"
        )

    if parsed.username is not None or parsed.password is not None:
        raise ConfigurationError("Outbound URL must not contain embedded userinfo credentials")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ConfigurationError("Outbound URL must include a valid hostname")

    if host in _BLOCKED_HOSTS:
        raise ConfigurationError(f"Outbound URL host '{host}' is blocked (SSRF protection)")

    if not allow_private:
        if host in ("localhost",) or host.endswith(".local") or host.endswith(".internal"):
            raise ConfigurationError(f"Private/local host '{host}' is not allowed in production")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip is not None:
            if _is_non_public_ip(ip):
                raise ConfigurationError(
                    f"Non-public IP address '{host}' is blocked (SSRF protection)"
                )
        elif resolve_dns:
            try:
                infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
            except socket.gaierror as exc:
                raise ConfigurationError(f"Could not resolve outbound host '{host}'") from exc
            for info in infos:
                resolved_ip = ipaddress.ip_address(info[4][0])
                if _is_non_public_ip(resolved_ip):
                    raise ConfigurationError(
                        f"Outbound host '{host}' resolved to non-public IP '{resolved_ip}' "
                        "(SSRF protection)"
                    )

    return cleaned


def sanitize_payload_pii(value: Any) -> tuple[Any, list[str]]:
    """Recursively redact sensitive PII/secrets from nested JSON payloads before DB persistence."""
    from saddle.guardrails.layer1 import detect_pii, redact_pii

    found: list[str] = []

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            flags = detect_pii(node)
            if flags:
                for flag in flags:
                    if flag not in found:
                        found.append(flag)
                return redact_pii(node)
            return node
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        return node

    return _walk(value), found
