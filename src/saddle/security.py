import ipaddress
import re
import socket
from dataclasses import dataclass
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

_PROHIBITED_V4_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("100.64.0.0/10"),  # CGNAT (RFC 6598)
    ipaddress.IPv4Network("198.18.0.0/15"),  # Benchmarking
    ipaddress.IPv4Network("192.0.0.0/24"),  # IETF protocol assignments
    ipaddress.IPv4Network("192.0.2.0/24"),  # TEST-NET-1
    ipaddress.IPv4Network("198.51.100.0/24"),  # TEST-NET-2
    ipaddress.IPv4Network("203.0.113.0/24"),  # TEST-NET-3
    ipaddress.IPv4Network("240.0.0.0/4"),  # Reserved
    ipaddress.IPv4Network("0.0.0.0/8"),  # "This" network
)

_PROHIBITED_V6_NETWORKS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network("fc00::/7"),  # ULA (RFC 4193)
    ipaddress.IPv6Network("64:ff9b::/96"),  # NAT64 well-known prefix
    ipaddress.IPv6Network("64:ff9b:1::/48"),  # NAT64 local-use
    ipaddress.IPv6Network("2002::/16"),  # 6to4
    ipaddress.IPv6Network("2001::/32"),  # Teredo
    ipaddress.IPv6Network("2001:db8::/32"),  # Documentation
)

# Reject hex (0x...), octal (0177...), integer (2130706433), or shortened IPv4 (127.1) encodings
_ALT_IPV4_RE = re.compile(r"^(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+)){0,3}$", re.I)


@dataclass(frozen=True, slots=True)
class PinnedDestination:
    """Validated outbound URL paired with a DNS-pinned IP to eliminate TOCTOU rebinding."""

    url: str
    scheme: str
    hostname: str
    port: int
    pinned_ip: str
    resolved_ips: tuple[str, ...] = ()

    @property
    def host_header(self) -> str:
        default_port = 443 if self.scheme == "https" else 80
        host_part = f"[{self.hostname}]" if ":" in self.hostname else self.hostname
        return host_part if self.port == default_port else f"{host_part}:{self.port}"

    def pinned_url(self) -> str:
        parsed = urlparse(self.url)
        ip_part = f"[{self.pinned_ip}]" if ":" in self.pinned_ip else self.pinned_ip
        default_port = 443 if self.scheme == "https" else 80
        netloc = ip_part if self.port == default_port else f"{ip_part}:{self.port}"
        return parsed._replace(netloc=netloc).geturl()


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


def _normalize_hostname(raw_host: str) -> str:
    host = raw_host.strip().lower().rstrip(".")
    if not host:
        raise ConfigurationError("Outbound URL must include a valid hostname")
    if any(ch.isspace() or ord(ch) < 32 for ch in host):
        raise ConfigurationError("Outbound URL hostname contains invalid characters")
    if ".." in host:
        raise ConfigurationError("Outbound URL hostname is malformed")

    # Reject raw IPv6 literals without normalizing through IDNA
    if ":" in host:
        return host

    try:
        ascii_host = host.encode("idna").decode("ascii").lower().rstrip(".")
    except UnicodeError as exc:
        raise ConfigurationError(f"Malformed IDNA hostname '{raw_host}'") from exc
    if not ascii_host:
        raise ConfigurationError("Outbound URL must include a valid hostname")
    return ascii_host


def _is_non_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        if any(ip in net for net in _PROHIBITED_V6_NETWORKS):
            return True
    else:
        if any(ip in net for net in _PROHIBITED_V4_NETWORKS):
            return True
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _is_alternate_ipv4_encoding(host: str) -> bool:
    if not _ALT_IPV4_RE.match(host):
        return False
    try:
        ipaddress.IPv4Address(host)
        return False  # Standard dotted-quad IPv4
    except ValueError:
        return True


def _validate_url_and_host(
    url: str, *, allow_private: bool
) -> tuple[str, str, str, int, ipaddress.IPv4Address | ipaddress.IPv6Address | None]:
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    allowed_schemes = ("http", "https") if allow_private else ("https",)
    if parsed.scheme not in allowed_schemes:
        raise ConfigurationError(
            f"URL scheme '{parsed.scheme}' not allowed; expected {' or '.join(allowed_schemes)}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ConfigurationError("Outbound URL must not contain embedded userinfo credentials")
    if parsed.hostname is None:
        raise ConfigurationError("Outbound URL must include a valid hostname")

    host = _normalize_hostname(parsed.hostname)
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)

    if host in _BLOCKED_HOSTS:
        raise ConfigurationError(f"Outbound URL host '{host}' is blocked (SSRF protection)")

    if not allow_private:
        if host in ("localhost",) or host.endswith(".local") or host.endswith(".internal"):
            raise ConfigurationError(f"Private/local host '{host}' is not allowed in production")
        if _is_alternate_ipv4_encoding(host):
            raise ConfigurationError(
                f"Alternate IPv4 encoding '{host}' is blocked (SSRF protection)"
            )

    try:
        ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    if ip is not None and not allow_private and _is_non_public_ip(ip):
        raise ConfigurationError(f"Non-public IP address '{host}' is blocked (SSRF protection)")

    # Rebuild normalized URL with canonical hostname
    netloc_host = f"[{host}]" if ":" in host else host
    default_port = 443 if parsed.scheme == "https" else 80
    netloc = netloc_host if port == default_port else f"{netloc_host}:{port}"
    normalized_url = parsed._replace(netloc=netloc).geturl()
    return normalized_url, parsed.scheme, host, port, ip


def validate_outbound_url(
    url: str,
    *,
    allow_private: bool = False,
    resolve_dns: bool = False,
) -> str:
    """Validate an outbound HTTP(S) URL against SSRF targets (cloud IMDS, non-global IPs)."""
    normalized_url, _scheme, host, port, ip = _validate_url_and_host(
        url, allow_private=allow_private
    )
    if ip is None and not allow_private and resolve_dns:
        resolve_and_validate_outbound_url(normalized_url, allow_private=False)
    return normalized_url


def resolve_and_validate_outbound_url(
    url: str,
    *,
    allow_private: bool = False,
) -> PinnedDestination:
    """Resolve DNS once, validate every A/AAAA record, and return a pinned destination."""
    normalized_url, scheme, host, port, ip = _validate_url_and_host(
        url, allow_private=allow_private
    )
    if ip is not None:
        return PinnedDestination(
            url=normalized_url,
            scheme=scheme,
            hostname=host,
            port=port,
            pinned_ip=str(ip),
            resolved_ips=(str(ip),),
        )

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ConfigurationError(f"Could not resolve outbound host '{host}'") from exc

    resolved: list[str] = []
    for info in infos:
        raw_ip = str(info[4][0])
        addr = ipaddress.ip_address(raw_ip)
        if not allow_private and _is_non_public_ip(addr):
            raise ConfigurationError(
                f"Outbound host '{host}' resolved to non-public IP '{addr}' (SSRF protection)"
            )
        if raw_ip not in resolved:
            resolved.append(raw_ip)

    if not resolved:
        raise ConfigurationError(f"Outbound host '{host}' returned no DNS records")

    return PinnedDestination(
        url=normalized_url,
        scheme=scheme,
        hostname=host,
        port=port,
        pinned_ip=resolved[0],
        resolved_ips=tuple(resolved),
    )


def sanitize_payload_pii(value: Any) -> tuple[Any, list[str]]:
    """Recursively redact sensitive PII/secrets from nested JSON keys and values."""
    from saddle.guardrails.layer1 import detect_pii, redact_pii

    found: list[str] = []

    def _record(flags: list[str]) -> None:
        for flag in flags:
            if flag not in found:
                found.append(flag)

    def _dedupe_key(target: dict[str, Any], key: str) -> str:
        if key not in target:
            return key
        suffix = 2
        while f"{key}_{suffix}" in target:
            suffix += 1
        return f"{key}_{suffix}"

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            flags = detect_pii(node)
            if flags:
                _record(flags)
                return redact_pii(node)
            return node
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, dict):
            cleaned: dict[str, Any] = {}
            for k, v in node.items():
                out_key = str(k) if not isinstance(k, str) else k
                key_flags = detect_pii(out_key)
                if key_flags:
                    _record(key_flags)
                    out_key = redact_pii(out_key)
                out_key = _dedupe_key(cleaned, out_key)
                cleaned[out_key] = _walk(v)
            return cleaned
        return node

    return _walk(value), found
