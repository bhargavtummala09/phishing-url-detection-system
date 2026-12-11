"""URL feature extraction for phishing detection.

Extracts lexical, structural, cybersecurity, and domain-age features from URLs
using string-processing primitives from ``string_algorithms``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import requests

from src.string_algorithms import (
    AhoCorasickMatcher,
    count_char_frequencies,
    has_ip_address,
    shannon_entropy,
)

SUSPICIOUS_KEYWORDS = (
    "login",
    "signin",
    "verify",
    "verification",
    "account",
    "update",
    "secure",
    "security",
    "banking",
    "confirm",
    "password",
    "credential",
    "webscr",
    "ebayisapi",
    "paypal",
    "appleid",
    "microsoft",
    "office365",
    "amazon",
    "netflix",
    "wallet",
    "billing",
    "invoice",
    "suspend",
    "locked",
    "unlock",
    "recover",
    "auth",
    "token",
    "bonus",
    "free",
    "prize",
)

SHORTENER_DOMAINS = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "adf.ly",
        "bit.do",
        "mcaf.ee",
        "su.pr",
        "rebrand.ly",
        "cutt.ly",
        "shorturl.at",
        "rb.gy",
        "tiny.cc",
    }
)

SUSPICIOUS_TLDS = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "xyz",
        "top",
        "club",
        "work",
        "click",
        "link",
        "live",
        "zip",
        "mov",
        "icu",
        "buzz",
        "rest",
        "cam",
        "quest",
    }
)

_KEYWORD_MATCHER = AhoCorasickMatcher(SUSPICIOUS_KEYWORDS)

# Ordered list of numeric features consumed by the ML pipeline.
FEATURE_COLUMNS: tuple[str, ...] = (
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "dot_count",
    "hyphen_count",
    "at_count",
    "question_count",
    "equal_count",
    "ampersand_count",
    "underscore_count",
    "percent_count",
    "slash_count",
    "special_char_count",
    "special_char_ratio",
    "digit_count",
    "digit_ratio",
    "has_ip_address",
    "uses_https",
    "has_https_in_domain_or_path",
    "has_double_slash_redirect",
    "has_port",
    "subdomain_count",
    "suspicious_keyword_count",
    "url_entropy",
    "hostname_entropy",
    "is_shortener",
    "has_punycode",
    "has_suspicious_tld",
    "domain_age_days",
    "domain_age_known",
    "is_new_domain",
)

# Lexical-only subset (excludes domain age metadata for datasets without WHOIS/age).
LEXICAL_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    col
    for col in FEATURE_COLUMNS
    if col not in {"domain_age_days", "domain_age_known", "is_new_domain"}
)


def _split_url(raw_url: str) -> tuple[str, Any, bool]:
    """Normalize URL for parsing while preserving whether a scheme was present."""
    cleaned = raw_url.strip()
    has_scheme = "://" in cleaned
    parse_target = cleaned if has_scheme else f"http://{cleaned}"
    parsed = urlsplit(parse_target)
    return cleaned, parsed, has_scheme


def _extract_host_without_port(netloc: str) -> tuple[str, bool]:
    """Return lowercase hostname (without userinfo/port) and whether a port is set."""
    host_part = netloc.split("@")[-1]
    has_port = False
    if host_part.startswith("["):
        end_bracket = host_part.find("]")
        if end_bracket != -1:
            host = host_part[: end_bracket + 1]
            remainder = host_part[end_bracket + 1 :]
            has_port = remainder.startswith(":") and remainder[1:].isdigit()
            return host.lower(), has_port
    if ":" in host_part:
        host, maybe_port = host_part.rsplit(":", 1)
        if maybe_port.isdigit():
            has_port = True
            return host.lower(), has_port
    return host_part.lower(), has_port


def extract_registrable_domain(hostname: str) -> str:
    """Return a best-effort registrable domain (e.g. 'login.paypal.com' -> 'paypal.com')."""
    host = hostname.strip(".").lower()
    if not host or has_ip_address(host):
        return host
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return host
    # Handle common two-level public suffixes like co.uk, com.au, co.in
    two_level_suffixes = {"co.uk", "org.uk", "com.au", "net.au", "co.in", "co.jp"}
    if ".".join(parts[-2:]) in two_level_suffixes and len(parts) >= 3:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def lookup_domain_age_days(hostname: str, timeout: float = 3.0) -> float | None:
    """Query public RDAP to compute domain registration age in days.

    Returns None when lookup fails, is offline, or hostname is an IP address.
    """
    if not hostname or has_ip_address(hostname):
        return 0.0 if has_ip_address(hostname) else None

    domain = extract_registrable_domain(hostname)
    if not domain or "." not in domain:
        return None

    try:
        resp = requests.get(f"https://rdap.org/domain/{domain}", timeout=timeout)
        if resp.status_code != 200:
            return None
        payload = resp.json()
        for event in payload.get("events", []):
            action = str(event.get("eventAction", "")).lower()
            if action in {"registration", "created"}:
                date_str = event.get("eventDate")
                if not date_str:
                    continue
                created = datetime.fromisoformat(str(date_str).replace("Z", "+00:00"))
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                age_days = (datetime.now(timezone.utc) - created).total_seconds() / 86400.0
                return max(0.0, round(age_days, 1))
    except (requests.RequestException, ValueError, TypeError):
        return None
    return None


def extract_url_features(
    url: str,
    domain_age_days: float | None = None,
    live_whois: bool = False,
) -> dict[str, float]:
    """Extract all lexical, structural, and domain-age features from a URL."""
    cleaned, parsed, has_scheme = _split_url(url)
    hostname, has_port = _extract_host_without_port(parsed.netloc)
    path = parsed.path or ""
    query = parsed.query or ""

    char_stats = count_char_frequencies(cleaned)
    url_len = max(len(cleaned), 1)

    ip_flag = 1.0 if has_ip_address(hostname) else 0.0
    uses_https = 1.0 if (has_scheme and parsed.scheme.lower() == "https") else 0.0

    # Strip scheme before checking for misleading 'https' token in domain/path
    without_scheme = cleaned.split("://", 1)[1] if has_scheme else cleaned
    has_https_token = 1.0 if "https" in without_scheme.lower() else 0.0

    # Double slash appearing anywhere after protocol prefix indicates URL redirection
    scheme_offset = cleaned.find("://") + 3 if has_scheme else 0
    has_double_slash_redirect = 1.0 if "//" in cleaned[scheme_offset:] else 0.0

    # Subdomain count: 'www.example.com' -> 1, 'a.b.example.com' -> 2, IP -> 0
    if ip_flag == 1.0 or not hostname:
        subdomain_count = 0.0
        tld = ""
    else:
        host_labels = [lbl for lbl in hostname.split(".") if lbl]
        subdomain_count = float(max(0, len(host_labels) - 2))
        tld = host_labels[-1] if host_labels else ""

    matched_keywords = _KEYWORD_MATCHER.find_matches(without_scheme)

    registrable = extract_registrable_domain(hostname)
    is_shortener = 1.0 if (hostname in SHORTENER_DOMAINS or registrable in SHORTENER_DOMAINS) else 0.0
    has_punycode = 1.0 if "xn--" in hostname else 0.0
    has_suspicious_tld = 1.0 if tld in SUSPICIOUS_TLDS else 0.0

    resolved_age = domain_age_days
    if resolved_age is None and ip_flag == 1.0:
        resolved_age = 0.0
    elif resolved_age is None and live_whois:
        resolved_age = lookup_domain_age_days(hostname)

    if resolved_age is not None and resolved_age >= 0:
        age_known = 1.0
        age_value = float(resolved_age)
        is_new_domain = 1.0 if age_value < 180.0 else 0.0
    else:
        age_known = 0.0
        age_value = -1.0
        is_new_domain = 0.0

    return {
        "url_length": float(len(cleaned)),
        "hostname_length": float(len(hostname)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "dot_count": float(char_stats["dots"]),
        "hyphen_count": float(char_stats["hyphens"]),
        "at_count": float(char_stats["at_symbols"]),
        "question_count": float(char_stats["questions"]),
        "equal_count": float(char_stats["equals"]),
        "ampersand_count": float(char_stats["ampersands"]),
        "underscore_count": float(char_stats["underscores"]),
        "percent_count": float(char_stats["percents"]),
        "slash_count": float(char_stats["slashes"]),
        "special_char_count": float(char_stats["special_total"]),
        "special_char_ratio": round(char_stats["special_total"] / url_len, 4),
        "digit_count": float(char_stats["digits"]),
        "digit_ratio": round(char_stats["digits"] / url_len, 4),
        "has_ip_address": ip_flag,
        "uses_https": uses_https,
        "has_https_in_domain_or_path": has_https_token,
        "has_double_slash_redirect": has_double_slash_redirect,
        "has_port": 1.0 if has_port else 0.0,
        "subdomain_count": subdomain_count,
        "suspicious_keyword_count": float(len(matched_keywords)),
        "url_entropy": round(shannon_entropy(cleaned), 4),
        "hostname_entropy": round(shannon_entropy(hostname), 4),
        "is_shortener": is_shortener,
        "has_punycode": has_punycode,
        "has_suspicious_tld": has_suspicious_tld,
        "domain_age_days": age_value,
        "domain_age_known": age_known,
        "is_new_domain": is_new_domain,
    }


def explain_url_signals(
    url: str,
    features: dict[str, float],
) -> list[str]:
    """Return human-readable risk indicators observed for a URL."""
    _, parsed, has_scheme = _split_url(url)
    without_scheme = url.strip().split("://", 1)[1] if has_scheme else url.strip()
    keywords = _KEYWORD_MATCHER.find_matches(without_scheme)

    signals: list[str] = []
    if features["has_ip_address"] > 0:
        signals.append("Raw IP address used instead of a domain name")
    if features["at_count"] > 0:
        signals.append("Contains '@' symbol (potential credential/host masking)")
    if features["has_double_slash_redirect"] > 0:
        signals.append("Contains '//' redirect sequence inside URL path")
    if features["url_length"] > 75:
        signals.append(f"Unusually long URL ({int(features['url_length'])} chars)")
    if features["subdomain_count"] >= 3:
        signals.append(f"Deep subdomain nesting ({int(features['subdomain_count'])} subdomains)")
    if features["hyphen_count"] >= 3:
        signals.append(f"Excessive hyphens ({int(features['hyphen_count'])})")
    if features["has_punycode"] > 0:
        signals.append("Punycode ('xn--') internationalized domain detected")
    if features["is_shortener"] > 0:
        signals.append("URL shortener hides final destination")
    if features["has_suspicious_tld"] > 0:
        signals.append("Uses a high-risk/commonly abused TLD")
    if keywords:
        signals.append(f"Suspicious keywords matched: {', '.join(keywords[:5])}")
    if features["uses_https"] == 0:
        signals.append("Does not use HTTPS")
    if features["has_https_in_domain_or_path"] > 0 and features["uses_https"] == 0:
        signals.append("Spoofs 'https' text inside non-HTTPS domain or path")
    if features["domain_age_known"] > 0 and features["domain_age_days"] < 180:
        signals.append(f"Recently registered domain ({int(features['domain_age_days'])} days old)")

    if not signals:
        signals.append("No major structural or lexical phishing red flags detected")
    return signals
