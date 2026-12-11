"""DSA I (Strings) algorithms for lexical URL analysis.

Implements:
- Aho-Corasick automaton for linear-time O(N + M + Z) multi-pattern keyword matching
- Manual IPv4 dotted-quad, hex/integer obfuscated IP, and IPv6 literal parsing
- Shannon entropy calculation over character frequency distributions
- Single-pass character class & special-character counting
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math
from typing import Iterable


@dataclass
class _TrieNode:
    """Internal node for the Aho-Corasick trie automaton."""

    children: dict[str, _TrieNode] = field(default_factory=dict)
    fail: _TrieNode | None = None
    outputs: list[str] = field(default_factory=list)


class AhoCorasickMatcher:
    """Multi-pattern string matcher using the Aho-Corasick automaton.

    Builds a trie with failure links over a dictionary of suspicious keywords
    so a URL can be scanned in a single O(len(text)) pass.
    """

    def __init__(self, patterns: Iterable[str]) -> None:
        self.root = _TrieNode()
        self.patterns = tuple(dict.fromkeys(p.lower() for p in patterns if p))
        self._build_trie()
        self._build_failure_links()

    def _build_trie(self) -> None:
        for pattern in self.patterns:
            node = self.root
            for ch in pattern:
                if ch not in node.children:
                    node.children[ch] = _TrieNode()
                node = node.children[ch]
            node.outputs.append(pattern)

    def _build_failure_links(self) -> None:
        queue: deque[_TrieNode] = deque()
        for child in self.root.children.values():
            child.fail = self.root
            queue.append(child)

        while queue:
            current = queue.popleft()
            for ch, child in current.children.items():
                fail_node = current.fail
                while fail_node is not None and ch not in fail_node.children:
                    fail_node = fail_node.fail
                child.fail = fail_node.children[ch] if fail_node is not None else self.root
                child.outputs.extend(child.fail.outputs)
                queue.append(child)

    def find_matches(self, text: str) -> list[str]:
        """Return unique matched patterns found in ``text`` (case-insensitive)."""
        if not text:
            return []

        node = self.root
        matched: set[str] = set()
        for ch in text.lower():
            while node is not self.root and ch not in node.children:
                node = node.fail if node.fail is not None else self.root
            if ch in node.children:
                node = node.children[ch]
            for pattern in node.outputs:
                matched.add(pattern)
        return sorted(matched)


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits per character) of a string."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    entropy = 0.0
    for count in counts.values():
        prob = count / length
        entropy -= prob * math.log2(prob)
    return entropy


def is_valid_ipv4(host: str) -> bool:
    """Validate standard dotted-quad IPv4 address using pure string parsing."""
    if not host:
        return False
    parts = host.split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not part or not part.isdigit():
            return False
        # Reject leading zeros like '01' unless the octet itself is '0'
        if len(part) > 1 and part[0] == "0":
            return False
        if not 0 <= int(part) <= 255:
            return False
    return True


def is_obfuscated_ip(host: str) -> bool:
    """Detect hex (0x...), octal, or integer-encoded IPv4 hostnames."""
    if not host:
        return False
    lowered = host.lower()
    if lowered.startswith("0x"):
        hex_digits = lowered[2:]
        return bool(hex_digits) and all(c in "0123456789abcdef" for c in hex_digits)

    # Single 32-bit decimal IP (e.g., http://3232235777/login)
    if lowered.isdigit():
        val = int(lowered)
        return 0 < val <= 0xFFFFFFFF

    # Dotted hex or octal octets (e.g., 0x7f.0x00.0x00.0x01 or 0177.0.0.1)
    parts = lowered.split(".")
    if len(parts) == 4:
        has_obfuscated_octet = False
        for part in parts:
            if not part:
                return False
            if part.startswith("0x"):
                hex_part = part[2:]
                if not hex_part or not all(c in "0123456789abcdef" for c in hex_part):
                    return False
                if int(hex_part, 16) > 255:
                    return False
                has_obfuscated_octet = True
            elif len(part) > 1 and part.startswith("0") and all(c in "01234567" for c in part):
                if int(part, 8) > 255:
                    return False
                has_obfuscated_octet = True
            elif part.isdigit():
                if int(part) > 255:
                    return False
            else:
                return False
        return has_obfuscated_octet
    return False


def is_ipv6_host(host: str) -> bool:
    """Check whether a hostname is an IPv6 literal (e.g., '[2001:db8::1]')."""
    if not host:
        return False
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if ":" not in cleaned:
        return False
    allowed = set("0123456789abcdefABCDEF:")
    return all(ch in allowed for ch in cleaned)


def has_ip_address(host: str) -> bool:
    """Return True if the hostname is an IPv4, obfuscated IP, or IPv6 literal."""
    return is_valid_ipv4(host) or is_obfuscated_ip(host) or is_ipv6_host(host)


def count_char_frequencies(text: str) -> dict[str, int]:
    """Single-pass O(N) character class and special-character counter."""
    stats = {
        "digits": 0,
        "letters": 0,
        "dots": 0,
        "hyphens": 0,
        "at_symbols": 0,
        "questions": 0,
        "equals": 0,
        "ampersands": 0,
        "underscores": 0,
        "percents": 0,
        "slashes": 0,
        "special_total": 0,
    }
    char_map = {
        ".": "dots",
        "-": "hyphens",
        "@": "at_symbols",
        "?": "questions",
        "=": "equals",
        "&": "ampersands",
        "_": "underscores",
        "%": "percents",
        "/": "slashes",
    }
    for ch in text:
        if ch.isdigit():
            stats["digits"] += 1
        elif ch.isalpha():
            stats["letters"] += 1
        else:
            stats["special_total"] += 1
            bucket = char_map.get(ch)
            if bucket is not None:
                stats[bucket] += 1
    return stats
