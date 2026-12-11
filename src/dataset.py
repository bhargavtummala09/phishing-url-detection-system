"""Dataset loader and generator for Phishing URL Detection.

Supports:
1. Built-in realistic dataset (safe vs. phishing URLs with domain age metadata)
2. Kaggle 'Phishing Site URLs' CSV (columns: URL, Label with 'good'/'bad')
3. UCI PhiUSIIL / UCI Phishing URL CSVs (auto-detects URL & label columns)
"""

from __future__ import annotations

from pathlib import Path
import random
from typing import Literal

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS, LEXICAL_FEATURE_COLUMNS, extract_url_features

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "phishing_urls.csv"

_SAFE_DOMAINS = (
    "google.com",
    "github.com",
    "wikipedia.org",
    "stackoverflow.com",
    "microsoft.com",
    "apple.com",
    "amazon.com",
    "python.org",
    "mozilla.org",
    "nytimes.com",
    "bbc.co.uk",
    "mit.edu",
    "stanford.edu",
    "coursera.org",
    "kaggle.com",
    "archive.ics.uci.edu",
    "linkedin.com",
    "reddit.com",
    "cloudflare.com",
    "stripe.com",
    "paypal.com",
    "chase.com",
    "netflix.com",
    "dropbox.com",
    "adobe.com",
    "openai.com",
    "arxiv.org",
    "nature.com",
    "ieee.org",
    "npr.org",
)

_SAFE_PATHS = (
    "",
    "/",
    "/about",
    "/docs/getting-started",
    "/blog/2026/security-update",
    "/products/overview",
    "/search?q=machine+learning",
    "/articles/python-string-algorithms",
    "/dp/B09G3HRMVB?ref=sr_1_1",
    "/users/profile/settings",
    "/courses/cybersecurity-101/syllabus",
    "/api/v2/reference#authentication",
    "/news/technology/2026/05/privacy-standards.html",
    "/support/help-center?topic=billing&lang=en",
    "/account/login",  # Realistic safe login path on legitimate domains
    "/signin?redirect_uri=https%3A%2F%2Fdocs.example.com",  # Long legitimate OAuth-style URL
)

_BRANDS = (
    "paypal",
    "appleid",
    "microsoft",
    "amazon",
    "netflix",
    "chase",
    "bankofamerica",
    "wellsfargo",
    "linkedin",
    "dropbox",
    "office365",
    "icloud",
    "coinbase",
    "binance",
    "dhl",
    "fedex",
)

_PHISH_TLDS = ("com", "net", "org", "xyz", "top", "tk", "ml", "icu", "click", "info", "live", "club")
_PHISH_ACTIONS = (
    "login",
    "verify",
    "secure-update",
    "account-confirm",
    "signin",
    "webscr",
    "billing-update",
    "unlock-account",
    "password-reset",
    "validate-session",
)


def generate_benchmark_dataset(
    output_path: Path | str = DEFAULT_DATASET_PATH,
    n_samples: int = 800,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a balanced, realistic URL dataset with safe and phishing links.

    Includes overlapping edge cases (e.g., long safe URLs with query strings,
    HTTPS phishing pages, newly registered legitimate domains) to avoid trivial
    rule separation and realistically benchmark ML generalization.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    half = n_samples // 2
    rows: list[dict[str, object]] = []
    seen_urls: set[str] = set()

    # 1. Safe / legitimate URLs (label = 0)
    safe_idx = 0
    while safe_idx < half:
        domain = rng.choice(_SAFE_DOMAINS)
        use_https = rng.random() < 0.90
        scheme = "https" if use_https else "http"
        sub_prefix = rng.choice(["", "www.", "docs.", "support.", "blog.", "learn.", "en."])
        path = rng.choice(_SAFE_PATHS)
        if rng.random() < 0.12:
            # Long legitimate tracking/search URL
            path = f"/search?q=data+science&page={rng.randint(1, 9)}&sort=relevance&utm_source=web"
        url = f"{scheme}://{sub_prefix}{domain}{path}"
        if url in seen_urls:
            # Append a benign query parameter to keep every benchmark URL unique
            url = f"{url}{'&' if '?' in url else '?'}ref=nav_{safe_idx}"
        seen_urls.add(url)

        # Most safe domains are established (300 - 9500 days), with occasional startups
        if rng.random() < 0.08:
            domain_age = int(np_rng.integers(45, 220))
        else:
            domain_age = int(np_rng.integers(365, 9500))

        rows.append({"url": url, "label": 0, "label_name": "safe", "domain_age_days": domain_age})
        safe_idx += 1

    # 2. Phishing URLs (label = 1) using diverse real-world attack patterns
    phish_target = n_samples - half
    phish_idx = 0
    while phish_idx < phish_target:
        pattern = rng.choices(
            ["brand_hyphen", "ip_host", "deep_subdomain", "at_or_redirect", "shortener", "punycode_or_random"],
            weights=[0.32, 0.16, 0.22, 0.12, 0.08, 0.10],
            k=1,
        )[0]
        brand = rng.choice(_BRANDS)
        action = rng.choice(_PHISH_ACTIONS)
        tld = rng.choice(_PHISH_TLDS)
        scheme = "https" if rng.random() < 0.42 else "http"  # Many modern phishing sites use HTTPS
        token = f"{rng.randint(1000, 99999)}"

        if pattern == "brand_hyphen":
            host = f"{brand}-{action}-portal.{tld}"
            path = f"/{action}/auth.php?session={token}&verify=true"
            url = f"{scheme}://{host}{path}"
        elif pattern == "ip_host":
            ip = f"{rng.randint(11, 223)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
            port = f":{rng.choice([8080, 8443, 8888])}" if rng.random() < 0.35 else ""
            url = f"{scheme}://{ip}{port}/{brand}/{action}.html?id={token}"
        elif pattern == "deep_subdomain":
            url = (
                f"{scheme}://{brand}.com.{action}.security-check.{rng.choice(['service', 'portal', 'cloud'])}-{token}.{tld}"
                f"/confirm?user=client&token={token}"
            )
        elif pattern == "at_or_redirect":
            if rng.random() < 0.5:
                url = f"{scheme}://{brand}.com@{action}-node-{token}.{tld}/login?next=https://{brand}.com"
            else:
                url = f"{scheme}://{action}-{brand}.{tld}//redirect/https://{brand}.com/account/verify?id={token}"
        elif pattern == "shortener":
            short_host = rng.choice(["bit.ly", "tinyurl.com", "cutt.ly", "rb.gy", "is.gd"])
            slug = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=7))
            url = f"{scheme}://{short_host}/{slug}"
        else:
            if rng.random() < 0.5:
                url = f"{scheme}://xn--{brand[:4]}-{token}.{tld}/{action}?ref={token}"
            else:
                rand_dom = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=12))
                url = f"{scheme}://{rand_dom}.{tld}/{brand}/{action}.php?auth={token}"

        if url in seen_urls:
            continue
        seen_urls.add(url)

        # IP-based URLs have age 0; phishing domains are mostly newly registered (1 - 150 days),
        # with a small fraction on older compromised domains.
        if pattern == "ip_host":
            domain_age = 0
        elif rng.random() < 0.12:
            domain_age = int(np_rng.integers(200, 1500))
        else:
            domain_age = int(np_rng.integers(1, 140))

        rows.append({"url": url, "label": 1, "label_name": "phishing", "domain_age_days": domain_age})
        phish_idx += 1

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _normalize_labels(df: pd.DataFrame, label_col: str) -> pd.Series:
    """Normalize labels to binary integers: 1 = phishing, 0 = safe."""
    raw = df[label_col]
    if pd.api.types.is_numeric_dtype(raw):
        unique_vals = set(raw.dropna().astype(int).unique().tolist())
        # Classic UCI Phishing Websites dataset uses -1 (phishing) and 1 (safe)
        if unique_vals == {-1, 1}:
            return (raw.astype(int) == -1).astype(int)
        # UCI PhiUSIIL uses 1 = legitimate, 0 = phishing
        if "URLSimilarityIndex" in df.columns or "TLDLegitimateProb" in df.columns:
            return (raw.astype(int) == 0).astype(int)
        return (raw.astype(int) != 0).astype(int)

    text_vals = raw.astype(str).str.strip().str.lower()
    mapping = {
        "bad": 1,
        "phishing": 1,
        "phish": 1,
        "malicious": 1,
        "malware": 1,
        "defacement": 1,
        "spam": 1,
        "1": 1,
        "-1": 1,
        "good": 0,
        "safe": 0,
        "legitimate": 0,
        "benign": 0,
        "0": 0,
    }
    mapped = text_vals.map(mapping)
    if mapped.isna().any():
        unknown = sorted(text_vals[mapped.isna()].unique().tolist())
        raise ValueError(f"Unrecognized label values in '{label_col}': {unknown}")
    return mapped.astype(int)


def load_url_dataset(
    csv_path: Path | str | None = None,
    max_rows: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, bool]:
    """Load a URL dataset from CSV (or generate the built-in dataset if absent).

    Returns:
        (dataframe_with_url_and_label, has_domain_age_column)
    """
    path = Path(csv_path) if csv_path else DEFAULT_DATASET_PATH
    if not path.exists():
        if csv_path is not None and path.resolve() != DEFAULT_DATASET_PATH.resolve():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        generate_benchmark_dataset(path)

    df = pd.read_csv(path)
    url_col = _find_column(list(df.columns), ("url", "urls", "domain"))
    label_col = _find_column(list(df.columns), ("label", "status", "class", "target", "result", "type"))

    if url_col is None or label_col is None:
        raise ValueError(
            f"Could not detect URL and label columns in {path}. Found columns: {list(df.columns)}"
        )

    age_col = _find_column(list(df.columns), ("domain_age_days", "domain_age", "age_of_domain"))

    clean_df = pd.DataFrame()
    clean_df["url"] = df[url_col].astype(str).str.strip()
    clean_df["label"] = _normalize_labels(df, label_col)
    clean_df["label_name"] = np.where(clean_df["label"] == 1, "phishing", "safe")

    has_age = age_col is not None
    if age_col is not None:
        clean_df["domain_age_days"] = pd.to_numeric(df[age_col], errors="coerce")

    clean_df = clean_df[clean_df["url"].str.len() > 0].drop_duplicates(subset=["url"]).reset_index(drop=True)

    if max_rows is not None and len(clean_df) > max_rows:
        clean_df = clean_df.sample(n=max_rows, random_state=seed).reset_index(drop=True)

    return clean_df, has_age


def build_feature_matrix(
    df: pd.DataFrame,
    include_domain_age: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Extract feature matrix X and target vector y from a loaded URL dataframe."""
    has_age_col = "domain_age_days" in df.columns
    use_age = include_domain_age and has_age_col
    cols = list(FEATURE_COLUMNS if use_age else LEXICAL_FEATURE_COLUMNS)

    records: list[dict[str, float]] = []
    for row in df.itertuples(index=False):
        age_val: float | None = None
        if use_age:
            raw_age = getattr(row, "domain_age_days", None)
            if raw_age is not None and not pd.isna(raw_age) and float(raw_age) >= 0:
                age_val = float(raw_age)
        feats = extract_url_features(row.url, domain_age_days=age_val, live_whois=False)
        records.append({c: feats[c] for c in cols})

    feature_df = pd.DataFrame(records, columns=cols)
    # Impute any unknown domain ages with the median of known ages
    if use_age and "domain_age_days" in feature_df.columns:
        known_mask = feature_df["domain_age_known"] == 1.0
        median_age = float(feature_df.loc[known_mask, "domain_age_days"].median()) if known_mask.any() else 365.0
        feature_df.loc[~known_mask, "domain_age_days"] = median_age

    y = df["label"].to_numpy(dtype=int)
    return feature_df, y, cols
