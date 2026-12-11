"""Comparative feature analysis between phishing and safe URLs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import build_feature_matrix, load_url_dataset

CONTINUOUS_GROUPS: dict[str, tuple[str, ...]] = {
    "Length Features": ("url_length", "hostname_length", "path_length", "query_length"),
    "Special Characters & Digits": (
        "dot_count",
        "hyphen_count",
        "at_count",
        "question_count",
        "equal_count",
        "slash_count",
        "special_char_count",
        "special_char_ratio",
        "digit_count",
    ),
    "Lexical Complexity & Keywords": (
        "subdomain_count",
        "suspicious_keyword_count",
        "url_entropy",
        "hostname_entropy",
    ),
}

BINARY_RATE_FEATURES: tuple[tuple[str, str], ...] = (
    ("has_ip_address", "IP address in URL"),
    ("uses_https", "Uses HTTPS scheme"),
    ("has_https_in_domain_or_path", "'https' token inside domain/path"),
    ("has_double_slash_redirect", "Double-slash '//' redirect in path"),
    ("has_punycode", "Punycode ('xn--') domain"),
    ("is_shortener", "URL shortener service"),
    ("has_suspicious_tld", "High-risk / commonly abused TLD"),
)


def compute_feature_comparison(
    feature_df: pd.DataFrame,
    labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float] | None]:
    """Compare continuous stats, binary rates, and domain age for safe vs. phishing."""
    df = feature_df.copy()
    df["label"] = labels
    safe_df = df[df["label"] == 0]
    phish_df = df[df["label"] == 1]

    continuous_rows: list[dict[str, object]] = []
    for group_name, cols in CONTINUOUS_GROUPS.items():
        for col in cols:
            if col not in df.columns:
                continue
            s_vals = safe_df[col]
            p_vals = phish_df[col]
            s_mean = float(s_vals.mean())
            p_mean = float(p_vals.mean())
            diff = p_mean - s_mean
            continuous_rows.append(
                {
                    "group": group_name,
                    "feature": col,
                    "safe_mean": round(s_mean, 3),
                    "safe_median": round(float(s_vals.median()), 3),
                    "phishing_mean": round(p_mean, 3),
                    "phishing_median": round(float(p_vals.median()), 3),
                    "mean_diff": round(diff, 3),
                }
            )

    rate_rows: list[dict[str, object]] = []
    for col, desc in BINARY_RATE_FEATURES:
        if col not in df.columns:
            continue
        safe_pct = float(safe_df[col].mean()) * 100.0
        phish_pct = float(phish_df[col].mean()) * 100.0
        rate_rows.append(
            {
                "feature": col,
                "description": desc,
                "safe_pct": round(safe_pct, 2),
                "phishing_pct": round(phish_pct, 2),
                "diff_pct": round(phish_pct - safe_pct, 2),
            }
        )

    age_summary: dict[str, float] | None = None
    if "domain_age_days" in df.columns and "domain_age_known" in df.columns:
        safe_known = safe_df[safe_df["domain_age_known"] == 1.0]["domain_age_days"]
        phish_known = phish_df[phish_df["domain_age_known"] == 1.0]["domain_age_days"]
        if len(safe_known) > 0 and len(phish_known) > 0:
            age_summary = {
                "safe_mean_days": round(float(safe_known.mean()), 1),
                "safe_median_days": round(float(safe_known.median()), 1),
                "phishing_mean_days": round(float(phish_known.mean()), 1),
                "phishing_median_days": round(float(phish_known.median()), 1),
                "safe_new_domain_pct": round(float((safe_known < 180).mean()) * 100.0, 2),
                "phishing_new_domain_pct": round(float((phish_known < 180).mean()) * 100.0, 2),
            }

    return pd.DataFrame(continuous_rows), pd.DataFrame(rate_rows), age_summary


def format_analysis_report(
    total_urls: int,
    safe_count: int,
    phishing_count: int,
    continuous_df: pd.DataFrame,
    rates_df: pd.DataFrame,
    age_summary: dict[str, float] | None,
) -> str:
    """Render comparative feature analysis into Markdown."""
    lines = [
        "# Phishing vs. Safe URL Feature Analysis Report",
        "",
        f"- **Total URLs analyzed:** {total_urls}",
        f"- **Safe URLs (0):** {safe_count}",
        f"- **Phishing URLs (1):** {phishing_count}",
        "",
        "## 1. Length, Special Characters & Lexical Complexity",
        "| Category | Feature | Safe Mean | Safe Median | Phishing Mean | Phishing Median | Diff (Phish - Safe) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in continuous_df.itertuples(index=False):
        lines.append(
            f"| {row.group} | `{row.feature}` | {row.safe_mean:.3f} | {row.safe_median:.3f} | "
            f"{row.phishing_mean:.3f} | {row.phishing_median:.3f} | {row.mean_diff:+.3f} |"
        )

    lines.extend(
        [
            "",
            "## 2. IP in URL, Protocol & Obfuscation Indicators",
            "| Feature | Description | Safe (%) | Phishing (%) | Diff (% pts) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in rates_df.itertuples(index=False):
        lines.append(
            f"| `{row.feature}` | {row.description} | {row.safe_pct:.2f}% | "
            f"{row.phishing_pct:.2f}% | {row.diff_pct:+.2f}% |"
        )

    if age_summary is not None:
        lines.extend(
            [
                "",
                "## 3. Domain Age Comparison",
                "| Metric | Safe URLs | Phishing URLs |",
                "|---|---:|---:|",
                f"| Mean Domain Age (days) | {age_summary['safe_mean_days']:.1f} | {age_summary['phishing_mean_days']:.1f} |",
                f"| Median Domain Age (days) | {age_summary['safe_median_days']:.1f} | {age_summary['phishing_median_days']:.1f} |",
                f"| Newly Registered (< 180 days) | {age_summary['safe_new_domain_pct']:.2f}% | {age_summary['phishing_new_domain_pct']:.2f}% |",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "## 3. Domain Age Comparison",
                "_Dataset does not include a `domain_age_days` column. Use `--live-whois` during prediction or enrich the CSV to analyze domain age._",
            ]
        )

    return "\n".join(lines)


def run_analysis(
    csv_path: Path | str | None = None,
    output_report_path: Path | str | None = None,
    max_rows: int | None = None,
) -> str:
    """Load dataset, extract features, compare safe vs phishing URLs, and optionally save report."""
    df, has_age = load_url_dataset(csv_path, max_rows=max_rows)
    feature_df, labels, _ = build_feature_matrix(df, include_domain_age=has_age)
    continuous_df, rates_df, age_summary = compute_feature_comparison(feature_df, labels)

    safe_count = int(np.sum(labels == 0))
    phish_count = int(np.sum(labels == 1))
    report = format_analysis_report(
        total_urls=len(df),
        safe_count=safe_count,
        phishing_count=phish_count,
        continuous_df=continuous_df,
        rates_df=rates_df,
        age_summary=age_summary,
    )

    if output_report_path is not None:
        out_path = Path(output_report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")

    return report
