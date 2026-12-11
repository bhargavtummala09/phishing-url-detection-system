"""Unit and integration tests for Phishing URL Detection."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.analyze import run_analysis
from src.dataset import generate_benchmark_dataset, load_url_dataset
from src.features import extract_url_features
from src.main import train_and_evaluate
from src.ml_models import PhishingDetectorPipeline
from src.string_algorithms import (
    AhoCorasickMatcher,
    count_char_frequencies,
    has_ip_address,
    is_obfuscated_ip,
    is_valid_ipv4,
    shannon_entropy,
)


class TestStringAlgorithms(unittest.TestCase):
    def test_aho_corasick_matches(self) -> None:
        matcher = AhoCorasickMatcher(["login", "verify", "paypal", "secure"])
        found = matcher.find_matches("http://PAYPAL-Verify.example.com/login-check")
        self.assertEqual(found, ["login", "paypal", "verify"])
        self.assertEqual(matcher.find_matches("https://wikipedia.org/wiki/Python"), [])

    def test_ip_detection(self) -> None:
        self.assertTrue(is_valid_ipv4("192.168.1.1"))
        self.assertFalse(is_valid_ipv4("256.1.1.1"))
        self.assertFalse(is_valid_ipv4("192.168.01.1"))
        self.assertTrue(is_obfuscated_ip("0x7f000001"))
        self.assertTrue(is_obfuscated_ip("3232235777"))
        self.assertTrue(has_ip_address("[2001:db8::1]"))
        self.assertFalse(has_ip_address("docs.python.org"))

    def test_entropy_and_char_counts(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertGreater(shannon_entropy("a9x7k2q8m4"), shannon_entropy("aaaaaaaaaa"))
        counts = count_char_frequencies("https://a-b.com/path?x=1&y=2")
        self.assertEqual(counts["dots"], 1)
        self.assertEqual(counts["hyphens"], 1)
        self.assertEqual(counts["questions"], 1)
        self.assertEqual(counts["equals"], 2)
        self.assertEqual(counts["ampersands"], 1)
        self.assertEqual(counts["digits"], 2)


class TestFeatureExtractor(unittest.TestCase):
    def test_phishing_vs_safe_features(self) -> None:
        phish = extract_url_features(
            "http://192.168.10.25/paypal-verify/login.php?user=1@evil.tk",
            domain_age_days=0,
        )
        safe = extract_url_features("https://www.python.org/downloads/", domain_age_days=8000)

        self.assertEqual(phish["has_ip_address"], 1.0)
        self.assertEqual(safe["has_ip_address"], 0.0)
        self.assertEqual(phish["at_count"], 1.0)
        self.assertEqual(phish["uses_https"], 0.0)
        self.assertEqual(safe["uses_https"], 1.0)
        self.assertGreater(phish["suspicious_keyword_count"], safe["suspicious_keyword_count"])
        self.assertEqual(phish["is_new_domain"], 1.0)
        self.assertEqual(safe["is_new_domain"], 0.0)


class TestDatasetAndPipeline(unittest.TestCase):
    def test_kaggle_csv_loading_and_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "kaggle_sample.csv"
            generate_benchmark_dataset(csv_path, n_samples=160, seed=7)

            df, has_age = load_url_dataset(csv_path)
            self.assertEqual(len(df), 160)
            self.assertTrue(has_age)
            self.assertEqual(set(df["label"].unique()), {0, 1})

            analysis_md = run_analysis(csv_path, tmp_dir / "analysis.md")
            self.assertIn("Phishing vs. Safe URL Feature Analysis Report", analysis_md)
            self.assertIn("Domain Age Comparison", analysis_md)

            model_path = tmp_dir / "model.pkl"
            report_path = tmp_dir / "accuracy.md"
            pipeline, acc_md = train_and_evaluate(
                csv_path=csv_path,
                model_out=model_path,
                report_out=report_path,
                test_size=0.25,
                seed=7,
            )
            self.assertIn("Confusion Matrix", acc_md)
            best = max(pipeline.evaluation_reports, key=lambda r: r.accuracy)
            self.assertGreaterEqual(best.accuracy, 0.85)

            loaded = PhishingDetectorPipeline.load(model_path)
            phish_pred = loaded.predict_url(
                "http://198.51.100.42/paypal-login/verify.php?session=12345",
                domain_age_days=0.0,
            )
            safe_pred = loaded.predict_url("https://github.com/python/cpython", domain_age_days=5500.0)
            self.assertEqual(phish_pred["prediction"], "phishing")
            self.assertEqual(safe_pred["prediction"], "safe")


if __name__ == "__main__":
    unittest.main()
