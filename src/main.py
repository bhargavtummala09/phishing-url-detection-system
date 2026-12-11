"""CLI entrypoint for Phishing URL Detection (analysis, training, prediction)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

from src.analyze import run_analysis
from src.dataset import DEFAULT_DATASET_PATH, build_feature_matrix, load_url_dataset
from src.ml_models import (
    DecisionTreeClassifier,
    EvaluationReport,
    LogisticRegression,
    PhishingDetectorPipeline,
    RandomForestClassifier,
    evaluate_classifier,
    format_accuracy_report,
    stratified_train_test_split,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "phishing_detector.pkl"
DEFAULT_ANALYSIS_REPORT = PROJECT_ROOT / "reports" / "feature_analysis_report.md"
DEFAULT_ACCURACY_REPORT = PROJECT_ROOT / "reports" / "accuracy_report.md"


def train_and_evaluate(
    csv_path: Path | str | None = None,
    model_out: Path | str = DEFAULT_MODEL_PATH,
    report_out: Path | str = DEFAULT_ACCURACY_REPORT,
    test_size: float = 0.2,
    lexical_only: bool = False,
    max_rows: int | None = None,
    seed: int = 42,
) -> tuple[PhishingDetectorPipeline, str]:
    """Train Logistic Regression, Decision Tree, and Random Forest and save the best."""
    df, has_age = load_url_dataset(csv_path, max_rows=max_rows, seed=seed)
    include_age = has_age and not lexical_only
    feature_df, y, feature_cols = build_feature_matrix(df, include_domain_age=include_age)

    X = feature_df.to_numpy(dtype=np.float64)
    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    candidates = [
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=40, max_depth=12, min_samples_split=4, max_features="sqrt", random_state=seed
            ),
        ),
        ("Decision Tree", DecisionTreeClassifier(max_depth=10, min_samples_split=4, random_state=seed)),
        ("Logistic Regression", LogisticRegression(c_reg=1.0, max_iter=500)),
    ]

    trained_models: dict[str, object] = {}
    reports: list[EvaluationReport] = []
    for name, clf in candidates:
        clf.fit(X_train, y_train)
        trained_models[name] = clf
        reports.append(evaluate_classifier(clf, name, X_test, y_test, feature_cols))

    best_report = max(reports, key=lambda r: (r.f1, r.accuracy, r.roc_auc))
    best_model = trained_models[best_report.model_name]

    median_age = 365.0
    if "domain_age_days" in feature_df.columns:
        median_age = float(feature_df["domain_age_days"].median())

    pipeline = PhishingDetectorPipeline(
        model=best_model,
        model_name=best_report.model_name,
        feature_columns=feature_cols,
        median_domain_age=median_age,
        evaluation_reports=reports,
    )
    pipeline.save(model_out)

    report_md = format_accuracy_report(reports)
    out_file = Path(report_out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(report_md, encoding="utf-8")

    return pipeline, report_md


def _print_prediction(result: dict[str, object]) -> None:
    label = str(result["prediction"]).upper()
    prob = float(result["phishing_probability"]) * 100.0
    conf = float(result["confidence"]) * 100.0
    feats = result["features"]
    assert isinstance(feats, dict)
    age_display = (
        f"{int(feats['domain_age_days'])} days" if feats.get("domain_age_known", 0) > 0 else "unknown (imputed)"
    )

    print(f"\nURL        : {result['url']}")
    print(f"Prediction : {label} (confidence: {conf:.2f}%, phishing risk: {prob:.2f}%)")
    print(
        f"Key Stats  : len={int(feats['url_length'])}, dots={int(feats['dot_count'])}, "
        f"hyphens={int(feats['hyphen_count'])}, ip={int(feats['has_ip_address'])}, "
        f"https={int(feats['uses_https'])}, keywords={int(feats['suspicious_keyword_count'])}, "
        f"domain_age={age_display}"
    )
    print("Signals    :")
    for sig in result["signals"]:
        print(f"  - {sig}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phishing URL Detection CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Compare phishing vs safe URL features")
    p_analyze.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH, help="Path to URL CSV dataset")
    p_analyze.add_argument("--out", type=Path, default=DEFAULT_ANALYSIS_REPORT, help="Output markdown report path")
    p_analyze.add_argument("--max-rows", type=int, default=None, help="Optional max rows to sample")

    p_train = sub.add_parser("train", help="Train classifiers and generate accuracy report")
    p_train.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH, help="Path to URL CSV dataset")
    p_train.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Saved pipeline path")
    p_train.add_argument("--report-out", type=Path, default=DEFAULT_ACCURACY_REPORT, help="Accuracy report path")
    p_train.add_argument("--test-size", type=float, default=0.2, help="Test split fraction (default 0.2)")
    p_train.add_argument("--lexical-only", action="store_true", help="Ignore domain_age_days during training")
    p_train.add_argument("--max-rows", type=int, default=None, help="Optional max rows to sample")

    p_pred = sub.add_parser("predict", help="Predict whether one or more URLs are safe or phishing")
    p_pred.add_argument("urls", nargs="+", help="One or more URLs to classify")
    p_pred.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to trained model")
    p_pred.add_argument("--domain-age", type=float, default=None, help="Optional known domain age in days")
    p_pred.add_argument("--live-whois", action="store_true", help="Query RDAP online for domain age")
    p_pred.add_argument("--json", action="store_true", help="Output JSON instead of formatted text")

    p_all = sub.add_parser("run-all", help="Run analysis, training, accuracy report, and sample predictions")
    p_all.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH, help="Path to URL CSV dataset")
    p_all.add_argument("--max-rows", type=int, default=None, help="Optional max rows to sample")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        report = run_analysis(csv_path=args.data, output_report_path=args.out, max_rows=args.max_rows)
        print(report)
        print(f"\nSaved feature analysis report to: {args.out}")
        return 0

    if args.command == "train":
        _, report = train_and_evaluate(
            csv_path=args.data,
            model_out=args.model_out,
            report_out=args.report_out,
            test_size=args.test_size,
            lexical_only=args.lexical_only,
            max_rows=args.max_rows,
        )
        print(report)
        print(f"\nSaved trained model to: {args.model_out}")
        print(f"Saved accuracy report to: {args.report_out}")
        return 0

    if args.command == "predict":
        if not args.model.exists():
            print(f"Model not found at {args.model}. Training default model first...", file=sys.stderr)
            train_and_evaluate()
        pipeline = PhishingDetectorPipeline.load(args.model)
        results = [
            pipeline.predict_url(url, domain_age_days=args.domain_age, live_whois=args.live_whois)
            for url in args.urls
        ]
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            for res in results:
                _print_prediction(res)
        return 0

    if args.command == "run-all":
        analysis_report = run_analysis(
            csv_path=args.data,
            output_report_path=DEFAULT_ANALYSIS_REPORT,
            max_rows=args.max_rows,
        )
        print(analysis_report)
        print("\n" + "=" * 72 + "\n")
        pipeline, acc_report = train_and_evaluate(
            csv_path=args.data,
            model_out=DEFAULT_MODEL_PATH,
            report_out=DEFAULT_ACCURACY_REPORT,
            max_rows=args.max_rows,
        )
        print(acc_report)
        print("\n" + "=" * 72 + "\nSample Predictions:")
        sample_cases = [
            ("https://www.github.com/python/cpython", 6500.0),
            ("https://docs.python.org/3/library/urllib.parse.html", 8000.0),
            ("http://192.168.45.12/paypal-verify/login.php?session=98123", 0.0),
            ("http://secure-paypal-login.verify-account.xyz/auth?token=4821", 12.0),
        ]
        for url, age in sample_cases:
            _print_prediction(pipeline.predict_url(url, domain_age_days=age))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
