"""Machine Learning classifiers and evaluation metrics built on NumPy & SciPy.

Implements:
- Stratified train/test split & StandardScaler
- L2-regularized Logistic Regression (L-BFGS-B optimization)
- CART Decision Tree Classifier (Gini impurity)
- Random Forest Classifier (bootstrap aggregating + feature subsampling)
- Classification metrics (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix)
- End-to-end PhishingDetectorPipeline for single-URL prediction & persistence
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.features import explain_url_signals, extract_url_features


def stratified_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split arrays into stratified train and test subsets."""
    rng = np.random.default_rng(random_state)
    train_idx: list[int] = []
    test_idx: list[int] = []

    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n_test = max(1, int(round(len(cls_indices) * test_size)))
        test_idx.extend(cls_indices[:n_test].tolist())
        train_idx.extend(cls_indices[n_test:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


class StandardScaler:
    """Standardize features by removing the mean and scaling to unit variance."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> StandardScaler:
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform.")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class LogisticRegression:
    """L2-regularized binary Logistic Regression solved with L-BFGS-B."""

    def __init__(self, c_reg: float = 1.0, max_iter: int = 500) -> None:
        self.c_reg = c_reg
        self.max_iter = max_iter
        self.scaler = StandardScaler()
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegression:
        X_scaled = self.scaler.fit_transform(X.astype(np.float64))
        y_float = y.astype(np.float64)
        n_samples, n_features = X_scaled.shape
        reg_strength = 1.0 / max(self.c_reg, 1e-6)

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            logits = X_scaled @ w + b
            probs = _sigmoid(logits)
            eps = 1e-12
            bce = -np.mean(y_float * np.log(probs + eps) + (1.0 - y_float) * np.log(1.0 - probs + eps))
            l2 = 0.5 * (reg_strength / n_samples) * float(np.sum(w * w))
            error = (probs - y_float) / n_samples
            grad_w = X_scaled.T @ error + (reg_strength / n_samples) * w
            grad_b = float(np.sum(error))
            return float(bce + l2), np.concatenate([grad_w, [grad_b]])

        init_params = np.zeros(n_features + 1, dtype=np.float64)
        res = minimize(
            loss_and_grad,
            init_params,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        self.weights_ = res.x[:-1]
        self.bias_ = float(res.x[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Model must be fitted before predict_proba.")
        X_scaled = self.scaler.transform(X.astype(np.float64))
        p1 = _sigmoid(X_scaled @ self.weights_ + self.bias_)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    @property
    def feature_importances_(self) -> np.ndarray:
        if self.weights_ is None:
            return np.array([])
        abs_w = np.abs(self.weights_)
        total = float(np.sum(abs_w))
        return abs_w / total if total > 0 else abs_w


@dataclass
class _TreeNode:
    feature_idx: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    prob_positive: float = 0.5


class DecisionTreeClassifier:
    """CART binary Decision Tree using Gini impurity."""

    def __init__(
        self,
        max_depth: int = 10,
        min_samples_split: int = 4,
        max_features: int | str | None = None,
        random_state: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.root_: _TreeNode | None = None
        self.n_features_: int = 0
        self.feature_importances_: np.ndarray = np.array([])

    def _resolve_max_features(self, n_features: int) -> int:
        if self.max_features is None:
            return n_features
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        return min(n_features, max(1, int(self.max_features)))

    @staticmethod
    def _gini(n_pos: float, n_total: float) -> float:
        if n_total <= 0:
            return 0.0
        p1 = n_pos / n_total
        return 1.0 - p1 * p1 - (1.0 - p1) * (1.0 - p1)

    def _best_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[int | None, float | None, float]:
        n_samples, n_features = X.shape
        total_pos = float(np.sum(y))
        parent_gini = self._gini(total_pos, float(n_samples))
        if parent_gini == 0.0:
            return None, None, 0.0

        k = self._resolve_max_features(n_features)
        feat_indices = (
            rng.choice(n_features, size=k, replace=False) if k < n_features else np.arange(n_features)
        )

        best_gain = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None

        for feat in feat_indices:
            col = X[:, feat]
            order = np.argsort(col, kind="mergesort")
            sorted_x = col[order]
            sorted_y = y[order]

            # Valid split points are where sorted_x changes value
            diff_mask = sorted_x[1:] != sorted_x[:-1]
            if not np.any(diff_mask):
                continue

            cum_pos = np.cumsum(sorted_y)[:-1]
            left_counts = np.arange(1, n_samples, dtype=np.float64)
            right_counts = n_samples - left_counts

            left_pos = cum_pos
            right_pos = total_pos - left_pos

            p_left = left_pos / left_counts
            p_right = right_pos / right_counts

            gini_left = 1.0 - p_left * p_left - (1.0 - p_left) * (1.0 - p_left)
            gini_right = 1.0 - p_right * p_right - (1.0 - p_right) * (1.0 - p_right)

            weighted_gini = (left_counts / n_samples) * gini_left + (right_counts / n_samples) * gini_right
            gains = parent_gini - weighted_gini
            gains[~diff_mask] = -1.0

            idx = int(np.argmax(gains))
            if gains[idx] > best_gain:
                best_gain = float(gains[idx])
                best_feat = int(feat)
                best_thresh = float(0.5 * (sorted_x[idx] + sorted_x[idx + 1]))

        return best_feat, best_thresh, best_gain

    def _build_tree(
        self,
        X: np.ndarray,
        y: np.ndarray,
        depth: int,
        rng: np.random.Generator,
        importances: np.ndarray,
        total_samples: int,
    ) -> _TreeNode:
        n_samples = len(y)
        prob_pos = float(np.mean(y)) if n_samples > 0 else 0.5

        if depth >= self.max_depth or n_samples < self.min_samples_split or prob_pos in (0.0, 1.0):
            return _TreeNode(prob_positive=prob_pos)

        feat, thresh, gain = self._best_split(X, y, rng)
        if feat is None or thresh is None or gain <= 1e-9:
            return _TreeNode(prob_positive=prob_pos)

        left_mask = X[:, feat] <= thresh
        right_mask = ~left_mask
        if not np.any(left_mask) or not np.any(right_mask):
            return _TreeNode(prob_positive=prob_pos)

        importances[feat] += (n_samples / total_samples) * gain
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1, rng, importances, total_samples)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1, rng, importances, total_samples)
        return _TreeNode(
            feature_idx=feat,
            threshold=thresh,
            left=left_child,
            right=right_child,
            prob_positive=prob_pos,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifier:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        self.n_features_ = X_arr.shape[1]
        importances = np.zeros(self.n_features_, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        self.root_ = self._build_tree(X_arr, y_arr, 0, rng, importances, len(y_arr))
        total = float(np.sum(importances))
        self.feature_importances_ = importances / total if total > 0 else importances
        return self

    def _predict_row(self, row: np.ndarray) -> float:
        node = self.root_
        while node is not None and node.feature_idx is not None and node.threshold is not None:
            if row[node.feature_idx] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.prob_positive if node is not None else 0.5

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.root_ is None:
            raise RuntimeError("DecisionTreeClassifier must be fitted before predict_proba.")
        X_arr = np.asarray(X, dtype=np.float64)
        p1 = np.array([self._predict_row(row) for row in X_arr], dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


class RandomForestClassifier:
    """Ensemble of bootstrapped Decision Trees with random feature subsampling."""

    def __init__(
        self,
        n_estimators: int = 40,
        max_depth: int = 12,
        min_samples_split: int = 4,
        max_features: int | str | None = "sqrt",
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.trees_: list[DecisionTreeClassifier] = []
        self.feature_importances_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestClassifier:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X_arr.shape
        rng = np.random.default_rng(self.random_state)

        self.trees_ = []
        importances = np.zeros(n_features, dtype=np.float64)

        for i in range(self.n_estimators):
            sample_idx = rng.integers(0, n_samples, size=n_samples)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                random_state=int(rng.integers(0, 1_000_000)) + i,
            )
            tree.fit(X_arr[sample_idx], y_arr[sample_idx])
            self.trees_.append(tree)
            importances += tree.feature_importances_

        importances /= max(1, len(self.trees_))
        total = float(np.sum(importances))
        self.feature_importances_ = importances / total if total > 0 else importances
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.trees_:
            raise RuntimeError("RandomForestClassifier must be fitted before predict_proba.")
        probs = np.mean([tree.predict_proba(X) for tree in self.trees_], axis=0)
        return probs

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


@dataclass
class EvaluationReport:
    """Structured classification metrics and confusion matrix."""

    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    confusion_matrix: list[list[int]]
    support_safe: int
    support_phishing: int
    safe_precision: float
    safe_recall: float
    safe_f1: float
    top_features: list[tuple[str, float]] = field(default_factory=list)


def compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute ROC-AUC using exact trapezoidal integration."""
    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(-y_scores, kind="mergesort")
    y_sorted = y_true[order]
    scores_sorted = y_scores[order]

    # Group ties so equal scores step diagonally
    distinct_idx = np.where(np.diff(scores_sorted))[0]
    threshold_idx = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[threshold_idx]
    fps = (1 + threshold_idx) - tps

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    return float(np.trapezoid(tpr, fpr))


def evaluate_classifier(
    model: Any,
    model_name: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
) -> EvaluationReport:
    """Evaluate a fitted binary classifier on test data."""
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    tn = int(np.sum((y_test == 0) & (preds == 0)))
    fp = int(np.sum((y_test == 0) & (preds == 1)))
    fn = int(np.sum((y_test == 1) & (preds == 0)))
    tp = int(np.sum((y_test == 1) & (preds == 1)))

    total = tn + fp + fn + tp
    accuracy = (tp + tn) / total if total else 0.0

    prec_phish = tp / (tp + fp) if (tp + fp) else 0.0
    rec_phish = tp / (tp + fn) if (tp + fn) else 0.0
    f1_phish = (2 * prec_phish * rec_phish / (prec_phish + rec_phish)) if (prec_phish + rec_phish) else 0.0

    prec_safe = tn / (tn + fn) if (tn + fn) else 0.0
    rec_safe = tn / (tn + fp) if (tn + fp) else 0.0
    f1_safe = (2 * prec_safe * rec_safe / (prec_safe + rec_safe)) if (prec_safe + rec_safe) else 0.0

    roc_auc = compute_roc_auc(y_test, probs)

    importances = getattr(model, "feature_importances_", None)
    top_features: list[tuple[str, float]] = []
    if importances is not None and len(importances) == len(feature_names):
        ranked = sorted(zip(feature_names, importances.tolist()), key=lambda x: x[1], reverse=True)
        top_features = [(name, round(float(score), 4)) for name, score in ranked[:10]]

    return EvaluationReport(
        model_name=model_name,
        accuracy=round(accuracy, 4),
        precision=round(prec_phish, 4),
        recall=round(rec_phish, 4),
        f1=round(f1_phish, 4),
        roc_auc=round(roc_auc, 4),
        confusion_matrix=[[tn, fp], [fn, tp]],
        support_safe=tn + fp,
        support_phishing=tp + fn,
        safe_precision=round(prec_safe, 4),
        safe_recall=round(rec_safe, 4),
        safe_f1=round(f1_safe, 4),
        top_features=top_features,
    )


def format_accuracy_report(reports: list[EvaluationReport]) -> str:
    """Format one or more evaluation reports into a readable Markdown/text summary."""
    lines = ["# Phishing URL Classifier — Accuracy Report", ""]
    lines.append("| Model | Accuracy | Precision (Phishing) | Recall (Phishing) | F1-Score | ROC-AUC |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for rep in reports:
        lines.append(
            f"| {rep.model_name} | {rep.accuracy * 100:.2f}% | {rep.precision:.4f} | "
            f"{rep.recall:.4f} | {rep.f1:.4f} | {rep.roc_auc:.4f} |"
        )

    best = max(reports, key=lambda r: (r.f1, r.accuracy, r.roc_auc))
    cm = best.confusion_matrix
    lines.extend(
        [
            "",
            f"## Best Model: {best.model_name}",
            "",
            "### Classification Breakdown",
            "| Class | Precision | Recall | F1-Score | Support |",
            "|---|---:|---:|---:|---:|",
            f"| Safe (0) | {best.safe_precision:.4f} | {best.safe_recall:.4f} | {best.safe_f1:.4f} | {best.support_safe} |",
            f"| Phishing (1) | {best.precision:.4f} | {best.recall:.4f} | {best.f1:.4f} | {best.support_phishing} |",
            "",
            "### Confusion Matrix (rows = actual, cols = predicted)",
            "| | Predicted Safe (0) | Predicted Phishing (1) |",
            "|---|---:|---:|",
            f"| **Actual Safe (0)** | {cm[0][0]} (TN) | {cm[0][1]} (FP) |",
            f"| **Actual Phishing (1)** | {cm[1][0]} (FN) | {cm[1][1]} (TP) |",
        ]
    )

    if best.top_features:
        lines.extend(["", "### Top Predictive Features", "| Rank | Feature | Importance |", "|---:|---|---:|"])
        for idx, (feat, score) in enumerate(best.top_features, start=1):
            lines.append(f"| {idx} | `{feat}` | {score:.4f} |")

    return "\n".join(lines)


@dataclass
class PhishingDetectorPipeline:
    """Serializable pipeline bundling feature schema, imputation, and trained classifier."""

    model: Any
    model_name: str
    feature_columns: list[str]
    median_domain_age: float = 365.0
    evaluation_reports: list[EvaluationReport] = field(default_factory=list)

    def predict_url(
        self,
        url: str,
        domain_age_days: float | None = None,
        live_whois: bool = False,
    ) -> dict[str, Any]:
        """Extract features from a single URL and classify it as safe or phishing."""
        raw_features = extract_url_features(url, domain_age_days=domain_age_days, live_whois=live_whois)
        model_features = dict(raw_features)
        if "domain_age_days" in self.feature_columns and model_features["domain_age_known"] == 0.0:
            model_features["domain_age_days"] = self.median_domain_age

        X = np.array([[model_features[col] for col in self.feature_columns]], dtype=np.float64)
        probs = self.model.predict_proba(X)[0]
        phishing_prob = float(probs[1])
        label = "phishing" if phishing_prob >= 0.5 else "safe"
        confidence = phishing_prob if label == "phishing" else float(probs[0])

        return {
            "url": url,
            "prediction": label,
            "phishing_probability": round(phishing_prob, 4),
            "confidence": round(confidence, 4),
            "features": raw_features,
            "signals": explain_url_signals(url, raw_features),
        }

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: Path | str) -> PhishingDetectorPipeline:
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected PhishingDetectorPipeline, got {type(obj).__name__}")
        return obj
