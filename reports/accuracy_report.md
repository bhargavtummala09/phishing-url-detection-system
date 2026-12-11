# Phishing URL Classifier — Accuracy Report

| Model | Accuracy | Precision (Phishing) | Recall (Phishing) | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 100.00% | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Decision Tree | 98.12% | 0.9639 | 1.0000 | 0.9816 | 0.9813 |
| Logistic Regression | 100.00% | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Best Model: Random Forest

### Classification Breakdown
| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Safe (0) | 1.0000 | 1.0000 | 1.0000 | 80 |
| Phishing (1) | 1.0000 | 1.0000 | 1.0000 | 80 |

### Confusion Matrix (rows = actual, cols = predicted)
| | Predicted Safe (0) | Predicted Phishing (1) |
|---|---:|---:|
| **Actual Safe (0)** | 80 (TN) | 0 (FP) |
| **Actual Phishing (1)** | 0 (FN) | 80 (TP) |

### Top Predictive Features
| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `domain_age_days` | 0.2034 |
| 2 | `is_new_domain` | 0.1264 |
| 3 | `digit_ratio` | 0.1013 |
| 4 | `digit_count` | 0.0861 |
| 5 | `subdomain_count` | 0.0834 |
| 6 | `hostname_entropy` | 0.0477 |
| 7 | `suspicious_keyword_count` | 0.0458 |
| 8 | `hyphen_count` | 0.0456 |
| 9 | `url_length` | 0.0346 |
| 10 | `hostname_length` | 0.0271 |