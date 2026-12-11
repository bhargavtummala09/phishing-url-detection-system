# Phishing URL Detection

Implementation of **Phishing URL Detection** covering **DSA I (Strings)**, **Cybersecurity**, and **Machine Learning**.

## Features Implemented
- **DSA I (Strings)** ([src/string_algorithms.py](src/string_algorithms.py)):
  - **Aho-Corasick Automaton** for linear-time $O(N)$ multi-pattern suspicious keyword matching (`login`, `verify`, `paypal`, `webscr`, etc.)
  - **Manual IPv4, Hex/Octal/Integer Obfuscated IP, and IPv6 Parser**
  - **Shannon Entropy** over character frequency distributions
  - **Single-pass character & special-symbol counter**
- **URL Feature Extractor** ([src/features.py](src/features.py)):
  - **Length features**: `url_length`, `hostname_length`, `path_length`, `query_length`
  - **Special characters**: dots, hyphens, `@`, `?`, `=`, `&`, `_`, `%`, `/`, ratios, digits, `//` redirect
  - **IP in URL & obfuscation**: IPv4/IPv6/hex IP, Punycode (`xn--`), URL shorteners, suspicious TLDs
  - **Domain age**: supports dataset-provided `domain_age_days` and optional live RDAP lookup (`--live-whois`)
- **Comparative Analysis** ([src/analyze.py](src/analyze.py)):
  - Compares phishing vs. safe URLs across length, special characters, IP presence, HTTPS usage, and domain age.
- **ML Classifiers & Accuracy Report** ([src/ml_models.py](src/ml_models.py)):
  - Trains & compares **Logistic Regression**, **Decision Tree**, and **Random Forest** (built on NumPy & SciPy), outputting Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, and top predictive features.
- **Dataset Compatibility** ([src/dataset.py](src/dataset.py)):
  - Includes a built-in realistic 800-URL dataset (`data/phishing_urls.csv`) and directly loads **Kaggle** (`URL, Label`) or **UCI** phishing CSV files via `--data path/to/dataset.csv`.

## Output Previews

### Interactive Streamlit UI
![Streamlit Phishing URL Detector](screenshots/streamlit_dashboard.png)

### Phishing vs. Safe URL Feature Analysis
![Feature Analysis Chart](screenshots/feature_analysis_chart.png)

### Model Accuracy Report & CLI Predictions
![Accuracy Report and CLI Output](screenshots/accuracy_and_cli_output.png)

## Quick Start
```bash
# Run analysis, model training, accuracy report, and sample predictions
python -m src.main run-all

# Classify specific URLs
python -m src.main predict "https://github.com/python/cpython" "http://192.168.1.50/paypal-login/verify.php"

# Use your own Kaggle or UCI CSV
python -m src.main analyze --data path/to/phishing_site_urls.csv
python -m src.main train --data path/to/phishing_site_urls.csv --max-rows 20000

# Optional interactive Streamlit dashboard
streamlit run app.py
```

## Run Tests
```bash
python -m unittest discover -s tests -v
```
