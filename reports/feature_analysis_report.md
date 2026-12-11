# Phishing vs. Safe URL Feature Analysis Report

- **Total URLs analyzed:** 800
- **Safe URLs (0):** 400
- **Phishing URLs (1):** 400

## 1. Length, Special Characters & Lexical Complexity
| Category | Feature | Safe Mean | Safe Median | Phishing Mean | Phishing Median | Diff (Phish - Safe) |
|---|---|---:|---:|---:|---:|---:|
| Length Features | `url_length` | 53.725 | 52.000 | 73.373 | 77.000 | +19.648 |
| Length Features | `hostname_length` | 15.275 | 15.000 | 29.113 | 26.000 | +13.838 |
| Length Features | `path_length` | 16.685 | 14.000 | 17.887 | 16.000 | +1.203 |
| Length Features | `query_length` | 12.920 | 0.000 | 17.015 | 23.000 | +4.095 |
| Special Characters & Digits | `dot_count` | 2.147 | 2.000 | 2.928 | 2.000 | +0.780 |
| Special Characters & Digits | `hyphen_count` | 0.403 | 0.000 | 2.118 | 2.000 | +1.715 |
| Special Characters & Digits | `at_count` | 0.000 | 0.000 | 0.062 | 0.000 | +0.062 |
| Special Characters & Digits | `question_count` | 0.398 | 0.000 | 0.915 | 1.000 | +0.518 |
| Special Characters & Digits | `equal_count` | 0.865 | 0.000 | 1.448 | 2.000 | +0.583 |
| Special Characters & Digits | `slash_count` | 3.882 | 4.000 | 3.962 | 4.000 | +0.080 |
| Special Characters & Digits | `special_char_count` | 9.953 | 9.000 | 13.140 | 15.000 | +3.188 |
| Special Characters & Digits | `special_char_ratio` | 0.189 | 0.185 | 0.186 | 0.174 | -0.003 |
| Special Characters & Digits | `digit_count` | 1.492 | 0.000 | 8.245 | 7.000 | +6.752 |
| Lexical Complexity & Keywords | `subdomain_count` | 0.960 | 1.000 | 0.880 | 0.000 | -0.080 |
| Lexical Complexity & Keywords | `suspicious_keyword_count` | 0.570 | 0.000 | 2.933 | 3.000 | +2.363 |
| Lexical Complexity & Keywords | `url_entropy` | 4.268 | 4.264 | 4.540 | 4.598 | +0.272 |
| Lexical Complexity & Keywords | `hostname_entropy` | 3.300 | 3.331 | 3.656 | 3.847 | +0.356 |

## 2. IP in URL, Protocol & Obfuscation Indicators
| Feature | Description | Safe (%) | Phishing (%) | Diff (% pts) |
|---|---|---:|---:|---:|
| `has_ip_address` | IP address in URL | 0.00% | 16.75% | +16.75% |
| `uses_https` | Uses HTTPS scheme | 89.50% | 39.00% | -50.50% |
| `has_https_in_domain_or_path` | 'https' token inside domain/path | 6.75% | 11.25% | +4.50% |
| `has_double_slash_redirect` | Double-slash '//' redirect in path | 0.00% | 11.25% | +11.25% |
| `has_punycode` | Punycode ('xn--') domain | 0.00% | 4.50% | +4.50% |
| `is_shortener` | URL shortener service | 0.00% | 8.50% | +8.50% |
| `has_suspicious_tld` | High-risk / commonly abused TLD | 0.00% | 50.50% | +50.50% |

## 3. Domain Age Comparison
| Metric | Safe URLs | Phishing URLs |
|---|---:|---:|
| Mean Domain Age (days) | 4609.2 | 149.0 |
| Median Domain Age (days) | 4594.5 | 71.0 |
| Newly Registered (< 180 days) | 4.25% | 88.25% |