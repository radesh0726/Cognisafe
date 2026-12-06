# Datasets

## URL model: PhiUSIIL Phishing URL Dataset
- Source: UCI Machine Learning Repository, id 967 (https://archive.ics.uci.edu/dataset/967)
- Licence: CC BY 4.0. Credit: Prasad, A. & Chandra, S. (2024), PhiUSIIL Phishing URL (Website), UCI ML Repository, https://doi.org/10.1016/j.cose.2023.103545
- Contents: 134,850 legitimate and 100,945 phishing URLs (235,795 rows before our cleaning).
- Labels in source: 1 = legitimate, 0 = phishing. prepare_url_data.py converts to is_phishing (1 = phishing).
- We use only the URL and label columns; the other columns are page-content features we cannot compute from a URL alone.

### Limitations
- Legitimate and phishing URLs were collected by different methods, so a model may learn collection artifacts rather than phishing itself.
- The phishing share (about 43%) is far higher than in real traffic, so real-world precision will be lower than test precision.
- Phishing URLs go stale quickly; the data is a snapshot and will age.
- Splits are grouped by registered domain and exact duplicates are removed, but near-duplicates (the same phishing kit on different domains) can remain.
- Scores are not calibrated probabilities.
- **Measured shortcut (found in Phase 11):** in the cleaned data, 100% of legitimate URLs start with
  `https://www.` and 0% have a path, while phishing URLs have a path in 28% of rows and start with
  `www.` in 41.8%. A model can score very highly by learning this, not phishing itself.
  Our first model scored 99.57% F1 for this reason. After removing `www.` and everything after the
  domain, it scored 76.93% F1 (6.96% false-positive rate, 32.19% false-negative rate).
- **Subdomain bias:** the legitimate side has no subdomains, so the model can flag real sites that
  use them (for example `docs.python.org`, `learn.microsoft.com`).
- Test data comes from the same collection as the training data, so real-world performance can be lower.

## Message model
## Message model: UCI SMS Spam Collection
- Source: UCI Machine Learning Repository, SMS Spam Collection (loaded as `sms_uci`).
- Licence: check the licence on the dataset's UCI page and write it here before submitting.
- Classes used: `legitimate` and `spam` only.
- Rows after splitting: 3,594 train, 770 validation, 771 test.

### Limitations
- SMS only. It does not represent emails, bank-impersonation or credential-theft messages, or
  modern smishing well, so its scores must not be quoted as email-phishing accuracy.
- Test data comes from the same collection as the training data, so real-world performance can be lower.
- Scores are not calibrated probabilities.
- The rule-based layer covers OTP, bank and urgency scams that this training data does not.