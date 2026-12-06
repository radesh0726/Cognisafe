# COGNISAFE 

**Detect. Analyse. Prevent. Protect.**

A college project: an MVP that checks links, messages and QR codes and gives one of four verdicts:
**SAFE**, **SUSPICIOUS**, **MALICIOUS** or **UNVERIFIED**. Nothing is called SAFE just because no
warning signs were found. When evidence is insufficient the verdict is UNVERIFIED.

## What is built

- **FastAPI backend** (`backend/`) with `/health`, `/api/scan/url`, `/api/scan/text`, `/api/history` and a SQLite scan history.
- **Two trained ML models** (`training/`, `models/`): a URL phishing classifier and a message spam classifier.
- **Rule-based checks** (`backend/app/heuristics.py`, text rules): `@` signs, raw IP addresses, shorteners, punycode and mixed-alphabet look-alikes, brand look-alikes, suspicious words, no HTTPS and more.
- **Threat intelligence** (`backend/app/threat_intelligence.py`): Google Safe Browsing is connected and tested. URLhaus and PhishTank are built but need keys that were not available (see Limitations).
- **Hybrid risk engine** (`backend/app/risk_engine.py`): combines the three layers by rule, not by averaging scores.
- **Streamlit dashboard** (`frontend/`): Home, URL Scanner, Email and Message Scanner, QR Shield, Scan History, Threat Intelligence Status, ML Model Performance, About.
- **Browser extension** (`extension/`, Manifest V3): scans pages after they load and warns you. **It does not block sites.**

## How the verdict is decided

The deciding rule is shown in each result under `details.rule`. Examples seen in testing:

- A trusted threat-intelligence listing gives **MALICIOUS** (Google's official test page scored 95).
- A verified official homepage gives **SAFE**.
- Rules and the ML model agreeing gives **SUSPICIOUS** with higher confidence (`ml_and_rules_agree`).
- A lone ML flag gives **SUSPICIOUS** with lower confidence (`ml_only`). This causes false alarms; see Limitations.
- A verified site that the ML model flags gives **UNVERIFIED** (`conflict_verified_site_vs_ml`).
- No evidence either way gives **UNVERIFIED** (`insufficient_evidence`).

Risk scores are ordinal indicators. Model scores are **not calibrated probabilities**.
Full strategy: `docs/RISK_STRATEGY.md`.

## Setup on Windows 11 (PowerShell)

Run these from the main `COGNISAFE` folder.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

Copy `.env.example` to `.env` and fill in only the keys you have (never commit `.env`):

```
GOOGLE_SAFE_BROWSING_API_KEY=
PHISHTANK_API_KEY=
URLHAUS_AUTH_KEY=
DATABASE_URL=sqlite:///./cognisafe.db
ALLOWED_ORIGINS=http://localhost:8501,http://127.0.0.1:8501
```

Without keys the app still works. Unconfigured services are shown as `unavailable`.

### Start the backend

```powershell
cd backend
uvicorn app.main:app --reload
```

API docs: http://127.0.0.1:8000/docs

### Start the dashboard (second terminal)

```powershell
cd frontend
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Dashboard: http://localhost:8501

### Load the extension

Open `chrome://extensions` (or `edge://extensions`), turn on Developer mode, click **Load unpacked**
and select the `extension` folder. The backend must be running. Open a normal website and click the
extension icon. With the backend stopped the popup shows **NOT CHECKED**.

## Training and retraining the models

Run from the `backend` folder. Training uses the same feature code as live scanning, so **changing
`backend/app/ml/feature_extraction.py` means the URL model must be retrained.** Restart the backend
after retraining.

```powershell
# 1. Download and prepare data (CHECK each script's top comment for options)
..\.venv\Scripts\python.exe ..\training\download_datasets.py
..\.venv\Scripts\python.exe ..\training\prepare_url_data.py
..\.venv\Scripts\python.exe ..\training\download_text_datasets.py
..\.venv\Scripts\python.exe ..\training\prepare_text_data.py

# 2. Train (saves models and *_metrics.json into models/)
..\.venv\Scripts\python.exe ..\training\train_url_model.py
..\.venv\Scripts\python.exe ..\training\train_text_model.py
```

Back up `models/` before retraining. Raw and processed data and model files are git-ignored.

## Measured results

Real numbers are shown on the dashboard page **ML Model Performance**, read from `models/*_metrics.json`.

**URL model** (random forest, phishing = positive class, test set):

| Version | Accuracy | Precision | Recall | F1 | False-positive rate | False-negative rate |
|---|---|---|---|---|---|---|
| First training (full URL) | 99.61% | 99.89% | 99.25% | 99.57% | 0.09% | 0.75% |
| Current (domain only, `www.` removed) | 81.71% | 88.81% | 67.81% | 76.93% | 6.96% | 32.19% |

The first scores were inflated by a dataset shortcut (below). The current model is the more honest one.
A third experiment, reducing each URL to its registered domain, fell to 56.65% accuracy
(about the same as always guessing "legitimate") and was discarded.

**Message model:** see the dashboard page for measured values.

## Known limitations

- **URL dataset shortcut:** in the cleaned PhiUSIIL data, 100% of legitimate URLs start with `https://www.` and none has a path, while phishing URLs vary. A model can score highly by learning this instead of phishing.
- **Subdomain false alarms:** the legitimate data has no subdomains, so real sites such as `docs.python.org` or `learn.microsoft.com` can be flagged SUSPICIOUS. In a small hand-picked check, 5 of 12 real sites were flagged.
- **Test data comes from the same collection as the training data**, so real-world performance can be lower. The phishing share in the data is far higher than on the real web, so real-world precision is lower than test precision.
- **The message model was trained on SMS spam only** (UCI SMS Spam Collection, two classes). It does not represent emails, bank-impersonation or credential-theft messages. The text rules cover some of these cases.
- **The URL model only sees the domain** (the part after the host is removed before scoring). Parts like `@`, query strings and `http` are left to the rule layer.
- **Only Google Safe Browsing is connected.** URLhaus needs a free abuse.ch key that was not available from our region. PhishTank has been closed to new registrations since about 2020.
- **Not being on a list is never treated as proof of safety.**
- The extension warns after a page loads. It does not block anything.

## Privacy and security

- API keys live only in `.env` (git-ignored), never in code, the dashboard or the extension.
- Only the web address, without anything after `?` or `#`, is sent to external services. Message text is never sent.
- The scanner does not open user-supplied links.
- The extension stores only the address without its query part, locally in the browser.
- CORS allows only the dashboard's origins.

## Tests

From the `backend` folder:

```powershell
..\.venv\Scripts\python.exe -m pytest ..\tests -q
```

Last run: 151 passed. The tests use no internet and no real API key.

## Future work (not built)

Blocking before navigation, Gmail integration with explicit permission, Android protection, cloud
deployment, user accounts, community reporting, a better URL dataset with real subdomains and paths,
brand checks on the part of an address before an `@`, email-trained text models, and probability
calibration.

## Data sources

See `datasets/README.md` for sources, licences and dataset limitations.