# COGNISAFE risk-assessment strategy (version 1)

Implemented in `backend/app/risk_engine.py`. If you change a rule, change this file and the tests.

## Principles
1. Users get one verdict: SAFE, SUSPICIOUS, MALICIOUS or UNVERIFIED.
2. Scores from different layers are never averaged. Layers report evidence; rules decide.
3. SAFE needs positive evidence. "Nothing suspicious found" means UNVERIFIED.
4. A failed or unavailable layer can never make a result safer. It is listed in the reasons.
5. MALICIOUS needs confirmation from a trusted threat-intelligence source (or a confirmed-malicious link inside a message).

## Layers and how far each is trusted
| Layer | What it is | Weakness | Can it decide alone? |
|---|---|---|---|
| Threat intelligence | Listings by Google Safe Browsing, PhishTank, URLhaus (Phase 10) | New threats are not listed yet; a clean result proves nothing | A listing: yes (MALICIOUS). A clean result: never lowers a verdict |
| Machine learning | Trained URL and message models | Scores are uncalibrated; trained on one dataset each; real traffic differs | Only a low-to-medium-confidence SUSPICIOUS |
| Rule-based heuristics | Hand-written checks with hand-set weights | Weights are judgement, not measurement; English only for messages | SUSPICIOUS at score 50 or more |

## Decision rules (first match wins)
1. Threat-intel source lists it malicious -> MALICIOUS (high). Score 95, or 100 if two or more sources.
2. A link in a message is MALICIOUS -> MALICIOUS (high). Score 95.
3. ML flags it and rules score 25 or more -> SUSPICIOUS (high). Score max(rules, 70), capped at 89.
4. Rules score 50 or more -> SUSPICIOUS (medium). Notes any disagreement with the model.
5. ML flags a verified official homepage and nothing else does -> UNVERIFIED (conflict).
6. ML flags it and nothing else supports it -> SUSPICIOUS: medium (score 60) if the model score is 0.90 or more, otherwise low (score 50). The 0.90 cut-off is a hand-set ordinal threshold, not a probability.
7. URL is the homepage of a verified official site over HTTPS (no port, credentials, path or query) with zero findings -> SAFE (high if ML and threat intel both ran, else medium). Score 5.
8. Otherwise -> UNVERIFIED. Score = rule score capped at 39.

Messages can never be SAFE.

## Score bands
SAFE 0-10, UNVERIFIED 0-39, SUSPICIOUS 50-89, MALICIOUS 90-100. The score is an ordinal indicator of warning signs, not a probability.

## Known limitations
- The verified-site list is tiny on purpose and only covers homepages.
- Official URL shorteners (for example a brand's own short links) are not recognised and may add suspicion.
- Brand-mismatch checks use a small starter list of brands.
- The message model's data is old, SMS-only by default, and uncalibrated.
- Message rules cover English only.
- Threat intelligence is not connected until Phase 10.