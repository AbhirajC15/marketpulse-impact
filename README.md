# MarketPulse Impact

Paste a headline, world event or forum post and get a 1–100 market-impact score with a tier label.

- **Tiers:** 1–20 Low Impact · 21–40 Moderately Low · 41–60 Medium · 61–80 Moderately High · 81–100 High
- **Model:** TF-IDF (word + char) + domain features → multinomial logistic regression. Score = expected value of tier centres under class probabilities.
- **Serving:** Flask (`app.py`) loads `model.joblib`. `static/index.html` is the dark-terminal UI.
- **Market strip:** SPY, QQQ, ^VIX with live values where available; labelled snapshot fallback otherwise.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

## Metrics

See `metrics.json` (v1) and `metrics_v2.json` (v2). v1 training rows are template-generated, so held-out test accuracy is inflated; the hand-written blind set (n=50) is the more honest signal. Tier 3 (Medium) has the weakest recall.
