"""MarketPulse Impact: Flask app. Scores text with the trained model (model.joblib)."""
import json, time, urllib.request
from pathlib import Path
import joblib
from flask import Flask, jsonify, request, send_from_directory
from features import score_from_probs, tier_from_score, domain_vector

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
app = Flask(__name__, static_folder=str(STATIC), static_url_path="")
MODEL = joblib.load(HERE / "model_v2.joblib")
METRICS = json.loads((HERE / "metrics_v2.json").read_text())

TIERS = {
    1: ("Low Impact", "#38BDF8", "1–20"),
    2: ("Moderately Low", "#10B981", "21–40"),
    3: ("Medium", "#F59E0B", "41–60"),
    4: ("Moderately High", "#F97316", "61–80"),
    5: ("High", "#EF4444", "81–100"),
}
SYMBOLS = {"SPY": "S&P 500 ETF", "QQQ": "Nasdaq-100 ETF", "^VIX": "CBOE Volatility Index"}

# Fallback used only when the live fetch fails. Labelled as a snapshot in the UI.
SNAPSHOT = {
    "as_of": "2026-12-22 close",
    "source": "Snapshot compiled from public closing-tape summaries and Yahoo Finance history for 22 Dec 2026. Sources differ slightly; indicative only.",
    "quotes": [
        {"symbol": "SPY", "name": SYMBOLS["SPY"], "price": 728.70, "pct": -0.38},
        {"symbol": "QQQ", "name": SYMBOLS["QQQ"], "price": 669.19, "pct": -1.30},
        {"symbol": "^VIX", "name": SYMBOLS["^VIX"], "price": 17.35, "pct": 2.06},
    ],
}
_cache = {"t": 0, "data": None}


def _fetch_live():
    out = []
    for sym in SYMBOLS:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?range=1d&interval=1d"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=4) as r:
            meta = json.load(r)["chart"]["result"][0]["meta"]
        price = meta["regularMarketPrice"]
        prev = meta.get("chartPreviousClose") or meta.get("previousClose")
        out.append({"symbol": sym, "name": SYMBOLS[sym], "price": round(price, 2),
                    "pct": round((price - prev) / prev * 100, 2)})
    return out


import urllib.parse  # noqa: E402


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


def _why(text, tier_name, conf):
    v = domain_vector(text)  # [fin/len, macro/len, scale/len, entity/len, fin_n, macro_n, scale_n, entity_n, pct, nums, logmag, money, words]
    drivers = []
    if v[5] > 0: drivers.append("macro-stress language")
    if v[4] > 0: drivers.append("market and earnings terms")
    if v[6] > 0: drivers.append("breadth or scale words")
    if v[11] > 0 and (v[8] > 0 or v[10] > 0): drivers.append("explicit money or percentage figures")
    if v[7] > 0: drivers.append("named institutions")
    first = f"The model reads this as {tier_name} with {conf:.0f}% confidence."
    if not drivers:
        return first + " Little market-relevant language, so it leans toward the low end of the scale."
    return first + " Main drivers: " + ", ".join(drivers) + "."


@app.post("/api/score")
def score():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify(error="Paste a headline, event or post first."), 400
    if len(text) > 2000:
        return jsonify(error="Keep it under 2,000 characters."), 400
    probs = MODEL.predict_proba([text])[0]
    classes = list(MODEL.classes_)
    p = {int(c): float(v) for c, v in zip(classes, probs)}
    score_val = int(round(max(1, min(100, score_from_probs(probs)))))
    tier = int(tier_from_score(score_val))
    name, colour, band = TIERS[tier]
    top = sorted(p.items(), key=lambda kv: -kv[1])
    return jsonify(
        score=score_val, tier=tier, tier_name=name, colour=colour, band=band,
        confidence=round(top[0][1] * 100, 1),
        probs={str(k): round(v * 100, 1) for k, v in p.items()},
        why=_why(text, name, top[0][1] * 100),
        model="TF-IDF (word + char) + finance/macro/scale/number features → logistic regression",
    )


@app.get("/api/market")
def market():
    now = time.time()
    if _cache["data"] and now - _cache["t"] < 300:
        return jsonify(_cache["data"])
    try:
        data = {"live": True, "as_of": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
                "source": "Yahoo Finance chart API (live fetch)", "quotes": _fetch_live()}
    except Exception as exc:  # rate limit, network, or parse error
        data = {"live": False, **SNAPSHOT, "error": type(exc).__name__}
    _cache.update(t=now, data=data)
    return jsonify(data)


@app.get("/api/metrics")
def metrics():
    return jsonify(METRICS)


@app.get("/api/examples")
def examples():
    return jsonify(json.loads((STATIC / "seed.json").read_text()))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
