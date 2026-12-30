"""Scores the five pre-seeded Recent Inputs with the real model, one per tier target."""
import json
from pathlib import Path
import joblib
from features import score_from_probs, tier_from_score
M = joblib.load("model.joblib")
CANDIDATES = [
 "Neighbourhood bake sale raised $340 for the library roof fund",
 "Local bakery announces new weekend opening hours starting in January",
 "Regional airline cuts 4% of flights on the Denver route after weak bookings",
 "Federal Reserve signals rate cuts later this year as inflation cools",
 "Central bank emergency rate hike of 150 basis points triggers global sell-off",
 "Oil spikes 12% as OPEC+ announces surprise output cut and Gulf supply disruption",
 "Major bank halts deposit withdrawals amid contagion fears; regulators weigh bailout",
 "Nvidia shares tumble 9% after guidance misses and China export ban widens",
 "Mid-size lender reports quarterly earnings in line with estimates",
 "Tech startup raises $12 million Series A to build scheduling software",
]
rows = []
for t in CANDIDATES:
    p = M.predict_proba([t])[0]
    s = int(round(score_from_probs(p)))
    rows.append({"text": t, "score": s, "tier": int(tier_from_score(s)), "probs": [round(float(x)*100,1) for x in p]})
    print(rows[-1]["tier"], s, t[:70])
