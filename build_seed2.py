import json
import joblib
from features import score_from_probs, tier_from_score
M = joblib.load("model.joblib")
picks = {
 1: "Local dog wins best-in-show at the county fair again, neighbours say",
 2: "Neighbourhood bake sale raised $340 for the library roof fund",
 3: "Regional airline cuts 4% of flights on the Denver route after weak bookings",
 4: "Nvidia shares tumble 9% after guidance misses and China export ban widens",
 5: "Central bank emergency rate hike of 150 basis points triggers global sell-off",
}
out = []
for want, t in picks.items():
    p = M.predict_proba([t])[0]
    s = int(round(score_from_probs(p)))
    out.append({"text": t, "score": s, "tier": int(tier_from_score(s)), "confidence": round(float(max(p))*100,1)})
    print(want, out[-1]["tier"], s, out[-1]["confidence"], t[:50])
assert [o["tier"] for o in out] == [1,2,3,4,5], "tier mismatch"
open("static/seed.json","w").write(json.dumps(out, indent=1))
