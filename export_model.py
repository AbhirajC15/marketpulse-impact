"""Exports the trained MarketPulse model (TF-IDF vocab/idf + LR weights) to JSON,
so the published site runs the SAME fitted model in the browser. Also writes
reference predictions on the blind set, used to verify the JS port matches Python."""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from features import MarketPulseFeatures, domain_vector, score_from_probs, tier_from_score
HERE = Path(__file__).resolve().parent
OUT = Path("/home/user/marketpulse-site")
model = joblib.load(HERE / "model.joblib")
feat = model.named_steps["features"]
clf = model.named_steps["clf"]
w, c = feat.word_, feat.char_
export = {
  "word": {"vocab": {k: int(v) for k, v in w.vocabulary_.items()}, "idf": [float(x) for x in w.idf_]},
  "char": {"vocab": {k: int(v) for k, v in c.vocabulary_.items()}, "idf": [float(x) for x in c.idf_]},
  "coef": [[float(x) for x in row] for row in clf.coef_],
  "intercept": [float(x) for x in clf.intercept_],
  "classes": [int(x) for x in clf.classes_],
  "n_domain": 13,
  "domain_names": ["kw:finance/len","kw:macro/len","kw:scale/len","kw:entity/len","kw:finance_n","kw:macro_n","kw:scale_n","kw:entity_n","num:percent","num:count","num:log_magnitude","num:has_money","len:words"],
}
(OUT / "model.json").write_text(json.dumps(export))
# reference predictions for the blind set + train-like sanity examples
blind = pd.read_csv(HERE / "data" / "blind_test.csv")
texts = blind["text"].astype(str).tolist()
P = model.predict_proba(texts)
ref = [{"text": t, "probs": [float(x) for x in p], "score": score_from_probs(p)} for t, p in zip(texts, P)]
(HERE / "reference_predictions.json").write_text(json.dumps(ref))
print("exported vocab word", len(w.vocabulary_), "char", len(c.vocabulary_), "coef", clf.coef_.shape, "size KB", (OUT/"model.json").stat().st_size//1024)
