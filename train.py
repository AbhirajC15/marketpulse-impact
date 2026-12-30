"""Trains the MarketPulse Impact classifier and writes model.joblib + metrics.json.

Pipeline: MarketPulseFeatures (word TF-IDF + char TF-IDF + domain keywords/numbers)
          -> multinomial LogisticRegression (class_weight=balanced).
Hyper-parameter C is chosen by 5-fold CV on the TRAIN split only.
The held-out TEST split (20%, stratified) is scored once. The BLIND set is
never used for fitting or selection.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier

from features import MarketPulseFeatures, TIER_NAMES, score_from_probs, tier_from_score

HERE = Path(__file__).resolve().parent
SEED = 42

train = pd.read_csv(HERE / "data" / "labeled_train.csv")
blind = pd.read_csv(HERE / "data" / "blind_test.csv")
X, y = train["text"].astype(str).values, train["tier"].astype(int).values

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

base = Pipeline([
    ("features", MarketPulseFeatures()),
    ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", solver="lbfgs")),
])
grid = GridSearchCV(base, {"clf__C": [0.5, 2.0, 8.0, 32.0]},
                    cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="accuracy", n_jobs=-1)
grid.fit(X_tr, y_tr)
model = grid.best_estimator_
cv_scores = grid.cv_results_["mean_test_score"]

# ---- held-out test (scored once) ----
pred_te = model.predict(X_te)
proba_te = model.predict_proba(X_te)
labels = [1, 2, 3, 4, 5]
exact = accuracy_score(y_te, pred_te)
pm1 = float(np.mean(np.abs(pred_te - y_te) <= 1))
prec, rec, f1, sup = precision_recall_fscore_support(y_te, pred_te, labels=labels, zero_division=0)
cm = confusion_matrix(y_te, pred_te, labels=labels).tolist()

# Score-space error on test (continuous mapping vs tier midpoints)
score_te = np.array([score_from_probs(p) for p in proba_te])
score_tier_te = np.array([tier_from_score(s) for s in score_te])
exact_score_tier = float(accuracy_score(y_te, score_tier_te))

# Majority baseline
dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
baseline = float(accuracy_score(y_te, dummy.predict(X_te)))

# ---- blind set (never used for training/selection) ----
Xb, yb = blind["text"].astype(str).values, blind["tier"].astype(int).values
pred_b = model.predict(Xb)
blind_exact = float(accuracy_score(yb, pred_b))
blind_pm1 = float(np.mean(np.abs(pred_b - yb) <= 1))
pb, rb, fb, sb = precision_recall_fscore_support(yb, pred_b, labels=labels, zero_division=0)

# ---- top feature importances (LR coefficients per tier, one-vs-rest sense) ----
feat = model.named_steps["features"]
names = np.array(feat.get_feature_names())
coef = model.named_steps["clf"].coef_  # shape (5, n_features)
top_features = {}
for i, t in enumerate(labels):
    order = np.argsort(coef[i])[::-1][:10]
    top_features[str(t)] = [{"feature": str(names[j]), "weight": round(float(coef[i][j]), 3)} for j in order]
# global importance: mean |coef| across classes
gimp = np.abs(coef).mean(axis=0)
gorder = np.argsort(gimp)[::-1][:15]
global_top = [{"feature": str(names[j]), "importance": round(float(gimp[j]), 4)} for j in gorder]

metrics = {
    "dataset": {
        "train_rows": int(len(train)),
        "hand_written": int((train["source"] == "hand-written").sum()),
        "template_generated": int((train["source"] == "template").sum()),
        "per_tier": {str(t): int((train["tier"] == t).sum()) for t in labels},
        "blind_rows": int(len(blind)),
        "split": "stratified 80/20 train/test, random_state=42",
        "train_n": int(len(X_tr)), "test_n": int(len(X_te)),
    },
    "model": {
        "type": "TF-IDF (word 1-2g + char_wb 3-5g) + domain keyword/number features -> LogisticRegression(multinomial, balanced)",
        "best_C": float(grid.best_params_["clf__C"]),
        "cv5_train_accuracy_by_C": {str(c): round(float(s), 4) for c, s in zip([0.5, 2.0, 8.0, 32.0], cv_scores)},
        "n_features": int(len(names)),
    },
    "test": {
        "exact_tier_accuracy": round(float(exact), 4),
        "within_1_tier_accuracy": round(pm1, 4),
        "exact_tier_accuracy_via_score_band": round(exact_score_tier, 4),
        "majority_baseline_accuracy": round(baseline, 4),
        "per_tier": [
            {"tier": t, "name": TIER_NAMES[t], "precision": round(float(prec[i]), 3),
             "recall": round(float(rec[i]), 3), "f1": round(float(f1[i]), 3), "support": int(sup[i])}
            for i, t in enumerate(labels)],
        "confusion_matrix": cm,
        "confusion_labels": [TIER_NAMES[t] for t in labels],
        "macro_f1": round(float(np.mean(f1)), 4),
    },
    "blind": {
        "note": "Hand-written in a different register; never used for training or selection. Small (n=50).",
        "exact_tier_accuracy": round(blind_exact, 4),
        "within_1_tier_accuracy": round(blind_pm1, 4),
        "per_tier": [
            {"tier": t, "precision": round(float(pb[i]), 3), "recall": round(float(rb[i]), 3),
             "support": int(sb[i])} for i, t in enumerate(labels)],
    },
    "top_features": {"global": global_top, "per_tier": top_features},
    "caveats": [
        "Labels were assigned by the project author against a written rubric; no inter-annotator agreement was measured.",
        "Training data is author-written and template-generated, not a sample of live news. Real-world accuracy will be lower.",
        "The 80/20 test split shares template sentence structure with training, so its accuracy is optimistic.",
        "The blind set is small (n=50) and also author-written.",
    ],
}

joblib.dump(model, HERE / "model.joblib")
with open(HERE / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(json.dumps({k: metrics[k] for k in ["model", "test", "blind"]}, indent=1)[:3500])
print("top global:", [g["feature"] for g in global_top[:10]])
print(classification_report(y_te, pred_te, target_names=[TIER_NAMES[t] for t in labels], zero_division=0))
