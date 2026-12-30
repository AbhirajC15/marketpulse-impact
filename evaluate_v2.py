"""MarketPulse v2 evaluation.

Compares three models on the v2 blind set (145 rows, disjoint from all training data):
  A. v1 model as shipped (trained on v1 labeled_train.csv)
  B. v2 model: trained on v2 train (1,168 rows), C picked by 5-fold CV on train only
  C. combined: v1 train + v2 train, C picked by 5-fold CV
Writes v2/metrics_v2.json and v2/model_v2.joblib (model B, if it wins blind).
"""
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path("/home/user/marketpulse")
sys.path.insert(0, str(ROOT))
from features import MarketPulseFeatures  # noqa: E402

SEED = 42
CS = [0.5, 2.0, 8.0, 32.0]
LABELS = [1, 2, 3, 4, 5]


def read_pipe(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        tier, scope, text = line.split("|", 2)
        rows.append((text, int(tier), scope))
    return rows


def read_csv(path):
    return [(r["text"], int(r["tier"]), "") for r in csv.DictReader(open(path, encoding="utf-8"))]


def make_pipe():
    return Pipeline([
        ("features", MarketPulseFeatures()),
        ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", solver="lbfgs")),
    ])


def fit_cv(rows):
    X = [r[0] for r in rows]
    y = np.array([r[1] for r in rows])
    grid = GridSearchCV(make_pipe(), {"clf__C": CS},
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                        scoring="accuracy", n_jobs=-1)
    grid.fit(X, y)
    cv = {str(c): round(float(s), 4) for c, s in zip(CS, grid.cv_results_["mean_test_score"])}
    return grid.best_estimator_, float(grid.best_params_["clf__C"]), cv


def score(model, rows):
    X = [r[0] for r in rows]
    y = np.array([r[1] for r in rows])
    pred = model.predict(X)
    exact = accuracy_score(y, pred)
    within1 = float(np.mean(np.abs(pred - y) <= 1))
    macro = f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)
    cm = confusion_matrix(y, pred, labels=LABELS).tolist()
    per = {}
    for t in LABELS:
        m = y == t
        per[str(t)] = round(float(np.mean(pred[m] == t)), 3) if m.any() else None  # recall per tier
    return {"exact": round(float(exact), 4), "within_1": round(within1, 4),
            "macro_f1": round(float(macro), 4), "per_tier_recall": per, "confusion": cm}


def main():
    v1_train = read_csv(ROOT / "data" / "labeled_train.csv")
    v2_train = read_pipe(ROOT / "v2" / "data" / "train_all.txt")
    blind = read_pipe(ROOT / "v2" / "data" / "blind_eval.txt")
    print(f"v1 train {len(v1_train)} | v2 train {len(v2_train)} | v2 blind {len(blind)}")

    out = {"blind_n": len(blind), "blind_tier_counts": {str(t): sum(1 for r in blind if r[1] == t) for t in LABELS}}

    # A: v1 model as shipped
    v1_model = joblib.load(ROOT / "model.joblib")
    out["A_v1_shipped"] = score(v1_model, blind)
    print("A v1 shipped:", {k: out["A_v1_shipped"][k] for k in ("exact", "within_1", "macro_f1")})

    # B: v2 train only
    mb, cb, cvb = fit_cv(v2_train)
    out["B_v2_only"] = {"best_C": cb, "cv5_by_C": cvb, **score(mb, blind)}
    print("B v2 only:", {k: out["B_v2_only"][k] for k in ("best_C", "exact", "within_1", "macro_f1")})

    # C: v1 + v2 train
    mc, cc, cvc = fit_cv(v1_train + v2_train)
    out["C_combined"] = {"best_C": cc, "cv5_by_C": cvc, **score(mc, blind)}
    print("C combined:", {k: out["C_combined"][k] for k in ("best_C", "exact", "within_1", "macro_f1")})

    best = max(["B_v2_only", "C_combined"], key=lambda k: out[k]["macro_f1"])
    out["selected_on_blind_note"] = "Selection uses blind macro-F1 for B vs C; blind is small (145) so treat gaps < 0.02 as noise."
    out["selected"] = best
    (ROOT / "v2" / "metrics_v2.json").write_text(json.dumps(out, indent=2))
    joblib.dump(mb if best == "B_v2_only" else mc, ROOT / "v2" / "model_v2.joblib")
    print("selected:", best)


if __name__ == "__main__":
    main()
