#!/usr/bin/env python3
"""AutoML predictive-maintenance PoC: UCI AI4I 2020 -> mljar-supervised leaderboard -> LightGBM exported to JavaScript.

Outputs (all under --out):
  leaderboard.csv, metrics.json, importance.json, model.js (m2cgen), selftest.json (rows + expected probs),
  holdout_curve.json (PR / ROC points), dataset.json (schema + ranges for the UI), explain/*.png (mljar SHAP/importance)
Dataset: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset (UCI id 601, CC BY 4.0).
"""
import argparse, datetime, io, json, os, shutil, sys, zipfile, urllib.request
import numpy as np, pandas as pd

FEATURES = ["Type", "Air temperature", "Process temperature", "Rotational speed", "Torque", "Tool wear"]
UNITS = {"Type": "L/M/H quality variant", "Air temperature": "K", "Process temperature": "K", "Rotational speed": "rpm", "Torque": "Nm", "Tool wear": "min"}
TARGET = "Machine failure"
LEAK = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]   # ids + failure-mode columns: never features
UCI_ZIP = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"

def load():
    try:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=601)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        src = "ucimlrepo id=601"
    except Exception as e:  # fallback: direct zip
        print("ucimlrepo failed:", e, "-> downloading zip", file=sys.stderr)
        raw = urllib.request.urlopen(UCI_ZIP, timeout=60).read()
        z = zipfile.ZipFile(io.BytesIO(raw)); name = [n for n in z.namelist() if n.endswith(".csv")][0]
        df = pd.read_csv(z.open(name)); src = UCI_ZIP
    import re
    df.columns = [re.sub(r"\s*\[.*?\]\s*$", "", c).strip() for c in df.columns]   # ucimlrepo drops units, the CSV keeps them
    assert TARGET in df.columns and all(f in df.columns for f in FEATURES), df.columns.tolist()
    return df, src

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out"); ap.add_argument("--time", type=int, default=900)
    ap.add_argument("--mode", default="Compete"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    df, src = load()
    n, pos = len(df), int(df[TARGET].sum())
    X = df[FEATURES].copy(); y = df[TARGET].astype(int)
    type_map = {"L": 0, "M": 1, "H": 2}; X["Type"] = X["Type"].map(type_map).astype(int)
    assert X.isna().sum().sum() == 0
    from sklearn.model_selection import train_test_split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # ---- 1. AutoML leaderboard (mljar-supervised)
    from supervised.automl import AutoML
    automl_dir = os.path.join(a.out, "automl"); shutil.rmtree(automl_dir, ignore_errors=True)
    automl = AutoML(results_path=automl_dir, mode=a.mode, total_time_limit=a.time, eval_metric="auc",
                    explain_level=2, random_state=42, verbose=0)
    automl.fit(Xtr, ytr)
    lb = automl.get_leaderboard(); lb.to_csv(os.path.join(a.out, "leaderboard.csv"), index=False)
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, roc_curve
    p_auto = automl.predict_proba(Xte)[:, 1]
    # mljar stores maximised metrics (auc) NEGATED so that lower is always better -> best = minimum
    lb_sorted = lb.sort_values("metric_value", ascending=True)
    best = str(lb_sorted.iloc[0]["name"])
    best_learner = str(lb_sorted[lb_sorted["model_type"] != "Ensemble"].iloc[0]["name"])   # Ensemble dirs carry no SHAP plots

    # ---- 2. Exportable model: LightGBM, imbalance-aware, same split
    import lightgbm as lgb, m2cgen as m2c
    clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                             subsample=0.9, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
                             scale_pos_weight=float((ytr == 0).sum() / max(1, (ytr == 1).sum())), random_state=42, verbose=-1)
    clf.fit(Xtr, ytr)
    p_lgb = clf.predict_proba(Xte)[:, 1]

    def summarize(p):
        pr, rc, th = precision_recall_curve(yte, p)
        # operating point: highest precision with recall >= 0.80 (missed failures are the expensive error)
        ok = np.where(rc[:-1] >= 0.80)[0]; i = ok[np.argmax(pr[:-1][ok])] if len(ok) else 0
        thr = float(th[i]); pred = (p >= thr).astype(int)
        tp = int(((pred == 1) & (yte == 1)).sum()); fp = int(((pred == 1) & (yte == 0)).sum())
        fn = int(((pred == 0) & (yte == 1)).sum()); tn = int(((pred == 0) & (yte == 0)).sum())
        return {"auc": float(roc_auc_score(yte, p)), "average_precision": float(average_precision_score(yte, p)),
                "threshold_recall80": thr, "precision_at": float(pr[i]), "recall_at": float(rc[i]),
                "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}
    m_auto, m_lgb = summarize(p_auto), summarize(p_lgb)
    base_rate = float(yte.mean())

    # curves for the page (LightGBM = the model that actually ships in the browser)
    pr, rc, _ = precision_recall_curve(yte, p_lgb); fpr, tpr, _ = roc_curve(yte, p_lgb)
    idx = np.linspace(0, len(pr) - 1, 120).astype(int); idr = np.linspace(0, len(fpr) - 1, 120).astype(int)
    json.dump({"pr": [[float(rc[i]), float(pr[i])] for i in idx], "roc": [[float(fpr[i]), float(tpr[i])] for i in idr]},
              open(os.path.join(a.out, "holdout_curve.json"), "w"))

    # ---- 3. JavaScript export + self-test vectors
    js = m2c.export_to_javascript(clf, function_name="score")
    open(os.path.join(a.out, "model.js"), "w").write(js)
    rows = Xte.iloc[:8]; probs = clf.predict_proba(rows)[:, 1]
    json.dump({"inputs": rows.values.tolist(), "expected": [float(v) for v in probs], "labels": yte.iloc[:8].tolist()},
              open(os.path.join(a.out, "selftest.json"), "w"))

    imp = dict(zip(FEATURES, [float(v) for v in clf.booster_.feature_importance(importance_type="gain")]))
    tot = sum(imp.values()) or 1.0
    json.dump({k: v / tot for k, v in sorted(imp.items(), key=lambda kv: -kv[1])}, open(os.path.join(a.out, "importance.json"), "w"), indent=1)

    ranges = {f: {"min": float(X[f].min()), "max": float(X[f].max()), "median": float(X[f].median())} for f in FEATURES}
    fail_medians = {f: float(X.loc[y == 1, f].median()) for f in FEATURES}
    json.dump({"features": FEATURES, "units": UNITS, "type_map": type_map, "ranges": ranges, "failure_medians": fail_medians,
               "n": n, "positives": pos, "positive_rate": pos / n, "holdout_n": int(len(yte)), "holdout_positives": int(yte.sum()),
               "source": src, "url": "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"},
              open(os.path.join(a.out, "dataset.json"), "w"), indent=1)

    json.dump({"stamp": stamp, "host": os.uname().nodename, "mode": a.mode, "time_limit_s": a.time,
               "automl_best": best, "automl_best_validation_auc": float(-lb_sorted.iloc[0]["metric_value"]), "automl_best_learner": best_learner, "automl_holdout": m_auto, "lightgbm_holdout": m_lgb, "holdout_base_rate": base_rate,
               "lightgbm_params": clf.get_params(), "model_js_bytes": len(js), "n_models": int(len(lb))},
              open(os.path.join(a.out, "metrics.json"), "w"), indent=1)

    # ---- 4. mljar explanation images for the best model
    exp = os.path.join(a.out, "explain"); os.makedirs(exp, exist_ok=True)
    bdir = os.path.join(automl_dir, best_learner) if os.path.isdir(os.path.join(automl_dir, best_learner)) else automl_dir
    for root, _, files in os.walk(bdir):
        for f in files:
            if f.endswith(".png") and ("shap" in f or "importance" in f or "learning_curves" in f):
                shutil.copy(os.path.join(root, f), os.path.join(exp, f))
    print(json.dumps({"best": best, "automl": m_auto, "lightgbm": m_lgb, "n_models": int(len(lb)), "model_js_bytes": len(js)}, indent=1))

if __name__ == "__main__":
    main()
