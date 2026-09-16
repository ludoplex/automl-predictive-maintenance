#!/usr/bin/env python3
"""Inject poc/out/* into docs/template.html -> docs/index.html; copy model.js + explanation PNGs. Deterministic."""
import csv, json, pathlib, shutil
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT, DOCS = ROOT / "poc" / "out", ROOT / "docs"

def j(name): return json.loads((OUT / name).read_text())
lb = []
with open(OUT / "leaderboard.csv", newline="") as f:
    for r in csv.DictReader(f):
        lb.append({"name": r["name"], "model_type": r.get("model_type", ""), "metric_value": abs(float(r["metric_value"])), "train_time": float(r["train_time"])})  # mljar negates maximised metrics
lb.sort(key=lambda r: -r["metric_value"]); lb = lb[:12]
expl = sorted(p.name for p in (OUT / "explain").glob("*.png")) if (OUT / "explain").exists() else []
data = {"dataset": j("dataset.json"), "metrics": j("metrics.json"), "importance": j("importance.json"),
        "curve": j("holdout_curve.json"), "leaderboard": lb, "selftest": j("selftest.json"), "explain": expl}
tpl = (DOCS / "template.html").read_text(encoding="utf-8")
assert tpl.count("/*__DATA__*/{}") == 1
(DOCS / "index.html").write_text(tpl.replace("/*__DATA__*/{}", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
shutil.copy(OUT / "model.js", DOCS / "model.js")
(DOCS / "explain").mkdir(exist_ok=True)
for n in expl: shutil.copy(OUT / "explain" / n, DOCS / "explain" / n)
print("index.html", (DOCS / "index.html").stat().st_size, "model.js", (DOCS / "model.js").stat().st_size, "explain", len(expl), "leaderboard rows", len(lb))
