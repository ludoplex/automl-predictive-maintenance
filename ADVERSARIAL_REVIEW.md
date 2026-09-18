# Adversarial review — design, use case, and implementation

**Repo:** `ludoplex/automl-predictive-maintenance` @ `fd57b03` · review date 2026-09-18
**Scope:** source code only (`poc/train.py`, `docs/build.py`, `docs/template.html`/`index.html`, `docs/model.js`, `poc/out/*`, `.github/*`, `README.md`). Every non-obvious claim below was **verified by execution** in this sandbox: the committed artifacts were rebuilt and diffed, `model.js` was executed in Node against `selftest.json`, the dataset was re-downloaded (mirrored via the GitHub API — UCI is unreachable from here), the split and the shipped LightGBM recipe were re-trained from scratch, a rule baseline was fit, and `train_test_split` ordering was probed across scikit-learn 1.1.3 → 1.9.1.

**Verdict in one line:** the metrics are real and the export path is verifiably faithful, but the page's two headline sentences overstate what was built, the committed self-test vectors cannot be produced by the committed code in any environment probed, and the operating point is tuned on the same holdout that scores it.

**Overall: 6.5/10 as a PoC — strong pipeline hygiene and export verification, undercut by claim inflation, one genuine provenance failure, and test-set contamination in threshold selection.**

---

## Scorecard

| Area | Grade | Summary |
|---|---|---|
| Claim accuracy (page copy vs. artifact) | **D** | Hero sentence misattributes the shipped model to AutoML; contradicted later on the same page |
| Methodological soundness | **C+** | Clean split and leak hygiene, but threshold tuned on the test set; no uncertainty quantification |
| Reproducibility | **C** | Deterministic build (verified); training reproducibility unversioned and — for the self-test vectors — already broken |
| Code correctness | **A−** | m2cgen export verified to 2.8e-17; no functional bugs found in shipped JS |
| Use-case validity | **C+** | No prediction horizon; cost asymmetry cited but never operationalized |
| Security/privacy | **B+** | No XSS surface, all local inference; Google Fonts contradicts the airgap pitch |
| Honesty disclosures | **B** | "What this is not" section is genuinely good; key caveats buried or missing |

---

## Part 1 — Findings (ordered by severity)

### F1 · CRITICAL (claims) — The hero sentence is false twice over
`docs/template.html:117`:

> "The model on the right was **chosen by AutoML from 78 candidates, then compiled to plain JavaScript**."

Neither clause survives contact with `poc/train.py`:

1. **Nothing that AutoML chose was compiled.** AutoML's winner (per `metrics.json`) is `Ensemble` — a stacked ensemble built around `78_Xgboost_GoldenFeatures` (validation AUC 0.9945). The compiled model is a **hand-specified** `LGBMClassifier` with a fixed hyperparameter recipe written by the author (`poc/train.py:62-66`). AutoML never selected it; the author did. The results section quietly admits this (`lb-note`: "the LightGBM row retrained with a fixed recipe" — itself imprecise: it is not a retrain of any leaderboard row), but the hero and the correction contradict each other on the same page.
2. **"78 candidates" includes the ensemble itself.** `leaderboard.csv` has 77 individual models + 1 `Ensemble` row; row numbering reaches 83 (pruned/failed runs leave gaps). Counting the ensemble as a "candidate" that AutoML "chose from" is circular.

This matters beyond pedantry: the entire selling point of the PoC is "AutoML picks the model, we compile what it picked." What actually ships is "AutoML ran as a demo; a human wrote a LightGBM recipe." A technically literate prospect who reads `train.py` — the exact audience this PoC targets — will catch it, and it poisons trust in everything else that *is* solid.

**Fix:** "One candidate family — LightGBM, the kind of model AutoML's search kept at the top — was retrained with a fixed recipe and compiled to plain JavaScript. AutoML's own winner was a stacked ensemble; its holdout AUC is the grey tile."

### F2 · CRITICAL (reproducibility/integrity) — The committed self-test vectors cannot be produced by the committed code
`poc/train.py:91` claims the self-test is `rows = Xte.iloc[:8]` — "the first 8 holdout rows." Verified finding: **no scikit-learn version produces that.**

- Committed `selftest.json` row order corresponds to UDI `[4852, 1392, 4496, 8583, 2998, 4872, 3859, 952]`.
- Probed `train_test_split(X, y, 0.2, stratify=y, random_state=42)` under sklearn **1.1.3, 1.2.2, 1.3.2, 1.4.2, 1.5.2, 1.6.1, 1.9.1**:
  - sklearn ≤ 1.2 yields a **class-blocked** ordering: first 4 positives are exactly `[4852, 1392, 4496, 8583]`, first 4 negatives are exactly `[2998, 4872, 3859, 952]`. The committed 8 rows are precisely **first-4-of-positives-block ++ first-4-of-negatives-block** — i.e. a curated 4-failure/4-healthy selection, not `iloc[:8]`.
  - sklearn ≥ 1.3 interleaves the classes; neither the inputs nor the label sequence `[1,1,1,1,0,0,0,0]` appears.
- Consequence: `README.md`'s reproduce block cannot regenerate the committed artifacts. The "browser model vs Python predict_proba" self-test and the eight "holdout #N" preset buttons are tied to a stale toolchain (or to an earlier version of `train.py` that selected class-balanced examples and was later rewritten without regenerating). Either way, **code and artifact disagree** — the exact failure mode this repo's own CI posture claims to prevent.

Note the subtle tell: the exact ordered pattern — first four draws failures, next four healthy, from a 3.4%-positive stream — has probability ≈1×10⁻⁶ (any 4/4 split in 8 draws: ≈8×10⁻⁵) if drawn as claimed. The rows are genuine holdout rows with genuine labels — it is the *selection story* that is false.

**Fix (pick one):** (a) regenerate with the current code and pin the toolchain (`requirements.txt` with `==` versions); (b) make the selection explicit and deterministic *by design*, e.g. `rng = np.random.RandomState(0); idx = np.flatnonzero(yte.values==1); pick = np.concatenate([rng.choice(idx,4), rng.choice(np.flatnonzero(yte.values==0),4)])` sorted by UDI — honest curation, reproducible forever; (c) at minimum, change the comment to describe what actually happened.

### F3 · HIGH (methodology) — The operating point is tuned on the test set it is scored on
`poc/train.py:71-74`: `summarize()` scans the PR curve **of the holdout set** and picks the threshold maximizing precision subject to recall ≥ 0.80 — then reports that precision/recall as the headline. The threshold (`0.62445`) is a parameter fit on the test data, and the page then hard-codes it into the live gauge (`template.html`: `thr = M.lightgbm_holdout.threshold_recall80`). This is textbook optimistic selection: with only 68 holdout positives, the max-precision scan over ~68 candidate thresholds inflates the reported operating point, and every visitor's "alarm threshold" marker is test-set-derived.

**Fix:** select the threshold on training data (out-of-fold predictions), apply it once to the holdout, report both numbers ("CV-tuned thr = X → holdout P/R = Y/Z"). Cost: a few lines; credibility gain: large.

### F4 · HIGH (design honesty) — The displayed probabilities are not probabilities
The shipped model uses `scale_pos_weight = 28.52` (`poc/train.py:64-65`), which deliberately distorts the sigmoid output. Measured on the reproduced holdout:

- mean(p) = **0.061** vs. true base rate **0.034** (≈1.8× inflation on average);
- score band p ∈ [0.13, 0.98] has an actual failure rate of **0.24**;
- only the extreme tail (p > 0.98 → 0.95 actual) is roughly calibrated;
- the alarm threshold is therefore **62.4%**, presented on-page as "failure probability" with a marker at 62% of the bar.

"Inspect — failure likely" at p = 0.62 that is really ~0.30 is a semantic lie on the main interactive element. Nobody checking the page against a real plant's base rates will reproduce the numbers. (The AutoML ensemble at threshold 0.252 has the same disease in milder form.)

**Fix:** calibrate before display (fit `CalibratedClassifierCV`/isotonic on train OOF, export that — m2cgen handles it), or relabel the gauge "risk score" and show calibrated probability separately.

### F5 · HIGH (use case) — "Prediction" with no time axis
The hero ("Failure **before** it happens") and README ("Predicting a failure … before it happens") sell lead time. AI4I 2020 has none: each row is one milling cycle's process snapshot; the label is whether *that cycle* fails. The model is a **contemporaneous condition classifier**, closer to state monitoring than to predictive maintenance, which requires horizon labels ("fails within next N cycles/hours"), survival handling, or at least temporal ordering of train/test (a real plant's PoC will be validated *forward in time*, not on a random stratified split — which is also vulnerable to temporal leakage on real data). Nowhere does the page draw this line, and it is the first thing a plant-floor skeptic will raise.

**Fix:** one honest paragraph: "this benchmark classifies the current cycle's failure state; deploying for real lead-time prediction requires horizon labels and forward-time validation — part of the engagement, not the demo."

### F6 · HIGH (use case coherence) — The cost story is cited, then never used
The whole motivation (Siemens/Senseye: $1.4T, 11% of revenue, ~25 incidents/month — figures verified against independent coverage [ISM, Aug 2024](https://www.ismworld.org/supply-management-news-and-reports/news-publications/inside-supply-management-magazine/blog/2024/2024-08/the-monthly-metric-unscheduled-downtime/); correctly characterized, incl. the per-plant framing) is asymmetric error costs. Yet:

- the recall ≥ 0.80 target is asserted, not derived (`train.py:71` comment: "missed failures are the expensive error" — then why stop at 80%?);
- no cost matrix (C_FN vs C_FP) is applied anywhere, though the cited report supplies the numbers to build one;
- the page never shows expected-cost-vs-threshold, the single most persuasive chart this dataset can produce;
- at the shipped operating point 29% of alarms are false (23/79) — at fleet scale that is the alarm-fatigue conversation, unaddressed.

**Fix:** add expected-cost curves per 1,000 cycles at 2–3 FN/FP cost ratios; justify (or drop) the 80% figure.

### F7 · MEDIUM (explanation design) — "Why it decides" explains the wrong model
The SHAP/learning-curve images are for `78_Xgboost_GoldenFeatures` (`metrics.json: automl_best_learner`), a model with mljar-generated interaction features (`Torque_multiply_Air temperature`, `Type_diff_Tool wear`, …) that **appear nowhere else on the page and are not the shipped model's inputs**. The SHAP ranking (Air temperature, Rotational speed on top) disagrees with the shipped model's gain chart (Torque 30%, Rotational speed 29%, Tool wear 25%). The eyebrow text does disclose "for the top individual learner," but the section headline is "Why it decides what it decides" — a visitor will read the SHAP chart as explaining the model in the gauge. It does not. The Golden-Features construction is also never mentioned, despite being load-bearing for AutoML's win.

**Fix:** caption each image with the exact model name; add one sentence on Golden Features; or additionally render SHAP for the shipped LightGBM (shap works out of the box) so the explanation section matches the shipped artifact.

### F8 · MEDIUM (statistics) — Single split, 68 positives, no intervals
Every number on the page is a point estimate from one 80/20 split. Verified uncertainty (Wilson/bootstrap, 400 resamples of the reproduced holdout):

- AUC 0.975 → 95% CI **[0.954, 0.992]**
- precision 0.709 → **[0.601, 0.797]**
- recall 0.824 → **[0.716, 0.896]**

The leaderboard's top rows (validation AUC 0.9912–0.9916 among the golden-features XGBoosts) differ by far less than fold noise — the ranking displayed is substantially arbitrary. None of this is surfaced; tiles print three decimals.

**Fix:** ± Wilson intervals on the tiles (trivial: they're computable offline and injectable by `build.py`), or repeated-split / CV-of-everything reporting.

### F9 · MEDIUM (statistical ceiling, undisclosed) — ~8% of positives are unpredictable *by construction*
The dataset's generator adds 18 `RNF` (random) failures and 9 rows labeled `Machine failure = 1` with `Failure Type = "No Failure"` (verified counts). These carry no learnable signal — a hard ceiling ≈ 93% recall. The 12 missed holdout failures decompose as 7×TWF, 2×HDF, 1×PWF, 2×No-Failure (verified). The page presents recall as a pure tuning dial ("tuned for ≥80% of failures caught") without noting that the benchmark itself eats a chunk of the headroom. Minor, but the target audience will eventually discover it — better from you than from them.

### F10 · MEDIUM (reproducibility posture) — "Every model in the leaderboard is reproducible" is not supportable
`template.html` method list, item 3. Three independent reasons this claim fails:

1. **No pinned dependencies exist at all** — no `requirements.txt`, no lockfile; README's reproduce block is an unpinned `pip install` of nine packages.
2. **The AutoML budget is wall-clock** (`total_time_limit=900`, `train.py:50`): mljar's search trajectory depends on machine speed, so model *set*, hyperparameters, and ensemble composition vary across hardware even with identical seeds. The commit message's "78 models" is a property of one $48/month droplet on one afternoon.
3. F2: the committed artifacts already diverge from the committed code.

**Verified credit where due:** despite the version fragility, re-training the shipped recipe on the reproduced split under lightgbm 4.7.0 / sklearn 1.9.1 reproduced the committed numbers **to six decimals** (AUC 0.974782, AP 0.808430, thr 0.624450, confusion 56/23/12/1909 — identical), and `docs/build.py` re-run in a clean copy reproduced `docs/index.html` and `docs/model.js` byte-identically. The artifacts are internally consistent; it is the *regeneration path* that is unenforced.

### F11 · MEDIUM (CI) — CI does not guard the thing this repo exists to guarantee
`.github/workflows/ci.yml`: one job checks CI-policy hygiene (permissions, pinning, dependabot), the other shellchecks shell scripts — of which the repo contains **zero**, so the "build and test" job is vacuous. Nothing runs `train.py`, nothing runs `docs/build.py`, nothing diffs `docs/` against `poc/out/` — the index.html/model.js drift F2 exemplifies would ship silently. The ci-kit drift gate only triggers on manifest files this repo doesn't use. Dependabot covers only GitHub Actions.

**Fix:** add a job: `pip install -r requirements.txt && python docs/build.py && git diff --exit-code docs/` plus a Node smoke test that loads `model.js` and re-checks the self-test vectors (both verified to work headlessly during this review — the whole guard costs ~10 lines).

### F12 · LOW (design) — The page never runs the comparison that would actually persuade
The strongest adversarial question is "why not six lines of if/else — the failure physics are documented?" The dataset's own generator rules (HDF: ΔT < 8.6 K & rpm < 1380; PWF: power < 3.5 kW or > 9 kW; OSF: wear·torque > 11/12/13 k·min·Nm per tier — all faithfully rendered in the live "derived" panel!) make a legitimate baseline. This review built it (thresholds fit on train only): **AUC 0.909, AP 0.320; at recall ≥ 0.80 → precision 0.31, confusion tp=60 fp=132 fn=8**. So the ML genuinely earns its complexity (+0.066 AUC, AP ×2.5, FP 132→23 at comparable recall) — and the page misses the chance to prove it. Right now the strongest argument *for* the PoC exists only in this reviewer's scratch files.

### F13 · LOW (privacy/consistency) — "Nothing leaves this page" while the page talks to Google
`template.html` preconnects to and loads **Google Fonts** (three families). Contextually the sentence is about sensor inputs, but a page pitched as airgap-friendly ("runs entirely in the browser," GitHub-Pages-only) breaks offline and phones home on first paint. Self-host the fonts (or fall back to system stacks). No CSP, no SRI — acceptable for a static artifact, worth one `<meta>` line.

### F14 · LOW (a11y/polish)
- The gauge (`#prob`, `#verdict`) updates on every slider input with **no `aria-live`** — screen-reader users get nothing.
- Canvases are 640×480 CSS-stretched: blurry on HiDPI (no `devicePixelRatio` handling).
- Preset buttons give no indication of which is active.
- Slider bounds silently clamp to dataset min/max (defensible — no extrapolation — but say so; currently an engineer dragging Torque to the rail doesn't know the model has never seen beyond it).
- `model.js` is 902 KB unminified, ~400 boosted trees; mljar's own learning-curve image shows test AUC plateauing by ~iteration 50–137. Half the file is dead weight against parse time on shop-floor tablets. `importance.json`'s gain shares are also computed with `importance_type="gain"` from the booster while `metrics.json` records `importance_type: "split"` (the sklearn-wrapper default) — harmless, but the provenance record contradicts the artifact.
- `train.py:99-101`: slider ranges/medians and `failure_medians` are computed on **all 10k rows including the holdout**. Metrics are untouched (verified clean), but the UI narrative is fit on test data — a purist stain in a repo whose brand is hygiene.
- "78 models" tiles/hero: also state "incl. the ensemble row."
- The Type dropdown's decorative fleet shares are wrong: page says "L 50% / M 30% / H 20%"; the dataset is **L 60.0% / M 30.0% / H 10.0%** (verified counts 6000/2997/1003). Trivial, but it is a checkable claim that fails — the kind of nick that costs trust with exactly the audience this page courts.

### F15 · INFO (small code observations, no action needed)
- `train.py:53-54`: the mljar negated-metric handling (`sort ascending`, `-metric_value`) is correct and the comment documents it — this is the kind of trap most people get wrong; verified against `leaderboard.csv` (all `metric_value` negative; best = Ensemble = min).
- `build.py` `abs(float(metric_value))` matches.
- `probOf()` in the page correctly handles m2cgen's `[1-p, p]` return; the two-branch sigmoid in `model.js` avoids `exp` overflow — genuinely careful export path.
- PR/ROC curves are 120-point linspace samples of the holdout curve; the PR points get re-sorted by recall in JS before drawing — correct, slightly hacky.
- No XSS surface: all `innerHTML` targets are repo-generated strings; no query-parameter reading anywhere in the page.

---

## Part 2 — What survives adversarial scrutiny (credit where due)

1. **Leak hygiene is exemplary for this dataset.** The #1 mistake with AI4I 2020 is keeping `TWF/HDF/PWF/OSF/RNF` as features; `train.py`'s `LEAK` list (with `UDI`, `Product ID`) excludes them, and the assert-verified feature set ships to the browser. Verified: none of the six inputs encodes the target.
2. **The exported model is exactly the trained model.** All 8 self-test vectors reproduce Python `predict_proba` in Node to max |Δ| = 2.8e-17. The footer's "model.js is the whole inference runtime" is literally true.
3. **The headline numbers are real.** Independently reproduced: AUC 0.9748 / AP 0.8084 / confusion matrix identical. No test-set leakage into *features*; the stratified holdout was never touched by training (the leakage that exists is in *threshold selection*, F3, and *UI stats*, F14).
4. **ML beats the documented physics.** The rule baseline built from the dataset's own generator rules loses clearly (AUC 0.909 vs 0.975; AP 0.32 vs 0.81) — the PoC's core thesis (AutoML/GBDT adds value here) is *true*, just never demonstrated on-page (F12).
5. **The external claims check out.** Siemens/Senseye 2024 figures ($1.4T, 11%, ~25/month) match the report's coverage; the synthetic nature of AI4I is disclosed on the page in the hero's source line; CC BY 4.0 attribution with link is present; the five-method "What this is not" list and the dual AutoML-vs-shipped tiles are more honest than 95% of PoC pages.
6. **Deterministic build, in-sync artifacts.** Re-ran `build.py` in a clean copy: `index.html` and `model.js` byte-identical to committed. The `/*__DATA__*/{}` single-slot injection with an assert is a tidy pattern.

---

## Part 3 — Prioritized fixes

**P0 — do before showing this to anyone technical**
1. Rewrite the hero sentence (F1) to match `train.py`.
2. Regenerate or re-story the self-test/preset rows; make selection explicit and seed-deterministic (F2).
3. Move threshold selection to train/OOF; report holdout numbers at the CV-chosen threshold (F3).
4. Add `requirements.txt` with exact pins (F10); note that mljar results are hardware-dependent.

**P1 — credibility upgrades, each ≤ an hour**
5. Calibrate or relabel the probability gauge (F4); show "risk score" + calibrated % if calibration export is too much work this week.
6. Add the horizon caveat paragraph (F5) and an expected-cost chart (F6).
7. Caption the SHAP images with the exact learner name + one line on Golden Features (F7).
8. CI job: rebuild `docs/` from `poc/out/` and `git diff --exit-code`; Node smoke test of `model.js` vs `selftest.json` (F11).
9. Wilson CIs on the four tiles (F8).

**P2 — polish**
10. Rule-baseline comparison row (F12); RNF/ceiling footnote (F9); self-hosted fonts (F13); `aria-live`, HiDPI canvases, active-preset state, extrapolation notice (F14); prune the tree count or minify `model.js`.

---

## Appendix — verification log (commands/results from this review)

| Check | Result |
|---|---|
| Rebuild `docs/` via `build.py`, diff vs committed | byte-identical (index.html, model.js) |
| `model.js` in Node vs `selftest.json` | max abs Δ = 2.78e-17 → PASS |
| Dataset integrity (mirrored CSV vs `dataset.json`) | n=10000, positives=339, all feature min/max/median exact-match |
| `Machine failure == OR(five mode cols)` | **False** — 27 rows differ (18 RNF-random, 9 target-1 "No Failure") |
| Reproduce split+LightGBM (sklearn 1.9.1, lightgbm 4.7.0) | AUC 0.974782 / AP 0.808430 / thr 0.624450 / 56-23-12-1909 — exact match to `metrics.json` |
| `train_test_split` ordering, sklearn 1.1.3→1.9.1 | committed selftest = first4(+) ++ first4(−) of the ≤1.2 class-blocked order; matches **no** probed version's `iloc[:8]` |
| Rule baseline (documented physics, train-fit thresholds) | AUC 0.909, AP 0.320; @rec≥0.8: P=0.31, 60/132/8/1800 |
| Shipped-model calibration (holdout) | mean p 0.061 vs base 0.034; band [0.13,0.98] → actual 0.24 |
| Bootstrap AUC CI (400 resamples) | [0.954, 0.992]; Wilson: prec [0.601,0.797], rec [0.716,0.896] |
| Missed-failure decomposition (12 FN) | 7 TWF, 2 HDF, 1 PWF, 2 No-Failure |
| Type distribution vs page's hardcoded "L 50% / M 30% / H 20%" | actual 60.0% / 30.0% / 10.0% (page's parenthetical is decorative, slightly wrong: H is 10%, not 20%) |
| Siemens TCOD 2024 figures | consistent with ISM/Aug-2024 and other independent coverage |

*Reviewer's note: findings F1–F3 are the ones a hostile reader would find in an afternoon. Everything else here is the kind of thing that gets found in an afternoon *after* those three are fixed.*
