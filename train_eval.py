#!/usr/bin/env python3
"""CardioFirst: train and evaluate a model on the UCI Heart Disease (Cleveland) data.

Data scope: the dataset describes 303 patients undergoing angiography at the Cleveland
Clinic (Detrano et al. 1989, Am J Cardiol 64:304-310, abstract at
https://pubmed.ncbi.nlm.nih.gov/2756873/). The model therefore learns from angiography patients only. It is a
research prototype and has NOT been tested on patients waiting for angiography, which is
the population a triage tool would actually serve.

Task (as defined in this study): among angiography patients, score the probability that
angiographic narrowing exceeds 50% in at least one major vessel (UCI field `num` > 0).

Protocol (held-out evaluation, seed 42 unless stated):
  1. Stratified 75/25 train/test split. The test set is used only for reporting: it is not
     used to choose the model, the hyper-settings or the threshold.
  2. Model selection: logistic regression (LR) vs random forest (RF), each scored by 5-fold
     stratified cross-validation INSIDE the training split. The higher inner-CV AUROC is the
     selected model (ties go to LR). Test metrics are then reported for both models.
  3. Threshold: out-of-fold (OOF) probabilities of the selected model on the training split
     are used to pick the threshold that minimises an assumed expected cost (FN = 5, FP = 1).
     The 5:1 ratio is a stated assumption, not clinically validated. Results for 1:1, 2:1,
     5:1 and 10:1 are reported.
  4. Test metrics are computed once with the training-set threshold. Bootstrap 95% CI for
     AUROC; Wilson 95% CI for sensitivity and specificity.
  5. Calibration on the test set (reliability bins, Brier score, calibration slope/intercept)
     and decision curve analysis (net benefit vs treat-all and treat-none) on the test set.
  6. Stability: steps 1-4 repeated over 20 random splits (seeds 0-19).
  7. Browser demo: the logistic regression (fit on the training split only, same threshold
     rule) is exported to demo/model_params.js. check_demo_parity.js checks the browser
     code against scikit-learn on all 303 rows.

Run:  python3 -I train_eval.py   (writes results/, model.json and demo/model_params.js)
Requires: numpy, pandas, scikit-learn, matplotlib (see requirements.txt).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "processed.cleveland.data"
RESULTS = HERE / "results"
MODEL_JSON = HERE / "model.json"
DEMO_DIR = HERE / "demo"

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
FEATURES = COLS[:-1]

COST_FN = 5.0      # assumed cost of a missed patient (stated assumption, not validated)
COST_FP = 1.0      # assumed cost of one false alarm
TEST_SIZE = 0.25
SEED = 42
N_BOOT = 1000
N_REPEATS = 20
COST_RATIOS = [1, 2, 5, 10]   # FN:FP ratios for the sensitivity check
THRESH_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
DCA_GRID = np.round(np.arange(0.01, 0.901, 0.01), 2)
MODEL_NAMES = ["logistic_regression", "random_forest"]


def load_data():
    df = pd.read_csv(DATA, header=None, names=COLS, na_values="?")
    assert len(df) == 303, len(df)
    X = df[FEATURES].astype(float)
    y = (df["num"] > 0).astype(int).to_numpy()
    return X, y


def make_model(name, seed=SEED):
    if name == "logistic_regression":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000)),
        ])
    if name == "random_forest":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)),
        ])
    if name == "baseline_age_sex_lr":
        return make_model("logistic_regression")
    raise ValueError(name)


def expected_cost(y, flag, fn_cost=COST_FN, fp_cost=COST_FP):
    fn = np.sum((y == 1) & (flag == 0))
    fp = np.sum((y == 0) & (flag == 1))
    return (fn_cost * fn + fp_cost * fp) / len(y)


def pick_threshold(oof_p, y, fn_cost=COST_FN, fp_cost=COST_FP):
    costs = [expected_cost(y, (oof_p >= t).astype(int), fn_cost, fp_cost) for t in THRESH_GRID]
    return float(THRESH_GRID[int(np.argmin(costs))])  # ties -> lowest threshold


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


def evaluate(y, p, thr):
    flag = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    return {
        "threshold": thr,
        "auroc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "sensitivity_95ci_wilson": wilson(tp, tp + fn),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "specificity_95ci_wilson": wilson(tn, tn + fp),
        "ppv": float(tp / (tp + fp)) if (tp + fp) else float("nan"),
        "npv": float(tn / (tn + fn)) if (tn + fn) else float("nan"),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "flagged_rate": float(flag.mean()),
        "cost_per_patient": float(expected_cost(y, flag)),
    }


def net_benefit(y, p, pt):
    flag = p >= pt
    n = len(y)
    tp = np.sum(flag & (y == 1))
    fp = np.sum(flag & (y == 0))
    return float(tp / n - fp / n * pt / (1 - pt))


def run_split(X, y, seed):
    """Full protocol for one split. Returns per-model metrics and test probabilities."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    # Inner-CV model selection (training split only)
    inner = {}
    for name in MODEL_NAMES:
        oof = cross_val_predict(make_model(name, seed), Xtr[FEATURES], ytr, cv=cv,
                                method="predict_proba")[:, 1]
        inner[name] = {"oof_auroc": float(roc_auc_score(ytr, oof)), "oof": oof}
    selected = "random_forest" if inner["random_forest"]["oof_auroc"] > inner["logistic_regression"]["oof_auroc"] else "logistic_regression"

    out, probs, thresholds = {}, {}, {}
    for name in MODEL_NAMES:
        oof = inner[name]["oof"]
        thr = pick_threshold(oof, ytr)
        model = make_model(name, seed).fit(Xtr[FEATURES], ytr)
        p = model.predict_proba(Xte[FEATURES])[:, 1]
        out[name] = evaluate(yte, p, thr)
        out[name]["train_oof_auroc"] = inner[name]["oof_auroc"]
        out[name]["train_oof_brier"] = float(brier_score_loss(ytr, oof))
        probs[name], thresholds[name] = p, thr
    # Age-and-sex-only logistic regression (weak baseline)
    oof_b = cross_val_predict(make_model("baseline_age_sex_lr"), Xtr[["age", "sex"]], ytr, cv=cv,
                              method="predict_proba")[:, 1]
    thr_b = pick_threshold(oof_b, ytr)
    pb = make_model("baseline_age_sex_lr").fit(Xtr[["age", "sex"]], ytr).predict_proba(Xte[["age", "sex"]])[:, 1]
    out["baseline_age_sex_lr"] = evaluate(yte, pb, thr_b)
    probs["baseline_age_sex_lr"], thresholds["baseline_age_sex_lr"] = pb, thr_b
    out["baseline_flag_all"] = evaluate(yte, np.ones(len(yte)), 0.5)
    out["baseline_flag_none"] = evaluate(yte, np.zeros(len(yte)), 0.5)
    return {"models": out, "probs": probs, "thresholds": thresholds, "selected": selected,
            "inner": {k: v["oof_auroc"] for k, v in inner.items()},
            "split": (Xtr, Xte, ytr, yte, cv)}


def bootstrap_auroc(y, p, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        aucs.append(roc_auc_score(yb, p[idx]))
    return {"auroc_95ci_bootstrap": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
            "n_resamples": len(aucs)}


def calibration_stats(y, p):
    """Calibration slope/intercept by logistic recalibration of logit(p); bins for the plot."""
    eps = 1e-6
    lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    recal = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y)
    frac, mean_pred = calibration_curve(y, p, n_bins=5, strategy="quantile")
    return {"calibration_slope": float(recal.coef_[0][0]),
            "calibration_intercept": float(recal.intercept_[0]),
            "bins_mean_predicted": [float(v) for v in mean_pred],
            "bins_observed_fraction": [float(v) for v in frac]}


def export_model(model, thr):
    imp = model.named_steps["impute"]
    sc = model.named_steps["scale"]
    lr = model.named_steps["clf"]
    params = {
        "features": FEATURES,
        "impute_median": [float(v) for v in imp.statistics_],
        "scaler_mean": [float(v) for v in sc.mean_],
        "scaler_scale": [float(v) for v in sc.scale_],
        "coef": [float(v) for v in lr.coef_[0]],
        "intercept": float(lr.intercept_[0]),
        "threshold": thr,
        "trained_on": "75% stratified training split, seed 42 (test split not used)",
    }
    MODEL_JSON.write_text(json.dumps(params, indent=2), encoding="utf-8")
    js = "window.CARDIO_MODEL = " + json.dumps(params, indent=1) + ";\n"
    (DEMO_DIR / "model_params.js").write_text(js, encoding="utf-8")
    return params


def manual_predict(params, row):
    z = []
    for i, v in enumerate(row):
        x = params["impute_median"][i] if np.isnan(v) else v
        z.append((x - params["scaler_mean"][i]) / params["scaler_scale"][i])
    logit = params["intercept"] + sum(c * zi for c, zi in zip(params["coef"], z))
    return 1.0 / (1.0 + np.exp(-logit))


def main():
    RESULTS.mkdir(exist_ok=True)
    DEMO_DIR.mkdir(exist_ok=True)
    X, y = load_data()
    print(f"rows={len(X)} positives={int(y.sum())} negatives={int((y == 0).sum())} "
          f"missing_cells={int(X.isna().sum().sum())}")

    # 1. Main held-out split (seed 42)
    main_run = run_split(X, y, SEED)
    Xtr, Xte, ytr, yte, cv = main_run["split"]
    probs, thr = main_run["probs"], main_run["thresholds"]
    out = main_run["models"]
    for name in MODEL_NAMES:
        out[name]["bootstrap"] = bootstrap_auroc(yte, probs[name])
        out[name]["calibration_test"] = calibration_stats(yte, probs[name])
    summary = {"main_split_seed": SEED, "n_train": int(len(ytr)), "n_test": int(len(yte)),
               "test_positives": int(yte.sum()), "cost_fn": COST_FN, "cost_fp": COST_FP,
               "selection": {"rule": "higher 5-fold inner-CV AUROC inside the training split (ties to LR)",
                             "inner_cv_auroc": main_run["inner"], "selected": main_run["selected"]},
               "models": out}

    # 2. Decision curve analysis (test set)
    dca = []
    prev = float(yte.mean())
    for pt in DCA_GRID:
        dca.append({"threshold_probability": float(pt),
                    "logistic_regression": net_benefit(yte, probs["logistic_regression"], pt),
                    "random_forest": net_benefit(yte, probs["random_forest"], pt),
                    "treat_all": float(prev - (1 - prev) * pt / (1 - pt)),
                    "treat_none": 0.0})
    dca_df = pd.DataFrame(dca)
    dca_df.to_csv(RESULTS / "decision_curve_seed42.csv", index=False)
    summary["decision_curve"] = {
        "net_benefit_at": {str(pt): {k: round(float(dca_df.loc[dca_df.threshold_probability == pt, k].iloc[0]), 4)
                                     for k in ["logistic_regression", "random_forest", "treat_all"]}
                           for pt in [0.05, 0.10, 0.20, 0.30, 0.50]},
        "lr_beats_both_defaults_range": _range_where(dca_df, "logistic_regression"),
        "rf_beats_both_defaults_range": _range_where(dca_df, "random_forest"),
    }

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(dca_df.threshold_probability, dca_df.logistic_regression, label="Logistic regression")
    ax.plot(dca_df.threshold_probability, dca_df.random_forest, label="Random forest")
    ax.plot(dca_df.threshold_probability, dca_df.treat_all, "--", color="grey", label="Flag all")
    ax.axhline(0, color="black", lw=0.8, label="Flag none")
    ax.set_ylim(-0.1, max(0.5, float(dca_df.treat_all.max()) + 0.05))
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit (test set, n=76)")
    ax.set_title("Decision curve analysis")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "decision_curve_seed42.png", dpi=120)
    plt.close(fig)

    # 3. Calibration plot (test set)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect")
    for name in MODEL_NAMES:
        c = out[name]["calibration_test"]
        ax.plot(c["bins_mean_predicted"], c["bins_observed_fraction"], "o-", label=name)
    ax.set_xlabel("Mean predicted probability (quantile bin)")
    ax.set_ylabel("Observed fraction with narrowing")
    ax.set_title("Calibration, test set (5 bins)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "calibration_seed42.png", dpi=120)
    plt.close(fig)

    # 4. Cost-ratio sensitivity: threshold re-picked on the training OOF for each ratio (LR)
    cost_sens = {}
    oof_lr = cross_val_predict(make_model("logistic_regression"), Xtr[FEATURES], ytr, cv=cv,
                               method="predict_proba")[:, 1]
    lr_model = make_model("logistic_regression").fit(Xtr[FEATURES], ytr)
    p_lr = lr_model.predict_proba(Xte[FEATURES])[:, 1]
    for r in COST_RATIOS:
        t_r = pick_threshold(oof_lr, ytr, fn_cost=float(r), fp_cost=1.0)
        res = evaluate(yte, p_lr, t_r)
        cost_sens[f"FN:FP={r}:1"] = {k: res[k] for k in
                                     ["threshold", "auroc", "sensitivity", "specificity",
                                      "flagged_rate", "fn", "fp"]}
    summary["cost_ratio_sensitivity_logistic_regression"] = cost_sens

    # 5. Stability over 20 random splits
    rep = {}
    for seed in range(N_REPEATS):
        res = run_split(X, y, seed)
        for name, m in res["models"].items():
            rep.setdefault(name, []).append(m)
        rep.setdefault("selected_is_random_forest", []).append(
            {"v": 1.0 if res["selected"] == "random_forest" else 0.0})
    rep_summary = {}
    for name, runs in rep.items():
        if name == "selected_is_random_forest":
            summary["stability_selected_random_forest_count"] = int(sum(r["v"] for r in runs))
            continue
        rep_summary[name] = {}
        for k in ["auroc", "sensitivity", "specificity", "brier", "cost_per_patient"]:
            vals = np.array([r[k] for r in runs], dtype=float)
            rep_summary[name][k] = {"mean": round(float(np.nanmean(vals)), 3),
                                    "min": round(float(np.nanmin(vals)), 3),
                                    "max": round(float(np.nanmax(vals)), 3)}
    summary["repeated_splits"] = {"n_splits": N_REPEATS, "seeds": f"0-{N_REPEATS - 1}",
                                  "summary": rep_summary}

    # 6. Export the logistic regression for the browser demo (fit on training split only)
    thr_lr = thr["logistic_regression"]
    params = export_model(lr_model, thr_lr)
    manual = np.array([manual_predict(params, r) for r in Xte[FEATURES].to_numpy()])
    max_diff = float(np.max(np.abs(manual - p_lr)))
    assert max_diff < 1e-9, max_diff
    summary["demo_parity_max_abs_diff_test_rows"] = max_diff
    all_p = lr_model.predict_proba(X[FEATURES])[:, 1]
    pd.DataFrame({"row": np.arange(len(X)), "prob": all_p}).to_csv(
        RESULTS / "final_lr_probs_all_rows.csv", index=False)

    pd.DataFrame({"test_row_in_split": np.arange(len(yte)), "true_label": yte,
                  "lr_prob": probs["logistic_regression"].round(4),
                  "lr_flag": (probs["logistic_regression"] >= thr["logistic_regression"]).astype(int),
                  "rf_prob": probs["random_forest"].round(4)}).to_csv(
        RESULTS / "test_predictions_seed42.csv", index=False)

    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def _range_where(dca_df, col):
    ok = dca_df[(dca_df[col] > dca_df["treat_all"]) & (dca_df[col] > dca_df["treat_none"])]
    if ok.empty:
        return None
    return [float(ok.threshold_probability.min()), float(ok.threshold_probability.max())]


if __name__ == "__main__":
    main()
