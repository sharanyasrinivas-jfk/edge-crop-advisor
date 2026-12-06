"""Train, tune, stress-test and explain crop-recommendation models.

Pipeline
    1. Load + clean data, stratified train/test split (test set touched once).
    2. Compare baseline models AND noise-augmented variants with stratified 5-fold CV,
       scoring clean accuracy, log-loss and accuracy on noise-corrupted validation data.
    3. Select the model with the best equal-weighted score of clean and noisy CV
       accuracy (ties broken by log-loss). Both numbers are shown for every model.
    4. Evaluate once on the held-out test set (clean + noisy).
    5. Explainability: permutation importance + per-crop "ideal condition" profiles.
    6. Out-of-distribution detector (IsolationForest) so the app can flag odd inputs.

Outputs: model/model.joblib, model/metrics.json, static/*.png

Usage:  python train.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    top_k_accuracy_score,
)
from sklearn.model_selection import (  # noqa: E402
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from conformal import (  # noqa: E402
    conformal_threshold,
    evaluate_sets,
    oof_true_class_scores,
)
from noise_aug import NoiseAugmentedClassifier, add_noise, noisy_accuracy_scorer  # noqa: E402
from partial import proba_with_missing, random_mask  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "Crop_recommendation.csv"
MODEL_DIR = ROOT / "model"
STATIC = ROOT / "static"
SEED = 42

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"
NOISE_LEVELS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]  # noise std as a fraction of feature std
AUG_LEVELS = (0.1, 0.25, 0.5)  # noise levels used to augment training data
NOISY_SELECTION_LEVELS = (0.25, 0.5)  # levels used by the CV "noisy accuracy" score
ALPHA = 0.1  # conformal miscoverage: sets contain the true crop ~90% of the time
FIELD_NOISE = 0.25  # noise level used for the reliability diagram
TIERS = {"precise": 0.0, "field": 0.25, "rough": 0.5}  # sensor quality -> calibration noise
MAX_MISSING = 3  # the app accepts up to 3 of 7 inputs missing


def augmented(est):
    return NoiseAugmentedClassifier(est, levels=AUG_LEVELS, copies=2, random_state=SEED)


def mlp():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=400, random_state=SEED),
    )


def base_models() -> dict:
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "SVM (RBF)": make_pipeline(
            StandardScaler(), CalibratedClassifierCV(SVC(random_state=SEED), ensemble=False)
        ),
        "Gaussian NB": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED),
        "MLP (neural net)": mlp(),
    }


def tune_random_forest(X, y, cv):
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        param_distributions={
            "n_estimators": [200, 300, 500],
            "max_depth": [None, 10, 20, 30],
            "min_samples_leaf": [1, 2, 3, 5],
            "max_features": ["sqrt", "log2", 0.5],
        },
        n_iter=12,
        cv=cv,
        scoring="accuracy",
        random_state=SEED,
        n_jobs=1,
    )
    search.fit(X, y)
    return search.best_params_


def main() -> None:
    df = pd.read_csv(DATA)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise SystemExit(f"Dataset is missing columns: {sorted(missing)}")
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # ---- 1. candidates: baselines + noise-augmented variants ---------------
    print("Tuning Random Forest ...")
    rf_params = tune_random_forest(X_tr, y_tr, cv)
    print(f"  best params: {rf_params}")
    rf_tuned = RandomForestClassifier(random_state=SEED, n_jobs=-1, **rf_params)

    models = base_models()
    models["Random Forest (tuned)"] = rf_tuned
    models["Gaussian NB + noise-aug"] = augmented(GaussianNB())
    models["KNN + noise-aug"] = augmented(
        make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
    )
    models["Random Forest + noise-aug"] = augmented(clone(rf_tuned))
    models["Hist GB + noise-aug"] = augmented(HistGradientBoostingClassifier(random_state=SEED))
    models["MLP + noise-aug"] = augmented(mlp())

    scoring = {
        "accuracy": "accuracy",
        "neg_log_loss": "neg_log_loss",
        "noisy": noisy_accuracy_scorer(NOISY_SELECTION_LEVELS, draws=3, seed=SEED),
    }
    cv_results = {}
    print(f"\n{'Model':<28}{'Clean':>8}{'±':>8}{'Noisy':>8}{'LogLoss':>9}")
    for name, est in models.items():
        r = cross_validate(est, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1)
        cv_results[name] = {
            "accuracy": float(r["test_accuracy"].mean()),
            "std": float(r["test_accuracy"].std()),
            "noisy_accuracy": float(r["test_noisy"].mean()),
            "log_loss": float(-r["test_neg_log_loss"].mean()),
        }
        c = cv_results[name]
        print(
            f"{name:<28}{c['accuracy']:>8.4f}{c['std']:>8.4f}"
            f"{c['noisy_accuracy']:>8.4f}{c['log_loss']:>9.4f}"
        )

    # ---- 2. selection ------------------------------------------------------
    # Objective stated up front: deployment sees noisy sensors, but we also want to be
    # right on clean readings, so weight them equally. Log-loss breaks ties.
    for c in cv_results.values():
        c["score"] = 0.5 * c["accuracy"] + 0.5 * c["noisy_accuracy"]
    best_name = max(
        cv_results, key=lambda n: (round(cv_results[n]["score"], 3), -cv_results[n]["log_loss"])
    )
    print(f"\nSelected (best 0.5*clean + 0.5*noisy): {best_name}")

    plt.figure(figsize=(7.5, 5))
    for name, c in cv_results.items():
        aug = "noise-aug" in name
        plt.scatter(
            c["accuracy"], c["noisy_accuracy"], s=110 if name == best_name else 60,
            marker="D" if aug else "o", color="#1f7a43" if aug else "#7a8f80",
            edgecolor="black" if name == best_name else "none", zorder=3,
        )
        plt.annotate(name, (c["accuracy"], c["noisy_accuracy"]), fontsize=7,
                     xytext=(4, 4), textcoords="offset points")
    plt.xlabel("CV accuracy on clean data")
    plt.ylabel("CV accuracy on noisy data (noise 0.25 / 0.5)")
    plt.title("Clean vs noisy accuracy (diamonds = noise-aware training)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(STATIC / "tradeoff.png", dpi=110)
    plt.close()

    # ---- 3. held-out evaluation -------------------------------------------
    best = clone(models[best_name]).fit(X_tr, y_tr)
    proba = best.predict_proba(X_te)
    preds = best.classes_[proba.argmax(1)]
    onehot = pd.get_dummies(y_te).reindex(columns=best.classes_, fill_value=0).values
    test = {
        "accuracy": float(accuracy_score(y_te, preds)),
        "top3_accuracy": float(top_k_accuracy_score(y_te, proba, k=3, labels=best.classes_)),
        "macro_f1": float(f1_score(y_te, preds, average="macro")),
        "log_loss": float(log_loss(y_te, proba, labels=best.classes_)),
        "brier": float(((proba - onehot) ** 2).sum(1).mean()),
    }
    print("\nHeld-out test:", {k: round(v, 4) for k, v in test.items()})
    report = classification_report(y_te, preds, output_dict=True, zero_division=0)
    per_class = {k: v for k, v in report.items() if k in set(map(str, y.unique()))}

    # ---- 4. robustness: same noisy test sets for every model ---------------
    feat_std = X_tr.std().values
    rng = np.random.default_rng(SEED)
    noisy_sets = {
        lv: [add_noise(X_te, lv, feat_std, rng) for _ in range(5)] for lv in NOISE_LEVELS
    }
    plot_models = {
        "Decision Tree": "Decision Tree",
        "KNN": "KNN",
        "Gaussian NB": "Gaussian NB",
        "Random Forest (tuned)": "Random Forest (tuned)",
        "Random Forest + noise-aug": "Random Forest + noise-aug",
    }
    plot_models[best_name] = best_name
    robust = {}
    for name in plot_models:
        m = clone(models[name]).fit(X_tr, y_tr)
        robust[name] = [
            float(np.mean([accuracy_score(y_te, m.predict(Xn)) for Xn in noisy_sets[lv]]))
            for lv in NOISE_LEVELS
        ]

    plt.figure(figsize=(7.5, 4.5))
    for name, accs in robust.items():
        selected = name == best_name
        plt.plot(
            NOISE_LEVELS, accs, marker="o", label=name + (" (deployed)" if selected else ""),
            lw=3 if selected else 1.4, alpha=1 if selected else 0.75,
        )
    plt.xlabel("Input noise (std as fraction of each feature's std)")
    plt.ylabel("Test accuracy")
    plt.title("Robustness to noisy sensor inputs")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(STATIC / "robustness.png", dpi=110)
    plt.close()

    # ---- 5. explainability -------------------------------------------------
    pi = permutation_importance(
        best, X_te, y_te, n_repeats=10, random_state=SEED, scoring="accuracy", n_jobs=1
    )
    importances = {
        f: {"mean": float(m), "std": float(s)}
        for f, m, s in zip(FEATURES, pi.importances_mean, pi.importances_std)
    }
    order = np.argsort(pi.importances_mean)
    plt.figure(figsize=(7, 4))
    plt.barh(
        [FEATURES[i] for i in order], pi.importances_mean[order],
        xerr=pi.importances_std[order], color="#1f7a43",
    )
    plt.xlabel("Drop in test accuracy when feature is shuffled")
    plt.title("Permutation feature importance")
    plt.tight_layout()
    plt.savefig(STATIC / "feature_importance.png", dpi=110)
    plt.close()

    profiles = {
        crop: {
            f: {
                "mean": float(g[f].mean()),
                "p5": float(g[f].quantile(0.05)),
                "p95": float(g[f].quantile(0.95)),
            }
            for f in FEATURES
        }
        for crop, g in df.groupby(TARGET)
    }

    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_te, preds, ax=ax, xticks_rotation=70, colorbar=False, cmap="Greens"
    )
    ax.set_title(f"{best_name} - confusion matrix (test acc={test['accuracy']:.3f})")
    fig.tight_layout()
    fig.savefig(STATIC / "confusion_matrix.png", dpi=110)
    plt.close(fig)

    corr = df[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Feature correlation")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(STATIC / "correlation.png", dpi=110)
    plt.close(fig)

    # ---- 5b. conformal prediction sets: one threshold per (sensor tier, #missing) --
    # Thresholds from out-of-fold scores on the TRAINING split, evaluated on the
    # untouched test split. The guarantee only holds when the test condition matches
    # the calibration condition; the mismatch table shows what happens when it does not.
    means_tr = X_tr.mean().to_dict()
    settings = [(lv, k) for lv in TIERS.values() for k in range(MAX_MISSING + 1)]
    cal = oof_true_class_scores(models[best_name], X_tr, y_tr, settings, X_tr.std(), means_tr, SEED)
    p_clean = best.predict_proba(X_te)
    p_noisy = [best.predict_proba(Xn) for Xn in noisy_sets[FIELD_NOISE]]
    mask_rng = np.random.default_rng(SEED + 1)
    conformal_eval = {}
    for tier, cal_lv in TIERS.items():
        q = conformal_threshold(cal[(cal_lv, 0)], ALPHA)
        per_test = {}
        for test_tier, test_lv in TIERS.items():
            rs = [
                evaluate_sets(best.predict_proba(Xn), y_te, best.classes_, q)
                for Xn in noisy_sets[test_lv]
            ]
            per_test[test_tier] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        by_missing = {}
        for k in range(MAX_MISSING + 1):
            qk = conformal_threshold(cal[(cal_lv, k)], ALPHA)
            rs = [
                evaluate_sets(
                    proba_with_missing(best, random_mask(Xn, k, mask_rng), means_tr),
                    y_te, best.classes_, qk,
                )
                for Xn in noisy_sets[cal_lv]
            ]
            by_missing[k] = {"q": qk, **{m_: float(np.mean([r[m_] for r in rs])) for m_ in rs[0]}}
        conformal_eval[tier] = {
            "calibrated_noise": cal_lv, "q": q, "tested_on": per_test, "by_missing": by_missing,
        }
    print("\nConformal sets (target coverage %.0f%%), rows = calibrated for, cols = tested on:" % (100 * (1 - ALPHA)))
    for tier, r in conformal_eval.items():
        cells = "  ".join(
            f"{t}: cov={v['coverage']:.3f} size={v['mean_set_size']:.2f}"
            for t, v in r["tested_on"].items()
        )
        print(f"  {tier:<8} {cells}")
    print("Conformal by #missing inputs (matched tier):")
    for tier, r in conformal_eval.items():
        cells = "  ".join(
            f"k={k}: cov={v['coverage']:.3f} size={v['mean_set_size']:.2f}"
            for k, v in r["by_missing"].items()
        )
        print(f"  {tier:<8} {cells}")

    # ---- 5c. harsher error models + which measurements matter ---------------
    # (a) correlated noise, (b) systematic bias (miscalibrated sensors), (c) missing inputs.
    def correlated_noise(Xd, level, rho=0.5, seed=0):
        g = np.random.default_rng(seed)
        z = np.sqrt(rho) * g.normal(size=(len(Xd), 1)) + np.sqrt(1 - rho) * g.normal(size=Xd.shape)
        return pd.DataFrame(Xd.values + z * feat_std * level, columns=Xd.columns)

    def biased(Xd, level, seed=0):
        g = np.random.default_rng(seed)
        shift = g.choice([-1.0, 1.0], size=Xd.shape[1]) * feat_std * level
        return pd.DataFrame(Xd.values + shift, columns=Xd.columns)

    scen_models = {
        "Gaussian NB": clone(models["Gaussian NB"]).fit(X_tr, y_tr),
        "Random Forest (tuned)": clone(models["Random Forest (tuned)"]).fit(X_tr, y_tr),
        "Random Forest + noise-aug": clone(models["Random Forest + noise-aug"]).fit(X_tr, y_tr),
        best_name: best,
    }
    scenarios = {
        "independent noise 0.25": [add_noise(X_te, 0.25, feat_std, np.random.default_rng(i)) for i in range(5)],
        "correlated noise 0.25 (rho=0.5)": [correlated_noise(X_te, 0.25, seed=i) for i in range(5)],
        "systematic bias 0.25": [biased(X_te, 0.25, seed=i) for i in range(5)],
        "systematic bias 0.5": [biased(X_te, 0.5, seed=i) for i in range(5)],
    }
    scenario_acc = {
        name: {
            sc: float(np.mean([accuracy_score(y_te, m.predict(Xs)) for Xs in sets]))
            for sc, sets in scenarios.items()
        }
        for name, m in scen_models.items()
    }
    print("\nHarsher error models (test accuracy):")
    for name, row in scenario_acc.items():
        print(f"  {name:<28}", {k: round(v, 3) for k, v in row.items()})

    # Accuracy with only some inputs measured (CV on the training split) and the
    # best subset of each size: which measurements are worth paying for?
    from itertools import combinations

    all_subsets = {n: list(combinations(range(len(FEATURES)), n)) for n in range(1, len(FEATURES) + 1)}
    sums = {sub: 0.0 for subs in all_subsets.values() for sub in subs}
    for tr_i, va_i in cv.split(X_tr, y_tr):
        m_ = clone(models[best_name]).fit(X_tr.iloc[tr_i], y_tr.iloc[tr_i])
        Xv, yv = X_tr.iloc[va_i], y_tr.iloc[va_i].values
        for sub in sums:
            keep = list(sub)
            Xm = Xv.astype(float)
            Xm.iloc[:, [i for i in range(len(FEATURES)) if i not in keep]] = np.nan
            pred = m_.classes_[proba_with_missing(m_, Xm, means_tr).argmax(1)]
            sums[sub] += float((pred == yv).mean())
    subset_acc = {
        n: sorted(
            ({"features": [FEATURES[i] for i in sub], "accuracy": sums[sub] / cv.get_n_splits()} for sub in subs),
            key=lambda d: -d["accuracy"],
        )[:3]
        for n, subs in all_subsets.items()
    }
    print("\nBest measurement subsets (CV accuracy):")
    for n, top3 in subset_acc.items():
        print(f"  {n} inputs: {top3[0]['features']} -> {top3[0]['accuracy']:.3f}")

    def reliability(proba, y_true, bins=10):
        conf_ = proba.max(1)
        hit = best.classes_[proba.argmax(1)] == np.asarray(y_true)
        edges = np.linspace(0, 1, bins + 1)
        xs, ys, ws = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (conf_ > lo) & (conf_ <= hi)
            if sel.any():
                xs.append(conf_[sel].mean())
                ys.append(hit[sel].mean())
                ws.append(sel.mean())
        ece = float(np.sum(np.abs(np.array(xs) - np.array(ys)) * np.array(ws)))
        return xs, ys, ece

    plt.figure(figsize=(5.5, 5))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    calibration = {}
    for label, proba_ in [("clean test", p_clean), (f"noisy test ({FIELD_NOISE})", p_noisy[0])]:
        xs, ys, ece = reliability(proba_, y_te)
        calibration[label] = {"ece": ece}
        plt.plot(xs, ys, marker="o", label=f"{label}, ECE={ece:.3f}")
    plt.xlabel("Predicted confidence (top-1)")
    plt.ylabel("Observed accuracy")
    plt.title("Reliability of confidence scores")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(STATIC / "calibration.png", dpi=110)
    plt.close()
    print("Calibration (ECE):", {k: round(v["ece"], 3) for k, v in calibration.items()})

    # ---- 6. final fit on all data + OOD detector ---------------------------
    final = clone(models[best_name]).fit(X, y)
    means_all = X.mean().to_dict()
    cal_all = oof_true_class_scores(models[best_name], X, y, settings, X.std(), means_all, SEED)
    conformal_bundle = {
        "alpha": ALPHA,
        "tiers": TIERS,
        "max_missing": MAX_MISSING,
        # q[tier][n_missing]
        "q": {
            t_: {k: conformal_threshold(cal_all[(lv, k)], ALPHA) for k in range(MAX_MISSING + 1)}
            for t_, lv in TIERS.items()
        },
    }
    scaler = StandardScaler().fit(X)
    iso = IsolationForest(n_estimators=300, random_state=SEED).fit(scaler.transform(X))
    # Threshold = 1st percentile of training scores: ~1% of real data gets flagged.
    ood_threshold = float(np.percentile(iso.score_samples(scaler.transform(X)), 1))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "pipeline": final,
            "features": FEATURES,
            "classes": [str(c) for c in final.classes_],
            "model_name": best_name,
            "ranges": {f: [float(X[f].min()), float(X[f].max())] for f in FEATURES},
            "feature_means": {f: float(X[f].mean()) for f in FEATURES},
            "profiles": profiles,
            "importances": importances,
            "conformal": conformal_bundle,
            "ood": {"scaler": scaler, "iso": iso, "threshold": ood_threshold},
        },
        MODEL_DIR / "model.joblib",
        compress=3,
    )
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "best_model": best_name,
                "rf_best_params": rf_params,
                "aug_levels": list(AUG_LEVELS),
                "cv": cv_results,
                "test": test,
                "robustness": {"noise_levels": NOISE_LEVELS, "accuracy": robust},
                "importances": importances,
                "conformal": {"alpha": ALPHA, "tiers": TIERS, "eval": conformal_eval},
                "calibration": calibration,
                "scenario_robustness": scenario_acc,
                "subset_accuracy": {str(n): v for n, v in subset_acc.items()},
                "n_samples": int(len(df)),
                "per_class": per_class,
            },
            indent=2,
        )
    )
    print("\nSaved model/model.joblib, model/metrics.json and plots in static/")


if __name__ == "__main__":
    main()
