"""Crop Advisor - Flask web app + JSON API for crop recommendation."""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

from conformal import prediction_set
from partial import proba_with_missing

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "model" / "model.joblib"
METRICS_PATH = ROOT / "model" / "metrics.json"

# Form/API field -> (model feature, label, unit, hard min, hard max)
FIELDS = {
    "nitrogen": ("N", "Nitrogen (N)", "kg/ha", 0, 300),
    "phosphorus": ("P", "Phosphorus (P)", "kg/ha", 0, 300),
    "potassium": ("K", "Potassium (K)", "kg/ha", 0, 400),
    "temperature": ("temperature", "Temperature", "°C", -10, 60),
    "humidity": ("humidity", "Humidity", "%", 0, 100),
    "ph": ("ph", "Soil pH", "", 0, 14),
    "rainfall": ("rainfall", "Rainfall", "mm", 0, 600),
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024  # 1 MB upload cap
MAX_BATCH_ROWS = 2000
MIN_INPUTS = 4  # at least this many of the 7 inputs must be provided
COLUMN_ALIASES = {"n": "nitrogen", "p": "phosphorus", "k": "potassium"}  # Kaggle-style names
_bundle = None


def get_bundle() -> dict:
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise RuntimeError("Model not found. Run `python train.py` first.")
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def _is_blank(raw) -> bool:
    return raw is None or str(raw).strip() == ""


def parse_inputs(data) -> tuple[dict, list[str]]:
    """Validate raw input (form, JSON or a CSV row).

    Blank fields (and nulls / empty CSV cells) mean "not measured" and are allowed, as long as
    at least MIN_INPUTS of the 7 inputs are provided. Returns (values by field name, errors).
    """
    values, errors, provided = {}, [], 0
    for name, (_, label, _unit, lo, hi) in FIELDS.items():
        raw = data.get(name)
        # pandas reads an empty CSV cell as float NaN; a typed "nan" string is still an error
        if _is_blank(raw) or (isinstance(raw, float) and raw != raw):
            continue
        provided += 1
        try:
            v = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a number.")
            continue
        if v != v or v in (float("inf"), float("-inf")):
            errors.append(f"{label} must be a finite number.")
        elif not lo <= v <= hi:
            errors.append(f"{label} must be between {lo} and {hi}.")
        else:
            values[name] = v
    if provided < MIN_INPUTS:
        errors.append(f"Provide at least {MIN_INPUTS} of the {len(FIELDS)} inputs (got {provided}).")
    return values, errors


def feature_row(values: dict, bundle: dict) -> dict:
    """Model-feature dict with NaN for inputs that were not provided."""
    row = {f: np.nan for f in bundle["features"]}
    row.update({FIELDS[n][0]: v for n, v in values.items()})
    return row


def proba_for(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    """predict_proba that handles missing (NaN) inputs."""
    return proba_with_missing(bundle["pipeline"], X[bundle["features"]], bundle["feature_means"])


def explain(bundle: dict, row: dict, crop: str, base_p: float) -> list[dict]:
    """Why this crop? Two views per feature:

    * contribution: drop in P(crop) when that feature is removed from the evidence
      (marginalised out) - a model-faithful measure of how much it pushed the
      prediction towards this crop.
    * status: whether the input lies inside the crop's typical (5th-95th pct) band.
    Inputs that were not provided are listed with status "missing" and no impact.
    """
    cls_idx = bundle["classes"].index(crop.lower())
    prof = bundle["profiles"][crop.lower()]
    out = []
    for feat in bundle["features"]:
        label = next(l for f, l, *_ in FIELDS.values() if f == feat)
        lo, hi, v = prof[feat]["p5"], prof[feat]["p95"], row[feat]
        entry = {"feature": feat, "label": label, "ideal_low": round(lo, 1), "ideal_high": round(hi, 1)}
        if v != v:  # NaN -> not measured
            out.append({**entry, "value": None, "contribution": 0.0, "status": "missing"})
            continue
        occluded = dict(row, **{feat: np.nan})
        p = proba_for(bundle, pd.DataFrame([occluded]))[0][cls_idx]
        status = "low" if v < lo else "high" if v > hi else "ok"
        out.append({**entry, "value": v, "contribution": round(float(base_p - p), 4), "status": status})
    return sorted(out, key=lambda d: abs(d["contribution"]), reverse=True)


SENSOR_TIERS = {
    "precise": "Precise (lab-grade readings)",
    "field": "Field (typical sensors)",
    "rough": "Rough (cheap or hand-estimated)",
}
DEFAULT_SENSOR = "field"
SOIL_FEATURES = {"N", "P", "K", "ph"}  # a farmer can amend these; climate they can't


def parse_target(raw, bundle: dict) -> tuple[str | None, str | None]:
    """Validate the optional target crop. Returns (crop key or None, error or None)."""
    if raw is None or str(raw).strip() == "":
        return None, None
    key = str(raw).strip().lower()
    if key not in bundle["classes"]:
        return None, f"Unknown crop '{raw}'. See GET /api/model for the supported crops."
    return key, None


def target_plan(bundle: dict, row: dict, crop: str) -> dict:
    """What would it take to grow `crop` here?

    For each input outside the crop's typical (5th-95th pct) band, report how far it is
    from the nearest edge. Then re-run the model with the soil inputs (N, P, K, pH) moved
    to the band, to show how much soil amendment alone could help given the climate.
    """
    prof = bundle["profiles"][crop]
    idx = bundle["classes"].index(crop)
    feats = bundle["features"]

    def prob(r: dict) -> float:
        return float(proba_for(bundle, pd.DataFrame([r]))[0][idx])

    steps, amended, not_measured = [], dict(row), []
    for feat in feats:
        lo, hi, v = prof[feat]["p5"], prof[feat]["p95"], row[feat]
        if v != v:
            not_measured.append(next(l for f, l, *_ in FIELDS.values() if f == feat))
            continue
        if lo <= v <= hi:
            continue
        edge = lo if v < lo else hi
        soil = feat in SOIL_FEATURES
        steps.append(
            {
                "feature": feat,
                "label": next(l for f, l, *_ in FIELDS.values() if f == feat),
                "value": v,
                "action": "increase" if v < lo else "decrease",
                "amount": round(abs(edge - v), 2),
                "target_range": [round(lo, 1), round(hi, 1)],
                "adjustable": soil,
            }
        )
        if soil:
            amended[feat] = edge
    return {
        "crop": crop.title(),
        "probability": round(prob(row), 4),
        "probability_after_soil_changes": round(prob(amended), 4),
        "steps": sorted(steps, key=lambda s: not s["adjustable"]),
        "climate_blockers": [s["label"] for s in steps if not s["adjustable"]],
        "not_measured": not_measured,
    }


def parse_sensor(raw) -> tuple[str, str | None]:
    if raw is None or str(raw).strip() == "":
        return DEFAULT_SENSOR, None
    key = str(raw).strip().lower()
    if key not in SENSOR_TIERS:
        return DEFAULT_SENSOR, f"sensor_quality must be one of: {', '.join(SENSOR_TIERS)}."
    return key, None


def recommend(
    values: dict, top_k: int = 3, target: str | None = None, sensor: str = DEFAULT_SENSOR
) -> dict:
    bundle = get_bundle()
    row = feature_row(values, bundle)
    X = pd.DataFrame([row])[bundle["features"]]
    n_missing = int(X.isna().sum().sum())
    proba = proba_for(bundle, X)[0]
    ranked = sorted(zip(bundle["classes"], proba), key=lambda t: t[1], reverse=True)
    top = [{"crop": c.title(), "confidence": round(float(p), 4)} for c, p in ranked[:top_k]]

    warnings = []
    for name, v in values.items():
        feat, label, *_ = FIELDS[name]
        lo, hi = bundle["ranges"][feat]
        if not lo <= v <= hi:
            warnings.append(
                f"{label} = {v:g} is outside the range the model was trained on "
                f"({lo:g}-{hi:g}); treat this result with caution."
            )

    missing_labels = [label for _, (f, label, *_r) in FIELDS.items() if row[f] != row[f]]
    if missing_labels:
        warnings.append(
            f"Based on {len(FIELDS) - n_missing} of {len(FIELDS)} inputs "
            f"({', '.join(missing_labels)} not provided); the set of plausible crops is widened accordingly."
        )

    ood = bundle["ood"]
    X_ood = X.fillna(pd.Series(bundle["feature_means"]))  # the OOD check needs a full row
    score = float(ood["iso"].score_samples(ood["scaler"].transform(X_ood))[0])
    unusual = score < ood["threshold"]
    if unusual:
        warnings.append(
            "This combination of conditions is unusual compared with the training data, "
            "so the recommendation may be unreliable."
        )
    if top[0]["confidence"] < 0.6:
        warnings.append(
            f"Low confidence ({top[0]['confidence']:.0%}); several crops fit similarly well."
        )

    conf = bundle["conformal"]
    plausible = [
        {"crop": c.title(), "confidence": round(p, 4)}
        for c, p in prediction_set(proba, bundle["classes"], conf["q"][sensor][n_missing])
    ]
    if len(plausible) > 1:
        warnings.append(
            f"With {sensor} sensor accuracy, {len(plausible)} crops are plausible; "
            "consider more precise measurements."
        )
    result = {
        "recommendation": top[0]["crop"],
        "top": top,
        "plausible_crops": plausible,
        "sensor_quality": sensor,
        "missing_inputs": missing_labels,
        "target_coverage": round(1 - conf["alpha"], 2),
        "explanation": explain(bundle, row, top[0]["crop"], float(ranked[0][1])),
        "unusual_input": unusual,
        "warnings": warnings,
    }
    if target and target != top[0]["crop"].lower():
        result["target"] = target_plan(bundle, row, target)
    return result


def read_batch_csv(file_storage) -> pd.DataFrame:
    """Parse an uploaded CSV into a frame with the 7 expected columns (or raise ValueError)."""
    try:
        df = pd.read_csv(file_storage.stream)
    except Exception:  # noqa: BLE001 - any parse failure is a user error here
        raise ValueError("Could not read the file as a CSV.") from None
    cols = [str(c).strip().lower() for c in df.columns]
    df.columns = [COLUMN_ALIASES.get(c, c) for c in cols]
    missing = [f for f in FIELDS if f not in df.columns]
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(missing)}.")
    if df.empty:
        raise ValueError("The CSV has no rows.")
    if len(df) > MAX_BATCH_ROWS:
        raise ValueError(f"Too many rows ({len(df)}); the limit is {MAX_BATCH_ROWS}.")
    return df[list(FIELDS)].reset_index(drop=True)


def recommend_batch(df: pd.DataFrame, sensor: str) -> list[dict]:
    """Predict many rows at once. Rows that fail validation get an `error`, not a crash."""
    bundle = get_bundle()
    results = [{"row": i + 1} for i in range(len(df))]
    valid, rows = [], []
    for i, rec in enumerate(df.to_dict("records")):
        values, errs = parse_inputs(rec)
        if errs:
            results[i]["error"] = "; ".join(errs)
            continue
        valid.append(i)
        rows.append(feature_row(values, bundle))
    if rows:
        X = pd.DataFrame(rows)[bundle["features"]]
        proba = proba_for(bundle, X)
        ood = bundle["ood"]
        X_ood = X.fillna(pd.Series(bundle["feature_means"]))
        unusual = ood["iso"].score_samples(ood["scaler"].transform(X_ood)) < ood["threshold"]
        n_missing = X.isna().sum(axis=1).to_numpy()
        qs = bundle["conformal"]["q"][sensor]
        for j, i in enumerate(valid):
            chosen = prediction_set(proba[j], bundle["classes"], qs[int(n_missing[j])])
            results[i].update(
                recommendation=chosen[0][0].title(),
                confidence=round(chosen[0][1], 4),
                plausible_crops=" | ".join(c.title() for c, _ in chosen),
                unusual_input=bool(unusual[j]),
                inputs_used=len(FIELDS) - int(n_missing[j]),
            )
    return results


def results_csv(df: pd.DataFrame, results: list[dict]) -> Response:
    out = pd.concat([df, pd.DataFrame(results).drop(columns="row")], axis=1)
    return Response(
        out.to_csv(index=False),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=crop_recommendations.csv"},
    )


@app.context_processor
def inject_measurement_tips():
    """Which inputs are worth measuring, from the training-time subset analysis."""
    tips = []
    if METRICS_PATH.exists():
        subsets = json.loads(METRICS_PATH.read_text()).get("subset_accuracy", {})
        label = {f: l for f, l, *_ in FIELDS.values()}
        for n in ("3", "4", "5"):
            if n in subsets:
                best = subsets[n][0]
                tips.append(
                    {"n": int(n), "features": [label[f] for f in best["features"]], "accuracy": best["accuracy"]}
                )
    return {"measurement_tips": tips, "min_inputs": MIN_INPUTS}


@app.errorhandler(413)
def too_large(_e):
    return jsonify(error="Upload too large (limit 1 MB)."), 413


@app.get("/batch")
def batch_page():
    return render_template("batch.html", sensors=SENSOR_TIERS, errors=[], max_rows=MAX_BATCH_ROWS)


@app.post("/batch")
def batch_download():
    errors = []
    sensor, err = parse_sensor(request.form.get("sensor_quality"))
    if err:
        errors.append(err)
    f = request.files.get("file")
    if not f or not f.filename:
        errors.append("Choose a CSV file to upload.")
    df = None
    if not errors:
        try:
            df = read_batch_csv(f)
        except ValueError as e:
            errors.append(str(e))
    if errors:
        return (
            render_template("batch.html", sensors=SENSOR_TIERS, errors=errors, max_rows=MAX_BATCH_ROWS),
            400,
        )
    return results_csv(df, recommend_batch(df, sensor))


@app.post("/api/batch")
def api_batch():
    f = request.files.get("file")
    if not f:
        return jsonify(error="Upload a CSV as the multipart field 'file'."), 400
    sensor, err = parse_sensor(request.form.get("sensor_quality"))
    if err:
        return jsonify(error=err), 400
    try:
        df = read_batch_csv(f)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    results = recommend_batch(df, sensor)
    if request.args.get("format") == "csv":
        return results_csv(df, results)
    return jsonify(
        sensor_quality=sensor,
        n_rows=len(results),
        n_errors=sum("error" in r for r in results),
        results=results,
    )


@app.get("/")
def home():
    return render_template(
        "index.html", fields=FIELDS, form={}, result=None, errors=[],
        crops=[c.title() for c in get_bundle()["classes"]],
        sensors=SENSOR_TIERS,
    )


@app.post("/predict")
def predict():
    values, errors = parse_inputs(request.form)
    target, err = parse_target(request.form.get("target_crop"), get_bundle())
    if err:
        errors.append(err)
    sensor, err = parse_sensor(request.form.get("sensor_quality"))
    if err:
        errors.append(err)
    result = recommend(values, target=target, sensor=sensor) if not errors else None
    status = 200 if not errors else 400
    return (
        render_template(
            "index.html", fields=FIELDS, form=request.form, result=result, errors=errors,
            crops=[c.title() for c in get_bundle()["classes"]],
            sensors=SENSOR_TIERS,
        ),
        status,
    )


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object body."), 400
    values, errors = parse_inputs(data)
    target, err = parse_target(data.get("target_crop"), get_bundle())
    if err:
        errors.append(err)
    sensor, err = parse_sensor(data.get("sensor_quality"))
    if err:
        errors.append(err)
    if errors:
        return jsonify(errors=errors), 400
    return jsonify(recommend(values, target=target, sensor=sensor))


@app.get("/api/model")
def model_info():
    bundle = get_bundle()
    info = {"model": bundle["model_name"], "crops": [c.title() for c in bundle["classes"]]}
    if METRICS_PATH.exists():
        m = json.loads(METRICS_PATH.read_text())
        info["test"] = m.get("test")
        info["test_accuracy"] = m.get("test", {}).get("accuracy")
        info["cv"] = m.get("cv")
        info["conformal"] = m.get("conformal")
        info["calibration"] = m.get("calibration")
    return jsonify(info)


@app.get("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
