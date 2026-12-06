"""Evaluate the C export against the Python model and measure its embedded footprint.

Compares, on the full dataset under several conditions (clean, noisy, missing inputs):
    Python (reference) vs C float32 vs C fixed-point
and cross-compiles the C code for ARM Cortex-M4F and Cortex-M0+ to measure code size and
list the runtime-library symbols each build pulls in.

Writes embedded/report.json.   Usage:  python embedded/evaluate.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from noise_aug import add_noise  # noqa: E402
from partial import proba_with_missing, random_mask  # noqa: E402

TARGETS = {
    "cortex-m4f": ["--target=thumbv7em-none-eabihf", "-mcpu=cortex-m4", "-mfloat-abi=hard"],
    "cortex-m0plus": ["--target=thumbv6m-none-eabi", "-mcpu=cortex-m0plus", "-mfloat-abi=soft"],
}
SEED = 42


def build_demo() -> Path:
    subprocess.run(["make", "-C", str(HERE), "demo"], check=True, capture_output=True)
    return HERE / "crop_demo"


def run_demo(exe: Path, X: pd.DataFrame) -> pd.DataFrame:
    lines = "\n".join(
        ",".join("" if np.isnan(v) else repr(float(v)) for v in row) for row in X.to_numpy()
    )
    out = subprocess.run([str(exe)], input=lines + "\n", capture_output=True, text=True, check=True)
    rows = [r.split(",") for r in out.stdout.strip().splitlines()]
    df = pd.DataFrame(rows, columns=["cf", "conf_f", "cq", "conf_q", "cqi", "conf_qi"]).astype(
        {"cf": int, "conf_f": float, "cq": int, "conf_q": float, "cqi": int, "conf_qi": float}
    )
    return df.assign(conf_q=df.conf_q / 32768.0, conf_qi=df.conf_qi / 32768.0)


def footprint() -> dict:
    result = {}
    variants = {
        "float32": ["-DCROP_NB_ENABLE_F32"],
        "fixed-point (float input)": ["-DCROP_NB_ENABLE_Q"],
        "fixed-point (integer only)": ["-DCROP_NB_ENABLE_Q", "-DCROP_NB_NO_FLOAT"],
        "integer only + class names": ["-DCROP_NB_ENABLE_Q", "-DCROP_NB_NO_FLOAT", "-DCROP_NB_WITH_NAMES"],
    }
    with tempfile.TemporaryDirectory() as tmp:
        # Bare-metal clang has no libc headers; declare the one libm function we call.
        (Path(tmp) / "math.h").write_text("float expf(float);\n")
        for tname, tflags in TARGETS.items():
            result[tname] = {}
            for vname, vflags in variants.items():
                obj = Path(tmp) / f"{tname}_{vname.replace(' ', '_').replace('+', '')}.o"
                subprocess.run(
                    ["clang", *tflags, "-Os", "-ffreestanding", "-std=c99", "-I", str(HERE), "-I", tmp,
                     *vflags, "-c", str(HERE / "crop_nb.c"), "-o", str(obj)],
                    check=True, capture_output=True, text=True,
                )
                sz = subprocess.run(["size", str(obj)], capture_output=True, text=True, check=True)
                text, data, bss = (int(v) for v in sz.stdout.splitlines()[1].split()[:3])
                nm = subprocess.run(["nm", "-u", str(obj)], capture_output=True, text=True)
                undefined = sorted(l.split()[-1] for l in nm.stdout.splitlines() if l.strip())
                result[tname][vname] = {
                    "flash_bytes": text + data, "ram_static_bytes": bss, "undefined_symbols": undefined,
                }
    return result


def main() -> None:
    exe = build_demo()
    bundle = joblib.load(ROOT / "model" / "model.joblib")
    df = pd.read_csv(ROOT / "data" / "Crop_recommendation.csv").drop_duplicates()
    X, y = df[bundle["features"]].astype(float).reset_index(drop=True), df["label"].reset_index(drop=True)
    classes = np.array(bundle["classes"])
    std = X.std().to_numpy()
    means = bundle["feature_means"]

    rng = np.random.default_rng(SEED)
    scenarios = {
        "clean": X,
        "noise 0.25": add_noise(X, 0.25, std, rng),
        "noise 0.5": add_noise(X, 0.5, std, rng),
        "2 inputs missing": random_mask(X, 2, rng),
        "noise 0.25 + 2 missing": random_mask(add_noise(X, 0.25, std, rng), 2, rng),
    }

    report = {"n_samples": int(len(X)), "scenarios": {}}
    print(f"{'scenario':<24}{'acc py':>8}{'acc f32':>9}{'acc fixed':>11}{'acc int-in':>12}"
          f"{'f32=py':>8}{'fix=f32':>9}{'int=fix':>9}{'max|dconf|':>12}")
    for name, Xs in scenarios.items():
        proba = proba_with_missing(bundle["pipeline"], Xs, means)
        py_cls, py_conf = classes[proba.argmax(1)], proba.max(1)
        c = run_demo(exe, Xs)
        f_cls, q_cls = classes[c.cf.to_numpy()], classes[c.cq.to_numpy()]
        qi_cls = classes[c.cqi.to_numpy()]
        r = {
            "accuracy_python": float((py_cls == y).mean()),
            "accuracy_c_float32": float((f_cls == y).mean()),
            "accuracy_c_fixed": float((q_cls == y).mean()),
            "accuracy_c_fixed_integer_input": float((qi_cls == y).mean()),
            "agree_integer_vs_float_input": float((qi_cls == q_cls).mean()),
            "agree_float32_vs_python": float((f_cls == py_cls).mean()),
            "agree_fixed_vs_float32": float((q_cls == f_cls).mean()),
            "max_abs_conf_diff_float32": float(np.abs(c.conf_f - py_conf).max()),
            "mean_abs_conf_diff_fixed": float(np.abs(c.conf_q - c.conf_f).mean()),
            "max_abs_conf_diff_fixed": float(np.abs(c.conf_q - c.conf_f).max()),
        }
        report["scenarios"][name] = r
        print(f"{name:<24}{r['accuracy_python']:>8.3f}{r['accuracy_c_float32']:>9.3f}"
              f"{r['accuracy_c_fixed']:>11.3f}{r['accuracy_c_fixed_integer_input']:>12.3f}"
              f"{r['agree_float32_vs_python']:>8.3f}{r['agree_fixed_vs_float32']:>9.3f}"
              f"{r['agree_integer_vs_float_input']:>9.3f}{r['max_abs_conf_diff_fixed']:>12.3f}")

    nc, nf = len(classes), X.shape[1]
    report["operations_per_inference"] = {
        "class_feature_terms": nc * nf,
        "multiplies_float32": 2 * nc * nf,
        "multiplies_fixed_point": 2 * nc * nf,
        "note": "cycles not measured (no hardware / simulator in this environment)",
    }
    report["footprint"] = footprint()
    print("\nFootprint (clang -Os, object file; flash = code + constants):")
    for t, variants in report["footprint"].items():
        for v, m in variants.items():
            print(f"  {t:<14}{v:<28}{m['flash_bytes']:>6} B flash  {m['ram_static_bytes']:>3} B static RAM"
                  f"  undefined: {', '.join(m['undefined_symbols']) or '-'}")
    (HERE / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
