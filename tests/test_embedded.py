"""Tests for the generated C model (embedded/). C-dependent tests skip without a C compiler."""
import ctypes
import shutil
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import export_c
from partial import proba_with_missing, random_mask

ROOT = Path(__file__).parent.parent
EMB = ROOT / "embedded"
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
needs_cc = pytest.mark.skipif(CC is None, reason="no C compiler available")

bundle = joblib.load(ROOT / "model" / "model.joblib")


def test_generated_c_matches_current_model():
    files = export_c.render(bundle)
    assert (EMB / "crop_nb.h").read_text() == files["crop_nb.h"]
    assert (EMB / "crop_nb.c").read_text() == files["crop_nb.c"], "run `python export_c.py`"


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    if CC is None:
        pytest.skip("no C compiler available")
    so = tmp_path_factory.mktemp("c") / "crop_nb.so"
    subprocess.run(
        [CC, "-O2", "-shared", "-fPIC", "-std=c99", "-I", str(EMB), str(EMB / "crop_nb.c"), "-lm", "-o", str(so)],
        check=True, capture_output=True,
    )
    L = ctypes.CDLL(str(so))
    f_arr, i16_arr, i32_arr = ctypes.c_float * 7, ctypes.c_int16 * 7, ctypes.c_int32 * 7
    L.crop_nb_predict_f32.argtypes = [f_arr, ctypes.c_uint8, ctypes.POINTER(ctypes.c_float)]
    L.crop_nb_quantize.argtypes = [f_arr, i16_arr]
    L.crop_nb_quantize_centi.argtypes = [i32_arr, i16_arr]
    L.crop_nb_predict_q.argtypes = [i16_arr, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint16)]
    L.f_arr, L.i16_arr, L.i32_arr = f_arr, i16_arr, i32_arr
    return L


def sample(n=300, seed=0):
    df = pd.read_csv(ROOT / "data" / "Crop_recommendation.csv").drop_duplicates()
    X = df[bundle["features"]].astype(float).sample(n, random_state=seed).reset_index(drop=True)
    return random_mask(X, 2, np.random.default_rng(seed))  # 2 missing per row


def run_c(lib, row):
    mask = sum(1 << j for j, v in enumerate(row) if not np.isnan(v))
    x = [0.0 if np.isnan(v) else float(v) for v in row]
    conf = ctypes.c_float()
    cf = lib.crop_nb_predict_f32(lib.f_arr(*x), mask, ctypes.byref(conf))
    xq, xqi = lib.i16_arr(), lib.i16_arr()
    lib.crop_nb_quantize(lib.f_arr(*x), xq)
    lib.crop_nb_quantize_centi(lib.i32_arr(*[int(round(v * 100)) for v in x]), xqi)
    c1, c2 = ctypes.c_uint16(), ctypes.c_uint16()
    cq = lib.crop_nb_predict_q(xq, mask, ctypes.byref(c1))
    cqi = lib.crop_nb_predict_q(xqi, mask, ctypes.byref(c2))
    return cf, conf.value, cq, c1.value / 32768, cqi, c2.value / 32768


def test_c_float32_matches_python(lib):
    X = sample()
    proba = proba_with_missing(bundle["pipeline"], X, bundle["feature_means"])
    for i, row in enumerate(X.to_numpy()):
        cf, conf, *_ = run_c(lib, row)
        assert cf == proba[i].argmax()
        assert abs(conf - proba[i].max()) < 1e-4


def test_fixed_point_agrees_with_float(lib):
    X = sample(seed=1)
    res = [run_c(lib, row) for row in X.to_numpy()]
    agree_q = np.mean([r[2] == r[0] for r in res])
    agree_int = np.mean([r[4] == r[0] for r in res])
    assert agree_q >= 0.98 and agree_int >= 0.98
    assert max(abs(r[3] - r[1]) for r in res) < 0.1


def test_missing_inputs_change_c_output_like_python(lib):
    full = [90, 42, 43, 20.9, 82, 6.5, 203]
    part = [90, 42, 43, np.nan, 82, np.nan, 203]
    _, conf_full, *_ = run_c(lib, full)
    _, conf_part, *_ = run_c(lib, part)
    assert conf_part < conf_full  # less evidence, less confidence (as in the app: 74% -> 55%)


@needs_cc
def test_sanitizers_clean_on_extreme_inputs(tmp_path):
    exe = tmp_path / "ub"
    build = subprocess.run(
        [CC, "-std=c99", "-O1", "-fsanitize=undefined,address", "-fno-sanitize-recover=all",
         "-I", str(EMB), str(EMB / "ub_check.c"), str(EMB / "crop_nb.c"), "-lm", "-o", str(exe)],
        capture_output=True, text=True,
    )
    if build.returncode != 0:
        pytest.skip("sanitizer runtime not available: " + build.stderr[-200:])
    out = subprocess.run([str(exe)], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stdout + out.stderr
