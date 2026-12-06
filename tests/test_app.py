import pytest

from app import app

RICE = {
    "nitrogen": 90, "phosphorus": 42, "potassium": 43,
    "temperature": 20.9, "humidity": 82, "ph": 6.5, "rainfall": 203,
}


@pytest.fixture()
def client():
    app.config.update(TESTING=True)
    return app.test_client()


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}


def test_home_renders_form(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Recommend crop" in r.data


def test_api_predicts_rice(client):
    r = client.post("/api/predict", json=RICE)
    body = r.get_json()
    assert r.status_code == 200
    assert body["recommendation"] == "Rice"
    assert len(body["top"]) == 3
    assert body["top"][0]["confidence"] >= body["top"][1]["confidence"]


def test_api_known_samples(client):
    # Textbook-typical profiles from the dataset.
    coffee = dict(RICE, nitrogen=101, phosphorus=28, potassium=29,
                  temperature=25.5, humidity=58, ph=6.8, rainfall=158)
    assert client.post("/api/predict", json=coffee).get_json()["recommendation"] == "Coffee"


def test_api_one_missing_field_is_allowed(client):
    partial = {k: v for k, v in RICE.items() if k != "ph"}
    body = client.post("/api/predict", json=partial).get_json()
    assert body["recommendation"] == "Rice" and body["missing_inputs"] == ["Soil pH"]
    assert any("6 of 7" in w for w in body["warnings"])


def test_too_few_inputs_rejected(client):
    r = client.post("/api/predict", json={"nitrogen": 90, "ph": 6.5, "humidity": 80})
    assert r.status_code == 400 and "at least 4" in r.get_json()["errors"][0]


@pytest.mark.parametrize("field,value", [("ph", 20), ("humidity", -5), ("nitrogen", "abc"),
                                         ("rainfall", "nan"), ("temperature", "inf")])
def test_api_rejects_bad_values(client, field, value):
    r = client.post("/api/predict", json=dict(RICE, **{field: value}))
    assert r.status_code == 400


def test_api_rejects_non_json(client):
    assert client.post("/api/predict", data="x").status_code == 400


def test_out_of_training_range_warns(client):
    r = client.post("/api/predict", json=dict(RICE, rainfall=550))
    assert r.status_code == 200 and r.get_json()["warnings"]


def test_form_flow(client):
    r = client.post("/predict", data=RICE)
    assert r.status_code == 200 and b"Rice" in r.data


def test_form_error_keeps_values(client):
    r = client.post("/predict", data=dict(RICE, ph=99))
    assert r.status_code == 400 and b"between" in r.data and b'value="90"' in r.data


def test_form_blank_field_is_ok(client):
    r = client.post("/predict", data=dict(RICE, ph="", potassium=""))
    assert r.status_code == 200 and b"not provided" in r.data


def test_model_info(client):
    body = client.get("/api/model").get_json()
    assert "Rice" in body["crops"] and len(body["crops"]) == 22


def test_explanation_structure(client):
    body = client.post("/api/predict", json=RICE).get_json()
    exp = body["explanation"]
    assert len(exp) == 7
    assert {e["feature"] for e in exp} == {"N", "P", "K", "temperature", "humidity", "ph", "rainfall"}
    assert all(e["status"] in {"ok", "low", "high"} for e in exp)
    # sorted by absolute impact
    impacts = [abs(e["contribution"]) for e in exp]
    assert impacts == sorted(impacts, reverse=True)


def test_typical_input_is_in_distribution(client):
    body = client.post("/api/predict", json=RICE).get_json()
    assert body["unusual_input"] is False and body["warnings"] == []


def test_odd_combination_flagged_unusual(client):
    odd = dict(nitrogen=0, phosphorus=145, potassium=5, temperature=40,
               humidity=15, ph=4, rainfall=290)
    body = client.post("/api/predict", json=odd).get_json()
    assert body["unusual_input"] is True


def test_form_page_shows_explanation(client):
    r = client.post("/predict", data=RICE)
    assert b"Why Rice?" in r.data


def test_model_info_has_test_metrics(client):
    body = client.get("/api/model").get_json()
    assert body["test"]["accuracy"] > 0.95 and body["test"]["top3_accuracy"] > 0.99


def test_target_crop_plan(client):
    # Rice conditions, but ask about coffee: soil can be amended, climate can't.
    body = client.post("/api/predict", json=dict(RICE, target_crop="coffee")).get_json()
    plan = body["target"]
    assert plan["crop"] == "Coffee"
    assert 0 <= plan["probability"] <= 1
    assert plan["probability_after_soil_changes"] >= plan["probability"]
    assert plan["steps"], "rice-like inputs should be outside coffee's typical range somewhere"
    assert all(s["action"] in {"increase", "decrease"} and s["amount"] > 0 for s in plan["steps"])
    adj = {s["feature"]: s["adjustable"] for s in plan["steps"]}
    assert all(adj[f] for f in adj if f in {"N", "P", "K", "ph"})
    assert not any(adj[f] for f in adj if f in {"temperature", "humidity", "rainfall"})


def test_target_equal_to_best_has_no_plan(client):
    body = client.post("/api/predict", json=dict(RICE, target_crop="rice")).get_json()
    assert "target" not in body


def test_unknown_target_rejected(client):
    r = client.post("/api/predict", json=dict(RICE, target_crop="dragonfruit"))
    assert r.status_code == 400 and "Unknown crop" in r.get_json()["errors"][0]


def test_form_target_flow(client):
    r = client.post("/predict", data=dict(RICE, target_crop="Coffee"))
    assert r.status_code == 200 and b"Growing Coffee instead?" in r.data


def test_plausible_crops_contains_top(client):
    body = client.post("/api/predict", json=RICE).get_json()
    assert body["recommendation"] in [c["crop"] for c in body["plausible_crops"]]
    assert body["sensor_quality"] == "field" and body["target_coverage"] == 0.9


def test_rougher_sensors_never_shrink_the_set(client):
    # Borderline rice/jute-like input: rougher sensors => more (or equal) plausible crops.
    mid = dict(RICE, nitrogen=70, humidity=80, rainfall=180, ph=6.9)
    sizes = [
        len(client.post("/api/predict", json=dict(mid, sensor_quality=q)).get_json()["plausible_crops"])
        for q in ("precise", "field", "rough")
    ]
    assert sizes == sorted(sizes)


def test_invalid_sensor_quality(client):
    r = client.post("/api/predict", json=dict(RICE, sensor_quality="magic"))
    assert r.status_code == 400 and "sensor_quality" in r.get_json()["errors"][0]


def test_form_shows_plausible_chips(client):
    r = client.post("/predict", data=dict(RICE, sensor_quality="rough"))
    assert r.status_code == 200 and b"Plausible crops" in r.data


# ---- batch upload -------------------------------------------------------
import io

CSV_HEADER = "nitrogen,phosphorus,potassium,temperature,humidity,ph,rainfall\n"
RICE_ROW = "90,42,43,20.9,82,6.5,203\n"


def _upload(client, text, url="/api/batch", **form):
    data = {"file": (io.BytesIO(text.encode()), "in.csv"), **form}
    return client.post(url, data=data, content_type="multipart/form-data")


def test_batch_api_predicts_and_flags_bad_rows(client):
    r = _upload(client, CSV_HEADER + RICE_ROW + "90,42,43,20.9,82,20,203\n")
    body = r.get_json()
    assert r.status_code == 200 and body["n_rows"] == 2 and body["n_errors"] == 1
    assert body["results"][0]["recommendation"] == "Rice"
    assert "pH" in body["results"][1]["error"]


def test_batch_accepts_kaggle_column_names_and_extra_columns(client):
    text = "N,P,K,temperature,humidity,ph,rainfall,label\n90,42,43,20.9,82,6.5,203,rice\n"
    body = _upload(client, text).get_json()
    assert body["results"][0]["recommendation"] == "Rice"


def test_batch_missing_columns(client):
    r = _upload(client, "nitrogen,ph\n1,2\n")
    assert r.status_code == 400 and "Missing column" in r.get_json()["error"]


def test_batch_row_limit_and_empty(client):
    assert _upload(client, CSV_HEADER).status_code == 400
    big = CSV_HEADER + RICE_ROW * 2001
    assert _upload(client, big).status_code == 400


def test_batch_csv_output(client):
    r = _upload(client, CSV_HEADER + RICE_ROW, url="/api/batch?format=csv")
    assert r.status_code == 200 and r.mimetype == "text/csv"
    lines = r.data.decode().strip().splitlines()
    assert "recommendation" in lines[0] and "Rice" in lines[1]


def test_batch_page_and_form_download(client):
    assert client.get("/batch").status_code == 200
    r = _upload(client, CSV_HEADER + RICE_ROW, url="/batch", sensor_quality="rough")
    assert r.status_code == 200 and "attachment" in r.headers["Content-Disposition"]
    assert _upload(client, "x", url="/batch").status_code == 400


def test_batch_requires_file_and_valid_sensor(client):
    assert client.post("/api/batch").status_code == 400
    assert _upload(client, CSV_HEADER + RICE_ROW, sensor_quality="magic").status_code == 400


def test_sample_csv_works(client):
    from pathlib import Path
    text = (Path(__file__).parent.parent / "static" / "sample_batch.csv").read_text()
    body = _upload(client, text).get_json()
    assert body["n_rows"] == 9 and body["n_errors"] == 1


def test_missing_inputs_widen_sets_and_ignore_nulls(client):
    full = client.post("/api/predict", json=dict(RICE, sensor_quality="rough")).get_json()
    part = client.post(
        "/api/predict",
        json=dict(RICE, sensor_quality="rough", temperature=None, ph=None, potassium=None),
    ).get_json()
    assert len(part["plausible_crops"]) >= len(full["plausible_crops"])
    assert set(part["missing_inputs"]) == {"Temperature", "Soil pH", "Potassium (K)"}
    status = {e["feature"]: e["status"] for e in part["explanation"]}
    assert status["temperature"] == status["ph"] == status["K"] == "missing"


def test_batch_blank_cells_and_too_sparse_rows(client):
    text = CSV_HEADER + "90,42,43,20.9,82,,203\n90,,,,,,203\n"
    body = _upload(client, text).get_json()
    assert body["results"][0]["inputs_used"] == 6 and body["results"][0]["recommendation"] == "Rice"
    assert "at least 4" in body["results"][1]["error"]
