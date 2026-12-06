# 🌱 Crop Advisor — Noise-Robust, Explainable Crop Recommendation (ML + Flask)

An end-to-end machine-learning project: given soil nutrients (N, P, K), temperature, humidity, pH and rainfall,
recommend the best crop, **say which crops are still plausible given how good your sensors are**, **explain why**,
and say **what it would take to grow a different crop**. The core ML idea: the public dataset is clean but real sensors
aren't, so the model is trained, selected and *calibrated* for noisy readings, not just clean accuracy.

**Dataset:** [Crop Recommendation Dataset (Kaggle)](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) — 2,200 samples, 22 crops, 7 features (included in `data/`).

## Highlights
| Area | What's done |
|---|---|
| Problem found | Models score ~99% on clean data but collapse on noisy inputs (plain Gaussian NB: 81% at noise 0.25, 50% at 0.5) |
| Fix | `NoiseAugmentedClassifier` trains on the data plus noisy copies; augmentation happens inside `fit`, so cross-validation only augments training folds |
| Fair selection | 13 candidates (incl. a neural network) scored on clean **and** noisy CV accuracy; chosen by a pre-stated equal-weight score (ties → log-loss) |
| Result | Deployed model keeps 94% at noise 0.25 and 74% at 0.5, at a cost of ~2 points of clean accuracy |
| Uncertainty | **Conformal prediction sets** with ~90% target coverage, calibrated per sensor-quality tier (precise / field / rough) |
| Missing inputs | Any 4 of the 7 inputs are enough: exact Naive Bayes marginalisation, and conformal thresholds calibrated per number of missing inputs (Mondrian / group-conditional) |
| Harsher error tests | Correlated noise and systematic sensor bias, not just independent noise |
| Measurement priorities | Which inputs are worth paying to measure (best subset of each size) |
| Calibration | Reliability diagram and ECE for the confidence scores, on clean and noisy data |
| Explainability | Permutation importance, per-prediction occlusion impact, comparison with the crop's typical range |
| Actionable | "Growing X instead?": per-input adjustments, soil (adjustable) vs climate (not), confidence after soil changes |
| Safety | Range checks, Isolation Forest out-of-distribution detector, low-confidence warning |
| Batch mode | Upload a CSV (up to 2,000 rows), get it back with recommendations; per-row validation, no crash on bad rows |
| Edge / TinyML | Model exported to C (float32 and int32-only fixed-point), under 2 KB of flash, runs on a Cortex-M0+ with no FPU; see `embedded/README.md` |
| Documentation | `MODEL_CARD.md` with intended use, data caveats, metrics and failure modes |
| Engineering | Flask UI + JSON API, validation, 57 pytest tests, GitHub Actions CI, Makefile, Dockerfile, no external CDNs |

## Results

**Cross-validation (training split, 5-fold).** *Noisy* = accuracy on validation folds corrupted at noise 0.25 and 0.5; *Score* = 0.5·Clean + 0.5·Noisy.

| Model | Clean | Noisy | Score | Log-loss |
|---|---|---|---|---|
| Decision Tree | 0.9852 ± 0.0068 | 0.5605 | 0.7729 | 0.5325 |
| KNN | 0.9455 ± 0.0104 | 0.8314 | 0.8884 | 0.1977 |
| SVM (RBF) | 0.9790 ± 0.0103 | 0.8291 | 0.9040 | 0.2285 |
| Gaussian NB | 0.9949 ± 0.0042 | 0.6532 | 0.8241 | 0.0158 |
| Random Forest | 0.9920 ± 0.0055 | 0.6764 | 0.8342 | 0.0852 |
| Hist Gradient Boosting | 0.9920 ± 0.0042 | 0.5845 | 0.7883 | 0.0466 |
| MLP (neural net) | 0.9830 ± 0.0031 | 0.7745 | 0.8787 | 0.0471 |
| Random Forest (tuned) | 0.9943 ± 0.0048 | 0.6822 | 0.8383 | 0.0606 |
| **Gaussian NB + noise-aug** | 0.9784 ± 0.0089 | 0.8364 | 0.9074 | 0.0763 |
| KNN + noise-aug | 0.9670 ± 0.0082 | 0.8312 | 0.8991 | 0.1900 |
| Random Forest + noise-aug | 0.9869 ± 0.0112 | 0.8175 | 0.9022 | 0.0754 |
| Hist GB + noise-aug | 0.9818 ± 0.0064 | 0.8142 | 0.8980 | 0.0639 |
| MLP + noise-aug | 0.9739 ± 0.0049 | 0.8060 | 0.8899 | 0.0726 |

![trade-off](static/tradeoff.png)

**Held-out test set (20%, used once):** accuracy **97.27%**, top-3 accuracy **100.00%**, macro-F1 0.973, log-loss 0.080, Brier 0.037. The deployed model is refit on all data.

**Robustness: test accuracy as input noise grows** (noise std as a fraction of each feature's std; mean of 5 noisy draws, identical for every model)

| Model | 0.0 | 0.1 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|---|
| Decision Tree | 98% | 91% | 70% | 44% | 30% | 23% |
| KNN | 97% | 96% | 92% | 77% | 59% | 45% |
| Gaussian NB | 100% | 98% | 81% | 50% | 34% | 25% |
| Random Forest (tuned) | 100% | 97% | 80% | 55% | 38% | 30% |
| Random Forest + noise-aug | 99% | 99% | 92% | 72% | 54% | 40% |
| **Gaussian NB + noise-aug** | 97% | 97% | 94% | 74% | 54% | 40% |

**Conformal prediction sets** (target coverage 90%; each cell = empirical test coverage / mean set size). Rows are the sensor tier the threshold was calibrated for, columns the noise the test inputs actually had.

| Calibrated for ↓ / tested on → | precise (noise 0.0) | field (noise 0.25) | rough (noise 0.5) |
|---|---|---|---|
| precise (calibrated at noise 0.0) | 97.3% / 1.00 | 93.7% / 1.00 | 74.5% / 1.00 |
| field (calibrated at noise 0.25) | 97.3% / 1.00 | 93.7% / 1.00 | 74.5% / 1.00 |
| rough (calibrated at noise 0.5) | 100.0% / 1.28 | 99.6% / 1.39 | 89.8% / 1.58 |

- When calibration matches reality, coverage is ≈ 90% or better and the sets grow with sensor noise (rough sensors → about 1.6 plausible crops on average).
- When sensors are **worse than the tier you calibrated for**, coverage collapses (e.g. 74% when "precise" thresholds meet rough inputs). The guarantee needs the test distribution to resemble the calibration one. That is why the app asks for sensor quality.
- "Precise" and "field" thresholds both give single-crop sets here because the model's top answer already exceeds 90% accuracy at those noise levels.

**Calibration:** ECE 0.036 on clean test data and 0.019 at noise 0.25 (`static/calibration.png`).

**Missing inputs.** Gaussian Naive Bayes assumes features are independent given the crop, so an unmeasured feature can be marginalised out *exactly* by dropping its likelihood term (a unit test checks this equals a model trained without those features). Conformal thresholds are calibrated separately for each number of missing inputs, so coverage holds in every group. Empirical test coverage / mean set size, matched calibration:

| Sensor tier | 0 missing | 1 missing | 2 missing | 3 missing |
|---|---|---|---|---|
| precise | 97.3% / 1.00 | 95.9% / 1.00 | 92.1% / 1.01 | 91.0% / 1.22 |
| field | 93.7% / 1.00 | 90.8% / 1.03 | 91.1% / 1.23 | 91.7% / 1.73 |
| rough | 90.3% / 1.62 | 89.8% / 2.05 | 89.7% / 2.66 | 90.8% / 3.83 |

**Harsher error models** (test accuracy; the independent-noise column repeats the earlier table). *Correlated* = half of the noise variance is shared across all features of a reading. *Bias* = every feature shifted by a fixed ±0.25σ / ±0.5σ, like a miscalibrated sensor.

| Model | independent noise 0.25 | correlated noise 0.25 (rho=0.5) | systematic bias 0.25 | systematic bias 0.5 |
|---|---|---|---|---|
| Gaussian NB | 81% | 82% | 80% | 38% |
| Random Forest (tuned) | 81% | 81% | 74% | 39% |
| Random Forest + noise-aug | 92% | 92% | 93% | 65% |
| **Gaussian NB + noise-aug** | 93% | 93% | 94% | 74% |

**Which inputs are worth measuring?** Best cross-validated accuracy for each number of provided inputs (exact marginalisation, training split only):

| Inputs | Best subset | Accuracy |
|---|---|---|
| 1 | rainfall | 34.5% |
| 2 | humidity, rainfall | 66.6% |
| 3 | P, humidity, rainfall | 88.4% |
| 4 | P, K, humidity, rainfall | 94.3% |
| 5 | N, P, K, humidity, rainfall | 96.2% |
| 6 | N, P, K, humidity, ph, rainfall | 97.7% |
| 7 | N, P, K, temperature, humidity, ph, rainfall | 97.8% |

Humidity and rainfall (often available from weather data) plus phosphorus already give ~88%; temperature and pH add the least.

> **Honest notes**
> - Noise-aware training is a trade-off, not a free win: clean test accuracy is 97.3% versus ~99.5% for the plain models.
> - Random Forest + noise-aug is a near tie by CV score and a reasonable alternative; the rule picked Gaussian NB + noise-aug.
> - Even the best model falls to ~74% at noise 0.5 and ~40% at 1.0. A real deployment needs real field data.
> - The noise is synthetic Gaussian and independent per feature; real sensor error is likely correlated and biased, so the conformal guarantee is only as good as that noise model.
> - The "best subset" ranking picks the top of 127 candidates on the same CV folds, so those accuracies are slightly optimistic.
> - With missing inputs, the out-of-distribution check runs on a mean-imputed row and is therefore weaker.
> - Calibrating on exactly-k-missing random masks assumes missingness is random; if the same input is always missing, results may differ.
> - The neural network (MLP) did not beat simpler models on this small tabular dataset.

**Permutation importance (accuracy drop):** humidity (0.37), rainfall (0.33), N (0.28), P (0.20), K (0.19), temperature (0.14), ph (0.06).

Other plots in `static/`: `robustness.png`, `confusion_matrix.png`, `feature_importance.png`, `correlation.png`.

## Project structure
```
crop-advisor/
├── app.py              # Flask app: UI, JSON API, explanations, target-crop plan, OOD checks
├── noise_aug.py        # NoiseAugmentedClassifier, noise helpers, noisy-accuracy scorer
├── conformal.py        # conformal thresholds, prediction sets, coverage evaluation
├── export_c.py         # generate dependency-free C (float32 + fixed-point) from the model
├── embedded/           # crop_nb.c/.h, test harness, sanitizer check, evaluate.py, report.json
├── partial.py          # exact missing-input handling for Naive Bayes, random masking
├── train.py            # compare, tune, evaluate, stress-test, calibrate, explain, save
├── MODEL_CARD.md       # intended use, data, metrics, limitations
├── data/Crop_recommendation.csv
├── model/              # model.joblib, metrics.json (generated by train.py)
├── templates/index.html
├── static/             # style.css + generated plots
├── tests/              # test_app.py (incl. batch), test_noise_aug.py, test_conformal.py
├── .github/workflows/ci.yml
├── Makefile  requirements.txt  Dockerfile
```

## Edge deployment (TinyML)
The deployed Gaussian Naive Bayes is exported to dependency-free C (`python export_c.py`) with a float32 path and an
**integer-only fixed-point path** (int16 parameters, int32 arithmetic, Q-format log-likelihoods, exp lookup table, missing-input bitmask).
Against the Python model on 2,200 samples, fixed-point matches the Python model's accuracy to within 0.1 percentage point at every noise level and changes the predicted class for
under 0.2% of inputs. Cross-compiled with `clang -Os` for Cortex-M4F and Cortex-M0+ (no FPU), the integer-only build is **1,632 B / 1,612 B of flash** and
needs only one integer-divide helper. Details, the Q-format derivation and caveats are in [`embedded/README.md`](embedded/README.md).

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py          # ~3 min; a trained model is already included
python app.py            # http://127.0.0.1:5000
pytest                   # 57 tests
```

## API
```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" \
  -d '{"nitrogen":90,"phosphorus":42,"potassium":43,"temperature":20.9,"humidity":82,"ph":6.5,"rainfall":203,"sensor_quality":"rough","target_crop":"coffee"}'
```
Blank or `null` inputs mean "not measured" (at least 4 of 7 required). Optional fields: `sensor_quality` (`precise` | `field` (default) | `rough`) and `target_crop`. Returns `recommendation`, `top`
(3 crops with confidence), `plausible_crops` (conformal set), `explanation` (per-feature value, ideal range, status, impact),
`target` (steps, confidence now and after soil changes), `unusual_input`, `warnings`. Other endpoints: `GET /api/model`, `GET /health`.

**Batch:** open `/batch` in the browser, or call the API (add `?format=csv` for a CSV response):
```bash
curl -X POST "http://127.0.0.1:5000/api/batch?format=csv" -F file=@static/sample_batch.csv -F sensor_quality=field
```
Columns: `nitrogen` (or `N`), `phosphorus` (`P`), `potassium` (`K`), `temperature`, `humidity`, `ph`, `rainfall`.
`static/sample_batch.csv` includes one deliberately invalid row to show per-row error handling. Limits: 2,000 rows, 1 MB.

## Docker
```bash
docker build -t crop-advisor . && docker run -p 8000:8000 crop-advisor
```

## Interview talking points
- **Main insight:** 99% on a clean benchmark hid a real problem. I measured degradation under input noise, fixed it with noise-augmented training, and showed the clean-vs-noisy trade-off.
- **Why is selection fair?** The objective (equal-weight clean and noisy CV accuracy) was fixed before looking at the test set, which was used once for final reporting.
- **Why augment inside `fit`?** Wrapping augmentation in an estimator keeps cross-validation honest: validation folds are never augmented, so there is no leakage.
- **What is conformal prediction?** A distribution-free way to turn probabilities into sets with a coverage guarantee. Score = 1 − P(true class); threshold = the ⌈(n+1)(1−α)⌉/n quantile of out-of-fold scores; the set is every class under the threshold.
- **What did you learn from the conformal results?** The guarantee only holds when test noise matches calibration noise (coverage fell to 74% on mismatched inputs), so the app makes sensor quality an explicit input.
- **How do you handle missing inputs?** Gaussian NB treats features as conditionally independent given the class, so a missing feature is marginalised out exactly by dropping its likelihood term; for other model types I would fall back to mean imputation. Conformal thresholds are calibrated per number of missing inputs so the coverage guarantee holds within each group.
- **What does a Mondrian / group-conditional conformal split buy you?** A single global threshold gives ~90% *on average* but can badly under-cover hard subgroups (e.g. many missing inputs); calibrating per group fixes that.
- **Which measurements matter?** Subset analysis shows humidity, rainfall and phosphorus carry most of the signal; pH and temperature add the least.
- **Why Naive Bayes on a microcontroller?** It is a lookup table plus a sum of per-feature terms: ~300 multiplies and under 2 KB of flash, no matrix libraries, and missing inputs are handled exactly by skipping terms.
- **How did you quantise it?** Z-score the inputs (Q5.10), store `1/(2σ²)` as Q9.6 and log-likelihoods as Q.12 in int32. I checked the quantisation error against the float C code and the Python model, not just the final accuracy, and verified no 64-bit multiply is needed so it runs on a Cortex-M0+.
- **What bug did testing find?** The integer input scaler subtracted the mean before clamping, so an extreme reading overflowed `int32` (undefined behaviour). UBSan caught it; the fix is to clamp first, and a sanitizer test now guards it.
- **What isn't measured?** Cycle counts and power, since I had no hardware or simulator. The next step is running it on a dev board and logging cycles with the DWT counter.
- **Why log-loss, Brier and ECE as well as accuracy?** The app shows probabilities, so they should be honest, not just the argmax.
- **How do explanations work?** Impact = drop in P(crop) when one feature is replaced by its dataset mean (occlusion). Model-faithful but one-at-a-time, so overlapping features can each look small.
- **Why didn't the neural net win?** Small (≈2,000 rows), low-dimensional tabular data with near-Gaussian classes favours simple generative and tree models; the MLP is in the comparison for that reason.
- **Limitations / next steps:** real field data, correlated and biased sensor-error models, SHAP for joint effects, online recalibration of conformal thresholds.
