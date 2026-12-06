# Model Card — Crop Advisor

## Summary
Multi-class classifier (22 crops) that recommends a crop from seven inputs: soil N, P, K, temperature, humidity, pH, rainfall.
Deployed model: **Gaussian NB + noise-aug** (Gaussian Naive Bayes trained on the data plus noisy copies), wrapped with conformal prediction sets,
an Isolation Forest out-of-distribution detector and occlusion-based explanations.

## Intended use
- Education, portfolio demonstration, and as a *starting point* for discussion about crop choice.
- **Not** for real agronomic, financial or purchasing decisions. It ignores soil type, season, market, pests, irrigation and local regulations.

## Data
- Kaggle "Crop Recommendation Dataset": 2,200 rows after de-duplication, 22 crops with equal counts, 7 numeric features.
- The data looks synthetic or heavily curated: classes are well separated and feature distributions are tidy. It does not represent real field variability.
- Geography, season and collection method are not documented.

## Training and selection
- Stratified 80/20 split; the 20% test set is used once for final reporting.
- 13 candidates (tree, KNN, SVM, Naive Bayes, Random Forest (tuned), gradient boosting, MLP, and noise-augmented variants) compared with 5-fold CV.
- Selection objective, fixed in advance: 0.5 × clean CV accuracy + 0.5 × CV accuracy on noise-corrupted validation folds (noise 0.25 and 0.5 of each feature's std); ties broken by log-loss.
- Final model refit on all data; conformal thresholds calibrated from out-of-fold scores.

## Performance (held-out test set)
| Metric | Value |
|---|---|
| Accuracy | 97.27% |
| Top-3 accuracy | 100.00% |
| Macro-F1 | 0.973 |
| Log-loss | 0.080 |
| Brier score | 0.037 |
| ECE (clean / noise 0.25) | 0.036 / 0.019 |

Accuracy as Gaussian input noise grows (0.0, 0.1, 0.25, 0.5, 0.75, 1.0): 97%, 97%, 94%, 74%, 54%, 40%.

Conformal sets (target 90% coverage), matched calibration: precise 97.3%,
field 93.7%, rough 89.8%.
Mismatched (precise thresholds on rough inputs): 74.5%.

Accuracy under harsher error models (clean-trained Gaussian NB → deployed model): correlated noise 0.25: 82% → 93%;
systematic bias 0.25: 80% → 94%; bias 0.5: 38% → 74%.
Missing inputs are supported (4 of 7 minimum): conformal coverage stays near 90% for 0–3 missing inputs in the matched sensor tier.

## Limitations and known failure modes
- **Clean-data optimism.** High accuracy reflects an easy dataset. Expect real-world accuracy to be lower.
- **Noise model is synthetic** (independent Gaussian). Real sensor errors are usually correlated, biased or drifting.
- **Conformal guarantee needs matched conditions.** If actual sensor error is worse than the selected tier, coverage drops well below 90%.
- **Clean-accuracy cost.** Noise-aware training lowers clean test accuracy by about 2 points versus the best clean-only models.
- **Explanations are approximate.** Occlusion impact is one-feature-at-a-time; overlapping features can each look unimportant.
- **Out-of-distribution detection is heuristic** (flags about 1% of training-like data) and cannot catch every unfamiliar input.
- **Unit assumptions.** N, P, K are treated as kg/ha, rainfall in mm, temperature in °C; mixed units silently give wrong answers.
- **Missing-input assumptions.** Calibration assumes inputs are missing at random; the out-of-distribution check uses a mean-imputed row when inputs are missing.
- **Scope.** 22 crops only; unlisted crops can never be recommended.

## Edge deployment
The model can be exported to C (`embedded/`): float32 and integer-only fixed-point paths, under 2 KB of flash. The C library has no
range or out-of-distribution checks, so callers must validate sensor readings themselves. Cycle counts and power were not measured.

## Ethical and safety considerations
- Recommendations could influence livelihoods. The app shows confidence, plausible alternatives, warnings and a disclaimer, but a human with local knowledge should decide.
- No personal data is collected or stored. Uploaded CSVs are processed in memory and not saved.

## Reproducibility
`python train.py` regenerates the model, `model/metrics.json` and all plots (fixed seed 42). `pytest` runs 57 tests. Dependency ranges are in `requirements.txt`.
