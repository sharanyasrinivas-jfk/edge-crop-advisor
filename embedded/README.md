# Edge deployment: the model on a microcontroller

The deployed model is a Gaussian Naive Bayes (trained with noise augmentation), which is just a table of
means, variances and priors: 22 classes × 7 features. `export_c.py` turns it into dependency-free C so the same
recommendation, confidence and missing-input handling run on a Cortex-M class chip, for example in a field sensor node.

```
python export_c.py              # regenerate crop_nb.h / crop_nb.c from model/model.joblib
cd embedded && make demo        # host build of the test harness
python embedded/evaluate.py     # parity + quantisation study + ARM footprint -> report.json
```

## Two inference paths
| | float32 | fixed-point |
|---|---|---|
| Parameters | `float` | `int16` / `uint16`, no tables of floats |
| Arithmetic | float, needs `expf()` for confidence | `int32` only: no floats, no 64-bit multiply, no libm |
| Confidence | softmax with `expf` | 128-entry exp lookup table (256 B) plus one integer divide |
| Inputs | raw floats | float, **or integers in hundredths of a unit** (20.9 °C → `2090`) |
| Missing inputs | bitmask (bit *j* = feature *j* measured) | same |

**Fixed-point scheme.** Features are z-scored, `z = (x − mean)/std`, then stored as Q5.10. Class means are Q5.10,
`1/(2·variance)` is Q9.6, and log-likelihoods are Q.12 in an `int32` (one nat = 4096). Per feature and class:
`d = xq − mean_q` (clamped), `d2 = (d·d) >> 10` (saturated), `t = (d2·b) >> 4`, `ll += a − t`.
The per-feature normaliser `−ln σ_j` is the same for every class, so it cancels in the softmax and can be dropped.
The integer input path computes `xq = ((x_centi − mean) · M + 2^15) >> 16` with the reading clamped first, so nothing can overflow.

## Results (2,200 samples; same inputs through every path)

| Condition | Python | C float32 | C fixed-point | C fixed, integer input | fixed = float32 (class) | max confidence error |
|---|---|---|---|---|---|---|
| clean | 98.0% | 98.0% | 98.0% | 98.0% | 100.0% | 0.017 |
| noise 0.25 | 93.4% | 93.4% | 93.4% | 93.4% | 100.0% | 0.028 |
| noise 0.5 | 75.6% | 75.6% | 75.6% | 75.7% | 99.9% | 0.042 |
| 2 inputs missing | 92.4% | 92.4% | 92.4% | 92.4% | 100.0% | 0.025 |
| noise 0.25 + 2 missing | 81.4% | 81.4% | 81.4% | 81.4% | 99.9% | 0.027 |

Fixed-point quantisation changes the predicted class for fewer than 0.2% of inputs and moves the confidence by at most
0.042. Accuracy matches the Python model to within 0.1 percentage point at every noise level. (These rows come from the training data, so
the numbers measure *fidelity to the Python model*, not generalisation; see the main README for held-out accuracy.)

## Footprint (clang `-Os`, object file; flash = code + constants, static RAM = 0)

| Core | Build | Flash | Runtime-library symbols it needs |
|---|---|---|---|
| cortex-m4f | float32 | 2,120 B | `expf` |
| cortex-m4f | fixed-point (float input) | 1,856 B | none |
| cortex-m4f | fixed-point (integer only) | 1,632 B | none |
| cortex-m4f | integer only + class names | 1,899 B | none |
| cortex-m0plus | float32 | 2,108 B | `__aeabi_fadd`, `__aeabi_fcmpgt`, `__aeabi_fdiv`, `__aeabi_fmul`, `__aeabi_fsub`, `expf` |
| cortex-m0plus | fixed-point (float input) | 1,816 B | `__aeabi_f2iz`, `__aeabi_fadd`, `__aeabi_fcmpge`, `__aeabi_fcmpgt`, `__aeabi_fcmplt`, `__aeabi_fmul`, `__aeabi_fsub`, `__aeabi_uidiv` |
| cortex-m0plus | fixed-point (integer only) | 1,612 B | `__aeabi_uidiv` |
| cortex-m0plus | integer only + class names | 1,879 B | `__aeabi_uidiv` |

- The whole model, including the exp table, is **under 2 KB of flash**; inference needs only a few hundred bytes of stack (22 log-likelihoods).
- Cortex-M0+ has no FPU and no divide instruction. The integer-only build needs just `__aeabi_uidiv` (for the confidence); the float builds pull in soft-float routines.
- Operations per inference: 154 class×feature terms, 308 multiplies, plus one divide for confidence. **Cycle counts and power were not measured** (no hardware or simulator here); that is the next step.

## Safety notes
- The C library does **no range or out-of-distribution checks**: a wildly wrong reading still produces a confident answer. Validate readings (the web app's ranges are in `app.py`) and consider a plausibility check before calling it.
- Extreme integer inputs saturate instead of overflowing (`ub_check.c`, run under UBSan and ASan in the tests). This test found and fixed a real signed-overflow bug in the first version of the integer quantiser.
- The generator asserts the clamp bounds cannot overflow `int32`; a test fails if `crop_nb.c` is out of date with the model.
- Class probabilities come from a model trained on a clean, near-synthetic dataset; see `MODEL_CARD.md`.
