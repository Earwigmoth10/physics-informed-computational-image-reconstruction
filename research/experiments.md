# Experiment log

Record only what was actually run. Nothing below has been executed yet on the real dataset.

## Planned experiments (commands in README)

| ID | Question | How | Data used for decisions |
|---|---|---|---|
| E1 | How much do blur and noise hurt, and what does each baseline recover? | `evaluate.py` levels blur-only, noise-only, combined | test (reporting only) |
| E2 | Does the data-consistency loss help? | Model A vs Model B, same seeds | selection on validation, final on test |
| E3 | How sensitive is Model B to lambda? | lambda in {0.01, 0.03, 0.1, 0.3, 1.0}; lambda = 0 is Model A | validation only |
| E4 | Generalisation to unseen strengths | levels blur4.0, noise0.12, comb4.0_0.12 lie outside the training ranges | test |
| E5 | Run-to-run variation | seeds 0, 1, 2 | validation / test |
| E6 | Cost | parameter count (`models.json`) and per-image inference time | test |

## Run log (fill in)

| Date | Command | Hardware | Seed(s) | Outcome / file |
|---|---|---|---|---|
| | | | | |

## Observations to record honestly
What improved, what did not, whether differences exceed seed-to-seed variation, failure cases (ringing, over-smoothing, noise amplification), and anything surprising.
