# 2. Direct vs. Residual Prediction for Online Learning

**An exploratory, reproducible study of learning changes rather than absolute future observations.**

## Abstract

We investigate whether predicting the change in observations improves online learning relative to predicting their next absolute values. Two equal-capacity linear predictors are trained on identical streaming transitions under four action-frequency distributions. Performance is measured on independent, action-balanced transitions, with errors stratified by the magnitude of the actual change. Across 20 seeds, residual prediction is consistently but only marginally better on significant changes (approximately 0.7–1.4% relative MSE improvement). Both methods deteriorate when informative actions become rare. These observations do not establish a general superiority of residual prediction.

## Research question and hypotheses

Does residual prediction improve (H1) learning speed, (H2) accuracy on significant changes, and (H3) robustness when most transitions are nearly static?

## Mathematical formulation

Given observation $x_t$ and action $a_t$, the **direct** predictor estimates:

$$
\hat{x}_{t+1}=F_{\theta}(x_t,a_t).
$$

The **residual** predictor estimates:

$$
\widehat{\Delta x}_t=G_{\phi}(x_t,a_t),\qquad \hat{x}_{t+1}=x_t+\widehat{\Delta x}_t.
$$

Both predictors use the same 8-output linear map over 13 features (8 state values, 4 one-hot action indicators and a bias), totaling **104 learned scalar weights** each. Both start with zero weights and use the same normalized online gradient update, with learning rate 0.055. The persistence baseline has zero learned parameters and predicts $x_{t+1}=x_t$.

## Synthetic environment

Observations $x_t$ have eight dimensions, drawn uniformly from $[-1,1]^8$ at each independent transition. This is a **transition-regression benchmark**, not a physically continuous robot trajectory. Four actions are available: action 0 produces no systematic change, and actions 1–3 induce smooth action-dependent changes with sensor noise. The unknown dynamics are fixed across all training seeds, so seeds measure sampling variability on one synthetic world, not generalization across worlds.

The training probability of action 0 is 20%, 50%, 80% or 95%; the remaining probability is shared equally by the three active actions. Each seed supplies 1,600 transitions. Evaluation uses a separate, action-balanced test stream with 1,200 transitions per seed and checkpoint.

## Metrics

- **All**: mean squared prediction error across all evaluated scalar outputs.
- **Small**: MSE conditional on $|\Delta x_i|<0.05$.
- **Significant**: MSE conditional on $|\Delta x_i|\geq0.05$.

The threshold is a prespecified value in the synthetic observation scale. This stratification is performed **per output coordinate**, not per entire transition. The test action mix is fixed across training ratios. The zero-change persistence baseline is essential to detect trivial solutions.

## Results

Final held-out MSE, means across 20 seeds (lower is better):

| Training idle fraction | Model | All | Small changes | Significant changes |
|---:|---|---:|---:|---:|
| 20% | persistence | 0.007103 | 0.000427 | 0.014705 |
| 20% | direct | 0.003817 | 0.001860 | 0.006044 |
| 20% | residual | 0.003795 | 0.001865 | 0.005992 |
| 50% | persistence | 0.007103 | 0.000427 | 0.014705 |
| 50% | direct | 0.003969 | 0.001253 | 0.007060 |
| 50% | residual | 0.003939 | 0.001249 | 0.007001 |
| 80% | persistence | 0.007103 | 0.000427 | 0.014705 |
| 80% | direct | 0.004682 | 0.000875 | 0.009016 |
| 80% | residual | 0.004610 | 0.000851 | 0.008890 |
| 95% | persistence | 0.007103 | 0.000427 | 0.014705 |
| 95% | direct | 0.005893 | 0.000562 | 0.011964 |
| 95% | residual | 0.005822 | 0.000504 | 0.011877 |

![Benchmark](results/benchmark.png)

### Interpretation

Residual prediction improves significant-change MSE only modestly, by roughly 0.7–1.4% relative to direct prediction at the tested checkpoint. Neither approach fully avoids the loss of information caused by rare active actions. The persistence baseline is especially weak on significant changes but performs well on small changes. No statistical significance claim is made; raw per-seed measurements are provided for paired uncertainty analysis.

## Limitations

- The environment is deliberately simple and its transitions are independently sampled rather than physically continuous.
- The data-generating map is mildly nonlinear, whereas the learners are linear.
- The test is balanced by action, **not by magnitude of delta**; magnitude-specific MSE is therefore reported separately.
- There is only one fixed synthetic world; no cross-world robustness is established.
- We use one shared learning rate and initialization, not individually optimized hyperparameters.
- The evaluation does not test long-term forgetting, reappearance, multimodal uncertainty or synaptic memory.
- Delta prediction does not itself reduce model parameter count or computation.

## Reproduce

```bash
python -m pip install -r requirements.txt
python src/experiment.py --seeds 20 --steps 1600
python -m pytest -q
```

`results/learning_curves.csv` includes individual seed and checkpoint values. `results/summary.csv` contains final means. The code is intentionally dependency-light and deterministic given its seed.

## Next steps

1. Test multiple independent worlds and uncertainty intervals for paired differences.
2. Evaluate nonlinear matched-capacity models and controlled learning-rate sensitivity.
3. Introduce continuous trajectories and explicit retention/reacquisition tests.
4. Only then test distributional synaptic representations and discovery-driven sampling.

## Extension: multi-world robustness and initialization control

A follow-up experiment adds **six independent synthetic worlds**, **12 training seeds per world**, and a third learned baseline: **direct prediction with identity initialization**. Each condition uses 1,000 streaming interactions and independent action-balanced evaluation. Run:

```bash
python src/robustness.py
python -m pytest -q
```

| Training idle fraction | Direct (zero initialization) | Direct (identity initialization) | Residual (zero initialization) |
|---:|---:|---:|---:|
| 20% | 0.006220 | 0.005500 | 0.005500 |
| 50% | 0.007262 | 0.006498 | 0.006498 |
| 80% | 0.009730 | 0.008834 | 0.008834 |
| 95% | 0.012817 | 0.011956 | 0.011956 |

Values are final held-out MSE on significant per-coordinate changes ($|\Delta x_i|\geq0.05$), averaged over 72 world-seed runs per training ratio. Raw observations are in `results/robustness.csv`.

**Key finding:** The identity-initialized direct predictor and the residual predictor are equivalent up to floating-point precision (maximum paired difference below $2\times10^{-17}$). In this linear setting with the same optimizer, the residual formulation's observed advantage over zero-initialized direct prediction is explained by the **identity inductive bias**, not by a unique improvement in representational capacity or learning dynamics.

Indeed, if the feature vector contains $x_t$ and the direct weight matrix is initialized with the identity on these coordinates, direct prediction has exactly the same initial predictions and gradient updates as residual prediction with zero weights. The equivalence may break with nonlinear architectures, regularization, parameter constraints, or different optimization rules. These remain open empirical questions.

**Decision:** Residual prediction is a practical default for subsequent work; identity-initialized direct prediction is the more meaningful matched baseline than a zero-initialized direct model alone. This experiment does not yet establish a general benefit beyond that inductive bias.
