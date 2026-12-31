# 3. Distributional Prediction: Representation, Robustness and Decision Value

## Abstract

A point forecast can be sufficient to predict a conditional mean while being insufficient for probabilistic risk-aware decisions. This standalone research repository separates three questions: (A) whether multimodal densities better represent multimodal observations, (B) whether the result survives context conditioning and learned variances, and (C) whether explicit uncertainty supports better decisions under a risk constraint. We include neural point-MLP and mixture-density-network controls. All findings are limited to synthetic scalar-output worlds; none validates Tan-HWG/HEG or continual-learning retention.

## Central research question

> Under which conditions does learning a predictive distribution provide useful information beyond a point prediction, and what does that additional information cost?

### Mathematical distinction

A point predictor optimized under squared loss estimates the conditional mean:

$$
\hat y(x,a)\approx \mathbb E[Y\mid x,a].
$$

A probabilistic model predicts the conditional density, e.g. a Gaussian mixture:

$$
p(y\mid x,a)=\sum_{k=1}^{K}\pi_k(x,a)\mathcal N(y;\mu_k(x,a),\sigma_k^2(x,a)).
$$

For risk-aware action choice we consider:

$$
\max_a\mathbb E[R\mid x,a]\quad\text{subject to}\quad P(R<-0.5\mid x,a)\leq0.10.
$$

The last constraint cannot be computed from a conditional mean alone without additional assumptions or information.

## Experimental map

| Campaign | Code | Main control | Main outcome |
|---|---|---|---|
| A: representation | `experiment.py` | Point mean, one Gaussian, two-component mixture | Multimodal density improves NLL as modes separate; point MSE is a separate metric. |
| B: context and misspecification | `contextual.py` | Three contexts, learned variances, K=1 versus K=2 | Advantage persists when variances must be learned. |
| B-neural: neural baseline | `neural.py` | Matched hidden layer, point MLP versus neural MDN, validation-selected Adam rate | Similar point MSE; MDN also produces a density. |
| C: decision value | `decision/benchmark.py` | Point, Gaussian, K=2 and K=3 mixtures, safety-constrained choice | Probabilistic forecasts sharply reduce unsafe choices, with a reward tradeoff. |

## Results: distribution representation

In the conditional experiment (20 independent seeds), held-out NLL is:

| Mode separation | Single Gaussian | Two-component mixture |
|---|---:|---:|
| 0.00 | **-0.245** | -0.241 |
| 0.25 | 0.292 | **0.224** |
| 0.55 | 0.894 | **0.431** |
| 0.90 | 1.345 | **0.453** |

![Conditional representation](results/contextual_nll.png)

In the neural control, point MLP and neural MDN have nearly identical held-out MSE at each mode separation. The MDN can additionally estimate likelihood and tail risk. This is a representational advantage, **not an MSE improvement**.

![Neural controls](results/neural_controls.png)

## Results: decision value

The decision experiment uses four observable contexts and two actions per context. The safe action has low-variance positive reward. The risky action has a positive mode and a rare severe negative mode. Across 30 independent worlds, each model receives 350 training outcomes per context/action and is evaluated on independent held-out outcomes. All Gaussian mixture variances are estimated from data. K=1, K=2 and K=3 test component-count misspecification. The model uses its predicted distribution to enforce a fixed 10% loss-probability constraint; the point baseline maximizes its predicted mean because it has no estimated tail probability.

| Model | Mean reward | Unsafe choices | Stored scalars |
|---|---:|---:|---:|
| Point mean | **0.369** | 57.5% | 8 |
| Single Gaussian | 0.316 | 5.8% | 16 |
| Mixture K=2 | 0.306 | **0%** | 40 |
| Mixture K=3 | 0.306 | **0%** | 64 |

![Decision summary](decision/results/decision_summary.png)

The point baseline achieves higher *unconstrained* reward by choosing risky actions, but violates the stated safety constraint frequently. A single Gaussian already provides substantial protection. The mixture avoids unsafe choices in these tested worlds, but consumes more state. This environment is intentionally designed so that tail risk matters, and the safe action is available in every context. Hence the result establishes decision relevance **within this controlled setting**, not general superiority or optimal risk calibration.

## Scientific interpretation

1. **Supported:** Predictive distributions capture multimodal outcomes that a point forecast does not describe; this improves density quality when the outcome law is multimodal.
2. **Supported:** Under an explicit tail-risk constraint, probabilistic models can make safer decisions than a mean-only decision rule.
3. **Not supported:** Distributional models necessarily improve MSE, maximize reward, beat all Gaussian baselines, or retain knowledge better under sequential learning.
4. **Not supported:** Any unique advantage of Tan-HWG/HEG. This repository tests generic statistical and neural distributions.

## Limitations and remaining threats

- Synthetic scalar rewards, discrete contexts, and only two actions. Real robot observations are continuous and high-dimensional.
- The risky action always violates the chosen risk threshold, while the safe action is available. More balanced risk-reward frontiers and safe/risky role reversals are needed for general decision claims.
- The point baseline does not receive a risk-estimation mechanism. This is deliberate for comparing information available to a mean-only predictor, but not a fair comparison against every possible risk-aware point-based agent.
- Gaussian mixtures use batch EM with multiple training passes, not online EM. This isolates representation but does **not** compare training cost or plasticity.
- Model state budgets are unequal; K=3 can overparameterize K=2 worlds. All budgets are reported.
- Neural MDN uses 86 weights and point MLP 41; matched hidden size does not imply matched parameter count. The neural control uses a limited validation grid and 12 held-out seeds.
- NLL and Brier measure distributional quality; point models have no density or event probability unless one is added, and must not receive fabricated scores.
- No causal claims about catastrophic forgetting or lifelong adaptation. Those belong in `4_continual-learning`.

## Reproducibility

Python 3.10+, NumPy, Matplotlib, pytest. No external data or network downloads.

```bash
python -m pip install -r requirements.txt
python experiment.py --seeds 30
python contextual.py --seeds 20
python neural.py --validation-seeds 4 --test-seeds 12 --epochs 120
python plot.py
python plot_contextual.py
python plot_neural.py
python -m pytest -q
cd decision
python benchmark.py --seeds 30
python plot.py
python -m pytest -q
```

All CSV results and figures are included. Random seeds and data-generating distributions are explicit in source code. The README uses GitHub-compatible `$` and `$$` math.

## Scope boundary

This is a **standalone, narrowly conclusive demonstration** of representational and decision relevance under explicit synthetic assumptions, not a general claim that a particular memory architecture is best. The next repository should fix a common probabilistic representation and compare gradient-based and local online updates under interference, replay restrictions, and equal total memory budgets.
