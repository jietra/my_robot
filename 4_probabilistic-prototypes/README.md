# 4. Probabilistic Prototype Memory: An Architectural R&D Assessment

**Decision: CONDITIONAL RETAIN probabilistic prototypes.** This is a reproducible synthetic research report, not a proof of universal architectural superiority.

## Abstract
We evaluate prototype-indexed probabilistic memories as an architecture for continual prediction. Point and unimodal statistical baselines establish the limits of simple conditional means; a learned prototype Gaussian mixture is compared with conditional neural mixture-density networks (MDNs) under A-B-C-A interference. Independent replication and capacity sweeps show that prototypes can offer favorable old-task prediction in the tested synthetic regimes, particularly when contexts are separable. Increasing prototype count or Gaussian components does not monotonically improve retention. A new matched-stream memory-quality screen compares larger prototypes with MDNs, but remains limited by small validation sets, different learning rules, and unequal compute. We retain probabilistic prototypes as a **candidate architecture for repository 5**, where plasticity mechanisms will be studied separately.

## Research question and scope
When does organizing conditional probabilistic predictions around prototypes provide useful **acquisition, retention, generalization and memory-cost** tradeoffs relative to global statistical memories and conditional neural mixtures?

- **Architecture:** point prototype, Gaussian prototype, prototype-indexed mixture, shared conditional MDN.
- **Not tested here:** faithful Tan-HEG/HWG synaptic distributions, consolidation, real robot sensors, comprehensive unseen-context interpolation.
- **Metrics:** point MSE for all point estimates; probabilistic NLL only where a density exists; absolute old-A NLL **and** forgetting increment; persistent state in scalar values. Different campaigns are not pooled.

## Figure 1. Simple baselines: conditional specialization is useful
![Point prediction baselines](figures/01_simple_point_mse.png)

Global mean/Gaussian and point/Gaussian prototype pairs have **identical point estimates**, so four plotted series overlap into two visible MSE curves. After C in the unimodal pilot (40 seeds), prototype point MSE is **0.03292** versus **0.09233** for the global mean. For bimodal data, the corresponding MSE values are **1.19250** and **1.24827**. These are benefits of context specialization, **not evidence that Gaussian densities capture two modes**. A single Gaussian cannot represent the synthetic bimodality.

## Figure 2. Architecture and optimizer are interacting factors
![Architecture optimizer interaction](figures/02_architecture_optimizer.png)

Shared, prototype and hybrid feature maps are crossed with SGD/Adam using a single-Gaussian head. Rankings vary with context overlap and phase. The C checkpoint measures old-A retention before return; the final A checkpoint also reflects reacquisition. This is a **separate exploratory campaign with unequal state**, retained as a methodological control, not combined numerically with the mixture results.

## Figure 3. Neural mixture capacity control
![MDN capacity](figures/03_mdn_capacity.png)

Learned prototypes (27 state scalars) are compared with MDNs of several K values and SGD/Adam. At overlap 0 after C in the short campaign, prototype old-A NLL is **0.912**, MDN K3-SGD **1.492** (also 27 state scalars), and MDN K3-Adam **1.767** (81 scalars including moments). At overlap 0.9 the values are **1.198**, **1.266**, **1.328**. Equal state does not imply equal functional capacity or optimization quality; the tested MDNs are small and coarsely tuned.

## Figure 4. Absolute acquisition and retention, independent replication
![Acquisition retention](figures/04_acquisition_retention.png)

An independent 24-seed test with fixed validation-selected rates shows the prototype's A NLL changing **0.864 → 0.916** after C at overlap 0, compared with MDN K3-SGD **1.018 → 1.506**. At overlap 0.9 the prototype changes **0.934 → 1.244**, while MDN K3-SGD changes **1.135 → 1.278**. Thus MDN K3-SGD has a **smaller forgetting increment** at high overlap but slightly worse **absolute retained A NLL**. These are different questions. Bootstrap intervals in the CSV describe *within-model forgetting*, not significance of cross-model superiority.

## Figure 5. Prototype capacity: P and K are different dimensions
![Prototype capacity](figures/05_prototype_scaling.png)

Varying prototype count $P\in\{2,3,6,12\}$ and modes per prototype $K\in\{1,2,4,8\}$ gives a non-monotonic old-A NLL landscape. The persistent state is $3P+3PK$ scalars. At low overlap, P6/K2 performs better than P3/K2 in this small sweep, but larger K is not always better; high overlap destabilizes specialization. Only 12 test seeds and three validation seeds were used for this within-family sweep, so it is an exploratory capacity screen.

## Figure 6. Memory-quality comparison against larger MDNs
![Memory versus retained quality](figures/06_memory_quality.png)

This **new matched-stream** experiment uses 16 paired test seeds, four disjoint validation seeds and 70 online observations per phase. It compares prototype mixtures P3/K2 (27 scalars), P6/K2 (54), P3/K4 (45) against conditional MDN K2 (18), K4 (36) and K8 (72), with per-configuration learning-rate selection from {0.003, 0.015, 0.05}. All see the same synthetic world and held-out probes; no replay.

| Overlap | Proto P3/K2 | Proto P6/K2 | MDN K2 | MDN K8 |
|---|---:|---:|---:|---:|
| 0.0 | 1.014 | **0.810** | 1.146 | 1.599 |
| 0.5 | 1.514 | **1.067** | 1.203 | 1.341 |
| 0.9 | 1.907 | 1.296 | **1.224** | 1.365 |

Values are **absolute old-A NLL after C**, lower is better. At strong overlap the smaller MDN K2 beats the tested prototype variants on this measure. The larger MDN K8 does **not** automatically improve retention; its optimization may be inadequate. This is **not** a fully optimized high-budget MDN study, and compute is not equalized. The figure is a resource-quality *scatter screen*, not a mathematically established Pareto frontier.

## Integrated interpretation

1. **Point prototypes** are useful controls for context specialization; their predictive means can match Gaussian prototype means exactly.
2. **Probabilistic prototypes** offer a compact way to retain distinct conditional outcome modes, with competitive absolute old-A quality in several synthetic conditions.
3. **The advantage is conditional.** It depends on context overlap, prototype count, mode count, update rate and state budget. In the latest strong-overlap screen, a small MDN performs better than the tested prototypes on old-A NLL.
4. **More capacity is not a free win.** P and K must be calibrated separately, and underused components or interference may erase the gain.
5. **HEG/HWG are not validated by this work.** Repository 5 should test plasticity while holding the probabilistic architecture fixed where feasible.

### R&D decision
**CONDITIONAL RETAIN** learned probabilistic prototypes as a reference architecture for repository 5. **RETAIN AS BASELINES** point prototypes and neural MDNs (SGD/Adam). **DEFER** HEG/HWG synaptic architecture claims and hybrids until independently implemented and controlled. This is a technology-prioritization decision, not a universal ranking.

## Limitations before a stronger publication claim
Synthetic scalar outputs; no real robot; small validation grids and seed counts; differing inductive biases and update rules; unequal FLOPs and inference cost; no robust unseen-context interpolation or rare-event decision benchmark; no paired between-model confidence intervals for the newest screen. A broad, equally optimized MDN architecture search could change the conclusion. These gaps are deliberately explicit.

## Repository layout
```text
README.md
DECISION.md
src/            # one-level experiment scripts, no nested experiment repositories
results/        # CSV summaries and raw observations, separated by filename
figures/        # numbered PNG/PDF figures
tests/          # reproducibility and invariants
requirements.txt
```

## Reproduce
```bash
python -m pip install -r requirements.txt
python src/simple_baselines.py
python src/architecture_capacity.py
python src/prototype_scaling.py
python src/pareto.py
python -m pytest -q tests
```

The older `src/legacy_figures.py` is retained for regenerating the first four plots from the original CSVs; it regenerates the first four plots into `figures/` using the consolidated CSV files. The numbered figures and source CSVs are included directly. The new Figure 6 is generated by `src/pareto.py`.

## Handoff to repository 5
Repository 5 will evaluate **learning mechanisms**, not re-argue the representation choice: online EM, SGD, Adam, HEG, HWG and normalized Euclidean controls on comparable probabilistic architectures. It should conclude with an **Architecture × Plasticity** decision matrix under constrained and generous resource envelopes. Sleep/replay consolidation is a separate question.
