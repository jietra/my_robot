# 1. Curiosity as a Prerequisite for Autonomous Discovery

**A reproducible exploratory benchmark of action selection and online predictive learning**

> **Research question.** Before an autonomous agent can learn from its own interactions, what causes it to act, and which exploration mechanism helps it acquire a useful model of action consequences?

**Status:** exploratory technical report and executable synthetic benchmark, not a peer-reviewed paper or a claim of a novel learning algorithm. This repository is a *research checkpoint* rather than a finished robotic system.

## Abstract

An agent cannot acquire interaction-based knowledge without generating observations through actions. Random initialization can initiate activity, but a fixed random policy may repeat uninformative actions. We investigate a minimal alternative: maintain a predictive model of the consequences of candidate actions and select actions stochastically according to their estimated information gain. We examine whether the exploration temperature can remain a relatively stable *trait* of an agent, rather than being mechanically annealed. In a synthetic hidden-object environment, we compare a single-outcome model, an unlabeled three-component latent model learned online, and a supervised reference, under several exploration policies. A latent representation is substantially more useful than a single pooled model, while stochastic action selection is essential for avoiding greedy exploration failure. A fixed intermediate temperature is competitive with simple annealing and posterior-entropy adaptation. These findings are **specific to the synthetic task** and do not demonstrate robotics autonomy, synaptic plasticity, or a general theory of curiosity.

## 1. Motivation and scope

Our long-term target is a robot with fixed pretrained multimodal encoders that expose sensory observables $x_j(t)$, actions $a_k(t)$, and outputs $y_i(t)=\widehat{x}_i(t+1)$. An **Operator Model (OM)** predicts the next observation from the current observation and the action:

$$
\widehat{\mathbf x}_{t+1}=F_\theta(\mathbf x_t,\mathbf a_t).
$$

A **Decision Model (DM)** must choose an action before the OM can learn from its consequences. The motivating hypothesis is that a persistent stochastic tendency, modulated by estimated information gain, can bootstrap autonomous discovery. A stable curiosity/exploration trait is plausible as an architectural choice; its biological analogy is a motivation, not evidence.

The present benchmark deliberately isolates the decision and discovery question. It does **not** implement multimodal embeddings, distributional embeddings, Tan-HWG/HEG synapses, or physical manipulation.

## 2. Synthetic task

Each episode contains one hidden object type, selected from **light, heavy, fixed**. The agent can execute five actions: weak push, strong push, lift, tap, and wait. Each action yields a noisy binary observation. The true Bernoulli probabilities, stored in `WORLD` in `src/benchmark.py`, generate the environment but are not accessible to the unlabeled agent.

The type remains constant within an episode. The agent does not receive the type label in the unsupervised condition. The number of latent types (three) and action alphabet (five) are provided as structural assumptions. An episode contains eight interactions. At its end, the agent updates its model and discards the temporary eight-action buffer.

## 3. Predictive architectures

| Architecture | Representation | Learning signal | Persistent model state |
|---|---|---|---|
| **Single** | One Bernoulli probability per action | Action and binary outcome | 10 Beta counts (five success/failure pairs) |
| **Latent-EM** | Three latent object components, action-conditioned Bernoulli probabilities | Unlabeled action/outcome sequences; online soft-EM | 30 Beta counts + 3 mixture-prior counts |
| **Labeled reference** | Same three-component family | True object type disclosed after episode | 30 Beta counts + 3 mixture-prior counts |

The supervised model receives privileged information and is **not** a fair unsupervised competitor. Parameter counts and compute are not matched between Single and Latent-EM. These are *sufficient-statistic memories*, not biological synapses. No old episodes are replayed, but the current episode is temporarily buffered.

For the latent model, a posterior over components is inferred from the sequence, and its responsibilities increment the component counts. This is online soft-EM, susceptible to local optima and component collapse.

## 4. Discovery policy and the meaning of curiosity

Let $b_t(z)$ denote the belief over hidden types and $G_t(a)$ the expected reduction in belief entropy after action $a$:

$$
G_t(a)=H(b_t)-\mathbb E_{o\mid a,b_t}[H(b_{t+1}\mid a,o)].
$$

The stochastic policy is:

$$
\pi_\tau(a\mid b_t)=\frac{\exp(G_t(a)/\tau)}{\sum_{a'}\exp(G_t(a')/\tau)}.
$$

- Small $\tau$: near-greedy information seeking.
- Intermediate $\tau$: biased but diverse exploration.
- Large $\tau$: approximately uniform action sampling.

We interpret $\tau$ as **action-selection stochasticity**, not curiosity itself. A separate coefficient $\beta$ on information gain would be redundant with $\tau$ in a pure $\beta G/\tau$ policy: only their ratio is identifiable. A stable $\tau$ is therefore a defensible, parsimonious baseline. Slow trait adaptation remains an open hypothesis.

Policies: uniform, greedy information gain, fixed $\tau=0.1$, linearly annealed $\tau$, and posterior-entropy-adaptive $\tau$. The adaptive rule is heuristic and measures uncertainty about the current object, **not calibrated uncertainty about the predictive model**.

## 5. Evaluation protocol

- **10 paired random seeds** per architecture-policy combination.
- **300 training episodes**, eight actions per episode.
- Checkpoints every 50 episodes.
- Held-out evaluation: **90 independent episodes** with balanced hidden types and fixed random action schedules, identical for all models; no updates during evaluation.
- Primary metric: **marginal sequence negative log-likelihood per observation** (NLL; lower is better).
- Diagnostic: action-outcome likelihood MSE after the best permutation of latent component labels (lower is better). True probabilities are used **only for offline diagnostics**.
- Curves show means and approximate 95% normal intervals; these are descriptive, not formal significance tests.

## 6. Results: nine architecture-policy configurations

![results_graph](results/benchmark.png)

| Architecture | Policy | Final held-out NLL ↓ | Parameter MSE ↓ |
|---|---|---:|---:|
| Single | Uniform | 0.55437 | 0.10320 |
| Single | Fixed $\tau=0.1$ | 0.55466 | 0.10353 |
| Latent-EM | Uniform | 0.42302 | **0.00647** |
| Latent-EM | Greedy | 0.64859 | 0.13268 |
| **Latent-EM** | **Fixed $\tau=0.1$** | **0.42198** | 0.01200 |
| Latent-EM | Annealed | 0.42499 | 0.01386 |
| Latent-EM | Adaptive | 0.42572 | 0.01475 |
| Labeled reference | Uniform | **0.41078** | **0.00066** |
| Labeled reference | Fixed $\tau=0.1$ | 0.41203 | 0.00094 |

These values reproduce the earlier exploratory phase-9 configuration; `results/benchmark.csv` contains a fresh executable reproduction from the packaged implementation. Small numeric differences across code revisions or random-number consumption are possible and should be disclosed rather than silently replaced.

### Interpretation

1. **Latent dynamics matter.** With uniform exploration, the latent model reduces NLL from 0.55437 to 0.42302 (approximately 23.7%). This comparison is *not capacity-matched*.
2. **Greedy curiosity can fail.** Latent-EM with deterministic information-gain selection reaches 0.64859 NLL, worse than uniform exploration. Early model errors bias subsequent data collection.
3. **A stable exploration temperature is competitive.** Fixed $\tau=0.1$ obtains 0.42198, close to uniform (0.42302), annealed (0.42499), and adaptive (0.42572). The differences are small and not established as statistically significant.
4. **Predictive fit and parameter identification differ.** Uniform exploration gives the best unsupervised latent parameter recovery, despite fixed $\tau$ giving marginally better NLL.
5. **Supervision helps, but changes the task.** The labeled reference is a useful upper benchmark, not evidence against unsupervised learning.

## 7. Reproduction

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python src/benchmark.py --seeds 10 --episodes 300 --horizon 8 --output results
python plot.py
pytest -q tests
```

Requirements: Python 3.10+; NumPy, Matplotlib, pytest. Set BLAS threads to one for more predictable runtime. No internet or pretrained weights are required after installation.

Repository layout:

```text
src/benchmark.py        Synthetic environment, models, policies, evaluation
plot.py                 Figure regeneration
results/benchmark.csv   Reproduced per-seed measurements
results/benchmark.png   Reproduced curves
tests/                  Automated correctness and determinism checks
requirements.txt        Dependency bounds
```

## 8. Limitations and threats to validity

- This is an abstract categorical discovery environment, **not a robot simulator**.
- The observation likelihood family, number of latent classes, and action alphabet are specified in advance.
- The agent uses a short within-episode buffer, so learning is not strictly one-step streaming.
- Online soft-EM can converge to a poor mixture; a good predictive NLL does not imply physically meaningful hidden categories.
- Models have different memory budgets; the labeled reference receives privileged supervision.
- A high exploration temperature is not identical to high curiosity, and the fixed-temperature optimum is task-specific.
- No changing-world A/B/A retention experiment is included in this benchmark.
- No multimodal encoder, distributional embedding, Wasserstein geometry, or Tan-HWG/HEG rule has been evaluated here.
- These are small synthetic experiments with ten seeds, not an exhaustive architecture search or a novelty claim.

## 9. Research roadmap

1. **Capacity-matched ablations:** equalize model state and total compute; add a uniform exploration floor to greedy policies.
2. **World changes and returns:** test A/B/A schedules, distinguish adaptation from forgetting, and compare retained knowledge without replay.
3. **Learned sensory dynamics:** move to $(\mathbf x_t,\mathbf a_t)\mapsto\widehat{\mathbf x}_{t+1}$ with fixed perceptual encoders, without hidden-type labels.
4. **Distributional OM:** compare point embeddings, multiple prototypes, latent mixtures, and distributional representations at matched budgets.
5. **Synaptic plasticity:** evaluate Tan-HEG/HWG against online SGD/LMS, regularization, and replay baselines, counting all additional state.
6. **Physical simulation:** test object interaction and informative action selection in a controlled physics engine before a real robot.

## Conclusion

**Discovery is a functional prerequisite for an agent that learns from self-generated interactions.** In this controlled benchmark, stochastic information-seeking is a viable mechanism, but its advantage over uniform exploration is small and conditional on the predictive model. A simple, relatively stable exploration temperature is a reasonable design choice. The larger finding is that representing multiple possible object dynamics matters more than fine-tuning curiosity in this particular task. The scientific contribution at this stage is a **transparent experimental scaffold and a set of falsifiable hypotheses**, not a validated autonomous robot architecture.

## License and citation

Code released under the MIT License (see `LICENSE`). If using these experiments, cite this repository and the specific commit hash. No formal publication or DOI is claimed.
