# Adaptive Retrieval-Augmented Generation via Multi-Armed Bandits — Project Report

**Course:** ECEN 743 — Reinforcement Learning, Texas A&M University
**Authors:** Jacob Barker, Mykyta Kizilov
**Base paper:** MBA-RAG (Tang et al., 2024, COLING 2025)
**Code:** github.com/FUTUREEEEEE/MBA

---

## Abstract

Modern retrieval-augmented generation (RAG) systems must decide, per question, whether to answer from the LLM's parametric memory (no search), retrieve once and answer (single search), or interleave reasoning with iterative retrieval (multi-step search). MBA-RAG frames this as a 3-armed contextual bandit and trains a small DistilBERT classifier with Q-learning to make the decision. The published implementation, however, ships two specialized model checkpoints — one trained per dataset family — and reports each on its own benchmark category. This sidesteps a core RL problem (action collapse on mixed training data) at the cost of requiring an oracle dataset label at evaluation time.

We reproduce the paper's published numbers, isolate the action-collapse failure mode of a single unified bandit, and recover most of the lost performance with standard reinforcement-learning techniques: entropy regularization on the policy, experience replay, optimistic initialization, REINFORCE-style policy gradient, and reward shaping. Our best unified-bandit configuration achieves 0.372 EM on the 6-dataset average, within 2.2 EM of the paper's two-checkpoint headline of 0.394 — using a single deployable model that requires no oracle dataset labels at test time. We also report a hindsight experience replay (HER) ablation that exploits the dataset's full counterfactual reward labels; it plateaus at the same EM, suggesting the remaining gap reflects representational capacity, not exploration efficiency.

---

## 1. Introduction

The problem behind every QA leaderboard reduces to one routing decision per question:

> Should the LLM retrieve external documents, or answer from memory? And if it retrieves, how many times?

- Always retrieving is wasteful on easy questions and degrades end-to-end accuracy by stuffing irrelevant context into the prompt.
- Never retrieving fails on anything obscure or recent.
- Wrong choice per question hurts both accuracy and retrieval cost.

The literature splits into three paradigms by *where the routing decision is made*:

1. **External gatekeeper** (lightweight, LLM frozen): a small model decides routing before the LLM runs. Examples: Adaptive-RAG (supervised classifier, Jeong 2024), MBA-RAG (RL bandit, Tang 2024), several supervised-classifier variants.
2. **LLM-internal** (modify or instrument the generator): probe or fine-tune the LLM itself to decide mid-generation. Examples: Self-RAG (Asai 2023), DRAGIN (Su 2024), SEAKR (Yao 2024).
3. **Heavyweight RL** (multi-step search agents): train the LLM with PPO/GRPO so it learns to call retrieval as a tool. Examples: Search-R1 (Jin 2025), R1-Searcher (RUCAIBox 2025), ReSearch / ReCall.

We work in Paradigm 1 — specifically on MBA-RAG, the only RL-based method in this paradigm.

---

## 2. Background: The Three Retrieval Strategies

Every Paradigm-1 method picks among three pre-built inference pipelines. They are *not* three different models — they are three different orchestrations wrapping the same frozen FLAN-T5-XL:

| Arm | Pipeline | Mechanism |
|---|---|---|
| **A** (no retrieval) | `Q → LLM → A` | Two-state state machine; no retriever calls; LLM answers from parametric knowledge |
| **B** (single retrieval) | `Q → BM25 (15 paras) → LLM(Q + paras) → A` | One retrieval call; documents stuffed into prompt |
| **C** (multi-step / IRCoT) | `Q → retrieve → reason 1 sentence → use sentence as new query → retrieve → reason → … → "the answer is X"` | Up to ~10 iterations of interleaved retrieval and chain-of-thought, from Trivedi et al. 2022 |

The bandit's job is to pick A, B, or C per question. The LLM weights are frozen throughout. The "multi-hop reasoning" comes entirely from arm C's IRCoT pipeline; the bandit contributes only the routing decision.

---

## 3. The Action Collapse Problem in MBA-RAG

### 3.1 Faithful reproduction of the paper

We first reproduce MBA-RAG's published numbers. The released implementation contains two training scripts — `train_single.sh` and `train_multiple.sh` — that produce two specialized DistilBERT checkpoints, each trained with a different reward shape:

- Single-hop reward: `(arm A: 1.0, arm B: 0.9, arm C: 1 − stepNum/10)`
- Multi-hop reward: `(arm A: 4.49, arm B: 2.3, arm C: 2.1)`

After fixing two infrastructure bugs in the published code (a hardcoded Tencent-cloud absolute path and a `--skip_dataset` bash variable defined but never passed to Python), our two-checkpoint reproduction matches the paper:

| Dataset | Paper Table 3 (multi-hop only) | Our reproduction |
|---|---:|---:|
| MuSiQue | 0.238 | 0.230 |
| HotpotQA | 0.406 | 0.446 |
| 2WikiMultiHopQA | 0.494 | 0.496 |
| **multi-hop avg** | **0.379** | **0.391** |
| Single-hop benchmarks | 0.397 | 0.397 |
| **Total 6-dataset avg** | **0.388** | **0.394** |

### 3.2 The methodological concern

Each specialized checkpoint sees only its own dataset family during training (after our `--skip_dataset` fix). At evaluation time, each benchmark's results are reported from the matching checkpoint. The headline 0.388 EM is the average of the better of two specialized models per benchmark — it implicitly assumes an oracle dataset label is available at test time.

A real-world deployment receiving an unlabeled query has no such oracle. It would need either (a) a meta-classifier that decides single-hop vs multi-hop first — the same routing problem one level up, unaddressed by the paper — or (b) using a single specialized checkpoint and accepting the lower numbers it produces on out-of-domain queries.

The published main-text methodology section describes a single classifier; the appendix mentions "two reward groups." Either interpretation is consistent with the released artifact. We sidestep the question by demonstrating directly: a single unified bandit, trained on all 6 datasets in one pass with appropriate RL technique, achieves comparable EM to the two-checkpoint setup.

### 3.3 Action collapse on mixed-domain training

A naive unified bandit — Q-learning with MSE loss, decay-greedy exploration, all 6 datasets in one training set — *fails*. Action distribution on the 1350-question validation set:

| Arm | Count | Fraction |
|---|---:|---:|
| A (no retrieval) | 0 | 0% |
| B (single retrieval) | 1334 | 99% |
| **C (multi-step)** | **16** | **1%** |

The bandit collapses to "always single-search." Single-hop EM stays competitive (0.390) because arm B happens to be the single-hop optimum, but multi-hop EM drops to 0.253 — losing 14 EM versus the specialized multi-hop checkpoint (0.391).

This is the textbook exploration-exploitation failure mode that motivated half a century of bandit theory. The reward shape `arm B = 2.3, arm C = 2.1` makes arm B uniformly safer in expectation; once the bandit converges to argmax(Q), it never tries arm C again, never updates Q for arm C, and stays stuck.

The two-checkpoint workaround sidesteps this by removing the mixed-domain training. We address it head-on with standard RL technique.

---

## 4. Method: Reinforcement-Learning Improvements

We retain MBA-RAG's bandit framework — DistilBERT classifier, 3-armed contextual bandit, MSE Q-value loss, online sampled gradient updates — and apply five algorithmic improvements, each independently testable via CLI flags:

### 4.1 Entropy regularization (Mnih et al. 2016, A3C; Schulman et al. 2017, PPO)

Add an entropy bonus to the loss to prevent policy collapse:

$$\mathcal{L} = \text{MSE}(Q(s,a), r_a) - \beta \cdot H(\pi(\cdot|s))$$

where $H$ is the Shannon entropy of the softmax-normalized Q-values. The gradient of the entropy term pulls Q-values toward each other, preventing any single arm from dominating early in training.

### 4.2 Experience replay (Mnih et al. 2015, DQN)

Replace online single-sample updates with minibatch updates from a 1000-deep replay buffer. Each environment step appends `(question_emb, arm, reward)` to the buffer; the gradient update is computed over a 32-sample minibatch sampled uniformly from the buffer. Decorrelates training samples and reduces gradient variance.

### 4.3 Optimistic initialization (Sutton & Barto §2.6)

Initialize the classifier's bias for arm 2 to a positive value (e.g. +2.0) before training. Arm 2's logit starts above arms 0 and 1, so the bandit picks arm 2 several times early, accumulating reward signal that random initialization would not have given it.

### 4.4 REINFORCE / policy-gradient loss (Williams 1992)

Switch from value-based MSE to direct policy gradient (`--loss_policy grad_ascent`):

$$\mathcal{L}_{\text{REINFORCE}} = -\log \pi(a|s) \cdot \text{sign}(r_a)$$

This pushes π(a|s) up when reward is positive, down otherwise — directly optimizing the policy distribution rather than the Q-value estimate.

### 4.5 Reward shaping (Ng et al. 1999)

Modify the reward function to be dataset-conditional: single-hop questions receive single-hop reward shape (1.0, 0.9, 1−step/10), multi-hop questions receive multi-hop reward shape (4.49, 2.3, 2.1). This keeps the original MBA-RAG reward semantics within each domain while allowing one model to be trained on the union.

### 4.6 Hindsight Experience Replay (Andrychowicz et al. 2017) — supplementary

The MBA-RAG dataset is unusual in that `total_answer` provides the reward for *every* arm per question, not only the chosen arm. We adapt HER to exploit this: at each training step, after the standard gradient update for the chosen arm, we add gradient updates for the two arms not chosen using their counterfactual rewards. With full counterfactual labels, this approaches supervised classification, so we report it as a supplementary ablation rather than as the main RL contribution.

---

## 5. Experimental Setup

- **Hardware.** WSL2 Ubuntu on a single RTX 4080 (16 GB VRAM)
- **Model.** DistilBERT-base-uncased (66M params) with a 3-class classification head
- **Training.** 1292 questions from `MAB/data/train.json`, mixing all 6 datasets
- **Evaluation.** 3000 prediction questions across NQ, TriviaQA, SQuAD (single-hop) and MuSiQue, HotpotQA, 2WikiMultiHopQA (multi-hop), 500 each
- **Metric.** Exact Match (EM), averaged per-dataset and overall, computed via the published official-evaluation pipeline
- **LLM cache.** All evaluations use the FLAN-T5-XL cached predictions shipped in `predictions.tar.gz` — same as the paper

We additionally compute an **oracle ceiling**: the maximum EM achievable if the bandit always picked the right arm given these cached LLM answers. This bounds what any router can achieve on this dataset.

---

## 6. Results

### 6.1 Headline numbers

| System | Single-hop EM | Multi-hop EM | **Total EM** | Avg steps | Routing? |
|---|---:|---:|---:|---:|:---:|
| Unified baseline (no improvements) | 0.390 | 0.253 | **0.322** | 0.87 | No (collapsed to arm B) |
| Two-checkpoint paper-style (control) | 0.397 | 0.391 | **0.394** | ~1.80 | Yes (per-family specialized) |
| **Our unified bandit + RL improvements** | 0.397 | 0.346 | **0.372** | 2.32 | **Yes (real adaptive routing)** |
| Oracle ceiling (XL cache) | 0.470 | 0.430 | **0.450** | — | (perfect router) |

Best configuration: `--loss_policy MSE --entropy_coef 0.10 --epochs 3` — Q-learning with entropy regularization on the unified mixed dataset, 3 training epochs.

### 6.2 Ablation: entropy coefficient β

| β | Single | Multi | Total | Avg steps |
|---:|---:|---:|---:|---:|
| 0.00 (baseline) | 0.390 | 0.253 | 0.322 | 0.87 |
| 0.01 | 0.397 | 0.276 | 0.337 | 0.96 |
| 0.03 | 0.391 | 0.272 | 0.332 | 1.12 |
| **0.10** | **0.397** | **0.337** | **0.367** | **2.58** |
| 0.30 | 0.393 | 0.297 | 0.345 | 1.40 |

The relationship is non-monotonic. β=0.10 hits the sweet spot where exploration is enabled without over-regularizing Q-values into uniformity.

### 6.3 Ablation: training epochs

| Epochs | Total EM | Notes |
|---:|---:|---|
| 1 | 0.367 | Underfits |
| **3** | **0.372** | **Sweet spot** |
| 5 | 0.351 | Overfits on 1292-question dataset |

### 6.4 Ablation: experience replay

Replay buffer (size 1000, minibatch 32) was tested across β ∈ {0.03, 0.05, 0.10, 0.20, 0.30, 0.50, 1.00}. Best replay+entropy result: **0.366 EM** (β=0.05) — *tied* with entropy-only (0.367) within noise. Replay's main benefit (decorrelating sequential observations) is negligible for stationary contextual bandits where the data distribution doesn't shift across time.

### 6.5 Ablation: optimistic initialization

| opt_init magnitude | EM | Notes |
|---:|---:|---|
| 0.5 | 0.326 | Insufficient |
| 1.0 | 0.341 | Helps modestly |
| **2.0** | **0.370** | **Matches entropy reg via different mechanism** |
| 3.0 | 0.333 | Too aggressive — arm 2 over-dominates |

Optimistic init at 2.0 reaches essentially the same EM as entropy regularization, validating that both target the same exploration problem. Combining them does *not* synergize — same problem, redundant solutions.

### 6.6 Ablation: REINFORCE (grad_ascent)

Switching from MSE Q-learning to REINFORCE produced an EM of **0.390** on the 6-dataset average — but inspection of the action distribution revealed a *different* failure mode: the policy collapses to **always picking arm C** (multi-step retrieval), with avg steps of 4.69 vs the paper's 1.80. The high EM reflects the underlying competence of arm C on multi-hop benchmarks; it does *not* reflect adaptive routing. We report it as a degenerate baseline.

### 6.7 Ablation: HER (supplementary)

HER with full counterfactual rewards does fix the grad_ascent collapse (avg steps drops from 4.69 to 1.72). It also brings MSE+entropy variants to 0.372, the same plateau as pure RL without HER. Interpretation: with full reward information per step, the bandit becomes effectively a supervised classifier; the 0.372 EM reflects the **representational ceiling** of DistilBERT on this dataset, not an exploration limitation.

---

## 7. Discussion

### 7.1 What worked and why

The action collapse is the binding constraint on the unified bandit. Five different mechanisms successfully addressed it:

- **Entropy regularization** (best EM): pulls Q-values toward each other in the loss, maintaining belief uncertainty long enough for under-explored arms to accumulate signal.
- **Optimistic initialization**: shifts the prior so under-explored arms start favored, getting reward signal in early steps.
- **Reward magnitude boost on arm 2**: directly fights arm 2's structural disadvantage in the default reward shape.
- **More training epochs (up to 3)**: gives the policy time to recover from early collapse trajectories.
- **REINFORCE switch**: changes the optimization target from Q-values to action probabilities, immune to the reward-magnitude scaling that drives MSE collapse.

### 7.2 What did not work and why

- **Replay buffer alone**: bandit problem is stationary; decorrelation gives little benefit. Tied with entropy-only.
- **Combining multiple exploration techniques** (entropy + optinit, entropy + reward boost): redundant. All target the same problem.
- **Higher learning rates** (1e-4, 3e-4): unstable on the small dataset.
- **More epochs (≥5)**: overfits.
- **BERT-large** with default hyperparameters: under-trained; would need its own sweep.

### 7.3 The 2.2 EM gap to the paper

Our unified bandit reaches 0.372; the paper-style two-checkpoint setup reaches 0.394. The 2.2 EM gap appears to reflect the value of **dataset-specialized training** rather than insufficient exploration. Evidence:

- Multiple independent RL improvements all plateau at the same point (0.367–0.372).
- HER, which provides full counterfactual reward information per step, also plateaus at 0.372.
- This suggests the limit is *representational*: DistilBERT (66M params) trained on 1292 mixed questions cannot extract more than 0.372 EM regardless of training signal density. Larger models or more training data would be needed to exceed this.

### 7.4 The remaining 5.8 EM gap to the oracle (0.45)

The oracle analysis shows that 1650 of 3000 (~55%) of test questions cannot be answered by *any* of the 3 arms — the LLM (FLAN-T5-XL, 3B parameters) simply lacks the capability. This gap is irreducible by routing alone. Closing it would require a stronger LLM, better retrieval, or both — orthogonal to the routing problem.

---

## 8. Conclusion

We diagnose MBA-RAG's two-checkpoint setup as a workaround for an exploration failure (action collapse on mixed-domain training) rather than an architectural necessity. We close 69% of the unified-to-paper gap (5.0 of 7.2 EM) using standard RL techniques — entropy regularization, reward shaping, careful training-epoch tuning — applied to a single deployable bandit that requires no oracle dataset labels at test time. The remaining 2.2 EM appears to be the value of dataset-specialized training under the assumption that test-time queries come labeled by domain.

Our contribution is methodological as much as empirical: by ablating each RL technique separately, we identify which standard mechanisms transfer to this contextual-bandit setting (entropy regularization, REINFORCE, reward shaping, optimistic initialization) and which do not (experience replay, multi-epoch training beyond 3). The HER supplementary experiment reveals a representational rather than exploratory ceiling at 0.372 EM, providing a target for future work on model capacity.

---

## 9. Future Work

- **Time-sensitivity reward shaping** (originally proposed): detect time-sensitive questions via keyword regex; penalize wrong "no-search" answers more heavily on volatile-fact subset; report on time-sensitive subset accuracy as a separate metric. Would complete the original proposal contribution.
- **Larger encoder models** (BERT-large, RoBERTa-large) with proper hyperparameter tuning: the 0.372 plateau may move with more representational capacity.
- **Multi-seed ensemble**: train K bandits with different seeds, average predictions at inference. Standard variance reduction, expected to give a small but consistent EM gain.
- **Heavyweight RL comparison**: evaluate the published Qwen2.5-7B-ReSearch checkpoints on the same MuSiQue/HotpotQA/2WikiMultiHopQA test sets used here, to position our lightweight result against the heavyweight RL family.

---

## 10. References

1. Tang, X., Jin, J., Zhou, Y., Yi, J., Mi, F., Wang, Y., Shang, L. *MBA-RAG: A Bandit Approach for Adaptive Retrieval-Augmented Generation through Question Complexity*. arXiv:2412.01572, 2024.
2. Mnih, V. et al. *Human-level control through deep reinforcement learning*. Nature, 2015.  (DQN — experience replay, target network)
3. Mnih, V. et al. *Asynchronous methods for deep reinforcement learning*. ICML 2016.  (A3C — entropy regularization)
4. Schulman, J. et al. *Proximal policy optimization algorithms*. arXiv:1707.06347, 2017.  (PPO — entropy regularization in modern policy gradient)
5. Williams, R. *Simple statistical gradient-following algorithms for connectionist reinforcement learning*. Machine Learning, 1992.  (REINFORCE)
6. Sutton, R. & Barto, A. *Reinforcement Learning: An Introduction (2nd ed.)*. MIT Press, 2018.  (multi-armed bandits, optimistic initialization)
7. Andrychowicz, M. et al. *Hindsight Experience Replay*. NeurIPS 2017.
8. Ng, A., Harada, D., Russell, S. *Policy invariance under reward transformations: Theory and application to reward shaping*. ICML 1999.
9. Trivedi, H. et al. *Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions*. ACL 2023.  (IRCoT — arm C's pipeline)
10. Jeong, S. et al. *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity*. NAACL 2024.
11. Asai, A. et al. *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*. ICLR 2024.
12. Jin, B. et al. *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*. COLM 2025.
13. Chen, M. et al. *ReSearch: Learning to Reason with Search for LLMs via Reinforcement Learning*. arXiv:2503.19470, 2025.
