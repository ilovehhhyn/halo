# Submission

## Track

- **Track:** `ft-nemotron` · **Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` · **Branch:** `creativity-ot`
- **Category / Reference row (optimization tracks):** not an optimization track / none
- **Best-use tracks:** `white-circle`, `lovable` · **Team lead:** `@ilovehhhyn`

## What changed and why

How do we train a model to take more creative approaches, when creativity is hard to define even outside LLMs? Stop rewarding LLMs only for what they write; start rewarding how their weights want to move. On Nemotron 3.5 Lightning 30B this gives 8 wins, 0 losses and 1 tie against the untouched base model on 9 sealed math tasks (`p = 0.0078`), a mean score on the 6 unseen task families that is `+27%` over the base model and `+13%` over vanilla RL (`1.090` vs `0.860` and `0.965`), and a 5-0 record with 1 tie against vanilla RL on 6 real-world tasks (4 from the training pool, 2 held out; `p = 0.0625`), from `323` training examples and `6` tiny LoRA RL steps. Although we only test this on algorithmic discovery, the math is domain-general: any verifiable domain with sparse breakthroughs vs. routine rollouts (code, math, scientific or weather models) could use gradient-space OT to get more post-training lift from fewer steps.

Rather than applying an existing post-training recipe to a benchmark or stacking off-the-shelf components, this project introduces **two original contributions**: **(A) a new RL post-training paradigm**—**Policy-Gradient Optimal Transport (Grad-OT)** reward shaping, which stops rewarding LLMs only for *what they write* and starts rewarding *how their weights want to move*, turning a handful of sparse verifier wins into dense, sample-efficient post-training progress—and **(B) new verifiable data and benchmark invention** spanning custom real-world optimization tasks and zero-overlap mathematical discovery families.

Standard RL for algorithmic discovery hits a structural ceiling: scalar verifier rewards in vanilla GRPO/DAPO (Shao et al., 2024; Yu et al., 2025) score only surface outputs and treat all winning rollouts identically, giving no geometric signal separating genuine algorithmic breakthroughs from minor rewrites—and when trained on systems tasks, vanilla RL causes cross-domain forgetting on math (`1.007 → 0.941`).

1. **Verifiable creativity vs. routine attempts.** On task $x$ with deterministic verifier $V$ and starter score $b(x)$, a rollout $y$ belongs to the verified creative set $\mathcal{C}(x)$ iff it executes cleanly and beats the starter ($V(x, y) > b(x)$). Every other rollout—crash, timeout, or $V(x, y) \le b(x)$—is a **routine attempt** ($y \in \mathcal{R}(x) = \mathcal{Y} \setminus \mathcal{C}(x)$).
2. **A new training paradigm: rewarding weight-update direction via Policy-Gradient OT.** Extending LESS (Xia et al., 2024)—which uses projected gradients for offline SFT selection against a validation set—into self-supervised RL reward shaping with no LLM judge and no validation set, we represent each rollout by its completion-only, length-normalized log-likelihood gradient on the top `4` layers' projection matrices, compressed via deterministic blockwise Rademacher CountSketch (Charikar et al., 2002) onto the `512`-dimensional unit sphere $\mathbb{S}^{511}$ ($g(x, y) \in \mathbb{S}^{511}$). Exact Wasserstein-1 Optimal Transport (Peyré & Cuturi, 2019; tiled $29 \times 29$ cosine linear assignment) between routine attempts $\mathcal{R}(x)$ and verified creative rollouts $\mathcal{C}(x)$ reveals sharp geometric separation ($W_1(\mu^-, \mu^+) = 0.883$, within-vs-between cosine separation $\Delta_{\text{cos}} = 0.248$, negative length correlation `-0.156`) and finds the geometric direction $v_{\text{OT}} = \operatorname{normalize}(\bar{\mu}^+_{\text{bal}} - \bar{\mu}^-)$ separating routine weight updates from verified creative ones. In Stage-3 DAPO-GRPO, we reward **directional alignment** ($\langle g, v_{\text{OT}} \rangle$) along that transport vector: creative rollouts receive $m \cdot (r_0 + 0.25 \cdot \operatorname{clip}(\langle g, v_{\text{OT}} \rangle, -0.5, 1.0))$ with White Circle multiplier $m = 0.5 + 0.5\,s_{\text{WC}} \in [0.5, 1.0]$ and verifier reward $r_0 > 0$; routine attempts receive `0`.
3. **Verifiable data invention & extreme data efficiency (little RL, big creative lift).** To train and test genuine cross-domain algorithmic transfer rather than benchmark memorization, we invented a compact 3-stage verifiable dataset—only **`323` total training examples** across all three stages (`274` Stage-1 SFT rows + `33` Stage-2 Micro-RFT verified programs + `16` Stage-3 RL programs)—and a `9`-task sealed mathematical construction benchmark (`sealed_eval_bench_v4.py`) including `6` newly invented zero-overlap unseen problem families. Stage 3 collects `4 × 8 = 32` rollouts on `4` custom deterministic real-world systems/science tasks (`3` creative, `29` routine, all `32` scored live against `5` White Circle quality policies $s_{\text{WC}} \in [0, 1]$ on Modal H100s); DAPO dynamic sampling drops the `2` zero-variance tasks, leaving `2` groups (`16` programs, `3` creative) trained for just **`6` tiny LoRA RL optimizer steps** (`batch_size=1 × grad_accum=8`, `8` programs/step, `lora_r=16`, `lr=2.5e-5`, `3` epochs). Eliciting a `+7.4` pt unseen-validity lift over SFT (and `+21.3` pts over base) within `6` steps and `323` total examples demonstrates high data efficiency from shaping updates in gradient space.

In short, $\mathcal{C}(x)$ defines verifiable creativity, and Grad-OT rewards *how the model's weights want to move* along $v_{\text{OT}}$—achieving strong cross-domain elicitation with minimal RL compute and data. All new code lives in `competition/creativity_OT` (Halo unchanged). Interactive Lovable writeup: https://gradient-compass-lab.lovable.app/.

## Result

**Headline (9 sealed math construction tasks—3 legacy + 6 zero-overlap unseen families—no self-repair):** Mean normalized gain (`0` = starter, `1` = reference) across seeds `11, 23, 37` (`K=6`, best kept, max `2560` new tokens, seed-11 step 1 greedy, rest `T=0.75`). All three Stage-3 runs initialize from the same Stage-2 Micro-RFT checkpoint and run the exact same `6` optimizer steps:

| Checkpoint | 6-Unseen Valid | Mean Gain | W-L-T vs. Base ($p$) | 95% CI $\Delta$ (6 Unseen) |
| :--- | :---: | :---: | :---: | :---: |
| `nem-untouched` (Base) | 42.6% | 0.806 | — | — |
| `nem-stage1-sft` (Stage 1) | 56.5% | 1.007 | 8-0-1 (`0.0078`) | `+0.197 [+0.048, +0.408]` |
| `v5-rw-no-ot-merged` (Stage 3, Vanilla RL) | 57.4% | 0.941 | 7-2-0 (`0.1797`) | `+0.105 [-0.039, +0.272]` |
| `v5-rw-emb-ot-merged` (Stage 3, Text-Emb OT) | 59.3% | 0.917 | 5-4-0 (`1.0000`) | `+0.127 [-0.214, +0.477]` |
| **`v5-rw-grad-ot-merged` (Stage 3, Ours)** | **63.9%** | **1.023** | **8-0-1 (`0.0078`)** | **`+0.229 [+0.054, +0.410]`** |

Across only `323` total training examples (`6` Stage-3 RL steps), Grad-OT lifts the untouched base (`0.8063821921269394 → 1.0226930234611082`) by `+0.216` all-9 mean gain, `+0.229` on the `6` unseen math families, and `+21.3` pts in unseen validity (`42.6% → 63.9%`). Crucially, whereas `6` steps of Stage-3 vanilla RL on systems tasks regress below Stage-1 SFT (`1.007 → 0.941`, unseen CI crossing zero; text-embedding OT control similarly drops to `0.917`, $W_1 = 0.109$ vs. `0.883`), **Grad-OT is the only RL method that eliminates cross-domain forgetting and beats both vanilla RL (`+0.082`) and Stage-1 SFT (`+0.016`, `+7.4` pts unseen validity)**.

| Task (Base / Grad-OT) | Score | Task (Base / Grad-OT) | Score | Task (Base / Grad-OT) | Score |
| :--- | :---: | :--- | :---: | :--- | :---: |
| `erdos_min_overlap` | 1.0847 / **1.3118** | `kissing_4d_16` | 0.3333 / **0.8813** | `sidon_set_200` | 0.6667 / **1.0000** |
| `hadamard_det_10` | 0.6275 / **0.8327** | `labs_merit_factor_25` | 1.6461 / **2.1615** | `tammes_sphere_14` | 0.3149 / **0.4113** |
| `heilbronn_triangle_11` | 0.3459 / **0.3554** | `ramsey_r44_avoid_17` | 1.2564 / 1.2564 | `tsp_tour_30` | 0.9820 / **0.9940** |

**Secondary OOD (5-seed real-world suite, seeds `11, 23, 37, 53, 71`):** Against matched Stage-3 vanilla RL (no-OT), Grad-OT wins **5–0** (`p = 0.0625`, with and without repair) and clears the `0.48` ref on held-out `eval_llm_sql_reorder` on **4/5 seeds** (`0.500` mean; `3/5` no repair) vs. `1/5` for base (`0.287`), vanilla RL (`0.337`), and text-embedding OT (`0.296`).

## How to reproduce

```bash
# Eval (1x 80 GB H100, ~112 min; pass any HF repo ID or local path for base/controls):
bash competition/creativity_OT/ot_agent/run_sealed_eval.sh hhhyn/nemotron-3.5-lightning-30b-a3b-grad-ot
# Stage-3 training: halo launch grpo/offline competition/creativity_OT/ot_agent/recipes/v5-rw-r1-grad-ot-kl015-lr25e6.yaml -n 1
```

## What it builds on

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`; **Halo 1.3.0**; `cxcscmu/Auto-Research-Recipes` (Apache-2.0) and `PrentisAI/AutoResearchEval` (CC BY 4.0); **ADRS**, **CodePDE**, **LLM-SRBench**; SciPy `linear_sum_assignment`; Shao et al. (2024), Yu et al. (2025), Xia et al. (2024), Peyré & Cuturi (2019), Charikar et al. (2002).

## Limits

- **Next steps — small Stage-3 budget & telescoping vector:** Stage 3 trained for 6 steps on 2 groups (16 programs, 3 creative), and $v_{\text{OT}}$ telescopes to a centroid difference; scaling with the Kantorovich dual potential $\phi^*$ is next work.

## Acknowledgment

- Rules read and accepted by: `@ilovehhhyn`, 2026-12-03
