# Moon-Tune: Methodology

*Agentic hyperparameter optimisation that reads the training dynamics of the base learner.*

This document describes the method, the agents, the data, the experimental design and the validity controls
of Moon-Tune, in enough detail to write the methods section of a paper and to reproduce the study. Code paths
are given in `this style` (relative to `moon-tune/`). Decisions and their history are logged in
`SHARED_CONTEXT.md` (decisions M1 to M18). Status: the infrastructure is built and tested; the comparison runs
(Arms A, C, D) have not run yet, so this document contains no results.

![Moon-Tune methodology](figures/methodology.png)

*Figure 1. One trial of Moon-Tune. Every trial's result and raw training dynamics go into a live dataset. The
Analyst agent studies that dataset with tools and its own code and maintains written findings; the
Strategist agent reads the findings, checks the evidence, and decides whether CMA-ES's candidate or its own
config is trained next. CMA-ES learns from every result. The figure is drawn by
`docs/figures/make_methodology_figure.py` (PNG, PDF and SVG).*

---

## 1. Research question and hypothesis

**Hypothesis.** An LLM cannot reliably choose good hyperparameters from final scores alone. To decide well it
must understand how the base learner *trains*: whether it is learning, where learning stalls, which layers
are unstable, whether capacity is wasted. Black-box HPO methods (random search, Bayesian optimisation,
CMA-ES) and recent LLM-based HPO methods see one number per trial: the final validation score. Everything
that happened during training is discarded.

**Research question.** Does giving LLM agents access to the *training dynamics* of every earlier trial, and
the freedom to analyse them themselves, improve hyperparameter optimisation under a fixed compute budget,
compared with CMA-ES alone and with an LLM that is consulted on a fixed schedule?

**Sub-questions.**
1. Do early training dynamics carry information about a trial's final score beyond its configuration?
   (Offline feasibility check, section 8.)
2. Can an LLM read that information? (Same check, LLM arm.)
3. Does an agent that *decides when to intervene* (Arm D) do better than an agent forced to intervene on a
   fixed schedule (Arm C) and than CMA-ES alone (Arm A)?

**Direction 1 (this study): prompt engineering / agents, no training of the LLM.** Direction 2 (later):
fine-tune an LLM on the recorded dynamics (section 12).

---

## 2. Starting point: the base work and its limitation

The project builds on a reproduction of Ferreira et al., which benchmarks HPO methods on Karpathy's
*autoresearch* NanoChat task (folder `../autoresearch-automl/`). Its best method, **Centaur**, combines CMA-ES
with an LLM: on a fixed 30 % of the trials the LLM proposes the config, otherwise CMA-ES does. Two limits
motivate Moon-Tune:

* **What the LLM sees.** Centaur's LLM sees configs and final scores (and CMA-ES's state), never how a trial
  trained.
* **When the LLM acts.** The 30 % share is a fixed design constant. Nothing in the data decides it.

Moon-Tune changes both: the agents see the full training dynamics, and in Arm D the agent itself decides on
every trial whether to intervene.

---

## 3. Why an agentic system, and not a richer prompt

A natural alternative is to put the dynamics into the prompt: summarise each trial's curves as text and ask
the LLM for the next config. We do not do this, for four reasons.

1. **Volume.** One 300 s trial with the default config (measured on the RTX 5090: 292 steps) produces ~300
   step rows, ~30 snapshots of ~60 weight tensors, ~7 probe evaluations per layer and 5 checkpoints (more for
   smaller models, fewer for larger). After 50 trials that is far beyond any context window. A summary has to
   be chosen by someone.
2. **Who chooses the summary is the research question.** If we pick the features (say, "loss at 25 %" and
   "update/weight ratio"), we inject our own hypotheses about what matters, and the LLM can at best confirm
   them. We want the system to *find* what matters for this model, in this run.
3. **Pattern finding needs computation, not reading.** LLMs are poor at spotting patterns in long numeric
   tables, but good at deciding what to compute. Giving them a query tool and a Python sandbox turns
   "read 50 curves" into "compute the correlation between early slope and final score across 50 trials",
   which they can do reliably.
4. **Knowledge must accumulate.** A prompt is rebuilt from scratch every trial. A researcher keeps a lab book:
   what was confirmed, what was refuted, what to try next. The agents keep exactly that, as files they write
   and rewrite.

So each agent is given an **environment** rather than a prompt: a live dataset, a set of tools, a sandbox
for its own code, and persistent notes. Within a bounded budget of tool calls it decides what to look at,
what to compute, and what to write down. This makes it an agent in the usual sense (perceive via tools,
reason, act, persist memory), and it makes the analysis *independent research* by the system rather than
our own analysis handed to it.

**What is fixed and what is free.**

| Fixed by us | Decided by the agents |
|---|---|
| The task, the search space, the budget | Which trials, signals and layers to examine |
| What is *recorded* (section 5) | Which statistics to compute, which hypotheses to test |
| The tools' interfaces and the sandbox limits | What to write into the findings and the scratchpad, and when to delete it |
| The arm's schedule (C) or the decision turn (D) | Which config to propose, and (in D) whether to propose at all |

---

## 4. The base learner and the HPO task

* **Model:** NanoChat, a GPT-style language model trained from scratch on web text (Karpathy's
  *autoresearch*, `nanochat/train.py`). Default: depth 8, ~50 M parameters, vocabulary 8,192.
* **Training budget per trial:** exactly 300 s of GPU training time. Startup, `torch.compile`, recording and
  evaluation do not count. Because time is fixed, every choice trades model size against the number of
  optimizer steps.
* **Optimizers:** Muon for the transformer matrices, AdamW for embeddings, unembedding and scalars. LR schedule:
  linear warmup, constant, linear warmdown to a final fraction.
* **Score:** `val_bpb`, validation bits per byte on held-out text. Lower is better.
* **Search space** (14 hyperparameters; extracted automatically from `train.py` by
  `moon_tune/core/search_space.py`, identical to the base work):

| Hyperparameter | Range | Scale |
|---|---|---|
| DEPTH | 4 - 24 | integer |
| ASPECT_RATIO | 32 - 128 | integer |
| HEAD_DIM | 64 - 256 | power of two |
| WINDOW_PATTERN | SSSL, SSLL, SLSL, LLLL, SSSS, LSSL | categorical |
| TOTAL_BATCH_SIZE | 65,536 - 2,097,152 tokens | power of two |
| DEVICE_BATCH_SIZE | 8 - 64 | power of two (memory/speed only) |
| EMBEDDING_LR | 0.01 - 2.0 | log |
| UNEMBEDDING_LR | 0.0005 - 0.05 | log |
| MATRIX_LR | 0.005 - 0.2 | log |
| SCALAR_LR | 0.05 - 2.0 | log |
| WEIGHT_DECAY | 0 - 0.5 | linear |
| WARMUP_RATIO | 0 - 0.3 | linear |
| WARMDOWN_RATIO | 0.1 - 0.8 | linear |
| FINAL_LR_FRAC | 0 - 0.2 | linear |

* **Baseline trial:** trial 0 of every arm is Karpathy's default config.

---

## 5. Recording the training dynamics

Compute is expensive and a trial cannot be repeated cheaply, so **everything plausibly useful is recorded in
one go**, and selection happens later. The recorder (`nanochat/dynrec.py`) is switched on for **every trial of
every arm**, so all arms use the identical training script and pay the identical recording cost.

**Non-interference.** The recorder only reads the model. It never changes weights, gradients, data order or
random state. Nothing runs inside the timed part of a step except a weight snapshot needed for update norms,
which `train.py` measures and subtracts. Recording therefore costs wall-clock time but **no training-budget
time**.

**Four levels of detail:**

| Level | Frequency | Content |
|---|---|---|
| Steps | every optimizer step | training loss and its moving average, LR multiplier, Muon momentum, weight decay, step time, tokens/s, global gradient norm, gradient norm per parameter group |
| Tensors | every 10 steps, per weight tensor (q, k, v, o, fc, proj, embeddings, lm_head, scalars) | weight RMS / max / mean, gradient RMS / max, update RMS, **update-to-weight ratio**, cosine(gradient, optimizer momentum) |
| Probes | every 50 steps + at init and end, on a **fixed validation batch identical in every trial** | probe loss, prediction entropy, logit size, top-1 accuracy; per layer: residual-stream RMS, attention and MLP output RMS, zero and dead MLP units, attention entropy (mean, sharpest head, most diffuse head) |
| Checkpoints | at 0, 25, 50, 75, 100 % of the budget | full model weights (bf16), so any other quantity (spectra, activations, ...) can be recomputed later from the weights and the fixed probe batch |

**Derived per-trial features (30)** are computed after each trial (`moon_tune/dynamics/features.py`, defined in
`moon_tune/dynamics/schema.py`): training loss at 10/25/50/75/100 % of the budget, early and late slope, loss
spikes and noise, gradient-norm median/max/spikes, update-to-weight ratios (early/late, max, first/last block,
lm_head, embedding), gradient-momentum agreement, weight growth, probe loss at mid/end and its gap to training
loss, top-1 accuracy, dead-unit fractions, attention entropy, residual-stream growth. These are conveniences:
the agents can always go back to the raw tables.

**Live dataset** (`moon_tune/dynamics/store.py`). After each trial the raw files are converted to Parquet and
appended: a `trials` table (one row per trial: source, status, `val_bpb`, every hyperparameter, every feature)
and per-trial `steps`, `tensors` and `probes` tables. At trial *n* the agents see trials 0 ... n-1 of their own
run. Failed trials (out-of-memory, divergence) stay in the dataset with their partial dynamics: they are
information too.

---

## 6. The agents

Two LLM agents with separate roles. Separating *analysis* from *decision* keeps the decision grounded in
written evidence and makes each role auditable.

### 6.1 Analyst

* **When:** after every trial, from the end of the warm-up on.
* **Job** (system prompt in `moon_tune/agents/prompts.py`):
  1. study the newest trial(s) and compare them with all earlier ones;
  2. test the existing findings and hypotheses against the new data: confirm, refine or remove;
  3. look for new patterns linking hyperparameters -> dynamics -> `val_bpb`;
  4. rewrite `findings.md` and `scratchpad.md`;
  5. end with `finish_analysis`: a summary of at most 120 words for the Strategist.
* **It does not choose configs.**
* **Budget:** at most 14 tool calls per session. At the limit it is forced to finish.

### 6.2 Strategist

* **When:** on decision turns (Arm C: every 3rd trial after warm-up; Arm D: every trial after warm-up).
* **Input:** a brief rebuilt from the live data (recent trials, best so far, budget left), the Analyst's
  summary, both notes files, and **CMA-ES's candidate for this trial**.
* **Job:** check whatever it is unsure about with the same tools, then call `submit` once:
  * Arm D: `decision = "cma"` (train CMA-ES's candidate) or `decision = "llm"` with its own `config`;
  * Arm C: must give its own config;
  * always with a `reason` citing evidence and an `expected` outcome (both logged, so the agent's
    predictions can be checked later against what happened).
* **Budget:** at most 10 tool calls.
* **Config repair** (`finalize_config` in `moon_tune/agents/roles.py`): missing hyperparameters are filled from
  CMA-ES's candidate, values are clipped to the search space, powers of two are snapped. Every adjustment is
  logged next to the requested config.

### 6.3 Shared memory: the notes

Two Markdown files per run, written by the agents (`moon_tune/agents/notes.py`):

* `findings.md`: confirmed patterns, each with its evidence (which trials, how large, how robust);
* `scratchpad.md`: hypotheses, open questions, concrete suggestions what to try or avoid next.

Agents append or rewrite them (`write_notes`, mode append or replace) and are told to keep them short. A copy
of both files is kept after every trial (`notes/history/`), so the evolution of the system's beliefs can be
analysed: when a finding first appeared, when it was dropped, whether it was right.

The complete prompts as the agents receive them (system prompts, an example brief of each agent, and the tool
definitions) are in `docs/AGENT_PROMPTS.md`, rendered from the code by `docs/render_agent_prompts.py`.

### 6.4 Tools

Eleven tools are shared by both agents (`moon_tune/agents/tools.py`). They return plain text tables, each result
capped at 7,000 characters.

| Tool | What it gives |
|---|---|
| `get_run_overview` | trials so far, failures, best score, budget used, available columns |
| `query_trials` | rows of the trials table, with a pandas filter, chosen columns, sorting |
| `get_trial_dynamics` | the raw steps / tensors / probes of one trial, downsampled, filterable by tensor kind or layer |
| `compare_trials` | one signal across several trials on a common progress axis |
| `correlate` | rank correlations of hyperparameters and features with `val_bpb` (or another target) |
| `detect_anomalies` | flags for one trial: spikes, divergence, dead units, unusual ratios |
| `surrogate` | a gradient-boosting model of `val_bpb` from the configs (cross-validated error; predictions for given configs) |
| `get_cma_state` | CMA-ES's mean (as a config), step size, per-dimension spread, correlations |
| `read_notes` / `write_notes` | the two notes files |
| `run_python` | arbitrary Python on the live dataset, sandboxed (section 6.5) |

### 6.5 The code sandbox (`run_python`)

The agents write their own analyses: pandas aggregations, curve fits, comparisons across many trials, anything
the fixed tools cannot do. The code runs in a separate process (`moon_tune/agents/sandbox.py`) with:

* ready-made variables: `trials`, `all_trials`, and loaders `steps(ids)`, `tensors(ids)`, `probes(ids)`;
  numpy, pandas, scipy, scikit-learn available;
* isolation (bubblewrap on Linux): read-only file system, no network, own temporary folder;
* limits: 60 s wall clock, 6 GB memory, CPU time, file size, output capped at 8,000 characters;
* on an error the traceback is returned and the agent can fix its code within its call budget.

Every piece of code and its output is logged. The agent decides *what* to compute, but every computation can
be re-run exactly.

### 6.6 LLM and decoding

All agent arms use the same model, fixed for the whole study: **Qwen3.8-27B, FP8 weights** (`Qwen/Qwen3.8-27B-FP8`),
served locally with vLLM 0.34 (OpenAI-compatible API, native tool calling with the `qwen3_xml` parser,
reasoning returned in a separate field and logged). Temperature 0.6, at most 8,192 output tokens per reply,
context up to 49,152 tokens. The server settings are identical for Arms C and D (decision M18).

### 6.7 Failure handling

LLM calls are retried on transport errors. If the Strategist still produces no valid decision, CMA-ES's
candidate is trained and the trial is marked `source = "cma_fallback"`, so it is never counted as an agent
choice. An Analyst session without a summary leaves the previous summary in place.

---

## 7. The optimisation loop

**CMA-ES** (Optuna's `CmaEsSampler`, the same sampler, seed handling and search space as the base work;
`moon_tune/optim/cma.py`) runs in every arm. It proposes a candidate on every trial and is told the result of
**every** trial, including trials whose config came from the agents. So the agents steer CMA-ES's
distribution rather than replace it. Its state survives restarts exactly (`moon_tune/optim/cma_resume.py`).

**One trial n** (`moon_tune/orchestrator.py`):

```
candidate  <- CMA-ES.ask()
decision   <- (source = cma, config = candidate)
if arm uses agents and n >= warm-up:
    Analyst session  (reads live dataset of trials 0..n-1, writes notes, returns summary)
    if decision turn (C: every 3rd; D: every trial):
        Strategist session -> submit(cma | llm, config, reason, expected)
        if no valid decision: decision <- (cma_fallback, candidate)
result     <- train(decision.config)  for 300 s, recorder on     # on the training worker
CMA-ES.tell(decision.config, result.val_bpb)                     # also for agent configs
append result + raw dynamics to the live dataset; snapshot notes
stop when the sum of training budget used >= 10 h
```

**Arms** (one seed each in the first round; same seed, budget, search space, training script and recorder):

| Arm | Who picks the config |
|---|---|
| A `cma_es` | CMA-ES on every trial. No agents. Baseline, and the first dynamics dataset. |
| C `agent_fixed` | CMA-ES, except every 3rd trial after a 10-trial warm-up, when the Strategist **must** propose (Centaur-like fixed schedule, ~30 %, but with dynamics and agents). |
| D `agent_decide` | After the warm-up the Strategist **decides on every trial** whether CMA-ES's candidate or its own config is trained. The share of agent trials is an outcome, not a setting. |

The warm-up of 10 trials exists because before it there are too few dynamics to analyse.

---

## 8. Offline feasibility check (between Arm A and Arms C/D)

Before spending GPU time on the agent arms, we test on Arm A's data whether the idea can work at all
(`moon_tune/feasibility.py`, no GPU needed). Only the **first 30 %** of each trial's dynamics is used: with the
whole run the final training loss nearly equals the answer.

1. **Surrogates** (gradient boosting, 5-fold cross-validation over successful trials) predicting `val_bpb` from
   (a) the mean only, (b) the config only, (c) config + early dynamics, (d) early dynamics only. Reported as
   mean absolute error and Spearman rank correlation (ranking is what HPO needs).
2. **Pairwise test** on random pairs of trials, "which one ends better?": a simple rule (lower training loss at
   the cut-off wins), the LLM given the two configs only, and the LLM given configs + early dynamics. Accuracy
   with 95 % intervals.

If (c) does not beat (b), and the LLM with dynamics does not beat the LLM without, the dynamics carry no
usable signal for this task and the agent arms would be expected to fail; that is itself a result.

---

## 9. Evaluation

**Primary metric:** best `val_bpb` found within the 10 h training budget (anytime curve: best-so-far vs.
cumulative training hours), per arm.

**Secondary metrics:**
* number of trials, failure rate (out-of-memory, divergence) and budget lost to failures;
* Arm D: share of trials where the agent intervened, and the outcome of its interventions vs. CMA-ES's
  candidates at the same point;
* agent cost: tokens, tool calls, `run_python` calls and wall-clock agent time per trial (not part of the
  training budget, reported separately);
* quality of the agents' beliefs: how often the Strategist's `expected` outcome was right; how findings
  evolved and whether later data confirmed them (notes history).

**Comparison with the base work:** Arm A reproduces the base work's CMA-ES setting on this hardware; the base
work's own numbers are not comparable across GPUs (section 10).

---

## 10. Validity controls

* **Same everything except the method.** All arms use the same `train.py` and recorder (frozen once
  comparison runs start; both PCs check identical file hashes before every trial), the same search space, the
  same seed and the same 10 h budget, on the **same GPU**. Results from different GPUs are never compared,
  because a fixed-time budget makes the score hardware-dependent.
* **Budget accounting.** The budget is the sum of training seconds of successful trials plus the full wall time
  of failed trials, so methods that propose crashing configs pay for it. Agent time, LLM latency, recording
  and data transfer are not counted (as in the base work), and are reported separately.
* **Same LLM** for both agent arms, fixed server settings.
* **No information leaks between arms.** Each arm's agents see only their own run's data (reading another
  run is possible but off for the comparison: it would give free trials).
* **Visible fallbacks.** Trials where the agent failed are marked `cma_fallback`.
* **Machine load is recorded** before and after every trial (CPU load, free RAM and swap), because the
  training PC is shared and other users' jobs reduce how much a 300 s trial trains. Trials can be checked or
  excluded afterwards.
* **Exact resume.** A crash or restart resumes from the last finished trial with CMA-ES's exact state.

---

## 11. Infrastructure and reproducibility

**Two PCs** (`docs/TWO_PC_SETUP.md`):

* **Controller PC** (Linux, RTX PRO 5000 48 GB): orchestrator, CMA-ES, both agents, the vLLM server, and all
  data (live datasets, notes, checkpoints, logs).
* **Training worker** (Windows 11, RTX 5090 32 GB, CUDA driver 576.88): trains one trial at a time. It pulls
  trials from the controller over SSH (`moon_tune/core/jobqueue.py`): fetch config, train 300 s with the
  recorder, upload dynamics, result and checkpoints, delete its copy. Its SSH key can run only the job queue
  on the controller (forced command, no shell). Timings are measured on the worker, so transfers cost no
  budget.

**Logged per trial** (`data/runs/<arm>/seed_<s>/`): the config and who chose it, CMA-ES's candidate, the
requested and final config with all repairs, the reason and expected outcome, status and score, timings, the
machine state, the recorder's status and overhead, and for each agent session the complete message history:
every tool call and result, every piece of code and its output, the model's reasoning, tokens and latency.
Plus the live dataset, the raw recorder files, the checkpoints and the notes history. With these, every
decision can be traced back to the evidence the agent looked at.

**Software:** Python 3.12, PyTorch 2.9.1 (CUDA 12.8), Optuna CMA-ES, vLLM 0.34.0; tests in `tests/`
(`pytest`, must pass before any run).

---

## 12. Limitations and future work

* **One seed per arm** in the first round; more seeds are needed before claiming significance.
* **No "Centaur without dynamics" arm.** C vs. A cannot fully separate "the LLM helps" from "the dynamics
  help". The feasibility check's LLM comparison (with vs. without dynamics) addresses part of this; a
  dynamics-free agent arm can be added.
* **CMA-ES does not optimise the categorical WINDOW_PATTERN.** Optuna's `CmaEsSampler` handles only numeric
  dimensions; it samples WINDOW_PATTERN at random on every trial (as in the base work, so all arms and the base
  work are treated alike). The agents can choose it deliberately; this is an advantage of the agent arms that
  should be reported.
* **One task and one model size.** NanoChat at 300 s; generality to other learners is untested.
* **Shared hardware.** Other users' load on the training PC adds noise; it is recorded, not prevented.
* **Agent stochasticity.** Temperature 0.6 makes agent runs non-deterministic even with fixed seeds; the logs
  make them auditable, not repeatable.
* **Direction 2: fine-tuning.** The recorded dynamics of all arms form a dataset for training an LLM (or a
  smaller model) to read training dynamics. With few labelled trials per run, labels can be multiplied:
  predict the final score from the first x % of a curve, pairwise "which trial ends better", "did the next
  config improve", and self-supervised next-k-steps prediction; split by run, never by trial, to avoid leaks;
  LoRA with AdamW, and a small surrogate as the bar to beat.

---

## 13. Where things are in the code

| Part | File |
|---|---|
| Per-trial loop, arms, budget, resume | `moon_tune/orchestrator.py` |
| Agents (roles, config repair) | `moon_tune/agents/roles.py` |
| System prompts and briefs | `moon_tune/agents/prompts.py` |
| Tools | `moon_tune/agents/tools.py` |
| Code sandbox | `moon_tune/agents/sandbox.py`, `sandbox_child.py` |
| Tool-calling loop, retries, logging | `moon_tune/agents/llm.py` |
| Notes and their history | `moon_tune/agents/notes.py` |
| Recorder | `nanochat/dynrec.py` (hooks in `nanochat/train.py`) |
| Data dictionary and features | `moon_tune/dynamics/schema.py`, `features.py`; live dataset `store.py` |
| CMA-ES and exact resume | `moon_tune/optim/cma.py`, `cma_resume.py` |
| Search space | `moon_tune/core/search_space.py` |
| Training worker and job queue | `moon_tune/core/jobqueue.py`, `trainer.py` |
| Feasibility check | `moon_tune/feasibility.py` |
| Figure 1 | `docs/figures/make_methodology_figure.py` |
