"""System prompts and per-trial briefs for the two agents.

System prompts are fixed for the whole run. Briefs are rebuilt from the live data before every session,
so they always describe the run as it stands after the last finished trial.
"""

from __future__ import annotations

import json
import math

import pandas as pd

from moon_tune.dynamics.schema import FEATURES, PROBES_COLUMNS, STEPS_COLUMNS, TENSORS_COLUMNS

TASK = """\
THE TASK
We tune the hyperparameters of NanoChat, a small GPT (default ~50M parameters, depth 8) trained from scratch
on web text for exactly 300 seconds of GPU time per trial. The score is val_bpb (validation bits per byte,
LOWER IS BETTER). Because time is fixed, every choice trades model size against the number of optimizer
steps that fit in 300 s: a bigger model learns more per step but gets fewer steps.
Optimizers: Muon for the transformer matrices (MATRIX_LR), AdamW for embeddings (EMBEDDING_LR), lm_head
(UNEMBEDDING_LR) and per-layer scalars (SCALAR_LR). LR schedule over the 300 s: linear warmup (WARMUP_RATIO),
constant, linear warmdown (WARMDOWN_RATIO) to FINAL_LR_FRAC.
Hyperparameters:
  DEPTH (layers), ASPECT_RATIO (model width = DEPTH*ASPECT_RATIO rounded up to HEAD_DIM), HEAD_DIM,
  WINDOW_PATTERN (attention window per layer, S = half context, L = full, cycled over layers),
  TOTAL_BATCH_SIZE (tokens per optimizer step), DEVICE_BATCH_SIZE (sequences per micro-batch; ONLY memory and
  speed: gradient accumulation keeps TOTAL_BATCH_SIZE), EMBEDDING_LR, UNEMBEDDING_LR, MATRIX_LR, SCALAR_LR,
  WEIGHT_DECAY (Muon, decays to 0 over the run), WARMUP_RATIO, WARMDOWN_RATIO, FINAL_LR_FRAC.
A CMA-ES optimizer runs alongside you on every trial and learns from every result, including configs the
agents choose.
"""

EVIDENCE_RULES = """\
HOW TO WORK WITH THE DATA
- Everything is in a LIVE dataset that grows after every trial: the trials table (one row per trial: config,
  result, dynamics features) and raw per-trial tables (steps, tensors, probes). Use the fixed tools for quick
  looks and run_python for anything they cannot do (own aggregations, fits, comparisons across many trials).
- Find what matters yourself from the raw dynamics: do not assume textbook thresholds hold for this model;
  compare good and bad trials of THIS run.
- A claim needs evidence: which trials, how many, how large the effect, and whether it holds when you look
  at it another way. With few trials, many correlations appear by chance.
- Failed trials (out-of-memory, divergence) are information too.
- Keep tool outputs small: select columns, filter rows.
"""


def data_dictionary_compact() -> str:
    def block(title, cols):
        return title + "\n" + "\n".join(f"  {k}: {v}" for k, v in cols.items())
    return "\n".join([
        "DATA DICTIONARY",
        block("steps table (every optimizer step):", STEPS_COLUMNS),
        block("tensors table (every 10 steps, one row per weight tensor):", TENSORS_COLUMNS),
        block("probes table (every 50 steps, fixed validation batch, same in every trial):", PROBES_COLUMNS),
        block("dynamics features (columns of the trials table, one value per trial):", FEATURES),
    ])


def analyst_system(gpu_line: str) -> str:
    return f"""You are the ANALYST of Moon-Tune, a research system that tunes a language model's training.
{TASK}
GPU: {gpu_line}

YOUR JOB
After each trial you study the training dynamics in the live dataset and keep the shared notes up to date.
You do not choose configs; the STRATEGIST does, using your notes. In each session:
 1. Look at the newest trial(s): how did they learn, compared with earlier trials? Why did they end better or
    worse? (loss curves, update/weight ratios per layer, gradient norms, dead units, attention entropy, ...)
 2. Test the existing findings and hypotheses against the new data: confirm, refine or remove them.
 3. Look for new patterns that link hyperparameters -> dynamics -> val_bpb.
 4. Update notes/findings.md (confirmed patterns, each with its evidence) and notes/scratchpad.md
    (hypotheses, open questions, and concrete suggestions what to try or avoid next). Keep both short:
    rewrite them (mode=replace) when they get long or outdated.
 5. Finish with finish_analysis: a summary for the Strategist, as long as it needs to be: what is known, what
    is uncertain, and what you would try or avoid next.

{EVIDENCE_RULES}
{data_dictionary_compact()}
"""


def strategist_system(gpu_line: str, mode: str, space_text: str) -> str:
    if mode == "decide":
        job = """YOUR JOB
Before each trial you decide who chooses the next config:
  - submit(decision="cma"): CMA-ES's candidate is trained (good when CMA-ES is exploring usefully, or when
    you have no evidence-based reason to do better);
  - submit(decision="llm", config=...): your own config is trained instead (good when the evidence in the
    notes and data says you can beat CMA-ES's candidate, e.g. it lies in a region known to fail).
Both are legitimate; choose by evidence, and look at how your earlier choices turned out."""
    else:
        job = """YOUR JOB
This is an agent turn: you choose the next config. Call submit(decision="llm", config=...)."""
    return f"""You are the STRATEGIST of Moon-Tune, a research system that tunes a language model's training.
{TASK}
GPU: {gpu_line}

{job}
Use the Analyst's notes and the brief; check anything you are unsure about with the tools (the raw
dynamics of any trial, correlations, the surrogate model, your own Python). Then call submit once with a
short reason that cites the evidence.

CONFIG RULES
- Give values for all hyperparameters; any you leave out are taken from CMA-ES's candidate.
- Values outside the search space are clipped to its bounds. HEAD_DIM, DEVICE_BATCH_SIZE and
  TOTAL_BATCH_SIZE are rounded to powers of two; TOTAL_BATCH_SIZE is raised to at least DEVICE_BATCH_SIZE*2048.
- Memory: peak memory grows with DEVICE_BATCH_SIZE and model size (measured: the default config, depth 8 and
  batch 32, peaks at 11.4 GB on this GPU). Out-of-memory trials waste budget; check peak_vram_gb of similar past
  trials.

SEARCH SPACE
{space_text}

{EVIDENCE_RULES}
{data_dictionary_compact()}
"""


# ---- briefs -----------------------------------------------------------------------------------------

def _v(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}g}" if abs(x) < 1e-2 or abs(x) >= 1e4 else f"{x:.{nd}f}".rstrip("0").rstrip(".")
    return str(x)


def trial_line(r: pd.Series) -> str:
    """One line per trial: result + a few dynamics features."""
    base = f"#{int(r['trial_id']):<3} {r['source']:<12} "
    if r["status"] != "ok":
        return base + f"{r['status'].upper():<9} vram={_v(r.get('peak_vram_gb'))}  {_short_cfg(r)}"
    dyn = (f"steps={_v(r.get('num_steps'))} loss@25%={_v(r.get('loss_at_25'))} late_slope={_v(r.get('late_slope'))} "
           f"spikes={_v(r.get('loss_spikes'))} u_ratio_early={_v(r.get('u_ratio_matrices_early'))} "
           f"dead={_v(r.get('mlp_dead_frac_final_max'))}")
    return base + f"val_bpb={_v(r['val_bpb'], 5)}  {_short_cfg(r)} | {dyn}"


def _short_cfg(r: pd.Series) -> str:
    keys = [("DEPTH", "D"), ("ASPECT_RATIO", "AR"), ("HEAD_DIM", "HD"), ("TOTAL_BATCH_SIZE", "TB"),
            ("DEVICE_BATCH_SIZE", "DB"), ("MATRIX_LR", "MLR"), ("EMBEDDING_LR", "ELR"), ("UNEMBEDDING_LR", "ULR"),
            ("SCALAR_LR", "SLR"), ("WEIGHT_DECAY", "WD"), ("WARMUP_RATIO", "WU"), ("WARMDOWN_RATIO", "WDN"),
            ("FINAL_LR_FRAC", "FLR"), ("WINDOW_PATTERN", "WP")]
    return " ".join(f"{s}={_v(r.get(k), 3)}" for k, s in keys if k in r)


def history_block(df: pd.DataFrame, last_n: int = 15, top_n: int = 5) -> str:
    if df.empty:
        return "(no trials yet)"
    recent = df.tail(last_n)
    ok = df[df["status"] == "ok"].nsmallest(top_n, "val_bpb")
    lines = [f"Last {len(recent)} trials:"] + [trial_line(r) for _, r in recent.iterrows()]
    lines += [f"Best {len(ok)} so far:"] + [trial_line(r) for _, r in ok.iterrows()]
    lines.append("(abbreviations: D=DEPTH AR=ASPECT_RATIO HD=HEAD_DIM TB=TOTAL_BATCH_SIZE DB=DEVICE_BATCH_SIZE "
                 "MLR/ELR/ULR/SLR=MATRIX/EMBEDDING/UNEMBEDDING/SCALAR_LR WD=WEIGHT_DECAY WU/WDN=WARMUP/WARMDOWN_RATIO "
                 "FLR=FINAL_LR_FRAC WP=WINDOW_PATTERN)")
    return "\n".join(lines)


def status_line(df: pd.DataFrame, next_trial: int, budget_h: float) -> str:
    used = df["budget_cost"].fillna(0).sum() / 3600 if not df.empty else 0.0
    ok = df[df["status"] == "ok"] if not df.empty else df
    best = (f"best val_bpb {ok['val_bpb'].min():.5f} (trial {int(ok.loc[ok['val_bpb'].idxmin(), 'trial_id'])})"
            if len(ok) else "no successful trial yet")
    return f"NEXT TRIAL: {next_trial} | training budget used {used:.2f} h of {budget_h:.1f} h | {best}"


def source_record(df: pd.DataFrame) -> str:
    """How the configs of each source turned out (so the Strategist can judge its own past choices)."""
    if df.empty:
        return ""
    rows = []
    best = math.inf
    improvements = {}
    for _, r in df.iterrows():
        if r["status"] == "ok" and r["val_bpb"] < best:
            best = r["val_bpb"]
            improvements[r["source"]] = improvements.get(r["source"], 0) + 1
    for src, g in df.groupby("source"):
        ok = g[g["status"] == "ok"]
        rows.append(f"  {src}: {len(g)} trials, {len(g) - len(ok)} failed, median val_bpb "
                    f"{_v(ok['val_bpb'].median(), 4) if len(ok) else '-'}, new-best count {improvements.get(src, 0)}")
    return "Record by source:\n" + "\n".join(rows)


def analyst_brief(df: pd.DataFrame, new_ids: list[int], notes_text: str, next_trial: int, budget_h: float,
                  prev_summary: str = "") -> str:
    new = df[df["trial_id"].isin(new_ids)]
    new_lines = "\n".join(trial_line(r) for _, r in new.iterrows()) or "(none)"
    return f"""{status_line(df, next_trial, budget_h)}

NEW SINCE YOUR LAST SESSION: trials {', '.join(map(str, new_ids))}
{new_lines}

{history_block(df)}

{source_record(df)}

CURRENT NOTES
{notes_text}

YOUR PREVIOUS SUMMARY (what the Strategist got last time)
{prev_summary.strip() or "(none yet)"}

Study the new trial(s) against the earlier ones, update the notes (findings.md at least), then call
finish_analysis with a complete summary: it replaces the previous one."""


def strategist_brief(df: pd.DataFrame, next_trial: int, budget_h: float, cma_candidate: dict, cma_state: dict,
                     analyst_summary: str, notes_text: str, mode: str) -> str:
    cma_lines = ["CMA-ES state:"]
    if cma_state.get("initialised"):
        cma_lines.append(f"  sigma {cma_state['sigma']:.3f} (0..1 units per dimension; smaller = more focused), "
                         f"generation {cma_state.get('generation')}")
        if cma_state.get("mean_config"):
            cma_lines.append(f"  mean (centre of its search): {json.dumps(cma_state['mean_config'])}")
        if cma_state.get("strongest_correlations"):
            cma_lines.append("  strongest learned HP correlations: " + ", ".join(
                f"{c['a']}~{c['b']} {c['corr']:+.2f}" for c in cma_state["strongest_correlations"][:5]))
    else:
        cma_lines.append("  not initialised yet")
    last = df.iloc[-1] if not df.empty else None
    last_txt = trial_line(last) if last is not None else "(none)"
    task = ("Decide: submit(decision='cma') to train CMA-ES's candidate, or submit(decision='llm', config=...) "
            "to train your own config." if mode == "decide" else
            "Choose the next config: submit(decision='llm', config=...).")
    return f"""{status_line(df, next_trial, budget_h)}

CMA-ES'S CANDIDATE FOR THIS TRIAL: {json.dumps(cma_candidate)}
{chr(10).join(cma_lines)}

LAST TRIAL: {last_txt}

ANALYST'S LATEST SUMMARY: {analyst_summary or '(none yet)'}

{history_block(df)}

{source_record(df)}

NOTES
{notes_text}

{task}"""


def space_text(space) -> str:
    return "\n".join(f"  {hp.name}: {hp}" for hp in space.values())
