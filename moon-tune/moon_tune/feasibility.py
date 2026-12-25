"""Stage 2: offline feasibility check on a finished run (normally Arm A, CMA-ES). No GPU needed.

Question: do EARLY training dynamics carry information about how good a trial will end up, beyond the
config itself, and can an LLM read it?

Only the first `early` fraction (default 30 %) of each trial's dynamics is used. Using the whole run would
be trivial (the final training loss nearly equals the result).

  1. Surrogates (gradient boosting, 5-fold CV over the successful trials), predicting val_bpb from:
       mean only | config only | config + early dynamics | early dynamics only
     reported as mean absolute error and Spearman rank correlation (ranking is what HPO needs).
  2. Pairwise test on random pairs of successful trials ("which one ended better?"):
       a. rule: the trial with lower smooth training loss at the cut-off wins
       b. LLM given the two configs only
       c. LLM given the two configs + early dynamics
     accuracy with a 95 % interval. (b, c need the LLM; skip with --no-llm.)

Writes <run>/feasibility/report.md and report.json, and the LLM's answers.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from moon_tune.dynamics.features import compute_features
from moon_tune.dynamics.store import LiveStore


def early_features(store: LiveStore, trial_id: int, early: float) -> dict:
    st = store.steps(trial_id)
    if st.empty:
        return {}
    st = st[st["progress"] <= early]
    last_step = int(st["step"].max()) if len(st) else 0
    te = store.tensors(trial_id)
    pr = store.probes(trial_id)
    te = te[te["step"] <= last_step] if not te.empty else te
    pr = pr[pr["step"] <= last_step] if not pr.empty else pr
    f = compute_features(st.assign(progress=st["progress"] / early) if len(st) else st, te, pr)
    keep = {"loss_at_25", "loss_at_50", "loss_at_75", "loss_final", "early_slope", "loss_spikes", "loss_noise",
            "grad_norm_median", "grad_norm_max", "grad_spikes", "u_ratio_matrices_early", "u_ratio_matrices_late",
            "u_ratio_max_early", "u_ratio_layer0_early", "u_ratio_lastlayer_early", "u_ratio_lm_head",
            "u_ratio_wte", "g_mom_cos_matrices", "w_rms_growth", "probe_loss_final", "top1_acc_final",
            "mlp_dead_frac_final_max", "attn_entropy_final_mean", "resid_growth"}
    out = {f"early_{k}": v for k, v in f.items() if k in keep}
    out["early_steps_done"] = last_step
    return out


def _cv(X: pd.DataFrame, y: np.ndarray, seed: int = 0) -> tuple[float, float]:
    from scipy.stats import spearmanr
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import KFold, cross_val_predict
    m = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=seed)
    pred = cross_val_predict(m, X, y, cv=KFold(min(5, len(y)), shuffle=True, random_state=seed))
    return float(np.mean(np.abs(pred - y))), float(spearmanr(pred, y).statistic)


def _encode(df: pd.DataFrame) -> pd.DataFrame:
    cats = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    return pd.get_dummies(df, columns=cats, dtype=float).astype(float)


def _wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def run(run_dir: Path, early: float = 0.3, pairs: int = 40, use_llm: bool = True, seed: int = 0) -> dict:
    store = LiveStore(run_dir)
    trials = store.trials()
    ok = trials[trials["status"] == "ok"].copy()
    if len(ok) < 10:
        raise SystemExit(f"need >= 10 successful trials, have {len(ok)}")
    hps = [c for c in trials.columns if c.isupper()]
    ef = pd.DataFrame([{"trial_id": t, **early_features(store, int(t), early)} for t in ok["trial_id"]])
    ok = ok.merge(ef, on="trial_id", how="left")
    early_cols = [c for c in ef.columns if c.startswith("early_") and ok[c].notna().mean() > 0.8]
    y = ok["val_bpb"].to_numpy()
    Xc = _encode(ok[hps])
    Xe = ok[early_cols].fillna(ok[early_cols].median())
    report: dict = {"run": str(run_dir), "early_fraction": early, "n_ok_trials": int(len(ok)),
                    "n_trials": int(len(trials)), "surrogates": {}}
    report["surrogates"]["mean_only"] = {"mae": float(np.mean(np.abs(y - y.mean()))), "spearman": None}
    for name, X in (("config_only", Xc), ("config_plus_early_dynamics", pd.concat([Xc, Xe], axis=1)),
                    ("early_dynamics_only", Xe)):
        mae, rho = _cv(X, y, seed)
        report["surrogates"][name] = {"mae": mae, "spearman": rho}

    # ---- pairwise ----
    rng = random.Random(seed)
    ids = list(ok.index)
    cand = [(i, j) for a, i in enumerate(ids) for j in ids[a + 1:] if abs(ok.at[i, "val_bpb"] - ok.at[j, "val_bpb"]) >= 0.003]
    rng.shuffle(cand)
    chosen = cand[:pairs]
    pw = {"n_pairs": len(chosen), "min_gap": 0.003}
    loss_col = "early_loss_final"
    k = sum(1 for i, j in chosen if (ok.at[i, loss_col] < ok.at[j, loss_col]) == (ok.at[i, "val_bpb"] < ok.at[j, "val_bpb"]))
    pw["rule_lower_early_loss_wins"] = {"correct": k, "accuracy": k / max(1, len(chosen)), "ci95": _wilson(k, len(chosen))}
    if use_llm and chosen:
        from moon_tune.settings import llm_settings
        llm = llm_settings()
        out_dir = Path(run_dir) / "feasibility"
        out_dir.mkdir(exist_ok=True)
        for cond in ("config_only", "config_plus_early_dynamics"):
            right, answers = 0, []
            for n, (i, j) in enumerate(chosen):
                a, b = (i, j) if rng.random() < 0.5 else (j, i)
                prompt = _pair_prompt(ok, store, a, b, hps, early, with_dyn=(cond != "config_only"))
                ans = _ask(llm, prompt)
                truth = "A" if ok.at[a, "val_bpb"] < ok.at[b, "val_bpb"] else "B"
                right += ans.get("better") == truth
                answers.append({"a": int(ok.at[a, "trial_id"]), "b": int(ok.at[b, "trial_id"]), "truth": truth, **ans})
            (out_dir / f"pairs_{cond}.json").write_text(json.dumps(answers, indent=1))
            pw[f"llm_{cond}"] = {"correct": right, "accuracy": right / len(chosen), "ci95": _wilson(right, len(chosen)),
                                 "model": llm.label}
    report["pairwise"] = pw
    _write_report(Path(run_dir), report)
    return report


def _pair_prompt(ok, store, a, b, hps, early, with_dyn) -> str:
    def cfg(i):
        return json.dumps({h: (ok.at[i, h].item() if hasattr(ok.at[i, h], "item") else ok.at[i, h]) for h in hps})

    def dyn(i):
        tid = int(ok.at[i, "trial_id"])
        st = store.steps(tid)
        st = st[st["progress"] <= early]
        pts = st.iloc[np.unique(np.linspace(0, len(st) - 1, 8).round().astype(int))] if len(st) else st
        curve = ", ".join(f"{p:.2f}:{l:.3f}" for p, l in zip(pts["progress"], pts["smooth_loss"]))
        feats = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in ok.loc[i].items()
                 if str(k).startswith("early_") and v is not None and not (isinstance(v, float) and math.isnan(v))}
        return f"  smooth training loss (progress:loss): {curve}\n  early features: {json.dumps(feats)}"

    text = ("Two training runs of the same small GPT, each trained for exactly 300 s of GPU time with different "
            "hyperparameters. Which run reaches the LOWER final validation loss (val_bpb)?\n")
    for tag, i in (("A", a), ("B", b)):
        text += f"\nRun {tag} config: {cfg(i)}\n"
        if with_dyn:
            text += f"Run {tag} dynamics during the first {int(early * 100)}% of its training:\n{dyn(i)}\n"
    text += '\nAnswer ONLY with JSON: {"better": "A" or "B", "confidence": 0.5-1.0, "reason": "<= 30 words"}'
    return text


def _ask(llm, prompt: str) -> dict:
    from openai import OpenAI
    client = OpenAI(base_url=llm.base_url, api_key=llm.api_key, timeout=llm.timeout_s)
    for _ in range(3):
        try:
            r = client.chat.completions.create(model=llm.model, messages=[{"role": "user", "content": prompt}],
                                               temperature=0.0, max_tokens=2048, extra_body=llm.extra_body or None)
            text = (r.choices[0].message.content or "").strip()
            s, e = text.find("{"), text.rfind("}")
            ans = json.loads(text[s:e + 1])
            if ans.get("better") in ("A", "B"):
                return ans
        except Exception as ex:                       # count as a wrong answer after 3 tries
            err = str(ex)
    return {"better": None, "error": locals().get("err", "unparseable answer")}


def _write_report(run_dir: Path, rep: dict) -> None:
    out = run_dir / "feasibility"
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    s = rep["surrogates"]
    lines = [f"# Feasibility check: {rep['run']}", "",
             f"Successful trials: {rep['n_ok_trials']} of {rep['n_trials']}. Dynamics used: first "
             f"{int(rep['early_fraction'] * 100)}% of each trial.", "",
             "## Surrogates (5-fold CV, predicting val_bpb)", "", "| inputs | MAE | Spearman |", "|---|---|---|"]
    for k, v in s.items():
        rho = "-" if v["spearman"] is None else f"{v['spearman']:.3f}"
        lines.append(f"| {k} | {v['mae']:.4f} | {rho} |")
    pw = rep["pairwise"]
    lines += ["", f"## Pairwise: which of two trials ended better? ({pw['n_pairs']} pairs, val_bpb gap >= {pw['min_gap']})",
              "", "| predictor | accuracy | 95% interval |", "|---|---|---|"]
    for k, v in pw.items():
        if isinstance(v, dict):
            lo, hi = v["ci95"]
            lines.append(f"| {k} | {v['accuracy']:.2f} ({v['correct']}/{pw['n_pairs']}) | {lo:.2f}-{hi:.2f} |")
    lines += ["", "Read: dynamics help if config+early-dynamics beats config-only (lower MAE, higher Spearman), and the",
              "LLM can read them if llm_config_plus_early_dynamics beats llm_config_only and the simple rule."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
