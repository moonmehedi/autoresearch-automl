"""Per-trial features computed from the raw dynamics (definitions in schema.FEATURES).

These are a convenience: the agents can always go back to the raw steps / tensors / probes tables.
Every feature is None when the trial has no data for it (e.g. out-of-memory at step 0).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

MATRIX_KINDS = ("attn.c_q", "attn.c_k", "attn.c_v", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")


def compute_features(steps: pd.DataFrame, tensors: pd.DataFrame, probes: pd.DataFrame) -> dict:
    f: dict[str, float | None] = {}
    f.update(_step_features(steps))
    f.update(_tensor_features(tensors))
    f.update(_probe_features(probes, f.get("loss_final")))
    return {k: (None if v is None or (isinstance(v, float) and not math.isfinite(v)) else float(v))
            for k, v in f.items()}


def _at(df: pd.DataFrame, frac: float, col: str = "smooth_loss"):
    hit = df[df["progress"] >= frac]
    return float(hit[col].iloc[0]) if len(hit) else None


def _step_features(s: pd.DataFrame) -> dict:
    keys = ["loss_at_10", "loss_at_25", "loss_at_50", "loss_at_75", "loss_final", "early_slope", "late_slope",
            "loss_spikes", "loss_noise", "grad_norm_median", "grad_norm_max", "grad_spikes"]
    if s.empty or "smooth_loss" not in s:
        return dict.fromkeys(keys)
    s = s.sort_values("step")
    f = {"loss_at_10": _at(s, 0.10), "loss_at_25": _at(s, 0.25), "loss_at_50": _at(s, 0.50),
         "loss_at_75": _at(s, 0.75), "loss_final": float(s["smooth_loss"].iloc[-1])}
    f["early_slope"] = ((f["loss_at_10"] - f["loss_at_25"]) / 0.15
                        if f["loss_at_10"] is not None and f["loss_at_25"] is not None else None)
    l80 = _at(s, 0.80)
    f["late_slope"] = (l80 - f["loss_final"]) / 0.2 if l80 is not None else None
    after = s[s["step"] > 20]
    if len(after) > 5:
        med = s["loss"].rolling(20, min_periods=5).median().shift(1)
        f["loss_spikes"] = int(((s["loss"] > 1.15 * med) & (s["step"] > 20)).sum())
        half = s[s["progress"] >= 0.5]
        f["loss_noise"] = float((half["loss"] - half["smooth_loss"]).std()) if len(half) > 3 else None
    else:
        f["loss_spikes"] = f["loss_noise"] = None
    if "grad_norm" in s and s["grad_norm"].notna().any():
        g = s[s["step"] > 10]["grad_norm"].dropna()
        f["grad_norm_median"] = float(g.median()) if len(g) else None
        f["grad_norm_max"] = float(g.max()) if len(g) else None
        gm = s["grad_norm"].rolling(20, min_periods=5).median().shift(1)
        f["grad_spikes"] = int(((s["grad_norm"] > 3 * gm) & (s["step"] > 10)).sum())
    else:
        f["grad_norm_median"] = f["grad_norm_max"] = f["grad_spikes"] = None
    return f


def _tensor_features(t: pd.DataFrame) -> dict:
    keys = ["u_ratio_matrices_early", "u_ratio_matrices_late", "u_ratio_max_early", "u_ratio_layer0_early",
            "u_ratio_lastlayer_early", "u_ratio_lm_head", "u_ratio_wte", "g_mom_cos_matrices", "w_rms_growth"]
    if t.empty or "u_ratio" not in t:
        return dict.fromkeys(keys)
    t = t[t["step"] > 0]                                   # step 0 has no momentum yet
    if t.empty:
        return dict.fromkeys(keys)
    steps = np.sort(t["step"].unique())
    n = max(1, int(round(len(steps) * 0.2)))
    early, late = steps[:n], steps[-n:]
    mat = t[t["kind"].isin(MATRIX_KINDS)]
    me, ml = mat[mat["step"].isin(early)], mat[mat["step"].isin(late)]
    last_layer = int(mat["layer"].max()) if len(mat) else None
    f = {
        "u_ratio_matrices_early": me["u_ratio"].median(),
        "u_ratio_matrices_late": ml["u_ratio"].median(),
        "u_ratio_max_early": t[t["step"].isin(early)]["u_ratio"].max(),
        "u_ratio_layer0_early": me[me["layer"] == 0]["u_ratio"].median(),
        "u_ratio_lastlayer_early": me[me["layer"] == last_layer]["u_ratio"].median() if last_layer is not None else None,
        "u_ratio_lm_head": t[t["kind"] == "lm_head"]["u_ratio"].median(),
        "u_ratio_wte": t[t["kind"] == "wte"]["u_ratio"].median(),
        "g_mom_cos_matrices": mat["g_mom_cos"].median() if "g_mom_cos" in mat else None,
    }
    if len(mat):
        first = mat[mat["step"] == steps[0]].set_index("name")["w_rms"]
        final = mat[mat["step"] == steps[-1]].set_index("name")["w_rms"]
        ratio = (final / first.replace(0, np.nan)).dropna()
        f["w_rms_growth"] = float(ratio.median()) if len(ratio) else None
    else:
        f["w_rms_growth"] = None
    return {k: (None if v is None or pd.isna(v) else float(v)) for k, v in f.items()}


def _probe_features(p: pd.DataFrame, loss_final) -> dict:
    keys = ["probe_loss_mid", "probe_loss_final", "probe_gap", "top1_acc_final", "mlp_dead_frac_final_max",
            "mlp_dead_frac_final_mean", "attn_entropy_final_mean", "attn_entropy_final_min", "resid_growth"]
    if p.empty or "layer" not in p:
        return dict.fromkeys(keys)
    whole = p[p["layer"] == -1].sort_values("step")
    layers = p[p["layer"] >= 0]
    f = dict.fromkeys(keys)
    trained = whole[whole["step"] > 0]
    if len(trained):
        f["probe_loss_final"] = float(trained["probe_loss"].iloc[-1])
        f["top1_acc_final"] = float(trained["top1_acc"].iloc[-1])
        mid_step = trained["step"].max() / 2
        f["probe_loss_mid"] = float(trained.iloc[(trained["step"] - mid_step).abs().argsort().iloc[0]]["probe_loss"])
        if loss_final is not None:
            f["probe_gap"] = f["probe_loss_final"] - loss_final
    if len(layers) and layers["step"].max() > 0:
        last = layers[layers["step"] == layers["step"].max()].sort_values("layer")
        f["mlp_dead_frac_final_max"] = last["mlp_dead_frac"].max()
        f["mlp_dead_frac_final_mean"] = last["mlp_dead_frac"].mean()
        f["attn_entropy_final_mean"] = last["attn_entropy_mean"].mean()
        f["attn_entropy_final_min"] = last["attn_entropy_mean"].min()
        r = last["resid_rms"].to_numpy()
        f["resid_growth"] = float(r[-1] / r[0]) if len(r) and r[0] else None
    return {k: (None if v is None or pd.isna(v) else float(v)) for k, v in f.items()}
