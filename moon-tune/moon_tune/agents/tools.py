"""The agents' tools: fixed analysis tools over the live dataset, notes, CMA-ES state, and run_python.

Every tool returns plain text (tables are printed with pandas) so the LLM can read it directly.
Tool results are capped in size, so a session's context stays bounded.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable

import numpy as np
import pandas as pd

from moon_tune.agents.notes import Notes
from moon_tune.agents.sandbox import run_python
from moon_tune.dynamics.schema import FEATURES
from moon_tune.dynamics.store import THIS, LiveStore

MAX_RESULT_CHARS = 7000


def _fmt(df: pd.DataFrame, max_rows: int = 60) -> str:
    if df is None or df.empty:
        return "(no rows)"
    with pd.option_context("display.width", 220, "display.max_columns", 60, "display.max_rows", max_rows + 5,
                           "display.float_format", lambda v: f"{v:.5g}"):
        return df.head(max_rows).to_string(index=False)


def _cap(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[: MAX_RESULT_CHARS - 200] + f"\n... [cut: {len(text) - MAX_RESULT_CHARS + 200} more chars; ask for fewer rows/columns]"


def _schema(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required or []}}}


_RUN = {"type": "string", "description": "'this' (default) or the name of a reference run"}


class Toolbox:
    """Tools shared by the Analyst and the Strategist (the final tools are added by each role)."""

    def __init__(self, store: LiveStore, notes: Notes, cma_state: Callable[[], dict], author: str):
        self.store = store
        self.notes = notes
        self.cma_state = cma_state
        self.author = author
        self.calls: list[dict] = []           # log of python runs, for reproducibility

    # ---- schemas -----------------------------------------------------------------------------------

    def schemas(self) -> list[dict]:
        runs = self.store.runs()
        run_note = "" if len(runs) == 1 else f" Reference runs available: {runs[1:]}."
        return [
            _schema("get_run_overview", "Status of the run: trials so far, failures, best val_bpb, budget used, "
                    "available columns and features." + run_note, {}),
            _schema("query_trials", "Rows of the trials table (one row per trial: source, status, val_bpb, every HP, "
                    "dynamics features). Filter with a pandas query, choose columns, sort.",
                    {"columns": {"type": "array", "items": {"type": "string"},
                                 "description": "columns to show (default: id, source, status, val_bpb, main HPs)"},
                     "where": {"type": "string", "description": "pandas query, e.g. \"status == 'ok' and DEPTH >= 10\""},
                     "sort_by": {"type": "string"}, "ascending": {"type": "boolean"},
                     "limit": {"type": "integer", "description": "max rows (default 30)"}, "run": _RUN}),
            _schema("get_trial_dynamics", "Raw dynamics of ONE trial over time, downsampled. table=steps (every step: "
                    "loss, lr, grad norms), tensors (every 10 steps per weight tensor: u_ratio, g_rms, w_rms, "
                    "g_mom_cos; aggregated per kind or per layer unless you filter), probes (every 50 steps: "
                    "probe_loss, per-layer activations, dead units, attention entropy).",
                    {"trial_id": {"type": "integer"},
                     "table": {"type": "string", "enum": ["steps", "tensors", "probes"]},
                     "columns": {"type": "array", "items": {"type": "string"}},
                     "kinds": {"type": "array", "items": {"type": "string"},
                               "description": "tensors only, e.g. ['attn.c_q','mlp.c_fc','lm_head']"},
                     "layers": {"type": "array", "items": {"type": "integer"}},
                     "aggregate": {"type": "string", "enum": ["kind", "layer", "none"],
                                   "description": "tensors only: median per (step, kind) [default], per (step, layer), or raw"},
                     "max_rows": {"type": "integer", "description": "default 30"}, "run": _RUN},
                    ["trial_id", "table"]),
            _schema("compare_trials", "One signal of several trials side by side on a common progress grid "
                    "(0 = start, 1 = end of the 300 s budget). Good for 'how did learning differ between A and B'.",
                    {"trial_ids": {"type": "array", "items": {"type": "integer"}},
                     "signal": {"type": "string", "description": "a column of steps (e.g. smooth_loss, grad_norm, lrm), "
                                "tensors (e.g. u_ratio, g_rms) or probes (e.g. probe_loss, mlp_dead_frac)"},
                     "table": {"type": "string", "enum": ["steps", "tensors", "probes"]},
                     "kind": {"type": "string", "description": "tensors: restrict to one kind"},
                     "layer": {"type": "integer", "description": "tensors/probes: restrict to one layer (probes: -1 = whole model)"},
                     "points": {"type": "integer", "description": "grid points (default 11)"}, "run": _RUN},
                    ["trial_ids", "signal", "table"]),
            _schema("correlate", "Spearman rank correlation of many columns (HPs and dynamics features) with a target "
                    "(default val_bpb) over successful trials, strongest first, with p-values and n. Positive rho "
                    "with val_bpb = higher value goes with WORSE result.",
                    {"target": {"type": "string"}, "columns": {"type": "array", "items": {"type": "string"}},
                     "where": {"type": "string", "description": "optional pandas query to restrict the trials"},
                     "top": {"type": "integer", "description": "default 15"},
                     "scope": {"type": "string", "enum": ["this", "all"], "description": "all = include reference runs"}}),
            _schema("detect_anomalies", "Unusual things in one trial: failure, loss/grad spikes, dead units, and features "
                    "far outside the range of the successful trials (z-scores).",
                    {"trial_id": {"type": "integer"}, "run": _RUN}, ["trial_id"]),
            _schema("surrogate", "Small gradient-boosting models fitted on the successful trials. action='report': "
                    "cross-validated error of (a) config-only and (b) config+dynamics models vs. predicting the mean, "
                    "and which inputs matter. action='predict': config-only model's predicted val_bpb for configs "
                    "(useful to screen candidates; trust it only if its CV error beats the mean baseline).",
                    {"action": {"type": "string", "enum": ["report", "predict"]},
                     "configs": {"type": "array", "items": {"type": "object"},
                                 "description": "predict: list of configs (missing HPs = current best's values)"}},
                    ["action"]),
            _schema("get_cma_state", "CMA-ES internals: its mean as a readable config, step size sigma, per-HP spread, "
                    "strongest learned correlations between HPs.", {}),
            _schema("read_notes", "Read notes/findings.md and/or notes/scratchpad.md.",
                    {"file": {"type": "string", "enum": ["findings", "scratchpad", "both"]}}),
            _schema("write_notes", "Write to the shared notes. findings = confirmed patterns WITH evidence; scratchpad "
                    "= hypotheses, open questions, plans. mode append adds an entry; replace rewrites the file "
                    "(use it to merge/clean up; keep it short).",
                    {"file": {"type": "string", "enum": ["findings", "scratchpad"]},
                     "mode": {"type": "string", "enum": ["append", "replace"]},
                     "text": {"type": "string"}}, ["file", "mode", "text"]),
            _schema("run_python", "Run your own Python analysis on the live data (read-only, no network, 60 s). "
                    "Preloaded: pd, np, stats (scipy.stats), sklearn importable; trials (DataFrame), all_trials, "
                    "steps(ids=None, run='this'), tensors(ids=None, run='this'), probes(ids=None, run='this') "
                    "(each returns a DataFrame with a trial_id column; ids = int or list, None = all trials), "
                    "HP_NAMES, FEATURE_NAMES. Use print() to show results; keep output short.",
                    {"code": {"type": "string"}}, ["code"]),
        ]

    # ---- dispatch ----------------------------------------------------------------------------------

    def call(self, name: str, args: dict) -> str:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return f"ERROR: unknown tool {name!r}"
        try:
            return _cap(fn(**args))
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"
        except Exception as e:
            return f"ERROR in {name}: {type(e).__name__}: {e}"

    # ---- tools -------------------------------------------------------------------------------------

    def _trials(self, run: str = THIS) -> pd.DataFrame:
        df = self.store.trials(run)
        if df.empty:
            raise ValueError("no trials yet")
        return df

    def t_get_run_overview(self) -> str:
        df = self._trials()
        ok = df[df["status"] == "ok"]
        lines = [f"trials: {len(df)} (ok {len(ok)}, failed {len(df) - len(ok)}: "
                 f"{df[df['status'] != 'ok']['status'].value_counts().to_dict()})",
                 f"by source: {df['source'].value_counts().to_dict()}",
                 f"training budget used: {df['budget_cost'].fillna(0).sum() / 3600:.2f} h"]
        if len(ok):
            b = ok.loc[ok["val_bpb"].idxmin()]
            lines.append(f"best val_bpb {b['val_bpb']:.5f} (trial {int(b['trial_id'])}, {b['source']}); "
                         f"median of ok trials {ok['val_bpb'].median():.4f}")
            for src, g in ok.groupby("source"):
                lines.append(f"  {src}: n={len(g)}, median {g['val_bpb'].median():.4f}, best {g['val_bpb'].min():.4f}")
        hps = [c for c in df.columns if c.isupper()]
        feats = [c for c in df.columns if c in FEATURES]
        lines += [f"HP columns: {hps}", f"feature columns: {feats}",
                  "raw tables per trial: steps, tensors, probes (see get_trial_dynamics / run_python)"]
        if len(self.store.runs()) > 1:
            lines.append(f"reference runs: {self.store.runs()[1:]}")
        return "\n".join(lines)

    def t_query_trials(self, columns=None, where=None, sort_by=None, ascending=True, limit=30, run=THIS) -> str:
        df = self._trials(run)
        if where:
            df = df.query(where)
        if sort_by:
            df = df.sort_values(sort_by, ascending=ascending, na_position="last")
        if not columns:
            columns = ["trial_id", "source", "status", "val_bpb", "num_steps", "peak_vram_gb", "DEPTH",
                       "ASPECT_RATIO", "HEAD_DIM", "MATRIX_LR", "EMBEDDING_LR", "UNEMBEDDING_LR", "TOTAL_BATCH_SIZE",
                       "DEVICE_BATCH_SIZE", "WEIGHT_DECAY", "WARMUP_RATIO", "WARMDOWN_RATIO"]
        missing = [c for c in columns if c not in df.columns]
        cols = [c for c in columns if c in df.columns]
        out = _fmt(df[cols], int(limit or 30))
        return out + (f"\n(unknown columns ignored: {missing})" if missing else "")

    def t_get_trial_dynamics(self, trial_id, table, columns=None, kinds=None, layers=None, aggregate="kind",
                             max_rows=30, run=THIS) -> str:
        df = self.store.table(table, int(trial_id), run)
        if df.empty:
            return f"no {table} data for trial {trial_id} (it may have failed before training started)"
        if table == "tensors":
            if kinds:
                df = df[df["kind"].isin(kinds)]
            if layers:
                df = df[df["layer"].isin(layers)]
            val_cols = columns or ["u_ratio", "g_rms", "w_rms", "g_mom_cos"]
            val_cols = [c for c in val_cols if c in df.columns]
            if aggregate == "kind":
                df = df.groupby(["step", "kind"], as_index=False)[val_cols].median()
            elif aggregate == "layer":
                df = df[df["layer"] >= 0].groupby(["step", "layer"], as_index=False)[val_cols].median()
            else:
                df = df[["step", "name", "layer", "kind", *val_cols]]
        else:
            if layers is not None and "layer" in df:
                df = df[df["layer"].isin(layers)]
            keep = ["step"] + (["progress"] if "progress" in df else []) + (["layer"] if "layer" in df else [])
            cols = columns or [c for c in df.columns if c not in ("trial_id", "wall", "tag", *keep)]
            df = df[keep + [c for c in cols if c in df.columns and c not in keep]]
        steps = np.sort(df["step"].unique())
        n = int(max_rows or 30)
        groups = max(1, len(df) // max(1, len(steps)))
        if len(steps) * groups > n:
            pick = steps[np.unique(np.linspace(0, len(steps) - 1, max(2, n // groups)).round().astype(int))]
            df = df[df["step"].isin(pick)]
        return f"trial {trial_id}, {table} ({len(steps)} recorded steps, showing {df['step'].nunique()}):\n" + _fmt(df, n * 3)

    def t_compare_trials(self, trial_ids, signal, table, kind=None, layer=None, points=11, run=THIS) -> str:
        grid = np.linspace(0, 1, int(points or 11))
        out = pd.DataFrame({"progress": grid})
        notes = []
        for tid in trial_ids:
            df = self.store.table(table, int(tid), run)
            st = self.store.steps(int(tid), run)
            if df.empty or signal not in df.columns:
                notes.append(f"trial {tid}: no {signal} in {table}")
                continue
            if table == "tensors":
                if kind:
                    df = df[df["kind"] == kind]
                if layer is not None:
                    df = df[df["layer"] == layer]
                df = df.groupby("step", as_index=False)[signal].median()
            elif table == "probes":
                df = df[df["layer"] == (-1 if layer is None else layer)][["step", signal]]
            if "progress" not in df.columns:
                if st.empty:
                    notes.append(f"trial {tid}: no steps table to map steps to progress")
                    continue
                prog = st.set_index("step")["progress"]
                df = df.assign(progress=df["step"].map(prog).fillna(1.0 if len(df) else 0))
                df.loc[df["step"] == 0, "progress"] = 0.0
            df = df.dropna(subset=[signal]).sort_values("progress")
            if df.empty:
                continue
            out[f"trial_{tid}"] = np.interp(grid, df["progress"].to_numpy(), df[signal].to_numpy(),
                                            left=np.nan, right=np.nan)
        trials = self._trials(run).set_index("trial_id")
        header = []
        for tid in trial_ids:
            if tid in trials.index:
                r = trials.loc[tid]
                header.append(f"trial {tid}: {r['source']} {r['status']} val_bpb={r['val_bpb']}")
        return "\n".join(header + notes) + f"\n{signal} ({table}{', ' + kind if kind else ''}) vs progress:\n" + _fmt(out)

    def t_correlate(self, target="val_bpb", columns=None, where=None, top=15, scope="this") -> str:
        from scipy.stats import spearmanr
        df = self.store.all_trials() if scope == "all" else self._trials()
        df = df[df["status"] == "ok"]
        if where:
            df = df.query(where)
        if target not in df.columns:
            return f"unknown target {target!r}"
        if columns is None:
            columns = [c for c in df.columns if (c.isupper() or c in FEATURES) and c != target]
        rows = []
        for c in columns:
            if c not in df.columns or not pd.api.types.is_numeric_dtype(df[c]):
                continue
            sub = df[[c, target]].dropna()
            if len(sub) < 5 or sub[c].nunique() < 2:
                continue
            r = spearmanr(sub[c], sub[target])
            rows.append({"column": c, "rho": r.statistic, "p": r.pvalue, "n": len(sub)})
        if not rows:
            return f"not enough successful trials with data (n={len(df)})"
        res = pd.DataFrame(rows).sort_values("rho", key=lambda s: -s.abs()).head(int(top or 15))
        return (f"Spearman vs {target} over {len(df)} successful trials (p < 0.05 is weak evidence with many "
                f"columns tested; prefer patterns that are also large and stable):\n" + _fmt(res))

    def t_detect_anomalies(self, trial_id, run=THIS) -> str:
        df = self._trials(run)
        row = df[df["trial_id"] == int(trial_id)]
        if row.empty:
            return f"no trial {trial_id}"
        r = row.iloc[0]
        flags = []
        if r["status"] != "ok":
            flags.append(f"FAILED: {r['status']} ({r.get('error')})")
        for key, thr, msg in (("loss_spikes", 0, "loss spikes"), ("grad_spikes", 0, "gradient-norm spikes")):
            v = r.get(key)
            if v is not None and not pd.isna(v) and v > thr:
                flags.append(f"{int(v)} {msg}")
        v = r.get("mlp_dead_frac_final_max")
        if v is not None and not pd.isna(v) and v > 0.01:
            flags.append(f"dead MLP units: up to {v:.1%} of a layer")
        ok = df[(df["status"] == "ok") & (df["trial_id"] != int(trial_id))]
        if len(ok) >= 5:
            z = []
            for f in FEATURES:
                if f in df.columns and pd.api.types.is_numeric_dtype(df[f]) and not pd.isna(r.get(f)):
                    col = ok[f].dropna()
                    if len(col) >= 5 and col.std() > 0:
                        z.append((f, (r[f] - col.mean()) / col.std(), r[f], col.median()))
            z.sort(key=lambda t: -abs(t[1]))
            for f, zz, v, med in z[:6]:
                if abs(zz) >= 2:
                    flags.append(f"{f} = {v:.4g} (z={zz:+.1f}; median of other ok trials {med:.4g})")
        else:
            flags.append("(fewer than 5 other successful trials: no z-scores yet)")
        return f"trial {trial_id} ({r['source']}, val_bpb={r['val_bpb']}):\n- " + ("\n- ".join(flags) if flags else "nothing unusual")

    def t_surrogate(self, action="report", configs=None) -> str:
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.model_selection import KFold, cross_val_predict
        df = self._trials()
        ok = df[df["status"] == "ok"].copy()
        hps = [c for c in df.columns if c.isupper()]
        if len(ok) < 8:
            return f"need >= 8 successful trials, have {len(ok)}"
        X_cfg = _encode(ok[hps])
        y = ok["val_bpb"].to_numpy()
        model = lambda: GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05,
                                                  subsample=0.8, random_state=0)
        if action == "predict":
            if not configs:
                return "give configs to predict"
            best = ok.loc[ok["val_bpb"].idxmin(), hps].to_dict()
            rows = pd.DataFrame([{**best, **c} for c in configs])[hps]
            m = model().fit(X_cfg, y)
            pred = m.predict(_encode(rows, like=X_cfg))
            cv = _cv_mae(model, X_cfg, y)
            return (f"config-only surrogate (n={len(y)}, CV MAE {cv:.4f} vs mean-baseline "
                    f"{np.mean(np.abs(y - y.mean())):.4f}):\n" +
                    "\n".join(f"  config {i}: predicted val_bpb {p:.4f}" for i, p in enumerate(pred)))
        feats = [f for f in FEATURES if f in ok.columns and ok[f].notna().mean() > 0.8]
        X_dyn = pd.concat([X_cfg, ok[feats].fillna(ok[feats].median())], axis=1)
        base = np.mean(np.abs(y - y.mean()))
        mae_cfg = _cv_mae(model, X_cfg, y)
        mae_dyn = _cv_mae(model, X_dyn, y)
        imp = pd.Series(model().fit(X_dyn, y).feature_importances_, index=X_dyn.columns).sort_values(ascending=False)
        return (f"surrogates on {len(y)} successful trials (5-fold CV mean absolute error, lower = better):\n"
                f"  predict the mean (baseline): {base:.4f}\n  (a) config only:            {mae_cfg:.4f}\n"
                f"  (b) config + dynamics:       {mae_dyn:.4f}\n"
                f"Note: (b) sees dynamics recorded DURING the trial, so it explains results; only (a) can screen "
                f"untried configs.\nMost important inputs of (b):\n" +
                "\n".join(f"  {k}: {v:.3f}" for k, v in imp.head(10).items()))

    def t_get_cma_state(self) -> str:
        s = self.cma_state()
        if not s.get("initialised"):
            return "CMA-ES has not built its distribution yet (it needs its first generation)."
        s = {k: v for k, v in s.items() if k != "covariance"}
        return json.dumps(s, indent=1, default=str)

    def t_read_notes(self, file="both") -> str:
        keys = ["findings", "scratchpad"] if file == "both" else [file]
        return "\n\n".join(f"=== {k} ===\n{self.notes.read(k)}" for k in keys)

    def t_write_notes(self, file, mode, text) -> str:
        return self.notes.write(file, text, mode, author=self.author)

    def t_run_python(self, code) -> str:
        res = run_python(code, self.store.run_dir, {k: str(v) for k, v in self.store.reference_runs.items()})
        self.calls.append({"code": code, **res})
        return f"[exit {res['exit_code']}, {res['seconds']} s]\n{res['output']}"


def _encode(df: pd.DataFrame, like: pd.DataFrame | None = None) -> pd.DataFrame:
    out = pd.get_dummies(df, columns=[c for c in df.columns if df[c].dtype == object or str(df[c].dtype) in ("str", "string")],
                         dtype=float)
    if like is not None:
        out = out.reindex(columns=like.columns, fill_value=0.0)
    return out.astype(float)


def _cv_mae(model_fn, X, y) -> float:
    from sklearn.model_selection import KFold, cross_val_predict
    k = min(5, len(y))
    pred = cross_val_predict(model_fn(), X, y, cv=KFold(k, shuffle=True, random_state=0))
    return float(np.mean(np.abs(pred - y)))
