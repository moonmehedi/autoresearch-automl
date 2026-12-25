"""Training-dynamics recorder for NanoChat (train.py). Moon-Tune's data source.

It is switched on only when the environment variable MOONTUNE_DYN_DIR is set; without it train.py runs
exactly as before. It only READS the model: it never changes weights, gradients, data order or the RNG,
so the training run itself is unchanged.

What it writes into MOONTUNE_DYN_DIR (raw, one JSON object per line, flushed as it goes, so an OOM or a
NaN abort still leaves everything recorded up to that point):

  meta.json       config, model shape, parameter counts, recorder settings
  steps.jsonl     EVERY step: loss, smoothed loss, LR multiplier, Muon momentum, weight decay, step time,
                  tokens/s, global gradient norm and gradient norm per parameter group
  tensors.jsonl   every `tensor_every` steps, one row per weight tensor (q, k, v, o, fc, proj, embeddings,
                  lm_head, ...): weight RMS/absmax/mean, gradient RMS/absmax, update RMS, update/weight
                  ratio, cosine(gradient, optimizer momentum). Also the per-layer residual lambdas.
  probes.jsonl    every `probe_every` steps (and at init and the end), on a FIXED validation batch that is
                  the same in every trial: probe loss, prediction entropy, logit size, and per layer the
                  residual-stream RMS, attention/MLP output RMS, dead/zero MLP units, attention entropy
  checkpoints/    bf16 weights at init, 25 %, 50 %, 75 % of the time budget and at the end, so any other
                  quantity (activations, spectra, ...) can be recomputed later from the weights and the
                  fixed probe batch

Timing rule: nothing here runs inside the timed part of a step (train.py's t0..t1), except the weight
snapshot needed for update norms; train.py measures that snapshot and subtracts it from the step time.
So recording costs wall-clock time but never training-budget time.

Naming rule: no ALL_CAPS module-level literals in this file or in the lines it adds to train.py,
because Moon-Tune's search-space builder turns every ALL_CAPS literal in train.py into a hyperparameter.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import re
import time

import torch
import torch.nn.functional as F

_layer_re = re.compile(r"^transformer\.h\.(\d+)\.(attn|mlp)\.(\w+)\.weight$")
_ve_re = re.compile(r"^value_embeds\.(\d+)\.weight$")


def _name_to_layer_kind(name: str) -> tuple[int, str]:
    m = _layer_re.match(name)
    if m:
        return int(m.group(1)), f"{m.group(2)}.{m.group(3)}"
    m = _ve_re.match(name)
    if m:
        return int(m.group(1)), "value_embed"
    if name == "transformer.wte.weight":
        return -1, "wte"
    if name == "lm_head.weight":
        return -1, "lm_head"
    return -1, name


def _env_int(key: str, default: int) -> int:
    v = os.environ.get(key)
    return int(v) if v not in (None, "") else default


def from_env(model, optimizer, meta: dict):
    """Return a recorder if MOONTUNE_DYN_DIR is set, else None (train.py then runs unrecorded)."""
    out_dir = os.environ.get("MOONTUNE_DYN_DIR")
    if not out_dir:
        return None
    return DynRecorder(
        model, optimizer, out_dir, meta,
        tensor_every=_env_int("MOONTUNE_TENSOR_EVERY", 10),
        probe_every=_env_int("MOONTUNE_PROBE_EVERY", 50),
        save_checkpoints=_env_int("MOONTUNE_CHECKPOINTS", 1) == 1,
        probe_rows=_env_int("MOONTUNE_PROBE_ROWS", 2),
    )


class DynRecorder:
    def __init__(self, model, optimizer, out_dir, meta, tensor_every=10, probe_every=50,
                 save_checkpoints=True, probe_rows=2):
        self.model = model                    # the UNCOMPILED module (shares parameters with the compiled one)
        self.optimizer = optimizer
        self.out_dir = out_dir
        self.tensor_every = max(1, tensor_every)
        self.probe_every = max(1, probe_every)
        self.save_checkpoints = save_checkpoints
        self.probe_rows = probe_rows
        os.makedirs(out_dir, exist_ok=True)
        self.ckpt_dir = os.path.join(out_dir, "checkpoints")
        if save_checkpoints:
            os.makedirs(self.ckpt_dir, exist_ok=True)

        self.named = [(n, p) for n, p in model.named_parameters()]
        self.params = [p for _, p in self.named]
        self.layer_kind = [_name_to_layer_kind(n) for n, _ in self.named]
        self.group_of = {}                    # param -> group label for per-group grad norms
        self.momentum_of = {}                 # param -> (state key, index or None) to find its momentum
        for g in optimizer.param_groups:
            for i, p in enumerate(g["params"]):
                self.group_of[p] = self._group_label(p, g)
                self.momentum_of[p] = (g["kind"], g["params"][0], i)

        self._before = None
        self._probe_x = self._probe_y = None
        self._ckpt_fracs = [0.25, 0.5, 0.75]
        self._ckpt_done = set()
        self._closed = False
        self._recorded_steps = 0
        self.overhead_s = 0.0                 # wall-clock time spent recording (not training time)
        self.overhead_by_part = {"steps": 0.0, "tensors": 0.0, "probes": 0.0, "checkpoints": 0.0}

        self.f_steps = open(os.path.join(out_dir, "steps.jsonl"), "a", buffering=1)
        self.f_tensors = open(os.path.join(out_dir, "tensors.jsonl"), "a", buffering=1)
        self.f_probes = open(os.path.join(out_dir, "probes.jsonl"), "a", buffering=1)
        self.meta = dict(meta)
        self.meta.update({
            "recorder": {"tensor_every": self.tensor_every, "probe_every": self.probe_every,
                         "checkpoints": save_checkpoints, "probe_rows": probe_rows,
                         "checkpoint_fracs": [0.0] + self._ckpt_fracs + [1.0]},
            "tensors": [{"name": n, "layer": lk[0], "kind": lk[1], "shape": list(p.shape),
                         "group": self.group_of.get(p)} for (n, p), lk in zip(self.named, self.layer_kind)],
            "status": "running",
            "started_at": time.time(),
        })
        self._write_meta()
        atexit.register(self.close, "process exit")

    # ---- setup -------------------------------------------------------------------------------------

    def _group_label(self, p, g) -> str:
        if g["kind"] == "muon":
            return "muon_matrices"
        name = next(n for n, q in self.named if q is p)
        if name.startswith("lm_head"):
            return "lm_head"
        if name.startswith("transformer.wte"):
            return "wte"
        if name.startswith("value_embeds"):
            return "value_embeds"
        if name == "resid_lambdas":
            return "resid_lambdas"
        if name == "x0_lambdas":
            return "x0_lambdas"
        return "other"

    def set_probe_batch(self, tokenizer, make_dataloader, seq_len):
        """Fixed probe batch: the first `probe_rows` rows of the validation stream (identical every trial)."""
        loader = make_dataloader(tokenizer, self.probe_rows, seq_len, "val")
        x, y, _ = next(loader)
        self._probe_x, self._probe_y = x.clone(), y.clone()
        del loader

    def start(self):
        """Record the state at initialisation (step 0, before any update)."""
        t0 = time.time()
        self._timed("checkpoints", self._save_checkpoint, "init")
        self._timed("probes", self._probe, step=0, tag="init")
        self.overhead_s += time.time() - t0

    def _timed(self, part, fn, *args, **kwargs):
        t = time.time()
        out = fn(*args, **kwargs)
        self.overhead_by_part[part] += time.time() - t
        return out

    # ---- per step ------------------------------------------------------------------------------------

    def tensor_step(self, step: int) -> bool:
        return step % self.tensor_every == 0

    @torch.no_grad()
    def snapshot_before_update(self):
        """Called inside the timed region just before optimizer.step(); train.py subtracts its time."""
        self._before = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def after_step(self, step: int, progress: float, scalars: dict):
        """Called after the timed region and BEFORE zero_grad (gradients are still there)."""
        t0 = time.time()
        row = {"step": step, "progress": progress, "wall": round(t0, 3)}
        row.update(scalars)
        row.update(self._grad_norms())
        self.f_steps.write(json.dumps(row) + "\n")
        self.overhead_by_part["steps"] += time.time() - t0
        if self._before is not None:
            self._timed("tensors", self._tensor_stats, step)
            self._before = None
        if step > 0 and step % self.probe_every == 0:
            self._timed("probes", self._probe, step=step, tag="periodic")
        for frac in self._ckpt_fracs:
            if progress >= frac and frac not in self._ckpt_done:
                self._ckpt_done.add(frac)
                self._timed("checkpoints", self._save_checkpoint, f"p{int(frac * 100):02d}_step{step}")
        self._recorded_steps += 1
        self.overhead_s += time.time() - t0

    def _grad_norms(self) -> dict:
        by_group = {}
        for p in self.params:
            if p.grad is None:
                continue
            by_group.setdefault(self.group_of.get(p, "other"), []).append(p.grad)
        out, labels, sq = {}, [], []
        for label, grads in by_group.items():
            norms = torch._foreach_norm(grads)
            labels.append(label)
            sq.append(torch.stack([n.float() ** 2 for n in norms]).sum())
        if not sq:
            return {"grad_norm": None}
        vals = torch.stack(sq).tolist()
        for label, v in zip(labels, vals):
            out[f"grad_norm_{label}"] = math.sqrt(v)
        out["grad_norm"] = math.sqrt(sum(vals))
        return out

    def _momentum(self, p):
        kind, first, idx = self.momentum_of.get(p, (None, None, None))
        if kind is None:
            return None
        state = self.optimizer.state.get(first if kind == "muon" else p, {})
        if kind == "muon":
            buf = state.get("momentum_buffer")
            return buf[idx] if buf is not None else None
        return state.get("exp_avg")

    @torch.no_grad()
    def _tensor_stats(self, step: int):
        stats = []                                  # flat list of 0-d tensors, one .tolist() at the end
        n_stats = 9
        for p, before in zip(self.params, self._before):
            w = p.detach().float()
            b = before.float()
            d = w - b
            g = p.grad.float() if p.grad is not None else None
            mom = self._momentum(p)
            nz = torch.tensor(float("nan"), device=w.device)
            w_norm_before = b.norm()
            if g is not None and mom is not None:
                mm = mom.float()
                cos = (g * mm).sum() / (g.norm() * mm.norm() + 1e-30)
            else:
                cos = nz
            stats += [
                w.pow(2).mean().sqrt(), w.abs().max(), w.mean(),
                g.pow(2).mean().sqrt() if g is not None else nz,
                g.abs().max() if g is not None else nz,
                d.pow(2).mean().sqrt(), d.norm() / (w_norm_before + 1e-30),
                cos,
                torch.tensor(float(w.numel()), device=w.device),
            ]
        vals = torch.stack([s.to(torch.float32).reshape(()) for s in stats]).tolist()
        lines = []
        for i, ((name, _), (layer, kind)) in enumerate(zip(self.named, self.layer_kind)):
            v = vals[i * n_stats:(i + 1) * n_stats]
            lines.append(json.dumps({
                "step": step, "name": name, "layer": layer, "kind": kind,
                "w_rms": v[0], "w_absmax": v[1], "w_mean": v[2], "g_rms": _nan_none(v[3]),
                "g_absmax": _nan_none(v[4]), "u_rms": v[5], "u_ratio": v[6], "g_mom_cos": _nan_none(v[7]),
            }))
        # per-layer residual scalars (tiny vectors; their values are informative on their own)
        for attr in ("resid_lambdas", "x0_lambdas"):
            t = getattr(self.model, attr, None)
            if t is not None:
                for layer, val in enumerate(t.detach().float().tolist()):
                    lines.append(json.dumps({"step": step, "name": f"{attr}[{layer}]", "layer": layer,
                                             "kind": attr[:-1], "w_mean": val}))
        self.f_tensors.write("\n".join(lines) + "\n")

    # ---- probe -------------------------------------------------------------------------------------

    @torch.no_grad()
    def _probe(self, step: int, tag: str):
        if self._probe_x is None:
            return
        # An explicit eager forward pass that mirrors GPT.forward / Block.forward / MLP.forward in train.py.
        # No hooks: registering hooks on modules that torch.compile traced can force a recompile (which
        # would cost seconds inside the timed region of the next step).
        model = self.model
        per_layer: dict[int, dict] = {}

        def rec(layer, key, value):
            per_layer.setdefault(layer, {})[key] = value

        def rms(t):
            return t.float().pow(2).mean().sqrt()

        idx = self._probe_x
        T = idx.size(1)
        cos_sin = model.cos[:, :T], model.sin[:, :T]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            x = model.transformer.wte(idx)
            x = F.rms_norm(x, (x.size(-1),))
            x0 = x
            for i, block in enumerate(model.transformer.h):
                x = model.resid_lambdas[i] * x + model.x0_lambdas[i] * x0
                ve = model.value_embeds[str(i)](idx) if str(i) in model.value_embeds else None
                a_in = F.rms_norm(x, (x.size(-1),))
                window = model.window_sizes[i]
                attn_out = block.attn(a_in, ve, cos_sin, window)
                ent = _attention_entropy(block.attn, a_in[:1], cos_sin, window[0])
                rec(i, "attn_entropy_mean", ent.mean())
                rec(i, "attn_entropy_min", ent.min())
                rec(i, "attn_entropy_max", ent.max())
                rec(i, "attn_out_rms", rms(attn_out))
                x = x + attn_out
                m_in = F.rms_norm(x, (x.size(-1),))
                h = F.relu(block.mlp.c_fc(m_in)).square()                   # MLP hidden units, (B, T, 4d)
                flat = h.reshape(-1, h.shape[-1])
                rec(i, "mlp_dead_frac", (flat.amax(dim=0) <= 0).float().mean())
                rec(i, "mlp_zero_frac", (flat <= 0).float().mean())
                rec(i, "mlp_hidden_rms", rms(flat))
                mlp_out = block.mlp.c_proj(h)
                rec(i, "mlp_out_rms", rms(mlp_out))
                x = x + mlp_out
                rec(i, "resid_rms", rms(x))
            x = F.rms_norm(x, (x.size(-1),))
            logits = model.lm_head(x).float()
            logits = 15 * torch.tanh(logits / 15)                           # same softcap as GPT.forward
        logp = F.log_softmax(logits, dim=-1)
        loss = F.nll_loss(logp.view(-1, logp.size(-1)), self._probe_y.view(-1), ignore_index=-1)
        pred_entropy = -(logp.exp() * logp).sum(-1).mean()
        top1 = (logp.argmax(-1) == self._probe_y).float().mean()
        summary = torch.stack([loss, pred_entropy, logits.abs().amax(-1).mean(), top1]).tolist()
        del logits, logp

        keys = sorted({k for d in per_layer.values() for k in d})
        flat = [per_layer[l].get(k, torch.tensor(float("nan"), device="cuda")).float().reshape(())
                for l in sorted(per_layer) for k in keys]
        vals = torch.stack(flat).tolist() if flat else []
        lines = [json.dumps({"step": step, "tag": tag, "layer": -1, "probe_loss": summary[0],
                             "pred_entropy": summary[1], "logit_absmax_mean": summary[2],
                             "top1_acc": summary[3]})]
        for li, layer in enumerate(sorted(per_layer)):
            row = {"step": step, "tag": tag, "layer": layer}
            for ki, k in enumerate(keys):
                row[k] = _nan_none(vals[li * len(keys) + ki])
            lines.append(json.dumps(row))
        self.f_probes.write("\n".join(lines) + "\n")

    # ---- checkpoints and end -----------------------------------------------------------------------

    def _save_checkpoint(self, tag: str):
        if not self.save_checkpoints:
            return
        sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in self.model.state_dict().items()}
        torch.save(sd, os.path.join(self.ckpt_dir, f"{tag}.pt"))

    def finish(self, step: int, extra: dict | None = None):
        """End of training (before the final evaluation): final probe and final checkpoint."""
        t0 = time.time()
        self._timed("probes", self._probe, step=step, tag="final")
        self._timed("checkpoints", self._save_checkpoint, f"final_step{step}")
        self.overhead_s += time.time() - t0
        self.meta.update(extra or {})
        self.close("finished")

    def close(self, reason: str = "closed"):
        if self._closed:
            return
        self._closed = True
        for f in (self.f_steps, self.f_tensors, self.f_probes):
            try:
                f.flush()
                f.close()
            except Exception:
                pass
        if self.meta.get("status") == "running":
            self.meta["status"] = reason
        self.meta["recorded_steps"] = self._recorded_steps
        self.meta["recorder_overhead_s"] = round(self.overhead_s, 2)
        self.meta["recorder_overhead_by_part_s"] = {k: round(v, 2) for k, v in self.overhead_by_part.items()}
        self.meta["ended_at"] = time.time()
        self._write_meta()

    def _write_meta(self):
        tmp = os.path.join(self.out_dir, "meta.json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.meta, f, indent=1, default=str)
        os.replace(tmp, os.path.join(self.out_dir, "meta.json"))


def _nan_none(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


@torch.no_grad()
def _attention_entropy(attn, x, cos_sin, window):
    """Per-head mean entropy (nats) of the causal sliding-window attention of `attn` on one sequence.

    Recomputes q, k exactly as CausalSelfAttention.forward does (rotary, then RMS norm), then the
    softmax over allowed keys, one head at a time to bound memory.
    """
    B, T, C = x.shape
    H, D = attn.n_head, attn.head_dim
    q = attn.c_q(x).view(B, T, H, D)
    k = attn.c_k(x).view(B, T, attn.n_kv_head, D)
    cos, sin = cos_sin
    d = D // 2

    def rot(t):
        t1, t2 = t[..., :d], t[..., d:]
        return torch.cat([t1 * cos + t2 * sin, t1 * (-sin) + t2 * cos], 3)

    q, k = rot(q), rot(k)
    q = F.rms_norm(q, (D,))
    k = F.rms_norm(k, (D,))
    idx = torch.arange(T, device=x.device)
    allowed = (idx[:, None] >= idx[None, :]) & (idx[:, None] - idx[None, :] <= window)
    rep = H // attn.n_kv_head
    out = []
    for h in range(H):
        qh = q[0, :, h, :].float()
        kh = k[0, :, h // rep, :].float()
        s = (qh @ kh.T) / math.sqrt(D)
        s = s.masked_fill(~allowed, float("-inf"))
        logp = torch.log_softmax(s, dim=-1)
        p = logp.exp()
        ent = -(p * torch.where(allowed, logp, torch.zeros_like(logp))).sum(-1)
        out.append(ent.mean())
    return torch.stack(out)
