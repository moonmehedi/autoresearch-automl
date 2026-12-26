"""Draws the Moon-Tune methodology figure (docs/figures/methodology.png / .pdf / .svg).

    python3 docs/figures/make_methodology_figure.py      (needs only matplotlib)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

C = {  # fill, edge
    "data": ("#E3EEFB", "#2F6DB5"), "agent": ("#FDEBD8", "#C76B12"), "notes": ("#FFF6CC", "#B38F00"),
    "cma": ("#E7F3E7", "#2E7D32"), "train": ("#EFE6F7", "#6A3D9A"), "arm": ("#F4F4F4", "#777777"),
}
INK = "#222222"

fig, ax = plt.subplots(figsize=(15, 9.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 74)
ax.axis("off")


def box(x0, y0, x1, y1, kind, title, body, title_size=12.5, body_size=9.6):
    fill, edge = C[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=fill, ec=edge, lw=1.8))
    ax.text((x0 + x1) / 2, y1 - 1.6, title, ha="center", va="top", fontsize=title_size, fontweight="bold",
            color=edge)
    ax.text(x0 + 1.0, y1 - 5.0, body, ha="left", va="top", fontsize=body_size, color=INK, linespacing=1.35)


def arrow(p, q, label="", kind="data", lx=0.0, ly=0.0, rad=0.0, size=9.2, ha="center"):
    edge = C[kind][1]
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.8, color=edge,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, ha=ha, va="center", fontsize=size,
                color=edge, style="italic",
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.95))


ax.text(50, 72.6, "Moon-Tune: hyperparameter optimisation by agents that study the training dynamics",
        ha="center", va="center", fontsize=15, fontweight="bold", color=INK)
ax.text(50, 69.6, "One loop per trial n.  The agents get no hand-written analysis: they query the raw dynamics "
        "of trials 0..n-1 themselves, write their own code and keep their own notes.",
        ha="center", va="center", fontsize=10.5, color="#444444")

# ---- boxes -----------------------------------------------------------------------------------------
box(1, 24, 23, 56, "data", "Live dataset",
    "grows after every trial\n\n"
    "trials table: config, val_bpb,\n  status, 30 dynamics features\n"
    "steps (every step):\n  loss, LR, gradient norms\n"
    "tensors (every 10 steps):\n  per weight tensor: update/\n  weight ratio, gradient RMS\n"
    "probes (every 50 steps, fixed\n  batch): probe loss, dead\n  units, attention entropy\n"
    "checkpoints: 0/25/50/75/100 %")

box(28, 44, 52, 66, "agent", "Analyst agent (LLM)",
    "runs after every trial\n\n"
    "- compares the newest trial with all\n  earlier ones\n"
    "- tests, refines or drops findings\n"
    "- searches HP -> dynamics -> val_bpb\n"
    "- 11 tools + run_python (own code)\n"
    "- ends with a short summary")

box(58, 50, 79, 66, "notes", "Shared notes (files)",
    "findings.md\n  confirmed patterns + evidence\n"
    "scratchpad.md\n  hypotheses, open questions,\n  what to try or avoid next")

box(28, 15, 52, 33, "cma", "CMA-ES",
    "proposes a candidate config x_n\n"
    "learns from EVERY result,\n  including the agents' configs\n"
    "its state (mean, step size,\n  covariance) is one of the tools")

box(58, 15, 79, 42, "agent", "Strategist agent (LLM)",
    "runs on decision turns\n\n"
    "reads summary + notes, checks\n  the evidence with the tools\n"
    "decides who picks trial n:\n"
    "  'cma': train CMA-ES's x_n\n"
    "  'llm': train its own config\n"
    "submits config + reason +\n  expected outcome")

box(83.5, 22, 99.8, 50, "train", "Training worker",
    "NanoChat GPT (~50M)\n"
    "300 s training per trial\n"
    "RTX 5090, separate PC\n\n"
    "recorder in train.py:\n"
    "  only reads the model;\n"
    "  recording time is not\n  budget time\n\n"
    "score: val_bpb\n  (lower = better)", body_size=9.3)

# ---- arrows ----------------------------------------------------------------------------------------
arrow((23, 52), (28, 56), "query:\ntools +\nown code", "data", lx=-2.2, ly=3.8, size=8.8)
arrow((52, 58), (58, 58), "writes", "notes", ly=1.5)
arrow((68.5, 50), (68.5, 42), "reads", "notes", lx=2.8)
arrow((47, 43.6), (60, 42.2), "summary", "agent", lx=0.5, ly=1.6, rad=-0.15)
arrow((52, 24), (58, 24), "x_n", "cma", ly=1.5)
arrow((23, 28), (28, 24), "every\nval_bpb", "cma", lx=-2.4, ly=-3.0, size=8.8)
arrow((79, 32), (84, 34), "config n\n+ reason", "agent", lx=0.0, ly=4.0, size=8.8)
# result loop along the bottom: worker -> live dataset
edge = C["train"][1]
ax.plot([91.75, 91.75, 12], [22, 11, 11], color=edge, lw=1.8, solid_capstyle="butt")
ax.add_patch(FancyArrowPatch((12, 11), (12, 24), arrowstyle="-|>", mutation_scale=16, lw=1.8, color=edge,
                             shrinkA=0, shrinkB=2))
ax.text(52, 11, "result + raw dynamics + checkpoints of trial n  ->  live dataset  ->  next trial",
        ha="center", va="center", fontsize=10, color=edge, style="italic", bbox=dict(fc="white", ec="none", pad=0.8))

# ---- arms ------------------------------------------------------------------------------------------
arms = [("Arm A: cma_es", "CMA-ES picks every config; no agents.\nBaseline, and the first dynamics dataset."),
        ("Arm C: agent_fixed", "After a 10-trial warm-up the Strategist must\npropose every 3rd trial; CMA-ES otherwise."),
        ("Arm D: agent_decide", "After the warm-up the Strategist decides on\nevery trial: CMA-ES's candidate or its own.")]
for i, (t, b) in enumerate(arms):
    x0 = 1 + i * 33.2
    fill, aedge = C["arm"]
    ax.add_patch(FancyBboxPatch((x0, 0.5), 31.6, 6.8, boxstyle="round,pad=0.2,rounding_size=0.8",
                                fc=fill, ec=aedge, lw=1.2))
    ax.text(x0 + 1, 5.6, t, ha="left", va="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.text(x0 + 1, 2.6, b, ha="left", va="center", fontsize=9, color=INK, linespacing=1.25)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"methodology.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight", facecolor="white")
print("wrote", OUT / "methodology.png")
