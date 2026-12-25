"""One description of the live dataset, used by the tools, the sandbox and the agents' prompts."""

STEPS_COLUMNS = {
    "trial_id": "trial number",
    "step": "optimizer step (0-based). Steps 0-10 include torch.compile warm-up and are not timed",
    "progress": "fraction of the 300 s training budget used before this step (0..1); LR schedule depends on it",
    "train_time": "training seconds used so far",
    "dt": "seconds this step took (recording time excluded)",
    "tok_per_sec": "training throughput of this step",
    "loss": "training loss of the last micro-batch of this step (noisy)",
    "smooth_loss": "exponential moving average of loss (beta 0.9, bias-corrected); use this for curves",
    "lrm": "learning-rate multiplier from the warmup/warmdown schedule (1.0 = full LR)",
    "muon_momentum": "momentum of the Muon optimizer (0.85 -> 0.95 over the first 300 steps)",
    "muon_weight_decay": "weight decay applied to matrices this step (WEIGHT_DECAY * (1 - progress))",
    "epoch": "data epoch",
    "grad_norm": "global L2 norm of all gradients (before the optimizer step)",
    "grad_norm_<group>": "gradient norm per parameter group: muon_matrices, lm_head, wte, value_embeds, "
                         "resid_lambdas, x0_lambdas",
}

TENSORS_COLUMNS = {
    "trial_id": "trial number",
    "step": "step of the snapshot (every 10 steps)",
    "name": "parameter name, e.g. transformer.h.3.attn.c_q.weight",
    "layer": "transformer block index (0 = first); -1 for wte/lm_head",
    "kind": "attn.c_q, attn.c_k, attn.c_v, attn.c_proj, attn.ve_gate, mlp.c_fc, mlp.c_proj, wte, lm_head, "
            "value_embed, resid_lambdas / x0_lambdas (the whole per-layer scalar vectors), "
            "resid_lambda / x0_lambda (one row per layer, value in w_mean)",
    "w_rms": "root-mean-square of the weights after the step",
    "w_absmax": "largest absolute weight",
    "w_mean": "mean weight (for resid_lambda / x0_lambda: the scalar's value)",
    "g_rms": "RMS of the gradient",
    "g_absmax": "largest absolute gradient entry",
    "u_rms": "RMS of the update (weights after minus before this step)",
    "u_ratio": "||update|| / ||weights||: the relative change of the tensor in this step. There is NO fixed "
               "healthy range here (Muon matrices move ~3-4%/step early in the default config); judge it by "
               "comparing trials: what values did the good trials have?",
    "g_mom_cos": "cosine between gradient and optimizer momentum: high = consistent direction, ~0 = noise",
}

PROBES_COLUMNS = {
    "trial_id": "trial number",
    "step": "step of the probe (step 0 = initialisation, then every 50 steps, plus the final step)",
    "tag": "init | periodic | final",
    "layer": "-1 = whole-model row (probe_loss etc.); 0..L-1 = per-layer row",
    "probe_loss": "loss on a FIXED validation batch, the same in every trial (comparable across trials)",
    "pred_entropy": "mean entropy of the next-token prediction (nats); ln(8192)=9.01 is uniform",
    "logit_absmax_mean": "mean of the largest |logit| per position (softcap is 15)",
    "top1_acc": "next-token top-1 accuracy on the probe batch",
    "resid_rms": "RMS of the residual stream after this block",
    "attn_out_rms": "RMS of this block's attention output",
    "mlp_out_rms": "RMS of this block's MLP output",
    "mlp_hidden_rms": "RMS of the MLP hidden activations (relu^2)",
    "mlp_zero_frac": "fraction of MLP hidden activations that are zero",
    "mlp_dead_frac": "fraction of MLP units that are zero for EVERY probe token (dead units)",
    "attn_entropy_mean": "mean attention entropy over heads (nats); high = diffuse, low = sharp/focused",
    "attn_entropy_min": "entropy of the sharpest head",
    "attn_entropy_max": "entropy of the most diffuse head",
}

TRIALS_COLUMNS = {
    "trial_id": "trial number (0 = the fixed baseline config)",
    "source": "who chose the config: baseline | cma | llm | cma_fallback",
    "status": "ok | oom | diverged | crash | timeout",
    "val_bpb": "final validation bits-per-byte (LOWER IS BETTER); empty for failed trials",
    "training_seconds": "timed training seconds (~300)",
    "budget_cost": "training-budget seconds charged to this trial",
    "peak_vram_gb": "peak GPU memory of the trial",
    "num_steps": "optimizer steps done in 300 s (bigger models / batches -> fewer steps)",
    "tok_per_sec": "final training throughput",
    "<HP NAME>": "every hyperparameter has its own column (DEPTH, MATRIX_LR, ...)",
    "<feature>": "per-trial dynamics features, see FEATURES",
}

FEATURES = {
    "loss_at_10": "smooth training loss when 10% of the budget was used",
    "loss_at_25": "... at 25%",
    "loss_at_50": "... at 50%",
    "loss_at_75": "... at 75%",
    "loss_final": "smooth training loss at the end",
    "early_slope": "loss decrease per unit progress between 10% and 25% (bigger = faster early learning)",
    "late_slope": "loss decrease per unit progress over the last 20% (bigger = still improving at the end, "
                  "i.e. under-trained)",
    "loss_spikes": "number of steps where loss jumped >15% above its recent median (instability)",
    "loss_noise": "std of (loss - smooth_loss) over the second half",
    "grad_norm_median": "median global gradient norm",
    "grad_norm_max": "max global gradient norm (after step 10)",
    "grad_spikes": "steps where grad norm exceeded 3x its recent median",
    "u_ratio_matrices_early": "median update/weight ratio of the transformer matrices over the first 20% of steps",
    "u_ratio_matrices_late": "same over the last 20% of steps",
    "u_ratio_max_early": "largest update/weight ratio of any tensor in the first 20% of steps",
    "u_ratio_layer0_early": "median update/weight ratio of block 0 matrices, first 20% of steps",
    "u_ratio_lastlayer_early": "same for the last block",
    "u_ratio_lm_head": "median update/weight ratio of lm_head",
    "u_ratio_wte": "median update/weight ratio of the token embedding",
    "g_mom_cos_matrices": "median cosine(gradient, momentum) of the matrices",
    "w_rms_growth": "median over matrices of final w_rms / first recorded w_rms",
    "probe_loss_mid": "probe loss at the probe closest to 50% of the steps",
    "probe_loss_final": "probe loss at the end of training (close to val loss)",
    "probe_gap": "probe_loss_final - loss_final (positive = training loss lower than held-out loss)",
    "top1_acc_final": "probe top-1 accuracy at the end",
    "mlp_dead_frac_final_max": "largest dead-unit fraction over layers at the end",
    "mlp_dead_frac_final_mean": "mean dead-unit fraction over layers at the end",
    "attn_entropy_final_mean": "mean attention entropy over layers at the end",
    "attn_entropy_final_min": "smallest per-layer mean attention entropy at the end",
    "resid_growth": "residual-stream RMS of the last block / first block at the end",
}


def data_dictionary_markdown() -> str:
    def table(title, cols):
        return f"### {title}\n" + "\n".join(f"- `{k}`: {v}" for k, v in cols.items()) + "\n"
    return "\n".join([
        "# Live training-dynamics dataset\n",
        "Updated after every trial. One row per trial in `trials`; raw per-step dynamics per trial.\n",
        table("trials (one row per trial)", TRIALS_COLUMNS),
        table("FEATURES (per-trial columns in trials, computed from the dynamics)", FEATURES),
        table("steps (every optimizer step)", STEPS_COLUMNS),
        table("tensors (every 10 steps, one row per weight tensor)", TENSORS_COLUMNS),
        table("probes (every 50 steps, fixed validation batch)", PROBES_COLUMNS),
    ])
