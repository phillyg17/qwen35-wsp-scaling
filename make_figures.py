"""
Generate Publication-Quality Vector Figures (PDF + 300 DPI PNG) directly from
saved JSON artifacts across:
  - results/                  (frozen exploratory 4x2 factorial series)
  - results/v2_uniform/       (harmonized rerun + bs1_sensitivity + bs1_base_controls + chat_if)
  - results/v3_preregistered/ (timestamped preregistered zero-overlap bs=1 confirmation)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_EXP = os.path.join(ROOT, "results")
RES_V2 = os.path.join(ROOT, "results", "v2_uniform")
RES_V3 = os.path.join(ROOT, "results", "v3_preregistered")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

SIZES = ["0.8B", "2B", "4B", "9B"]
SIZES_NUM = np.array([0.8, 2.0, 4.0, 9.0])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cccccc",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_fig(fig, stem):
    pdf = os.path.join(FIG_DIR, f"{stem}.pdf")
    png = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf & .png")


def make_fig1_geometry():
    mlp_er, dn_er, fa_er, dl_vals = [], [], [], []
    mlp_dw, dn_dw, fa_dw, emb_dw = [], [], [], []

    for sz in SIZES:
        d_exp = load_json(os.path.join(RES_EXP, f"qwen35_{sz.lower()}_inst.json"))
        s = d_exp["diagnostics"]["summary"]
        L = d_exp["diagnostics"]["num_layers"]
        H = d_exp["diagnostics"]["hidden_size"]
        dl_vals.append(H / L)
        mlp_er.append(s["mean_mlp_down_erank_frac"])
        dn_er.append(s["mean_deltanet_out_erank_frac"])
        fa_er.append(s["mean_fullattn_out_erank_frac"])

        tv = load_json(os.path.join(RES_V2, f"task_vector_{sz}.json"))
        bm = tv["diff_stats"]["by_module"]
        mlp_dw.append(bm["mlp"] * 100.0)
        dn_dw.append(bm["linear_deltanet"] * 100.0)
        fa_dw.append(bm["full_attn"] * 100.0)
        emb_dw.append(bm["embeddings"] * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x = np.arange(len(SIZES))

    # Panel A: Normalized Effective Rank vs Aspect Ratio d/L
    ax1.plot(x, mlp_er, "o-", color="#1b9e77", lw=2.3, ms=7, label="MLP down_proj (erank/d)")
    ax1.plot(x, dn_er, "s-", color="#d95f02", lw=2.3, ms=7, label="DeltaNet out_proj (erank/d)")
    ax1.plot(x, fa_er, "^-", color="#7570b3", lw=2.3, ms=7, label="FullAttn o_proj (erank/d)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Qwen3.5-{s}\n(d/L={dl:.1f})" for s, dl in zip(SIZES, dl_vals)], fontsize=9.0)
    ax1.set_ylim(0.32, 0.89)
    ax1.set_ylabel("Normalized Effective Rank (erank / d)")
    ax1.set_title("A. Effective Rank and Width-to-Depth Ratio")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: Base -> Instruct Relative ||dW||/||W||
    w = 0.20
    ax2.bar(x - 1.5*w, mlp_dw, w, color="#1b9e77", label="MLP (down/gate/up)")
    ax2.bar(x - 0.5*w, emb_dw, w, color="#66a61e", alpha=0.85, label="Embeddings / Head")
    ax2.bar(x + 0.5*w, fa_dw, w, color="#7570b3", label="FullAttn (q/k/v/o)")
    ax2.bar(x + 1.5*w, dn_dw, w, color="#d95f02", label="DeltaNet (linear_attn)")
    for i in range(len(SIZES)):
        ratio = mlp_dw[i] / max(fa_dw[i], 1e-6)
        ax2.text(x[i] - 1.5*w, mlp_dw[i] + 0.22, f"{ratio:.2f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1b9e77")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Qwen3.5-{s}" for s in SIZES])
    ax2.set_ylim(0, 10.6)
    ax2.set_ylabel("Relative Post-Training Shift ||ΔW|| / ||W|| (%)")
    ax2.set_title("B. MLP Relative Weight Shift Exceeds Attention")
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "fig1_geometry")


def make_fig2_single_model_null():
    fams = ["residual_gain", "attn_decay", "spectral", "rys"]
    fam_labels = ["Residual\nGain", "Attn /\nDecay", "Spectral\n(LASER)", "Layer Loop\n(RYS)"]
    rows_labels = []
    mat = []
    sig_mat = []
    rys_base_ppl, rys_inst_ppl = [], []

    for sz in SIZES:
        for var, v_lbl in [("base", "Base"), ("inst", "Inst")]:
            d = load_json(os.path.join(RES_EXP, f"qwen35_{sz.lower()}_{var}.json"))
            rows_labels.append(f"{sz} {v_lbl}")
            r_vals, r_sig = [], []
            for f in fams:
                agg = d["test_selected"][f]["test_comparison"]["aggregate_all"]
                r_vals.append(agg["delta_acc"] * 100.0)
                r_sig.append(agg["mcnemar_p"] < 0.05)
            mat.append(r_vals)
            sig_mat.append(r_sig)
            wt_rys = d["test_selected"]["rys"]["test_comparison"]["wikitext2"]["delta_ppl"]
            if var == "base":
                rys_base_ppl.append(wt_rys)
            else:
                rys_inst_ppl.append(wt_rys)

    mat = np.array(mat)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    norm = TwoSlopeNorm(vmin=-2.1, vcenter=0.0, vmax=1.0)
    im = ax1.imshow(mat, cmap="RdBu", norm=norm, aspect="auto")
    ax1.set_xticks(np.arange(len(fams)))
    ax1.set_xticklabels(fam_labels, fontsize=9.5)
    ax1.set_yticks(np.arange(len(rows_labels)))
    ax1.set_yticklabels(rows_labels, fontsize=9.5)
    ax1.set_title("A. Exploratory Single-Model TEST ΔAcc (0 / 32 Sig. Gains)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            star = "*" if sig_mat[i][j] else ""
            txt = f"{mat[i, j]:+.2f}%{star}"
            color = "white" if mat[i, j] < -1.1 else "#111111"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=8.8, fontweight="bold" if star else "normal", color=color)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("TEST Δ Micro Accuracy (pp)")

    # Panel B: RYS WikiText-2 PPL penalty vs scale
    x = np.arange(len(SIZES))
    w = 0.34
    ax2.bar(x - w/2, rys_base_ppl, w, color="#4e79a7", label="Base (RYS ΔWT2 PPL)")
    ax2.bar(x + w/2, rys_inst_ppl, w, color="#e15759", label="Instruct (RYS ΔWT2 PPL)")
    for i in range(len(SIZES)):
        ax2.text(x[i] - w/2, rys_base_ppl[i] + 0.08, f"+{rys_base_ppl[i]:.2f}", ha="center", fontsize=8.3, color="#2c4f75")
        ax2.text(x[i] + w/2, rys_inst_ppl[i] + 0.08, f"+{rys_inst_ppl[i]:.2f}", ha="center", fontsize=8.3, color="#a82c2e")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Qwen3.5-{s}" for s in SIZES])
    ax2.set_ylim(0, 4.15)
    ax2.set_ylabel("WikiText-2 Perplexity Penalty (ΔPPL, lower is better)")
    ax2.set_title("B. RYS Perplexity Penalty Shrinks With Scale")
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.8)

    fig.tight_layout()
    save_fig(fig, "fig2_single_model_null")


def make_fig3_scaling_law():
    bs1_sum = load_json(os.path.join(RES_V2, "bs1_sensitivity", "test_bs1_summary.json"))
    v3_sum = load_json(os.path.join(RES_V3, "FRESH_CONFIRMATION_SUMMARY.json"))

    v2_orig_y, v2_orig_lo, v2_orig_hi = [], [], []
    v2_bs1_y, v2_bs1_lo, v2_bs1_hi = [], [], []
    v2_wt2_pct = []
    for row in bs1_sum["per_size"]:
        oa, ba = row["orig_agg"], row["bs1_agg"]
        v2_orig_y.append(oa["delta_acc"] * 100)
        v2_orig_lo.append((oa["delta_acc"] - oa["ci95_lo"]) * 100)
        v2_orig_hi.append((oa["ci95_hi"] - oa["delta_acc"]) * 100)
        v2_bs1_y.append(ba["delta_acc"] * 100)
        v2_bs1_lo.append((ba["delta_acc"] - ba["ci95_lo"]) * 100)
        v2_bs1_hi.append((ba["ci95_hi"] - ba["delta_acc"]) * 100)
        tv = load_json(os.path.join(RES_V2, f"task_vector_{row['size']}.json"))
        v2_wt2_pct.append(tv["test_comparison"]["wikitext2"]["rel_ppl_pct"])

    v3_y, v3_lo, v3_hi, v3_wt2_pct = [], [], [], []
    for row in v3_sum["per_size"]:
        a = row["aggregate_all"]
        v3_y.append(a["delta_acc"] * 100)
        v3_lo.append((a["delta_acc"] - a["ci95_lo"]) * 100)
        v3_hi.append((a["ci95_hi"] - a["delta_acc"]) * 100)
        v3_wt2_pct.append(row["wikitext2_fresh"]["rel_ppl_pct"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5))
    logx = np.log10(SIZES_NUM)
    dx = 0.032

    bo = bs1_sum["paired_slope_bootstrap"]["original_batched"]
    bb = bs1_sum["paired_slope_bootstrap"]["exact_bs1"]
    bv3 = v3_sum["paired_slope_bootstrap"]

    ax1.axhline(0, color="#666666", lw=1.0, ls="--")
    ax1.errorbar(logx - dx, v2_orig_y, yerr=[v2_orig_lo, v2_orig_hi], fmt="o--", color="#4e79a7", capsize=3.5, lw=1.8, ms=6,
                 label=f"v2 Harmonized Batched (n=3,572): {bo['slope_pp_per_10x']:+.2f} pp/10× [{bo['ci95_lo']:+.2f}, {bo['ci95_hi']:+.2f}]")
    ax1.errorbar(logx, v2_bs1_y, yerr=[v2_bs1_lo, v2_bs1_hi], fmt="s-", color="#1b9e77", capsize=3.5, lw=2.2, ms=6.5,
                 label=f"v2 Exact bs=1 (n=3,572): {bb['slope_pp_per_10x']:+.2f} pp/10× [{bb['ci95_lo']:+.2f}, {bb['ci95_hi']:+.2f}]")
    ax1.errorbar(logx + dx, v3_y, yerr=[v3_lo, v3_hi], fmt="D-", color="#d95f02", capsize=3.5, lw=2.3, ms=6.5,
                 label=f"v3 Preregistered Fresh bs=1 (n=2,498): {bv3['slope_pp_per_10x']:+.2f} pp/10× [{bv3['ci95_lo']:+.2f}, {bv3['ci95_hi']:+.2f}]")

    ax1.set_xticks(logx)
    ax1.set_xticklabels([f"Qwen3.5-{s}" for s in SIZES])
    ax1.set_ylim(-1.20, 3.75)
    ax1.set_ylabel("Aggregate TEST Δ Accuracy vs Instruct (pp)")
    ax1.set_title("A. Diminishing Accuracy Gain With Scale (95% Paired CIs)")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel B: Scale-Invariant WT2 PPL Recovery (%)
    x = np.arange(len(SIZES))
    w = 0.34
    ax2.bar(x - w/2, [-v for v in v2_wt2_pct], w, color="#1b9e77", label="v2 WT2 Test Chunks 0–99 (100/100 improved)")
    ax2.bar(x + w/2, [-v for v in v3_wt2_pct], w, color="#d95f02", label="v3 Unseen WT2 Chunks 100–199 (100/100 improved)")
    for i in range(len(SIZES)):
        ax2.text(x[i] - w/2, -v2_wt2_pct[i] + 0.25, f"{v2_wt2_pct[i]:.1f}%", ha="center", fontsize=8.3, color="#126e52", fontweight="bold")
        ax2.text(x[i] + w/2, -v3_wt2_pct[i] + 0.25, f"{v3_wt2_pct[i]:.1f}%", ha="center", fontsize=8.3, color="#9e4400", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Qwen3.5-{s}" for s in SIZES])
    ax2.set_ylim(0, 14.5)
    ax2.set_ylabel("WikiText-2 Perplexity Reduction (% lower PPL)")
    ax2.set_title("B. Perplexity Recovery Persists Across All Scales (0.8B–9B)")
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    save_fig(fig, "fig3_scaling_law")


def make_fig4_tax_and_chat():
    three_way = load_json(os.path.join(RES_V2, "bs1_base_controls", "base_bs1_three_way_summary.json"))

    tax_acc = [-r["inst_minus_base_pp"] for r in three_way["per_size"]]
    rec_acc = [r["edit_minus_inst_pp"] for r in three_way["per_size"]]
    acc_rec_pct = [r["acc_tax_recovered_pct"] for r in three_way["per_size"]]
    ppl_rec_pct = [r["ppl_tax_recovered_pct"] for r in three_way["per_size"]]

    if_base, if_inst, if_edit = [], [], []
    comb_base, comb_inst, comb_edit = [], [], []
    for sz in SIZES:
        cd = load_json(os.path.join(RES_V2, f"chat_if_{sz}.json"))
        if_base.append(cd["results"]["base"]["custom_if_40"]["acc"] * 100)
        if_inst.append(cd["results"]["instruct"]["custom_if_40"]["acc"] * 100)
        if_edit.append(cd["results"]["tv_asym_fa1.10_mlp0.75_dn0.80"]["custom_if_40"]["acc"] * 100)
        comb_base.append(cd["results"]["base"]["combined_acc"] * 100)
        comb_inst.append(cd["results"]["instruct"]["combined_acc"] * 100)
        comb_edit.append(cd["results"]["tv_asym_fa1.10_mlp0.75_dn0.80"]["combined_acc"] * 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5))
    x = np.arange(len(SIZES))
    w = 0.34

    # Panel A: Exact bs=1 Alignment Tax vs Recovery
    ax1.bar(x - w/2, tax_acc, w, color="#e15759", alpha=0.88, label="Observed Base − Instruct Gap (pp)")
    ax1.bar(x + w/2, rec_acc, w, color="#1b9e77", label="tv_asym Recovery (Edit − Inst, pp)")
    for i in range(len(SIZES)):
        ax1.text(x[i] - w/2, tax_acc[i] + 0.09, f"{tax_acc[i]:.2f}", ha="center", fontsize=8.3, color="#a82c2e")
        ax1.text(x[i] + w/2, rec_acc[i] + 0.09, f"+{rec_acc[i]:.2f}\n({acc_rec_pct[i]:.0f}%)", ha="center", fontsize=8.0, color="#126e52", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Qwen3.5-{s}\n(PPL rec: {p:.0f}%)" for s, p in zip(SIZES, ppl_rec_pct)], fontsize=8.8)
    ax1.set_ylim(0, 4.85)
    ax1.set_ylabel("Completion Accuracy Tax / Recovery (pp, bs=1)")
    ax1.set_title("A. Base–Instruct Gaps and Edit Gains (bs=1)")
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.3)

    # Panel B: 5,000-Token Chat & Custom-IF-40 Control
    w3 = 0.25
    ax2.bar(x - w3, if_base, w3, color="#bab0ac", label="Base (Custom-IF-40)")
    ax2.bar(x,      if_inst, w3, color="#4e79a7", label="Instruct (Custom-IF-40)")
    ax2.bar(x + w3, if_edit, w3, color="#1b9e77", label="tv_asym (Custom-IF-40)")
    # Overlay combined score markers
    ax2.plot(x - w3, comb_base, "o", color="#555555", ms=5.5, label="Combined (IF+Chat-GSM8K)")
    ax2.plot(x,      comb_inst, "o", color="#1f3b5c", ms=5.5)
    ax2.plot(x + w3, comb_edit, "o", color="#0c5c43", ms=5.5)
    for i in range(len(SIZES)):
        ax2.text(x[i] + w3, if_edit[i] - 4.5, f"{if_edit[i]:.1f}%", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Qwen3.5-{s}" for s in SIZES])
    ax2.set_ylim(35, 102)
    ax2.set_ylabel("Accuracy (%) [Bars: IF-40 | Dots: Combined]")
    ax2.set_title("B. Chat & Custom-IF-40 Control (max_tokens=5000 GSM)")
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=7.9, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig4_tax_and_chat")


if __name__ == "__main__":
    make_fig1_geometry()
    make_fig2_single_model_null()
    make_fig3_scaling_law()
    make_fig4_tax_and_chat()
    print("All 4 publication figures generated cleanly in", FIG_DIR)
