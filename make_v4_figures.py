"""Generate publication-quality figures for v4_thinking (Option A, 32K standard)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "results" / "v4_thinking" / "V4_THINKING_SUMMARY.json"
FIG_DIR = ROOT / "figures"

SIZES = ["0.8B", "2B", "4B", "9B"]
X_VALS = np.array([0.8, 2.0, 4.0, 9.0])
BENCHMARKS = [
    ("math500", "MATH-500 (n=480)"),
    ("ifeval", "Official IFEval (n=521)"),
    ("humaneval_plus", "HumanEval+ (n=150)"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def make_fig5(res: dict):
    """Fig 5: Paired edit gain (thinking=off vs thinking=on) across 0.8B -> 9B with 95% CIs."""
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.0), dpi=300)
    by_sb = {(c["size"], c["benchmark"]): c for c in res["cells"]}

    c_off = "#64748b"   # Slate gray for thinking=off
    c_on = "#2563eb"    # Royal blue for thinking=on

    for ax, (b, title) in zip(axes[:3], BENCHMARKS):
        y_off, lo_off, hi_off = [], [], []
        y_on, lo_on, hi_on = [], [], []
        stars_on = []
        for sz in SIZES:
            c = by_sb[(sz, b)]
            go = c["edit_gain_off"]
            gn = c["edit_gain_on"]
            y_off.append(go["diff_pp"])
            lo_off.append(go["diff_pp"] - go["boot_ci95_pp"][0])
            hi_off.append(go["boot_ci95_pp"][1] - go["diff_pp"])
            y_on.append(gn["diff_pp"])
            lo_on.append(gn["diff_pp"] - gn["boot_ci95_pp"][0])
            hi_on.append(gn["boot_ci95_pp"][1] - gn["diff_pp"])
            stars_on.append(gn["sig_holm_05"])

        ax.axhline(0.0, color="#94a3b8", lw=1.0, ls="--", zorder=1)
        if b == "ifeval":
            ax.axhline(-4.0, color="#dc2626", lw=1.0, ls=":", zorder=1, label="NI margin (-4.0 pp)")

        # Slight x-jitter on log scale so error bars never overlap
        x_off = X_VALS * 0.94
        x_on = X_VALS * 1.06

        ax.errorbar(
            x_off, y_off, yerr=[lo_off, hi_off],
            fmt="o--", color=c_off, capsize=3.5, lw=1.6, ms=5.5, label="Thinking OFF", zorder=3,
        )
        ax.errorbar(
            x_on, y_on, yerr=[lo_on, hi_on],
            fmt="s-", color=c_on, capsize=3.5, lw=2.0, ms=6.0, label="Thinking ON", zorder=4,
        )

        for x, y, hi, star in zip(x_on, y_on, hi_on, stars_on):
            if star:
                ax.text(x, y + hi + 0.8, "*", color=c_on, ha="center", va="bottom", fontsize=13, fontweight="bold")

        ax.set_xscale("log")
        ax.set_xticks(X_VALS)
        ax.set_xticklabels(SIZES)
        ax.set_xlim(0.62, 11.5)
        if b == "math500":
            ax.set_ylim(-9.0, 18.8)
        ax.set_title(title)
        ax.set_xlabel("Model Size (Parameters)")
        if b == "math500":
            ax.set_ylabel("Paired Edit Gain (tv_asym − Instruct, pp)")
        ax.grid(axis="y", alpha=0.22)

    # Panel 4: Equal-benchmark-weight composite
    ax = axes[3]
    y_off, lo_off, hi_off = [], [], []
    y_on, lo_on, hi_on = [], [], []
    for sz in SIZES:
        co = res["composites_by_size"][sz]
        v_off = co["off"]["equal_weight_pp"]
        ci_off = co["off"]["equal_weight_ci95_pp"]
        v_on = co["on"]["equal_weight_pp"]
        ci_on = co["on"]["equal_weight_ci95_pp"]
        y_off.append(v_off)
        lo_off.append(v_off - ci_off[0])
        hi_off.append(ci_off[1] - v_off)
        y_on.append(v_on)
        lo_on.append(v_on - ci_on[0])
        hi_on.append(ci_on[1] - v_on)

    ax.axhline(0.0, color="#94a3b8", lw=1.0, ls="--", zorder=1)
    ax.errorbar(
        X_VALS * 0.94, y_off, yerr=[lo_off, hi_off],
        fmt="o--", color=c_off, capsize=3.5, lw=1.6, ms=5.5, label="Thinking OFF", zorder=3,
    )
    ax.errorbar(
        X_VALS * 1.06, y_on, yerr=[lo_on, hi_on],
        fmt="s-", color="#0f766e", capsize=3.5, lw=2.1, ms=6.2, label="Thinking ON (Composite)", zorder=4,
    )
    sl_on = res["scaling_slopes"]["on"]["composite_equal_benchmark_weight"]
    ax.text(
        0.96, 0.96,
        f"ON slope: {sl_on['slope_pp_per_10x']:+.2f} pp/10×\n95% CI [{sl_on['boot_ci95_pp_per_10x'][0]:+.2f}, {sl_on['boot_ci95_pp_per_10x'][1]:+.2f}]",
        transform=ax.transAxes, va="top", ha="right", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0fdfa", ec="#0f766e", alpha=0.90),
    )
    ax.set_xscale("log")
    ax.set_xticks(X_VALS)
    ax.set_xticklabels(SIZES)
    ax.set_xlim(0.62, 11.5)
    ax.set_title("Equal-Weight Composite")
    ax.set_xlabel("Model Size (Parameters)")
    ax.grid(axis="y", alpha=0.22)

    # Shared clean legend
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=9.5)
    fig.suptitle(
        "v4_thinking (Option A, 32K Budget): Frozen Task-Vector Edit Gains Under Thinking OFF vs. ON",
        y=1.09, fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_v4_thinking_interaction.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig6(res: dict):
    """Fig 6: Failure-mode rescue (32K cutoffs) & thinking-token compression under thinking=on."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=300)
    by_sb = {(c["size"], c["benchmark"]): c for c in res["cells"]}

    # Panel A: MATH-500 & IFEval 32K cutoff rates (Instruct vs tv_asym, thinking=on)
    x = np.arange(len(SIZES))
    w = 0.20
    m_inst = [by_sb[(sz, "math500")]["telemetry"]["instruct_on"]["hit_cap_rate"] * 100.0 for sz in SIZES]
    m_edit = [by_sb[(sz, "math500")]["telemetry"]["edited_on"]["hit_cap_rate"] * 100.0 for sz in SIZES]
    i_inst = [by_sb[(sz, "ifeval")]["telemetry"]["instruct_on"]["hit_cap_rate"] * 100.0 for sz in SIZES]
    i_edit = [by_sb[(sz, "ifeval")]["telemetry"]["edited_on"]["hit_cap_rate"] * 100.0 for sz in SIZES]

    ax1.bar(x - 1.5 * w, m_inst, width=w, color="#fca5a5", edgecolor="#991b1b", label="MATH-500 Instruct")
    ax1.bar(x - 0.5 * w, m_edit, width=w, color="#dc2626", edgecolor="#7f1d1d", label="MATH-500 tv_asym")
    ax1.bar(x + 0.5 * w, i_inst, width=w, color="#93c5fd", edgecolor="#1e40af", label="IFEval Instruct")
    ax1.bar(x + 1.5 * w, i_edit, width=w, color="#2563eb", edgecolor="#1e3a8a", label="IFEval tv_asym")
    ax1.set_xticks(x)
    ax1.set_xticklabels(SIZES)
    ax1.set_ylabel("32,768-Token Cutoff Rate (%)")
    ax1.set_xlabel("Model Size (Parameters)")
    ax1.set_title("(a) 32K Thinking-Loop Cutoff Reduction (Thinking ON)")
    ax1.legend(loc="upper right", fontsize=8.3)
    ax1.grid(axis="y", alpha=0.22)

    # Panel B: Mean thinking-token % change (tv_asym vs Instruct) across all 3 benchmarks
    w2 = 0.25
    colors = {"math500": "#dc2626", "ifeval": "#2563eb", "humaneval_plus": "#0f766e"}
    labels = {"math500": "MATH-500", "ifeval": "Official IFEval", "humaneval_plus": "HumanEval+"}
    offsets = {"math500": -w2, "ifeval": 0.0, "humaneval_plus": w2}
    ax2.axhline(0.0, color="#64748b", lw=1.0, ls="--", zorder=1)
    for b in ("math500", "ifeval", "humaneval_plus"):
        pcts = [by_sb[(sz, b)]["thinking_token_change_on"]["pct_change"] for sz in SIZES]
        bars = ax2.bar(x + offsets[b], pcts, width=w2, color=colors[b], alpha=0.88, label=labels[b], zorder=3)
        for rect, val in zip(bars, pcts):
            va = "bottom" if val >= 0 else "top"
            dy = 1.0 if val >= 0 else -1.2
            ax2.text(rect.get_x() + rect.get_width() / 2.0, val + dy, f"{val:+.0f}%", ha="center", va=va, fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(SIZES)
    ax2.set_ylabel("Mean Generated Token Change (%Δ vs. Instruct)")
    ax2.set_xlabel("Model Size (Parameters)")
    ax2.set_title("(b) Thinking-Mode Token Length Change (Thinking ON)")
    ax2.set_ylim(-26, 60)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.22)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig6_v4_thinking_efficiency.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    res = json.loads(SUMMARY_PATH.read_text())
    make_fig5(res)
    make_fig6(res)
    print("Generated figures/fig5_v4_thinking_interaction.{pdf,png} and fig6_v4_thinking_efficiency.{pdf,png}")


if __name__ == "__main__":
    main()
