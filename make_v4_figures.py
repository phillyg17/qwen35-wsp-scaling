"""Generate publication-quality figures for v4_thinking (Option A, 32K standard)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "results" / "v4_thinking" / "V4_THINKING_SUMMARY.json"
PART2_SUMMARY_PATH = ROOT / "results" / "v4_thinking" / "V4_PART2_SUMMARY.json"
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

    fig.text(0.5, -0.015, "Nominal 95% item-bootstrap intervals; * Holm p < 0.05 within the 24-test family.", ha="center", fontsize=8)

    # Shared clean legend
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=9.5)
    fig.suptitle(
        "Part 2 — first batch: edit benefits with thinking off and on",
        y=1.09, fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    fig.text(0.5, -0.06, "Corrected cap/closure scoring; original generations preserved. See PRESENTATION_REVIEW.md.",
             ha="center", fontsize=8, color="#475569")
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_v4_thinking_interaction.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig6(res: dict):
    """Fig 6: Token-limit hits and total output length under thinking=on."""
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
    ax1.set_title("(a) Token-limit hits (thinking on)")
    ax1.legend(loc="upper right", fontsize=8.3)
    ax1.grid(axis="y", alpha=0.22)

    # Panel B: Mean total output-token % change (tv_asym vs Instruct) across all 3 benchmarks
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
    ax2.set_title("(b) Total output length change (thinking on)")
    ax2.set_ylim(-26, 60)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.22)

    fig.tight_layout()
    fig.text(0.5, -0.06, "Corrected cap/closure scoring; original generations preserved. See PRESENTATION_REVIEW.md.",
             ha="center", fontsize=8, color="#475569")
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig6_v4_thinking_efficiency.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig7(res: dict):
    """Fig 7: Part 2 extension (MMLU-Pro Fresh, GPQA Diamond),
    Combined 5-Benchmark Composite (29,584 gens), and 32K Cutoff / Token Efficiency."""
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4), dpi=300)
    by_sb = {(c["size"], c["benchmark"]): c for c in res["cells"]}

    c_off = "#64748b"   # Slate gray for thinking=off
    c_on = "#2563eb"    # Royal blue for thinking=on
    c_comp = "#0f766e"  # Teal for 5-benchmark composite

    x_off = X_VALS * 0.94
    x_on = X_VALS * 1.06

    # Panels (a) and (b): MMLU-Pro Fresh and GPQA Diamond
    p2_panels = [
        (axes[0, 0], "mmlu_pro_v4", "(a) MMLU-Pro: 500 new questions", (-7.0, 14.5)),
        (axes[0, 1], "gpqa_diamond", "(b) GPQA Diamond (n=198, PhD Science)", (-15.0, 22.5)),
    ]
    for ax, b, title, ylim in p2_panels:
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
        ax.errorbar(
            x_off, y_off, yerr=[lo_off, hi_off],
            fmt="o--", color=c_off, capsize=3.5, lw=1.7, ms=5.8, label="Thinking OFF", zorder=3,
        )
        ax.errorbar(
            x_on, y_on, yerr=[lo_on, hi_on],
            fmt="s-", color=c_on, capsize=3.5, lw=2.1, ms=6.2, label="Thinking ON", zorder=4,
        )
        for x, y, hi, star in zip(x_on, y_on, hi_on, stars_on):
            if star:
                ax.text(x, y + hi + 0.7, "*", color=c_on, ha="center", va="bottom", fontsize=14, fontweight="bold")

        sl = res["part2_scaling_slopes"]["on"]["per_benchmark"][b]
        ax.text(
            0.97, 0.96,
            f"ON slope: {sl['slope_pp_per_10x']:+.2f} pp/10×\n95% CI [{sl['boot_ci95_pp_per_10x'][0]:+.2f}, {sl['boot_ci95_pp_per_10x'][1]:+.2f}]",
            transform=ax.transAxes, va="top", ha="right", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.32", fc="#eff6ff", ec=c_on, alpha=0.92),
        )

        ax.set_xscale("log")
        ax.set_xticks(X_VALS)
        ax.set_xticklabels(SIZES)
        ax.set_xlim(0.62, 11.5)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_xlabel("Model Size (Parameters)")
        ax.set_ylabel("Paired Edit Gain (tv_asym − Instruct, pp)")
        ax.grid(axis="y", alpha=0.22)

    # Panel (c): Combined 5-Benchmark Equal-Weight Composite
    ax = axes[1, 0]
    y_off, lo_off, hi_off = [], [], []
    y_on, lo_on, hi_on = [], [], []
    for sz in SIZES:
        co = res["combined_5bench_composites_by_size"][sz]
        v_off, ci_off = co["off"]["equal_weight_pp"], co["off"]["equal_weight_ci95_pp"]
        v_on, ci_on = co["on"]["equal_weight_pp"], co["on"]["equal_weight_ci95_pp"]
        y_off.append(v_off)
        lo_off.append(v_off - ci_off[0])
        hi_off.append(ci_off[1] - v_off)
        y_on.append(v_on)
        lo_on.append(v_on - ci_on[0])
        hi_on.append(ci_on[1] - v_on)

    ax.axhline(0.0, color="#94a3b8", lw=1.0, ls="--", zorder=1)
    ax.errorbar(
        x_off, y_off, yerr=[lo_off, hi_off],
        fmt="o--", color=c_off, capsize=3.5, lw=1.7, ms=5.8, label="Thinking OFF", zorder=3,
    )
    ax.errorbar(
        x_on, y_on, yerr=[lo_on, hi_on],
        fmt="s-", color=c_comp, capsize=3.5, lw=2.2, ms=6.4, label="Thinking ON (5-Bench Eq-Wt)", zorder=4,
    )
    sl5 = res["combined_5bench_scaling_slopes"]["on"]["composite_equal_benchmark_weight"]
    ax.text(
        0.97, 0.96,
        f"ON slope: {sl5['slope_pp_per_10x']:+.2f} pp/10×\n95% CI [{sl5['boot_ci95_pp_per_10x'][0]:+.2f}, {sl5['boot_ci95_pp_per_10x'][1]:+.2f}]",
        transform=ax.transAxes, va="top", ha="right", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.32", fc="#f0fdfa", ec=c_comp, alpha=0.92),
    )
    ax.set_xscale("log")
    ax.set_xticks(X_VALS)
    ax.set_xticklabels(SIZES)
    ax.set_xlim(0.62, 11.5)
    ax.set_ylim(-4.8, 11.5)
    ax.set_title("(c) Combined 5-Benchmark Composite (1,849 items/size)")
    ax.set_xlabel("Model Size (Parameters)")
    ax.set_ylabel("Equal-Weight Paired Gain (pp)")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.22)

    # Panel (d): Part 2 32K Cutoff Rate Reduction (Thinking ON) + Token %Δ annotations
    ax = axes[1, 1]
    x = np.arange(len(SIZES))
    w = 0.20
    m_inst = [by_sb[(sz, "mmlu_pro_v4")]["telemetry"]["instruct_on"]["hit_cap_rate"] * 100.0 for sz in SIZES]
    m_edit = [by_sb[(sz, "mmlu_pro_v4")]["telemetry"]["edited_on"]["hit_cap_rate"] * 100.0 for sz in SIZES]
    g_inst = [by_sb[(sz, "gpqa_diamond")]["telemetry"]["instruct_on"]["hit_cap_rate"] * 100.0 for sz in SIZES]
    g_edit = [by_sb[(sz, "gpqa_diamond")]["telemetry"]["edited_on"]["hit_cap_rate"] * 100.0 for sz in SIZES]
    m_tok = [by_sb[(sz, "mmlu_pro_v4")]["thinking_token_change_on"]["pct_change"] for sz in SIZES]
    g_tok = [by_sb[(sz, "gpqa_diamond")]["thinking_token_change_on"]["pct_change"] for sz in SIZES]

    ax.bar(x - 1.5 * w, m_inst, width=w, color="#93c5fd", edgecolor="#1e40af", label="MMLU-Pro Instruct")
    ax.bar(x - 0.5 * w, m_edit, width=w, color="#2563eb", edgecolor="#1e3a8a", label="MMLU-Pro tv_asym")
    ax.bar(x + 0.5 * w, g_inst, width=w, color="#fcd34d", edgecolor="#92400e", label="GPQA Instruct")
    ax.bar(x + 1.5 * w, g_edit, width=w, color="#d97706", edgecolor="#78350f", label="GPQA tv_asym")

    for i in range(len(SIZES)):
        ax.text(x[i] - 1.25 * w, max(m_inst[i], m_edit[i]) + 1.6, f"{m_tok[i]:+.0f}% tok",
                ha="center", va="bottom", fontsize=7.2, color="#1e3a8a", fontweight="bold")
        ax.text(x[i] + 1.05 * w, max(g_inst[i], g_edit[i]) + 1.6, f"{g_tok[i]:+.0f}% tok",
                ha="center", va="bottom", fontsize=7.2, color="#92400e", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(SIZES)
    ax.set_ylim(0, 92)
    ax.set_ylabel("32,768-Token Cutoff Rate (%)")
    ax.set_xlabel("Model Size (Parameters)")
    ax.set_title("(d) Token-limit hits and total output length (thinking on)")
    ax.legend(loc="upper right", fontsize=8.2)
    ax.grid(axis="y", alpha=0.22)

    fig.text(0.5, -0.025, "Nominal 95% item-bootstrap intervals; * Holm p < 0.05 within the 16-test extension family.", ha="center", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.015), fontsize=9.8)
    fig.suptitle(
        "Part 2 — extension and five-benchmark average (corrected scores)",
        y=1.055, fontsize=12.5, fontweight="bold",
    )
    fig.tight_layout()
    fig.text(0.5, -0.06, "Corrected cap/closure scoring; original generations preserved. See PRESENTATION_REVIEW.md.",
             ha="center", fontsize=8, color="#475569")
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig7_v4_part2_reasoning.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig8(res: dict):
    """Reader-facing overview of the five-benchmark average, from corrected primary scores."""
    fig, ax = plt.subplots(figsize=(8.3, 4.8), dpi=200)
    for mode, color, marker, offset, label in [
        ("off", "#64748b", "o", 0.96, "Thinking off"),
        ("on", "#0f766e", "s", 1.04, "Thinking on"),
    ]:
        cells = [res["combined_5bench_composites_by_size"][sz][mode] for sz in SIZES]
        y = np.array([c["equal_weight_pp"] for c in cells])
        ci = np.array([c["equal_weight_ci95_pp"] for c in cells])
        ax.errorbar(X_VALS * offset, y, yerr=[y-ci[:, 0], ci[:, 1]-y],
                    fmt=marker, linestyle="none", color=color, markersize=7,
                    capsize=5, elinewidth=2, label=label)
        for x, value in zip(X_VALS * offset, y):
            ax.annotate(f"{value:+.2f}", (x, value), xytext=(9, 0),
                        textcoords="offset points", va="center", fontsize=10, color=color)
    ax.axhline(0, color="#94a3b8", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks(X_VALS, SIZES)
    ax.set_xlim(.62, 13)
    ax.set_ylim(-5, 11)
    ax.set_xlabel("Model size (parameters)")
    ax.set_ylabel("Edited minus unedited score (percentage points)")
    ax.set_title("Part 2: the edit helps smaller models more with thinking on", pad=16)
    ax.grid(axis="y", alpha=.18)
    ax.legend(loc="upper right")
    fig.text(.12, .055, "Five benchmarks, each weighted equally. Bars: nominal 95% item-bootstrap intervals; one seed.", fontsize=8.5)
    fig.text(.12, .02, "Corrected cap/closure scores. Original grader-score summaries are archived separately.", fontsize=8.5, color="#475569")
    fig.tight_layout(rect=(0, .09, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig8_two_part_overview.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    res = json.loads(SUMMARY_PATH.read_text())
    make_fig5(res)
    make_fig6(res)
    if PART2_SUMMARY_PATH.exists():
        res_p2 = json.loads(PART2_SUMMARY_PATH.read_text())
        make_fig7(res_p2)
        make_fig8(res_p2)
        print("Generated Part 2 figures 5–8 as PDF and PNG")
    else:
        print("Generated figures/fig5_v4_thinking_interaction.{pdf,png} and fig6_v4_thinking_efficiency.{pdf,png}")


if __name__ == "__main__":
    main()
