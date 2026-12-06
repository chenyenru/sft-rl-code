"""Figures for the SFT-vs-RLVR allocation question on Gemma 4 E4B (OpenR1-Math).

Reads only local result files (no bucket access) and writes vector PDFs (plus PNG previews) next to this script.
Run from anywhere:  python3 experiments/gemma4-e4b/openr1-sftrl/figures/sft_vs_rlvr/make_figs.py

  fig1_failure_modes   how base-SFT samples end (truncated / stopped with bad format / well-formed) vs SFT epochs
  fig2_sft_scaling     accuracy vs SFT updates on AIME 2026, MATH-500 Level 5, GSM8K-Platinum
  fig3_math_levels     MATH-500 accuracy by difficulty level
  fig4_start_point     base+SFT vs E4B-it on the hard-math dev set (same protocol for every model)
  fig5_rl_census       per-problem pass counts (k of 8) on 512 RL-pool problems: SFT checkpoint vs E4B-it
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path.home() / ".claude/skills/figure-guide/scripts"))
from paper_style import apply_style, round_ticks, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]                      # experiments/gemma4-e4b/openr1-sftrl
RUNS = EXP / "runs"
MAIN = RUNS / "gemma4-e4b-openr1-sftrl-20261112"
MATH500_HF = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl")))
assert MATH500_HF, "pinned HF MATH-500 snapshot not in the local cache"

VIOLET, BLUE, TERRA = "#483e8c", "#1b76d2", "#dc8969"
GREEN = "#5a9e6f"
UPD_26K, UPD_60K = 202, 468               # updates per epoch at global batch 128 (26K and 60K sets)


def load(p):
    return json.load(open(p))


def evalfile(label):
    """Main-protocol (e4b-openr1-math-benchmarks-v1) result for a label."""
    cands = {
        "base": MAIN / "results/eval-base.json",
        "cooldown": RUNS / "gemma4-e4b-sft26k-cooldown/results/eval-full-fp32w-const-lr3e-5-cooldown202-f10.json",
        "itsft": RUNS / "gemma4-e4b-it-sft26k-eval/results/eval-itsft-ep1.json",
    }
    if label in cands:
        return load(cands[label])
    if label.startswith("sft60k"):
        return load(RUNS / f"gemma4-e4b-sft60k-eval/results/eval-{label}.json")
    return load(MAIN / f"results/eval-{label}.json")


PROTOCOL = "062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805"


def bench(label, b):
    d = evalfile(label)
    sha = d.get("protocol_sha256")
    sha = sha[0] if isinstance(sha, list) else sha
    assert sha == PROTOCOL, (label, sha)
    return d["benchmarks"][b]


# ---------------------------------------------------------------- MATH-500 levels from per-problem counts
def math_levels():
    """problem_id -> level, matching eval/benchmarks.jsonl to the HF MATH-500 test split by problem text."""
    hf = [json.loads(l) for l in open(MATH500_HF[0])]
    lv = {r["problem"].strip(): int(r["level"]) for r in hf}
    rows = [json.loads(l) for l in open(EXP / "eval/benchmarks.jsonl")]
    out = {r["problem_id"]: lv[r["problem"].strip()] for r in rows if r["source"] == "math500"}
    assert len(out) == 500
    return out


PP_LABEL = {"cooldown": "full-fp32w-const-lr3e-5-cooldown202-f10", "itsft": "itsft-ep1"}   # names in the counts file


def per_problem_math(label):
    """(sorted ids, correct counts, n) for MATH-500 from analysis/per_problem_counts.json."""
    import hashlib
    pc = load(MAIN / "analysis/per_problem_counts.json")[PP_LABEL.get(label, label)]["math500"]
    rows = [json.loads(l) for l in open(EXP / "eval/benchmarks.jsonl")]
    ids = sorted(r["problem_id"] for r in rows if r["source"] == "math500")
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == pc["ids_sha256"], label
    return ids, np.array(pc["correct"], float), pc["n"]


def acc_se(correct, n):
    p = correct / n
    return 100 * p.mean(), 100 * p.std(ddof=1) / np.sqrt(len(p))


def level_acc(label, level, levels):
    ids, c, n = per_problem_math(label)
    m = np.array([levels[i] == level for i in ids])
    return acc_se(c[m], n)


# ---------------------------------------------------------------- figures
def fig1_failure_modes():
    labels = ["base"] + [f"full-fp32w-const-lr3e-5-ep{k}" for k in range(1, 7)] + ["cooldown"]
    ticks = ["Base", "1", "2", "3", "4", "5", "6", "6+CD"]
    benches = [("aime26", "AIME 2026"), ("math500", "MATH-500"), ("gsm8k_platinum", "GSM8K-Platinum")]
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.35), sharey=True)
    x = np.arange(len(labels))
    for ax, (b, title) in zip(axes, benches):
        tr = np.array([bench(l, b)["truncated"] for l in labels]) * 100
        fv = np.array([bench(l, b)["format_valid"] for l in labels]) * 100
        bad = 100 - tr - fv
        acc = np.array([bench(l, b)["accuracy"] for l in labels]) * 100
        ax.bar(x, tr, 0.75, color=TERRA, label="Truncated at 16K tokens")
        ax.bar(x, bad, 0.75, bottom=tr, color="#f1cdbd", label="Stopped, malformed answer")
        ax.bar(x, fv, 0.75, bottom=tr + bad, color="#c9d9ee", label="Well-formed answer")
        ax.plot(x, acc, "o-", color="black", ms=3.5, lw=1.0, label="Accuracy")
        ax.set_xticks(x, ticks)
        ax.set_title(title)
        ax.set_xlim(-0.6, len(x) - 0.4)
        ax.set_xlabel("SFT epoch (26K, LR 3e-5)")
    round_ticks(axes[0], "y", ticks=[0, 25, 50, 75, 100])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Share of samples (%)")
    h, l = axes[0].get_legend_handles_labels()
    h, l = h[1:] + h[:1], l[1:] + l[:1]
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(w_pad=0.6)
    return fig


def fig2_sft_scaling(levels):
    runs = {
        "26K, constant 3e-5": (VIOLET, "o", [(202 * k, f"full-fp32w-const-lr3e-5-ep{k}") for k in range(1, 7)]),
        "26K, cosine 6e-5 (3 ep)": (BLUE, "s", [(202 * k, f"full-fp32w-lr6e-5-ep{k}") for k in range(1, 4)]),
        "60K, constant 3e-5": (TERRA, "D", [(UPD_60K * k, f"sft60k-ep{k}") for k in range(1, 4)]),
    }
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.45))
    panels = [("aime26", "AIME 2026 (avg@16)", [0, 2, 4, 6, 8]),
              ("l5", "MATH-500 Level 5 (134 problems)", [0, 10, 20, 30, 40]),
              ("gsm8k_platinum", "GSM8K-Platinum", [0, 25, 50, 75, 100])]
    for ax, (b, title, yt) in zip(axes, panels):
        def val(label):
            if b == "l5":
                return level_acc(label, 5, levels)   # KeyError if a label has no counts: no silent gaps
            r = bench(label, b)
            return 100 * r["accuracy"], 100 * r["accuracy_se"]
        base = val("base")
        for name, (col, mk, pts) in runs.items():
            xs, ys, es = [0], [base[0]], [base[1]]
            for u, lab in pts:
                v = val(lab)
                if v is not None:
                    xs.append(u); ys.append(v[0]); es.append(v[1])
            ax.errorbar(xs, ys, yerr=es, color=col, marker=mk, ms=3.5, lw=1.2, capsize=1.5, elinewidth=0.7, label=name)
        cd = val("cooldown")
        if cd is not None:
            ax.errorbar([1414], [cd[0]], yerr=[cd[1]], color="black", marker="*", ms=7, ls="none", capsize=1.5,
                        elinewidth=0.7, label="26K const. 6 ep + cooldown")
        it = val("itsft")
        if it[0] <= yt[-1]:
            ax.axhline(it[0], color=GREEN, ls="--", lw=1.0, label="E4B-it + 26K SFT")
        else:   # far above this axis: note the value instead of a line
            ax.text(0.03, 0.95, f"E4B-it + SFT: {it[0]:.1f}%\n(off axis)", transform=ax.transAxes, va="top",
                    ha="left", color=GREEN)
        ax.set_title(title)
        ax.set_xlabel("SFT updates (batch 128)")
        ax.set_xticks([0, 500, 1000, 1500])
        ax.set_xlim(-60, 1550)
        round_ticks(ax, "y", ticks=yt)
        ax.set_ylim(yt[0] - 0.02 * (yt[-1] - yt[0]), yt[-1])   # small margin so markers at 0 are not clipped
        ax.grid(True, axis="both")
    axes[0].set_ylabel("Accuracy (%)")
    h, l = axes[2].get_legend_handles_labels()
    order = [1, 2, 3, 4, 0]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(w_pad=0.8)
    return fig


def fig3_math_levels(levels):
    series = [("base", "Base (no SFT)", "#9a9a9a", "o"),
              ("full-fp32w-const-lr3e-5-ep1", "26K const. 3e-5, 1 ep (202 upd.)", "#b6aee0", "o"),
              ("full-fp32w-const-lr3e-5-ep3", "26K const. 3e-5, 3 ep (606 upd.)", "#7d72c4", "o"),
              ("full-fp32w-const-lr3e-5-ep6", "26K const. 3e-5, 6 ep (1,212 upd.)", VIOLET, "o"),
              ("full-fp32w-lr6e-5-ep3", "26K cosine 6e-5, 3 ep (606 upd.)", BLUE, "s")]
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    L = [1, 2, 3, 4, 5]
    for lab, name, col, mk in series:
        v = [level_acc(lab, l, levels) for l in L]
        ax.errorbar(L, [a for a, _ in v], yerr=[e for _, e in v], color=col, marker=mk, ms=3.5, lw=1.2, capsize=1.5,
                    elinewidth=0.7, label=name)
    ax.set_xticks(L, [f"L{l}\n({sum(1 for v in levels.values() if v == l)})" for l in L])
    ax.set_xlabel("MATH level (problems)")
    ax.set_ylabel("MATH-500 accuracy (%)")
    round_ticks(ax, "y", ticks=[0, 25, 50, 75, 100])
    ax.set_ylim(0, 100)
    ax.grid(True)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.4)
    fig.tight_layout()
    return fig


def fig4_start_point():
    D = RUNS / "gemma4-e4b-hardmath-dev/results"
    rows = [("eval-full-fp32w-const-lr3e-5-ep1.json", "Base +\nSFT 202", "#b6aee0"),
            ("eval-full-fp32w-lr6e-5-ep3.json", "Base +\nSFT 606", "#7d72c4"),
            ("eval-gemma4-e4b-sft26k-cooldown--full-fp32w-const-lr3e-5-cooldown202-f10.json", "Base +\nSFT 1,414", VIOLET),
            ("eval-gemma4-e4b-it-sft26k--it-base.json", "E4B-it", TERRA),
            ("eval-gemma4-e4b-it-sft26k--itsft-ep1.json", "E4B-it +\nSFT 267", GREEN)]
    panels = [("math_l5_dev", "MATH Level 5 dev (400 problems)"), ("aime_hist_dev", "AIME 1983–2025 dev (155 problems)")]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.3), sharey=True)
    x = np.arange(len(rows))
    for ax, (b, title) in zip(axes, panels):
        for i, (f, name, col) in enumerate(rows):
            d = load(D / f)
            assert d["schema"] == "e4b-hardmath-dev-v1"
            r = d["benchmarks"][b]
            a, e = 100 * r["accuracy"], 100 * r["accuracy_se"]
            ax.bar(i, a, 0.7, color=col, yerr=e, capsize=2, error_kw=dict(lw=0.7, capthick=0.7))
            ax.text(i, a + e + 1.5, f"{a:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, [n for _, n, _ in rows])
        ax.set_xlabel("Model (SFT updates)")
        ax.set_title(title)
        ax.set_xlim(-0.6, len(x) - 0.4)
    round_ticks(axes[0], "y", ticks=[0, 25, 50, 75, 100])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Accuracy (%)")
    fig.tight_layout(w_pad=0.8)
    return fig


def fig5_rl_census():
    C = RUNS / "gemma4-e4b-rl-census/results"
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    k = np.arange(9)
    w = 0.4
    for off, (f, name, col) in zip([-w / 2, w / 2], [("census-sft.json", "Base + SFT (606 upd.)", BLUE),
                                                     ("census-it.json", "E4B-it", TERRA)]):
        c = load(C / f)
        assert c["problems"] == 512 and c["samples_per_problem"] == 8
        # correct_finished: a truncated sample gets zero reward under the RL design, so it is not a success here.
        i = c["per_problem_fields"].index("correct_finished")
        cnt = np.bincount([v[i] for v in c["per_problem"].values()], minlength=9)
        share = 100 * cnt / cnt.sum()
        mixed = share[1:8].sum()
        ax.bar(k + off, share, w, color=col, label=f"{name}: {mixed:.0f}% mixed")
    ax.axvspan(0.5, 7.5, color="#eeeeee", zorder=0)
    ax.text(4, 47, "mixed: nonzero GRPO advantage", ha="center", va="top", fontsize=8)
    ax.set_xticks(k)
    ax.set_xlabel("Correct samples out of 8")
    ax.set_ylabel("Share of problems (%)")
    round_ticks(ax, "y", ticks=[0, 10, 20, 30, 40, 50])
    ax.set_ylim(0, 52)
    ax.set_xlim(-0.6, 8.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.86), handlelength=1.2)
    fig.tight_layout()
    return fig


def main():
    font = apply_style(9)
    print("font:", font)
    levels = math_levels()
    for name, fn in [("fig1_failure_modes", fig1_failure_modes),
                     ("fig2_sft_scaling", lambda: fig2_sft_scaling(levels)),
                     ("fig3_math_levels", lambda: fig3_math_levels(levels)),
                     ("fig4_start_point", fig4_start_point),
                     ("fig5_rl_census", fig5_rl_census)]:
        fig = fn()
        print(save_figure(fig, HERE / name, png=True, dpi=200))
        plt.close(fig)


if __name__ == "__main__":
    main()
