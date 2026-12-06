"""Figures for the 2026-12-04 group meeting (work since 2026-11-27).

Reads only local result files (no bucket access). Writes vector PDFs plus PNG previews next to this script.
Run:  python3 experiments/gemma4-e4b/openr1-sftrl/figures/meeting_20261204/make_meeting_figs.py

  m1_headline        headline accuracy of key base-SFT checkpoints (cooldown is the new best)
  m2_paired_ablate   paired differences: packed vs unpacked, length cap vs random control
  m3_decontam        AIME 2026 accuracy before/after removing training-set overlaps
  m4_aime_gap        AIME 2026: E4B-it vs best SFT under several decoding settings
  m5_aime_loops      how AIME 2026 samples end (loop truncation, long truncation, finished wrong, correct)
  m6_codeforces      Codeforces held-out pass@1 and truncation per checkpoint
  m7_in_progress     training loss of the paused big SFT run and the OLMicro-2.7B SFT run; progress to target
  m7b_progress       Dec 4 deck version: big SFT loss and progress bars per item (OLMicro SFT per LR)
  m8_olmicro_probe   OLMicro-2.7B base step-0 probe: shared prompt vs OLMicro R1 template
Figures reused unchanged from ../sft_vs_rlvr/: fig2_sft_scaling, fig4_start_point, fig5_rl_census.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path.home() / ".claude/skills/figure-guide/scripts"))
from paper_style import apply_style, round_ticks, save_figure  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]                                  # experiments/gemma4-e4b/openr1-sftrl
RUNS = EXP / "runs"
MAIN = RUNS / "gemma4-e4b-openr1-sftrl-20261112"
OLM = EXP.parents[1] / "olmicro/label-budget/runs/olmicro27b-sft-b20k-us-east5"

VIOLET, BLUE, TERRA, GREEN = "#483e8c", "#1b76d2", "#dc8969", "#5a9e6f"
LIGHT_TERRA, LIGHT_BLUE, LIGHT_VIOLET = "#f0c9b8", "#c9d9ef", "#b9b2e0"
PROTOCOL = "062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805"
SCREEN_PROTOCOL_PREFIX = "503188f010d9"


def load(p):
    return json.load(open(p))


def headline(label):
    """Main-protocol result file for a label, protocol hash checked."""
    special = {
        "base": MAIN / "results/eval-base.json",
        "cooldown": RUNS / "gemma4-e4b-sft26k-cooldown/results/eval-full-fp32w-const-lr3e-5-cooldown202-f10.json",
        "itsft": RUNS / "gemma4-e4b-it-sft26k-eval/results/eval-itsft-ep1.json",
    }
    if label in special:
        p = special[label]
    elif label.startswith("sft60k"):
        p = RUNS / f"gemma4-e4b-sft60k-eval/results/eval-{label}.json"
    else:
        p = MAIN / f"results/eval-{label}.json"
    d = load(p)
    sha = d.get("protocol_sha256")
    shas = sha if isinstance(sha, list) else [sha]
    assert shas and all(x == PROTOCOL for x in shas), (label, sha)
    return d["benchmarks"]


def paired(a, b, field="correct"):
    """Paired difference in accuracy points (a - b) over shared problems: mean, SE, problem count."""
    ia, ib = a["per_problem_fields"].index(field), b["per_problem_fields"].index(field)
    na, nb = a["per_problem_fields"].index("samples"), b["per_problem_fields"].index("samples")
    pa, pb = a["per_problem"], b["per_problem"]
    assert set(pa) == set(pb), "problem sets differ"
    d = np.array([pa[k][ia] / pa[k][na] - pb[k][ib] / pb[k][nb] for k in sorted(pa)]) * 100
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d)


# ---------------------------------------------------------------- m1 headline
def m1_headline():
    rows = [("base", "Base model"), ("full-fp32w-lr6e-5-ep3", "26K cosine 6e-5, 3 ep (606 upd.)"),
            ("full-fp32w-const-lr3e-5-ep6", "26K constant 3e-5, 6 ep (1,212 upd.)"),
            ("cooldown", "26K const. 6 ep + cooldown (1,414 upd.)"), ("sft60k-ep3", "60K constant 3e-5, 3 ep (1,404 upd.)")]
    benches = [("aime26", "AIME 2026 (avg@16)", 8, 2), ("math500", "MATH-500", 60, 20),
               ("gsm8k_platinum", "GSM8K-Platinum", 100, 25)]
    cols = ["#9a9a9a", BLUE, LIGHT_VIOLET, VIOLET, TERRA]
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.6))
    out = {}
    for ax, (b, title, top, step) in zip(axes, benches):
        acc, se = [], []
        for lab, _ in rows:
            r = headline(lab)[b]
            acc.append(100 * r["accuracy"])
            se.append(100 * r["accuracy_se"])
        out[b] = dict(zip([r[0] for r in rows], acc))
        x = np.arange(len(rows))
        bars = ax.bar(x, acc, 0.72, color=cols, yerr=se, capsize=2, error_kw={"elinewidth": 0.8})
        for xi, a, s in zip(x, acc, se):
            ax.text(xi, a + s + top * 0.02, f"{a + 1e-9:.1f}", ha="center", va="bottom", fontsize=7.5)  # half-up
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_ylim(0, top)
        round_ticks(ax, "y", step=step)
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(bars, [r[1] for r in rows], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02),
               handlelength=1.0, columnspacing=1.2)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.2, 1, 1))
    save_figure(fig, HERE / "m1_headline", png=True)
    return out


# ---------------------------------------------------------------- m2 paired ablations
def m2_paired():
    S = RUNS / "gemma4-e4b-math-screen/results"
    D = RUNS / "gemma4-e4b-hardmath-dev/results"

    def screen(name):
        d = load(S / f"screen-{name}.json")
        assert d["protocol_sha256"].startswith(SCREEN_PROTOCOL_PREFIX), name
        return d

    def dev(name, bench="math_l5_dev"):
        d = load(D / f"eval-{name}.json")
        assert d["schema"] == "e4b-hardmath-dev-v1", name
        return {"per_problem_fields": d["per_problem_fields"], "per_problem": d["per_problem"][bench]}

    pk, up = "gemma4-e4b-sft60k-packcmp--packed-ep1", "gemma4-e4b-sft60k-packcmp--unpacked-ep1"
    lc = "gemma4-e4b-sft26k-lencap--lencap-cap10240-lr6e-5-2ep-ep{}"
    lr = "gemma4-e4b-sft26k-lencap--lencap-ctrl10240s0-lr6e-5-2ep-ep{}"
    groups = [
        ("Packed − unpacked\n(60K, 1 epoch)", [
            ("MATH-500 screen", paired(screen(pk), screen(up))),
            ("MATH L5 dev", paired(dev(pk), dev(up)))]),
        ("Length cap − control\n(26K, epoch 1)", [
            ("MATH-500 screen", paired(screen(lc.format(1)), screen(lr.format(1)))),
            ("MATH L5 dev", paired(dev(lc.format(1)), dev(lr.format(1))))]),
        ("Length cap − control\n(26K, epoch 2)", [
            ("MATH-500 screen", paired(screen(lc.format(2)), screen(lr.format(2)))),
            ("MATH L5 dev", paired(dev(lc.format(2)), dev(lr.format(2))))]),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    y, ticks, labels, out = 0, [], [], {}
    for gname, items in groups:
        for (iname, (m, s, n)), col, mk in zip(items, [BLUE, TERRA], ["o", "s"]):
            ax.errorbar(m, y, xerr=1.96 * s, fmt=mk, color=col, ms=5, capsize=2, elinewidth=0.9,
                        label=iname if gname == groups[0][0] else None)
            ax.text(m, y + 0.28, f"{m:+.1f} ± {s:.1f}", ha="center", va="bottom", fontsize=7.5)
            out[f"{gname.splitlines()[0]} {gname.splitlines()[1]} {iname}"] = (round(m, 2), round(s, 2), n)
            y -= 1
        ticks.append(y + 1.5)
        labels.append(gname)
        y -= 0.6
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(ticks, labels)
    ax.set_xlim(-8, 14)
    round_ticks(ax, "x", step=4)
    ax.set_ylim(y + 0.4, 1.0)
    ax.set_xlabel("Paired difference in accuracy (points); text: mean ± SE, bars: 95% CI")
    ax.grid(axis="x", ls="--", lw=0.5, color="#cccccc")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", handletextpad=0.3)
    fig.tight_layout()
    save_figure(fig, HERE / "m2_paired_ablate", png=True)
    return out


# ---------------------------------------------------------------- m3 decontamination
def m3_decontam():
    d = load(MAIN / "analysis/decontam_scores.json")
    rows = [("full-fp32w-const-lr3e-5-ep3", "Const.\n3 ep"), ("full-fp32w-const-lr3e-5-ep4", "Const.\n4 ep"),
            ("full-fp32w-const-lr3e-5-ep6", "Const.\n6 ep"), ("full-fp32w-lr6e-5-ep2", "Cosine\n2 ep"),
            ("full-fp32w-lr6e-5-ep3", "Cosine\n3 ep"), ("full-fp32w-const-lr3e-5-cooldown202-f10", "Const. 6 ep\n+ cooldown"),
            ("sft60k-ep1", "60K\n1 ep")]
    raw = [100 * d[k]["aime26"]["all"]["accuracy"] for k, _ in rows]
    rse = [100 * d[k]["aime26"]["all"]["accuracy_se"] for k, _ in rows]
    cln = [100 * d[k]["aime26"]["union"]["accuracy"] for k, _ in rows]
    cse = [100 * d[k]["aime26"]["union"]["accuracy_se"] for k, _ in rows]
    for k, _ in rows:
        assert d[k]["aime26"]["union"]["problems"] == 29
    x, w = np.arange(len(rows)), 0.38
    fig, ax = plt.subplots(figsize=(6.75, 2.3))
    ax.bar(x - w / 2, raw, w, color=LIGHT_TERRA, yerr=rse, capsize=2, error_kw={"elinewidth": 0.8},
           label="All 30 problems")
    ax.bar(x + w / 2, cln, w, color=VIOLET, yerr=cse, capsize=2, error_kw={"elinewidth": 0.8},
           label="Clean: 29 problems (aime26-01 removed)")
    ax.set_xticks(x, [r[1] for r in rows], fontsize=8)
    ax.set_ylabel("AIME 2026 accuracy (%)")
    ax.set_ylim(0, 8)
    round_ticks(ax, "y", step=2)
    ax.legend(loc="upper left")
    fig.tight_layout()
    save_figure(fig, HERE / "m3_decontam", png=True)
    return {k: (round(a, 2), round(c, 2)) for (k, _), a, c in zip(rows, raw, cln)}


# ---------------------------------------------------------------- m4 AIME gap
def m4_gap():
    G = RUNS / "gemma4-e4b-aime-gap-check/results"
    sft16 = headline("full-fp32w-lr6e-5-ep3")["aime26"]
    cells = [  # (setting, it file or None, sft source)
        ("16K tokens\nt = 0.6", "gap-it-16k-t06.json", ("main", sft16)),
        ("16K tokens\nt = 1.0, top-k 64", "gap-it-16k-t1.json", None),
        ("32K tokens\nt = 0.6", None, ("gap", "gap-sft-32k-t06.json")),
        ("32K tokens\nt = 1.0, top-k 64", "gap-it-32k-t1.json", ("gap", "gap-sft-32k-t1.json")),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 2.4))
    x, w, out = np.arange(len(cells)), 0.38, {}
    for i, (name, itf, sft) in enumerate(cells):
        if itf:
            r = load(G / itf)
            assert r["kind"] == "it" and r["samples"] == 480, itf
            a, s = 100 * r["accuracy"], 100 * r["accuracy_se"]
            ax.bar(i - w / 2, a, w, color=TERRA, yerr=s, capsize=2, error_kw={"elinewidth": 0.8},
                   label="E4B-it (native chat template)" if i == 0 else None)
            ax.text(i - w / 2, a + s + 1.5, f"{a:.1f}", ha="center", fontsize=7.5)
            out[f"it {name}"] = round(a, 2)
        else:
            ax.text(i - w / 2, 1.5, "not run", ha="center", fontsize=7, rotation=90)
        if sft:
            r = sft[1] if sft[0] == "main" else load(G / sft[1])
            a, s = 100 * r["accuracy"], 100 * r["accuracy_se"]
            ax.bar(i + w / 2, a, w, color=BLUE, yerr=s, capsize=2, error_kw={"elinewidth": 0.8},
                   label="Base SFT: 26K cosine 6e-5, 3 ep" if i == 0 else None)
            ax.text(i + w / 2, a + s + 1.5, f"{a:.1f}", ha="center", fontsize=7.5)
            out[f"sft {name}"] = round(a, 2)
        else:
            ax.text(i + w / 2, 1.5, "not run", ha="center", fontsize=7, rotation=90)
    ax.set_xticks(x, [c[0] for c in cells], fontsize=8)
    ax.set_ylabel("AIME 2026 accuracy (%)")
    ax.set_ylim(0, 70)
    round_ticks(ax, "y", step=20)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    save_figure(fig, HERE / "m4_aime_gap", png=True)
    return out


# ---------------------------------------------------------------- m5 AIME loops
def m5_loops():
    L = load(MAIN / "analysis/aime_loops.json")
    rows = [("full-fp32w-const-lr3e-5-ep1", "Const. 3e-5, ep 1"), ("full-fp32w-const-lr3e-5-ep2", "ep 2"),
            ("full-fp32w-const-lr3e-5-ep3", "ep 3"), ("full-fp32w-const-lr3e-5-ep4", "ep 4"),
            ("full-fp32w-const-lr3e-5-ep5", "ep 5"), ("full-fp32w-const-lr3e-5-ep6", "ep 6"),
            ("full-fp32w-const-lr3e-5-cooldown202-f10", "ep 6 + cooldown"),
            ("full-fp32w-lr6e-5-ep3", "Cosine 6e-5, ep 3"), ("sft60k-ep1", "60K, ep 1"), ("sft60k-ep3", "60K, ep 3"),
            ("sft-32k-t06", "Cosine ep 3 at 32K tokens"), ("it-16k-t06", "E4B-it (16K tokens)")]
    cats = [("Truncated: repetition loop", TERRA), ("Truncated: other", LIGHT_TERRA),
            ("Finished, wrong", LIGHT_BLUE), ("Finished, correct", VIOLET)]
    data, out = [], {}
    for k, _ in rows:
        r = L[k]
        assert "error" not in r, k
        t = r["truncated_classes"]
        loop = t["fuzzy_loop"] + t["loop_block"] + t["loop_phrase"]
        other = t["no_loop"] + t["after_answer"]
        assert loop + other == r["truncated"] and r["truncated"] + r["finished"] == r["samples"], k
        assert r["truncated_correct"] == 0, k   # else the right-hand "Correct" column would undercount
        v = np.array([loop, other, r["finished"] - r["finished_correct"], r["finished_correct"]]) / r["samples"] * 100
        data.append(v)
        out[k] = [round(float(a), 1) for a in v]
    data = np.array(data)
    fig, ax = plt.subplots(figsize=(6.75, 3.1))
    y = np.arange(len(rows))[::-1].astype(float)
    y[-3:] += 0  # keep spacing uniform
    left = np.zeros(len(rows))
    for j, (name, col) in enumerate(cats):
        ax.barh(y, data[:, j], 0.72, left=left, color=col, label=name)
        left += data[:, j]
    for yi, v in zip(y, data):
        if v[0] >= 6:
            ax.text(v[0] / 2, yi, f"{v[0]:.0f}", ha="center", va="center", fontsize=7)
        ax.text(100.8, yi, f"{v[3]:.1f}", ha="left", va="center", fontsize=7)
    ax.text(100.8, y[0] + 0.85, "Correct", ha="left", va="center", fontsize=7)
    ax.set_yticks(y, [r[1] for r in rows], fontsize=8)
    ax.set_xlim(0, 100)
    round_ticks(ax, "x", step=25)
    ax.set_xlabel("Share of 480 AIME 2026 samples (%)")
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.45, 1.13), handlelength=1.0, columnspacing=0.8,
              fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, HERE / "m5_aime_loops", png=True)
    return out


# ---------------------------------------------------------------- m6 Codeforces
def m6_codeforces():
    C = RUNS / "gemma4-e4b-openr1-codeforces-eval/results"
    labs = [("base", "Base"), ("ep1", "1"), ("ep2", "2"), ("ep3", "3"), ("b64-ep1", "1"), ("b64-ep2", "2"),
            ("b64-ep3", "3")]
    rs = [load(C / f"eval-{k}.json") for k, _ in labs]
    sha = {s for r in rs for s in (r["protocol_sha256"] if isinstance(r["protocol_sha256"], list)
                                   else [r["protocol_sha256"]])}
    assert len(sha) == 1 and all(r["problems"] == 100 and r["samples_per_problem"] == 4 for r in rs), sha
    acc = [100 * r["pass_at_1"] for r in rs]
    se = [100 * r["pass_at_1_se"] for r in rs]
    tr = [100 * r["truncated"] for r in rs]
    x = np.array([0, 1.2, 2.2, 3.2, 4.6, 5.6, 6.6])
    cols = ["#9a9a9a", BLUE, BLUE, BLUE, TERRA, TERRA, TERRA]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.3))
    ax = axes[0]
    ax.bar(x, acc, 0.75, color=cols, yerr=se, capsize=2, error_kw={"elinewidth": 0.8})
    for xi, a, s in zip(x, acc, se):
        ax.text(xi, a + s + 0.2, f"{a:.1f}", ha="center", fontsize=7.5)
    ax.set_ylabel("pass@1 (%)")
    ax.set_ylim(0, 8)
    round_ticks(ax, "y", step=2)
    ax.set_title("Held-out Codeforces (100 problems × 4)")
    ax2 = axes[1]
    ax2.bar(x, tr, 0.75, color=cols)
    ax2.set_ylabel("Truncated at 16K tokens (%)")
    ax2.set_ylim(0, 100)
    round_ticks(ax2, "y", step=25)
    ax2.set_title("Truncation")
    for a in axes:
        a.set_xticks(x, [l[1] for l in labs])
        a.text(2.2, -0.30, "Batch 128 (epoch)", transform=a.get_xaxis_transform(), ha="center", fontsize=8)
        a.text(5.6, -0.30, "Batch 64 (epoch)", transform=a.get_xaxis_transform(), ha="center", fontsize=8)
    fig.tight_layout()
    save_figure(fig, HERE / "m6_codeforces", png=True)
    return {k: (round(a, 2), round(t, 1)) for (k, _), a, t in zip(labs, acc, tr)}


# ---------------------------------------------------------------- m7 in progress
def loss_curve(path):
    last = {}
    for line in open(path):
        line = line.strip()
        if line:
            r = json.loads(line)
            last[int(r["step"])] = float(r["loss"])   # a resume can repeat steps; keep the latest
    s = np.array(sorted(last))
    return s, np.array([last[i] for i in s])


def smooth(v, k=15):
    if len(v) < k:
        return v
    pad = np.pad(v, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def m7_in_progress():
    big = RUNS / "packed-fp32w-bigsft187k-const-lr3e-5/results/packed-fp32w-bigsft187k-const-lr3e-5-loss.jsonl"
    olm = OLM / "results/olmicro27b-sft-b20k-lr4e-05-loss.jsonl"
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    out = {}
    for ax, (p, title, col) in zip(axes[:2], [(big, "E4B big packed SFT (187K)", VIOLET),
                                              (olm, "OLMicro-2.7B SFT, LR 4e-5", TERRA)]):
        s, v = loss_curve(p)
        sm = np.empty_like(v)
        for seg in np.split(np.arange(len(s)), np.where(np.diff(s) > 3)[0] + 1):   # no line or average across log gaps
            sm[seg] = smooth(v[seg])
            ax.plot(s[seg], v[seg], color=col, lw=0.6, alpha=0.35)
            ax.plot(s[seg], sm[seg], color=col, lw=1.4)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Update")
        ax.grid(ls="--", lw=0.5, color="#cccccc")
        out[title] = (int(s[-1]), round(float(sm[-1]), 3))
    axes[0].set_ylabel("Train loss")
    axes[0].set_ylim(0.4, 1.0)
    round_ticks(axes[0], "y", step=0.1)
    axes[0].set_xlim(0, 300)
    round_ticks(axes[0], "x", step=100)
    axes[1].set_ylim(0.3, 0.8)
    round_ticks(axes[1], "y", step=0.1)
    axes[1].set_xlim(0, 100)
    round_ticks(axes[1], "x", step=25)
    # Progress toward each target; numbers are from the journal / status files as of 2026-12-03.
    prog = [("Big SFT ep 1\n(paused)", 300, 1987), ("Warmup plain\nrows (paused)", 20111, 32000),
            ("OLMicro SFT\n(4 LRs)", 99, 4 * 468)]
    ax = axes[2]
    yy = np.arange(len(prog))[::-1]
    for yi, (n, a, b) in zip(yy, prog):
        ax.barh(yi, 100, 0.55, color="#e6e6e6")
        ax.barh(yi, 100 * a / b, 0.55, color=GREEN)
        ax.text(100 * a / b + 2, yi, f"{100 * a / b:.0f}%", va="center", fontsize=7.5)
    ax.set_yticks(yy, [p[0] for p in prog], fontsize=8)
    ax.set_xlim(0, 100)
    round_ticks(ax, "x", step=50)
    ax.set_xlabel("Done (%)")
    ax.set_title("Progress to target", fontsize=9)
    fig.tight_layout(w_pad=0.6)
    save_figure(fig, HERE / "m7_in_progress", png=True)
    return out


def m7b_progress():
    """Dec 4 version of m7 for the deck: big-SFT loss plus progress bars per item. The OLMicro loss curve moved to
    m9, so this figure only shows how far each item got. OLMicro updates come from the loss logs; big SFT and warmup
    are paused, and their counts are from the journal (2026-12-03 pause entry; unchanged since, units inactive)."""
    big = RUNS / "packed-fp32w-bigsft187k-const-lr3e-5/results/packed-fp32w-bigsft187k-const-lr3e-5-loss.jsonl"
    st = load(OLM / "supervisor-status.json")["runs"]   # supervisor's recorded step, not the loss log's last row
    olm_done = {lr: int(st[f"olmicro27b-sft-b20k-lr{lr}"]["step"]) for lr in ("4e-05", "0.0001", "0.0003", "0.001")}
    assert olm_done["4e-05"] == 468 and st["olmicro27b-sft-b20k-lr4e-05"]["status"] == "DONE", olm_done
    assert olm_done["0.0003"] == olm_done["0.001"] == 0, olm_done   # the bar below assumes neither has started
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.4), gridspec_kw={"width_ratios": [1, 1.55]})
    ax = axes[0]
    s, v = loss_curve(big)
    assert int(s.max()) == 287, s.max()   # the log ends at 287; the run's status reports step 300 (last checkpoint)
    for seg in np.split(np.arange(len(s)), np.where(np.diff(s) > 3)[0] + 1):   # no line or average across log gaps
        ax.plot(s[seg], v[seg], color=VIOLET, lw=0.6, alpha=0.35)
        ax.plot(s[seg], smooth(v[seg]), color=VIOLET, lw=1.4)
    ax.set_title("E4B big packed SFT, paused", fontsize=9)
    ax.text(295, 0.95, "loss log ends at 287;\nlast checkpoint 300", ha="right", va="top", fontsize=7.5)
    ax.set_xlabel("Update")
    ax.set_ylabel("Train loss")
    ax.grid(ls="--", lw=0.5, color="#cccccc")
    ax.set_ylim(0.4, 1.0)
    round_ticks(ax, "y", step=0.1)
    ax.set_xlim(0, 300)
    round_ticks(ax, "x", step=100)
    # (label, done, target, unit)
    prog = [("Big SFT, epoch 1\n(paused)", 300, 1987, "updates"),
            ("Warmup plain rows\n(paused)", 20111, 32000, "rows"),
            ("OLMicro SFT\nLR 4e-5", olm_done["4e-05"], 468, "updates"),
            ("OLMicro SFT\nLR 1e-4", olm_done["0.0001"], 468, "updates"),
            ("OLMicro SFT LR 3e-4,\n1e-3 (queued)", 0, 2 * 468, "updates")]
    ax = axes[1]
    yy = np.arange(len(prog))[::-1]
    for yi, (n, a, b, unit) in zip(yy, prog):
        f = 100 * a / b
        ax.barh(yi, 100, 0.55, color="#e6e6e6")
        ax.barh(yi, f, 0.55, color=GREEN)
        ax.text(2 if f >= 50 else f + 2, yi, f"{f + 1e-9:.0f}%  ({a:,} of {b:,} {unit})", va="center",
                fontsize=7.5)   # long bars hold their label inside, short ones to the right
    ax.set_yticks(yy, [p[0] for p in prog], fontsize=8)
    ax.set_xlim(0, 100)
    round_ticks(ax, "x", step=50)
    ax.set_xlabel("Done (%)")
    ax.set_title("Progress to target, Dec 5", fontsize=9)
    fig.tight_layout(w_pad=0.6)
    save_figure(fig, HERE / "m7b_progress", png=True)
    return {p[0].replace("\n", " "): [p[1], p[2]] for p in prog}


# ---------------------------------------------------------------- m8 OLMicro probe
def m8_probe():
    line = (MAIN / "analysis/olmicro-probe/result.txt").read_text()
    p = json.loads(line[line.index("PROBE ") + 6:].strip().splitlines()[0])
    metrics = [("correct", "Correct"), ("boxed", "Boxed answer"), ("truncated", "Truncated\n(4K tokens)"),
               ("problems_mixed", "Problems mixed\n(1–3 of 4 right)")]
    x, w = np.arange(len(metrics)), 0.38
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    for off, key, name, col in [(-w / 2, "shared/eos", "Shared prompt (chosen)", VIOLET),
                                (w / 2, "r1/eos", "OLMicro R1 template", TERRA)]:
        v = [p[key][m] for m, _ in metrics]
        ax.bar(x + off, v, w, color=col, label=name)
        for xi, a in zip(x + off, v):
            ax.text(xi, a + 1.2, f"{a:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [m[1] for m in metrics], fontsize=8)
    ax.set_ylabel("Share (%)")
    ax.set_ylim(0, 80)
    round_ticks(ax, "y", step=20)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    save_figure(fig, HERE / "m8_olmicro_probe", png=True)
    return {k: p[k] for k in ("shared/eos", "r1/eos")}



# ================================================================ direct-label versions (no recipe legends)
# One color per training run, used in every figure. The LR strip under m1 shows each run's schedule, so the
# figure itself says which run is flat LR, which decays, and that the decay branch continues the flat run.
RUN_A = dict(name="26K × 6 ep, flat LR, then decay", short="26K × 6 ep", col=VIOLET, mk="o",
             pts=[(202 * k, f"full-fp32w-const-lr3e-5-ep{k}") for k in range(1, 7)])
RUN_B = dict(name="26K × 3 ep, LR decays throughout", short="26K × 3 ep", col=BLUE, mk="s",
             pts=[(202 * k, f"full-fp32w-lr6e-5-ep{k}") for k in range(1, 4)])
RUN_C = dict(name="60K × 3 ep, flat LR", short="60K × 3 ep", col=TERRA, mk="D",
             pts=[(468 * k, f"sft60k-ep{k}") for k in range(1, 4)])
DECAY = (1414, "cooldown")      # run A's branch: restore update 1,212, decay the LR over 202 more updates
BASE_COL = "#7a7a7a"


def lr_schedules():
    """(updates, LR in units of 1e-5) per run, from the recipes: 3% linear warmup; MaxText cosine to the final
    fraction; run A: constant 3e-5 to 1,212, then cosine 3e-5 -> 3e-6 over 202 (recipe-cooldown.json)."""
    def warm(u, w, peak):
        return peak * np.minimum(u / w, 1.0)
    ua = np.linspace(0, 1212, 400)
    la = warm(ua, 36, 3.0)
    ud = np.linspace(1212, 1414, 120)
    td = np.clip((ud - 1212) / 201, 0, 1)                    # cooldown_schedule.py: 3e-6 reached at update 1,414
    ld = 0.3 + 0.5 * (3.0 - 0.3) * (1 + np.cos(np.pi * td))
    ub = np.linspace(0, 606, 400)
    tb = np.clip((ub - 18) / (606 - 18 - 1), 0, 1)           # MaxText cosine: 6e-6 reached at update 606
    lb = np.where(ub < 18, 6.0 * ub / 18, 0.6 + 0.5 * (6.0 - 0.6) * (1 + np.cos(np.pi * tb)))
    uc = np.linspace(0, 1404, 400)
    lc = warm(uc, 42, 3.0)
    return {"A": (np.r_[ua, ud], np.r_[la, ld]), "B": (ub, lb), "C": (uc, lc)}


def draw_lr(ax, label):
    s = lr_schedules()
    ax.plot(*s["C"], color=RUN_C["col"], lw=3.0)      # wide underneath, so run A's identical flat part shows on top
    ax.plot(*s["A"], color=RUN_A["col"], lw=1.2)
    ax.plot(*s["B"], color=RUN_B["col"], lw=1.3)
    ax.set_ylim(0, 7)
    round_ticks(ax, "y", ticks=[0, 3, 6])
    ax.set_xlim(-60, 1550)
    ax.set_xticks([0, 500, 1000, 1500])
    ax.set_xlabel("SFT updates (batch 128)")
    ax.grid(True, ls="--", lw=0.5, color="#cccccc")
    if label:
        ax.set_ylabel("LR (×1e-5)")
        ax.text(330, 4.4, "decays", color=RUN_B["col"], fontsize=7.5, ha="center")
        ax.text(800, 3.5, "flat", color="black", fontsize=7.5, ha="center")
        ax.text(1330, 3.5, "decay", color=RUN_A["col"], fontsize=7.5, ha="center")


def draw_runs(ax, val):
    """Accuracy vs updates for runs A-C (all start at the base model) plus run A's decay branch."""
    b0 = val("base")
    ax.errorbar([0], [b0[0]], yerr=[b0[1]], color=BASE_COL, marker="o", ms=3.5, capsize=1.5, elinewidth=0.7)
    pts = {}
    for run in (RUN_C, RUN_B, RUN_A):
        xs, ys, es = [0], [b0[0]], [b0[1]]
        for u, lab in run["pts"]:
            a, s = val(lab)
            xs.append(u); ys.append(a); es.append(s)
        ax.errorbar(xs, ys, yerr=es, color=run["col"], marker=run["mk"], ms=3.5, lw=1.2, capsize=1.5,
                    elinewidth=0.7)
        pts[run["short"]] = (xs[-1], ys[-1])
    a6 = val(RUN_A["pts"][-1][1])
    cd = val(DECAY[1])
    ax.plot([1212, DECAY[0]], [a6[0], cd[0]], color=RUN_A["col"], lw=1.2, ls="--")
    ax.errorbar([DECAY[0]], [cd[0]], yerr=[cd[1]], color=RUN_A["col"], marker="*", ms=8, ls="none", capsize=1.5,
                elinewidth=0.7)
    pts["decay"] = (DECAY[0], cd[0])
    pts["base"] = (0, b0[0])
    return pts


def acc_axes(ax, title, yt):
    ax.set_title(title)
    ax.set_xlim(-60, 1550)
    ax.set_xticks([0, 500, 1000, 1500])
    ax.tick_params(labelbottom=False)
    round_ticks(ax, "y", ticks=yt)
    ax.set_ylim(yt[0] - 0.02 * (yt[-1] - yt[0]), yt[-1])
    ax.grid(True, ls="--", lw=0.5, color="#cccccc")


def m1_trajectory():
    benches = [("aime26", "AIME 2026 (avg@16)", [0, 2, 4, 6, 8]), ("math500", "MATH-500", [0, 20, 40, 60]),
               ("gsm8k_platinum", "GSM8K-Platinum", [0, 25, 50, 75, 100])]
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 3.5),
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12, "width_ratios": [1, 1.4, 1]})
    out = {}
    for j, (b, title, yt) in enumerate(benches):
        ax = axes[0, j]

        def val(label, b=b):
            r = headline(label)[b]
            return 100 * r["accuracy"], 100 * r["accuracy_se"]
        p = draw_runs(ax, val)
        out[b] = {k: round(v[1], 2) for k, v in p.items()}
        acc_axes(ax, title, yt)
        draw_lr(axes[1, j], label=(j == 0))
        if b == "math500":   # direct labels on the largest panel; colors are the same in every panel
            ax.annotate("+ LR decay", p["decay"], xytext=(-9, 0), textcoords="offset points",
                        ha="right", va="center", color=RUN_A["col"], fontsize=7.5)
            ax.text(760, 29, RUN_C["short"], ha="left", va="center", color=RUN_C["col"], fontsize=7.5)
            ax.annotate(RUN_B["short"], p[RUN_B["short"]], xytext=(0, 8), textcoords="offset points",
                        ha="center", va="bottom", color=RUN_B["col"], fontsize=7.5)
            ax.annotate(RUN_A["short"], p[RUN_A["short"]], xytext=(0, -12), textcoords="offset points",
                        ha="center", va="top", color=RUN_A["col"], fontsize=7.5)
            ax.annotate("base", p["base"], xytext=(6, -2), textcoords="offset points", ha="left", va="center",
                        color=BASE_COL, fontsize=7.5)
    axes[0, 0].set_ylabel("Accuracy (%)")
    fig.align_ylabels(axes[:, 0])
    fig.subplots_adjust(left=0.09, right=0.99, top=0.92, bottom=0.13, wspace=0.28)
    save_figure(fig, HERE / "m1_headline", png=True)
    return out


def m1b_level5():
    sys.path.insert(0, str(HERE.parent / "sft_vs_rlvr"))
    import make_figs as mf                                   # per-problem MATH-500 counts and MATH levels
    levels = mf.math_levels()
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 3.3), gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})
    ax = axes[0]
    p = draw_runs(ax, lambda lab: mf.level_acc(lab, 5, levels))
    acc_axes(ax, "MATH-500 Level 5 (134 problems)", [0, 10, 20, 30, 40])
    draw_lr(axes[1], label=True)
    ax.annotate(f"+ LR decay: {p['decay'][1]:.1f}", p["decay"], xytext=(-7, 7), textcoords="offset points",
                ha="right", va="bottom", color=RUN_A["col"], fontsize=8)
    ax.text(700, 9.5, RUN_C["short"], ha="left", va="center", color=RUN_C["col"], fontsize=8)
    ax.annotate(f"{RUN_B['short']}: {p[RUN_B['short']][1]:.1f}", p[RUN_B["short"]], xytext=(-4, 8),
                textcoords="offset points", ha="right", va="bottom", color=RUN_B["col"], fontsize=8)
    ax.annotate(RUN_A["short"], p[RUN_A["short"]], xytext=(0, -12), textcoords="offset points", ha="center",
                va="top", color=RUN_A["col"], fontsize=8)
    ax.annotate("base", p["base"], xytext=(6, -2), textcoords="offset points", ha="left", va="center",
                color=BASE_COL, fontsize=8)
    it = mf.level_acc("itsft", 5, levels)
    ax.text(0.03, 0.95, f"E4B-it + 26K SFT: {it[0]:.1f}%, above this axis", transform=ax.transAxes, va="top",
            ha="left", color=GREEN, fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    fig.align_ylabels(axes)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.92, bottom=0.14)
    save_figure(fig, HERE / "m1b_level5", png=True)
    return {k: round(v[1], 2) for k, v in p.items()} | {"itsft": round(it[0], 2)}


def m1c_aime():
    """AIME 2026 alone: same runs and LR strip as m1, labels at the line ends, E4B-it + SFT as a reference."""
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 3.3), gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})
    ax = axes[0]

    def val(label):
        r = headline(label)["aime26"]
        return 100 * r["accuracy"], 100 * r["accuracy_se"]
    p = draw_runs(ax, val)
    acc_axes(ax, "AIME 2026 (30 problems, avg@16)", [0, 2, 4, 6, 8, 10])
    draw_lr(axes[1], label=True)
    dec = load(MAIN / "analysis/decontam_scores.json")["full-fp32w-const-lr3e-5-cooldown202-f10"]["aime26"]
    assert dec["union"]["problems"] == 29
    assert abs(100 * dec["all"]["accuracy"] - p["decay"][1]) < 1e-9     # rescore has the same raw score
    clean = 100 * dec["union"]["accuracy"]
    ax.annotate(f"+ LR decay: {p['decay'][1]:.1f}\n({clean:.1f} without aime26-01)", p["decay"], xytext=(-8, 0),
                textcoords="offset points", ha="right", va="center", color=RUN_A["col"], fontsize=8)
    ax.annotate(f"{RUN_B['short']}: {p[RUN_B['short']][1]:.1f}", p[RUN_B["short"]], xytext=(-9, 3),
                textcoords="offset points", ha="right", va="bottom", color=RUN_B["col"], fontsize=8)
    ax.annotate(RUN_A["short"], p[RUN_A["short"]], xytext=(-18, -14), textcoords="offset points", ha="center",
                va="top", color=RUN_A["col"], fontsize=8)
    ax.annotate(RUN_C["short"], (936, val("sft60k-ep2")[0]), xytext=(-6, 8), textcoords="offset points",
                ha="right", va="bottom", color=RUN_C["col"], fontsize=8)
    ax.annotate("base", p["base"], xytext=(6, 4), textcoords="offset points", ha="left", va="bottom",
                color=BASE_COL, fontsize=8)
    it = val("itsft")
    ax.text(0.03, 0.95, f"Reference, E4B-it start + 26K SFT (packed): {it[0]:.1f} ± {it[1]:.1f}%, off this axis",
            transform=ax.transAxes,
            va="top", ha="left", color=GREEN, fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    fig.align_ylabels(axes)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.92, bottom=0.14)
    save_figure(fig, HERE / "m1c_aime", png=True)
    return {k: round(v[1], 2) for k, v in p.items()} | {"decay_clean": round(clean, 2), "itsft": round(it[0], 2)}


def m3_decontam_direct():
    import hashlib
    d = load(MAIN / "analysis/decontam_scores.json")
    pc = load(MAIN / "analysis/per_problem_counts.json")
    con = load(MAIN / "analysis/contaminated_ids.json")
    excl = set(con["26k"]["aime26"]) | set(con["60k"]["aime26"])
    ids = sorted(json.loads(l)["problem_id"] for l in open(EXP / "eval/benchmarks.jsonl")
                 if json.loads(l)["source"] == "aime26")
    keep = np.array([i not in excl for i in ids])
    assert len(ids) == 30 and keep.sum() == 29
    fig, ax = plt.subplots(figsize=(6.75, 2.6))
    out = {}

    def pair(label):
        """AIME accuracy on all 30 and on the 29 clean problems, from per-problem counts (covers const ep5)."""
        a = pc[label]["aime26"]
        assert a["ids_sha256"] == hashlib.sha256("\n".join(ids).encode()).hexdigest() and a["n"] == 16, label
        c = np.array(a["correct"], float) / a["n"]
        r, cl = 100 * c.mean(), 100 * c[keep].mean()
        if label in d:   # same numbers as the decontamination rescore wherever it has the label
            assert abs(r - 100 * d[label]["aime26"]["all"]["accuracy"]) < 1e-9, label
            assert abs(cl - 100 * d[label]["aime26"]["union"]["accuracy"]) < 1e-9, label
        return r, cl
    # Markers are shifted ±10 updates so runs A and B don't overlap at 202/404/606 (stated in the caption).
    series = [(RUN_A, RUN_A["pts"], -10), (RUN_B, RUN_B["pts"], 10)]
    for run, pts, dx in series:
        xs, raw, cln = [], [], []
        for u, lab in pts:
            r, c = pair(lab)
            xs.append(u + dx); raw.append(r); cln.append(c)
            out[lab] = (round(r, 2), round(c, 2))
        xs, raw, cln = map(np.array, (xs, raw, cln))
        ax.vlines(xs, cln, raw, color=run["col"], lw=1.0, alpha=0.7)
        ax.plot(xs, raw, ls="none", marker=run["mk"], mfc="white", mec=run["col"], ms=5, mew=1.1)
        ax.plot(xs, cln, ls="-", marker=run["mk"], color=run["col"], ms=5, lw=1.0)
    r, c = pair("full-fp32w-const-lr3e-5-cooldown202-f10")
    out["cooldown"] = (round(r, 2), round(c, 2))
    x = DECAY[0] - 10
    ax.vlines([x], [c], [r], color=RUN_A["col"], lw=1.0, alpha=0.7)
    ax.plot([x], [r], ls="none", marker="*", mfc="white", mec=RUN_A["col"], ms=9, mew=1.1)
    ax.plot([x], [c], ls="none", marker="*", color=RUN_A["col"], ms=9)
    ax.plot([1212 - 10, x], [pair("full-fp32w-const-lr3e-5-ep6")[1], c], color=RUN_A["col"], ls="--", lw=1.0)
    # Direct labels: what the open and filled markers mean, and which run each line is.
    rb, cb = pair("full-fp32w-lr6e-5-ep3")
    ax.annotate("all 30 problems (open)", (616, rb), xytext=(-9, 0), textcoords="offset points", ha="right",
                va="center", fontsize=7.5)
    ax.annotate("29 clean problems (filled)", (616, cb), xytext=(9, 0), textcoords="offset points",
                ha="left", va="center", fontsize=7.5)
    ax.annotate(RUN_B["name"], (616, rb), xytext=(0, 11), textcoords="offset points", ha="center", va="bottom",
                color=RUN_B["col"], fontsize=7.5)
    ax.annotate("+ LR decay", (x, r), xytext=(-9, 0), textcoords="offset points", ha="right", va="center",
                color=RUN_A["col"], fontsize=7.5)
    ax.text(1180, 0.2, RUN_A["name"], color=RUN_A["col"], fontsize=7.5, ha="center", va="center")
    ax.set_xlim(100, 1500)
    ax.set_xticks([202, 404, 606, 808, 1010, 1212, 1414])
    ax.set_xlabel("SFT updates (batch 128)")
    ax.set_ylabel("AIME 2026 accuracy (%)")
    round_ticks(ax, "y", step=1)
    ax.set_ylim(-0.15, 5)
    ax.grid(True, ls="--", lw=0.5, color="#cccccc")
    fig.tight_layout()
    save_figure(fig, HERE / "m3_decontam", png=True)
    return out


def m4_gap_direct():
    G = RUNS / "gemma4-e4b-aime-gap-check/results"
    sft16 = headline("full-fp32w-lr6e-5-ep3")["aime26"]
    cells = [("16K tokens\nt = 0.6", "gap-it-16k-t06.json", sft16),
             ("16K tokens\nt = 1.0, top-k 64", "gap-it-16k-t1.json", None),
             ("32K tokens\nt = 0.6", None, "gap-sft-32k-t06.json"),
             ("32K tokens\nt = 1.0, top-k 64", "gap-it-32k-t1.json", "gap-sft-32k-t1.json")]
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    w, out, ticks, tl = 0.38, {}, [], []
    for i, (name, itf, sft) in enumerate(cells):
        for off, src, col, who in ((-w / 2, itf, TERRA, "E4B-it"), (w / 2, sft, RUN_B["col"], "base + SFT")):
            ticks.append(i + off); tl.append(who)
            if src is None:
                ax.text(i + off, 1.5, "not run", ha="center", fontsize=7, rotation=90)
                continue
            r = src if isinstance(src, dict) else load(G / src)
            if who == "E4B-it":
                assert r["kind"] == "it" and r["samples"] == 480, src
            a, s = 100 * r["accuracy"], 100 * r["accuracy_se"]
            ax.bar(i + off, a, w, color=col, yerr=s, capsize=2, error_kw={"elinewidth": 0.8})
            ax.text(i + off, a + s + 1.5, f"{a:.1f}", ha="center", fontsize=7.5)
            out[f"{who} {name}"] = round(a, 2)
        ax.text(i, -0.16, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    ax.set_xticks(ticks, tl, fontsize=7)
    ax.set_ylabel("AIME 2026 accuracy (%)")
    ax.set_ylim(0, 65)
    round_ticks(ax, "y", step=20)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.27)
    save_figure(fig, HERE / "m4_aime_gap", png=True)
    return out


def m5_loops_grouped():
    L = load(MAIN / "analysis/aime_loops.json")
    groups = [(RUN_A["name"], RUN_A["col"], [(f"full-fp32w-const-lr3e-5-ep{k}", f"epoch {k}") for k in range(1, 7)]
               + [("full-fp32w-const-lr3e-5-cooldown202-f10", "epoch 6 + LR decay")]),
              (RUN_B["name"], RUN_B["col"], [("full-fp32w-lr6e-5-ep3", "epoch 3"),
                                              ("sft-32k-t06", "epoch 3, 32K-token cap")]),
              (RUN_C["name"], RUN_C["col"], [("sft60k-ep1", "epoch 1"), ("sft60k-ep3", "epoch 3")]),
              ("E4B-it (no extra training)", "#1b1b1b", [("it-16k-t06", "16K-token cap")])]
    cats = [("Truncated: repetition loop", TERRA), ("Truncated: other", LIGHT_TERRA),
            ("Finished, wrong", LIGHT_BLUE), ("Finished, correct", VIOLET)]
    rows, ylab, ycol, out = [], [], [], {}
    y = 0
    ys = []
    for gname, gcol, items in groups:
        ylab.append(gname); ycol.append(gcol); ys.append(y); rows.append(None); y -= 1
        for k, lab in items:
            r = L[k]
            assert "error" not in r and r["truncated_correct"] == 0, k
            t = r["truncated_classes"]
            loop = t["fuzzy_loop"] + t["loop_block"] + t["loop_phrase"]
            other = t["no_loop"] + t["after_answer"]
            assert loop + other == r["truncated"] and r["truncated"] + r["finished"] == r["samples"], k
            v = np.array([loop, other, r["finished"] - r["finished_correct"], r["finished_correct"]]) / r["samples"] * 100
            rows.append(v); ylab.append("   " + lab); ycol.append("black"); ys.append(y); y -= 1
            out[k] = [round(float(a), 1) for a in v]
        y -= 0.3
    fig, ax = plt.subplots(figsize=(6.75, 3.9))
    for yi, v in zip(ys, rows):
        if v is None:
            continue
        left = 0.0
        for j, (name, col) in enumerate(cats):
            ax.barh(yi, v[j], 0.72, left=left, color=col, label=name if yi == ys[1] else None)
            left += v[j]
        if v[0] >= 6:
            ax.text(v[0] / 2, yi, f"{v[0]:.0f}", ha="center", va="center", fontsize=7)
        ax.text(100.8, yi, f"{v[3]:.1f}", ha="left", va="center", fontsize=7)
    ax.text(100.8, ys[0], "Correct", ha="left", va="center", fontsize=7)
    ax.set_yticks(ys, ylab, fontsize=8)
    for t, c in zip(ax.get_yticklabels(), ycol):
        t.set_color(c)
        if not t.get_text().startswith("   "):
            t.set_ha("left")
    ax.tick_params(axis="y", length=0)
    ax.yaxis.set_tick_params(pad=136)
    ax.set_xlim(0, 100)
    ax.set_ylim(min(ys) - 0.6, 0.6)
    round_ticks(ax, "x", step=25)
    ax.set_xlabel("Share of 480 AIME 2026 samples (%)")
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.42, 1.09), handlelength=1.0, columnspacing=0.8,
              fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, HERE / "m5_aime_loops", png=True)
    return out

# ---------------------------------------------------------------- m9 OLMicro SFT finished + epoch-1 eval
OLM_EVAL = MAIN / "analysis/olmicro-eval"


def olm_eval(tag, label=None, merged=False):
    """EVAL_DONE line of an OLMicro eval (protocol olmicro-label-budget-math-v1) -> {bench: (acc, se, c, n, trunc)}.
    The base eval used split drivers in two regions (all 8 shards were finally scored in europe-west4); its merged
    line carries the word "merged" after the label."""
    import re
    label = label or tag
    line = [l for l in (OLM_EVAL / tag / "result.txt").read_text().splitlines() if l.startswith("EVAL_DONE")]
    assert len(line) == 1, tag
    assert line[0].startswith(f"EVAL_DONE label={label} " + ("merged {" if merged else "{")), line[0][:80]
    d = json.loads(line[0][line[0].index("{"):])
    assert set(d) == {"aime26", "math500", "gsm8k_platinum"}, d.keys()
    out = {}
    for b, txt in d.items():
        m = re.fullmatch(r"([\d.]+)\+-([\d.]+) \((\d+)/(\d+)\) trunc ([\d.]+)%", txt)
        assert m, txt
        a, se, c, n, tr = float(m[1]), float(m[2]), int(m[3]), int(m[4]), float(m[5])
        assert abs(100 * c / n - a) < 0.006, (b, txt)          # printed accuracy = correct / samples
        assert n == {"aime26": 480, "math500": 2000, "gsm8k_platinum": 1209}[b], (b, n)
        out[b] = (a, se, c, n, tr)
    return out


def m9_olmicro_sft():
    s, v = loss_curve(OLM / "results/olmicro27b-sft-b20k-lr4e-05-loss.jsonl")
    assert s[-1] == 468
    ev = olm_eval("sft-b20k-lr4e-05-ep1")
    base = olm_eval("olmicro27b-base-merged", label="olmicro27b-base", merged=True)
    # Reference: Qwen2.5-7B-Instruct under hf-qwen25-7b-instruct-math-v1 (same benchmarks, n, T, top-p and grading;
    # Qwen chat template, 30,720 new tokens). Drawn only once its merged result exists.
    qwen_dir = OLM_EVAL / "qwen25-7b-instruct-merged"
    qwen = (olm_eval("qwen25-7b-instruct-merged", label="qwen25-7b-instruct", merged=True)
            if (qwen_dir / "result.txt").exists() else None)
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.5), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.3})
    ax = axes[0]
    for seg in np.split(np.arange(len(s)), np.where(np.diff(s) > 1)[0] + 1):   # no line across missing updates
        ax.plot(s[seg], v[seg], color=TERRA, lw=0.6, alpha=0.35)
        ax.plot(s[seg], smooth(v[seg]), color=TERRA, lw=1.4)
    for k in (1, 2):
        ax.axvline(156 * k, color="black", lw=0.6, ls=":")
    for k, lab in enumerate(["epoch 1", "epoch 2", "epoch 3"]):
        ax.text(78 + 156 * k, 0.515, lab, ha="center", va="top", fontsize=8)
    ax.text(468, smooth(v)[-1] - 0.02, f"{v[-1]:.2f}", ha="right", va="top", color=TERRA, fontsize=8)
    ax.set_xlim(0, 480)
    ax.set_xticks([0, 156, 312, 468])
    ax.set_ylim(0.2, 0.53)
    round_ticks(ax, "y", ticks=[0.2, 0.3, 0.4, 0.5])
    assert v.max() < 0.53, v.max()
    ax.set_xlabel("Update (LR 4e-5)")
    ax.set_ylabel("Train loss")
    ax.set_title("OLMicro-2.7B SFT, 3 epochs")
    ax.grid(ls="--", lw=0.5, color="#cccccc")
    ax = axes[1]
    names = [("aime26", "AIME 2026"), ("math500", "MATH-500"), ("gsm8k_platinum", "GSM8K-P")]
    x = np.arange(len(names))
    groups = [(base, BASE_COL, "base", "white"), (ev, TERRA, "ep 1", "black")]
    if qwen:
        # layout limits: value labels stay under the note, and the in-bar "Qwen" label needs a tall GSM8K-P bar
        assert max(q[0] + q[1] for q in qwen.values()) < 100 and qwen["gsm8k_platinum"][0] > 15, qwen
        groups.append((qwen, BLUE, "Qwen2.5-7B-Inst.", "white"))
    w = 0.76 / len(groups)
    for gi, (src, col, lab, tc) in enumerate(groups):
        off = (gi - (len(groups) - 1) / 2) * w
        acc = [src[b][0] for b, _ in names]
        se = [src[b][1] for b, _ in names]
        ax.bar(x + off, acc, w, color=col, yerr=se, error_kw=dict(lw=0.8, capsize=2))
        for xi, a, e in zip(x + off, acc, se):
            ax.text(xi, a + e + 2, f"{a + 1e-9:.1f}", ha="center", va="bottom", fontsize=7 if qwen else 7.5)   # half-up
        # direct label inside the GSM8K-P bar instead of a legend
        ax.text(2 + off, 3, lab if lab != "Qwen2.5-7B-Inst." else "Qwen", ha="center", va="bottom", fontsize=7,
                color=tc, rotation=90)
    ax.set_xticks(x, [n for _, n in names])
    ax.set_ylim(0, 135 if qwen else 100)          # headroom for the note above the bars when there are three
    round_ticks(ax, "y", ticks=[0, 25, 50, 75, 100])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Base, epoch 1, Qwen2.5-7B-Inst." if qwen else "Base vs epoch-1 checkpoint (update 156)")
    ax.text(0.03, 0.97, "T 1.0, 32K new tokens\n(Qwen: chat template, 30K)\nerror bars: ± 1 SE" if qwen else
            "OLMicro eval: T 1.0, 32K tokens\nerror bars: ± 1 SE", transform=ax.transAxes, ha="left", va="top",
            fontsize=7.5)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.18)
    save_figure(fig, HERE / "m9_olmicro_sft", png=True)
    return {"final_loss": round(float(v[-1]), 3), "steps": int(s[-1]), "ep1": ev, "base": base, "qwen25_7b_instruct": qwen}


# ---------------------------------------------------------------- m10 RL-Zero attempts, Dec 4-5 (driver logs)
RL_LOGS = [("E4B RL-Zero", ["e4b-rlzero-smoke", "e4b-rlzero-smoke-2"], VIOLET),
           ("OLMicro RL-Zero", ["olmicro-rlzero"], TERRA)]
# How each attempt ended. "bug" = a code, config or memory failure in the RL job; "lost" = the spot slice went away
# (preempted, deleted, or gone during staging). Causes from the journal entries for these attempts (2026-12-03 to 05).
# Keyed by attempt name; rl_attempts() checks each kind against the driver log's own evidence.
RL_END = {
    "e4b-rlzero-20261204T031324Z": ("lost", ""),
    "e4b-rlzero-20261204T032234Z": ("bug", "vLLM head_dim"),
    "e4b-rlzero-20261204T035239Z": ("bug", "KV cache sizing"),
    "e4b-rlzero-20261204T041409Z": ("bug", "KV cache sizing"),
    "e4b-rlzero-20261204T042916Z": ("bug", "weight sync"),
    "e4b-rlzero-20261204T050638Z": ("lost", ""),
    "e4b-rlzero-20261205T095833Z": ("lost", ""),
    "olmicro-rl-20261204T040359Z": ("bug", "KV cache 52 GiB"),
    "olmicro-rl-20261204T134832Z": ("lost", ""),
    "olmicro-rl-20261204T144000Z": ("lost", ""),
    "olmicro-rl-20261204T150522Z": ("lost", ""),
    "olmicro-rl-20261204T174803Z": ("lost", ""),
    "olmicro-rl-20261204T202600Z": ("bug", "v6e-64: HBM 34 > 31 GB"),
    "olmicro-rl-20261204T224021Z": ("lost", ""),
    "olmicro-rl-20261205T013619Z": ("lost", ""),      # train phase crashed as the slice went NOT_FOUND
    "olmicro-rl-20261205T022158Z": ("lost", ""),
    "olmicro-rl-20261205T033735Z": ("lost", ""),
    "olmicro-rl-20261205T041850Z": ("lost", ""),
    "olmicro-rl-20261205T055045Z": ("lost", ""),
    "olmicro-rl-20261205T092406Z": ("lost", ""),      # launch ssh failed, slice closed
    "olmicro-rl-20261205T105852Z": ("lost", ""),
    "olmicro-rl-20261205T111939Z": ("bug", "first train step: HBM"),
    "olmicro-rl-20261205T134426Z": ("bug", "first train step: HBM"),
    "olmicro-rl-20261205T173611Z": ("lost", ""),
    "olmicro-rl-20261205T180705Z": ("lost", ""),
    "olmicro-rl-20261205T210249Z": ("lost", ""),
    "olmicro-rl-20261205T213813Z": ("lost", ""),
}
# Attempts whose log carries evidence for both kinds; RL_END's kind needs a sourced reason here.
RL_CONFLICT = {
    "e4b-rlzero-20261204T031324Z": ("lost", "slice entered DELETING during the idle probe (journal 2026-12-04); the "
                                            "old driver logged 'ended: fail'"),
    "olmicro-rl-20261205T013619Z": ("lost", "rl FAIL 01:58Z, then slice NOT_FOUND and 'ended: lost' 02:01Z (journal "
                                            "2026-12-05); the crash's trigger is not verified"),
}
RL_CUTOFF = 48.0   # hours after Dec 4 00:00 UTC: the figure's window; later claims are left out of marks and totals


def rl_attempts(d):
    """Parse a driver.log into attempts: claim / setup / launch / stop / release times (hours since Dec 4 00:00 UTC)
    and the accelerator. The kind in RL_END must be among the log's own evidence: failure lines (rl FAIL -> bug;
    a slice state in the driver's GONE_STATES or chips not idle -> lost) plus the driver's 'ended: fail|lost' verdict.
    A 'stage failed' line only stops the clock: the driver itself decides from the slice state whether it was lost."""
    import re
    from datetime import datetime, timezone
    t0 = datetime(2026, 12, 4, tzinfo=timezone.utc).timestamp()
    att = {}
    for line in (MAIN / "analysis" / d / "driver.log").read_text().splitlines():
        m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) (.*)", line)
        if not m:
            continue
        h = (datetime.strptime(m[1], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp() - t0) / 3600
        msg = m[2]
        c = re.match(r"claimed (\S+) (\S+) ", msg)
        if c:
            att[c[1]] = {"claim": h, "acc": c[2], "sig": set()}
            continue
        r = re.match(r"(?:released |STOP: )?(\S+) ", msg)
        if not r or r[1] not in att:
            continue
        a = att[r[1]]
        if msg.endswith("setup done"):
            a["setup"] = h
        elif "rl launch: started" in msg:
            a["launch"] = h
        elif msg.startswith("released") and "end" not in a:
            a["end"] = h
        e = re.match(r"\S+ ended: (fail|lost);", msg)   # the driver's own verdict line, not worker output
        if e:
            a["sig"].add("bug" if e[1] == "fail" else "lost")
        t = re.match(r"(?:\S+ ended: |released |\S+ released by hand ).*; total ([0-9.]+) chip-hours$", msg)
        if t:                                 # cumulative ledger after this attempt ('ended:' or a manual release)
            a["total"] = float(t[1])
        if "rl: FAIL" in msg:
            a["sig"].add("bug")
            a.setdefault("stop", h)
        probe = bool(re.match(r"\S+ STOP: chips not confirmed idle|\S+ slice gone before the idle probe", msg))
        if probe:
            a.setdefault("probe_stop", True)  # stopped at the idle probe, before staging began
        if probe or re.match(r"\S+ state (GONE|PREEMPTED|TERMINATED|DELETING|STOPPED|STOPPING)\b", msg):
            # the driver's own '<attempt> state <STATE>' line; states from probe_driver.GONE_STATES
            a["sig"].add("lost")
            a.setdefault("stop", h)
            a.setdefault("lost_at", h)
        if "stage failed" in msg:
            a.setdefault("stop", h)
    att = {k: a for k, a in att.items() if a["claim"] < RL_CUTOFF}
    for k, a in att.items():
        assert "end" in a and k in RL_END, (d, k)
        sig = a.pop("sig")
        assert RL_END[k][0] in sig, (k, RL_END[k], sig)
        assert len(sig) == 1 or RL_CONFLICT.get(k, ("",))[0] == RL_END[k][0], (k, RL_END[k], sig)
        a.setdefault("stop", a["end"])
        a.setdefault("lost_at", a["end"])     # loss only confirmed at release when no loss line was logged
    return att


def rl_chip_hours(d, att):
    """Chip-hours in run dir d up to the cutoff: the driver's cumulative total after the last attempt claimed before
    it. Equal to state.json's ledger whenever every claim in the log is inside the window."""
    if not att:
        return 0.0
    last = max(att.values(), key=lambda a: a["claim"])
    assert "total" in last, (d, "last in-window attempt has no closing ledger total")
    tot = last["total"]
    claims = len(re.findall(r"Z claimed ", (MAIN / "analysis" / d / "driver.log").read_text()))
    if claims == len(att):
        assert abs(tot - load(MAIN / "analysis" / d / "state.json")["chip_hours"]) < 0.01, (d, tot)
    return tot


def m10_rl_attempts():
    """Every RL-Zero attempt on Dec 4-5 on one time axis, one track per run. Failure causes are labeled where they
    happened (failures within 3 h of a group's first share its label); spot losses get a cross."""
    fig, ax = plt.subplots(figsize=(6.75, 2.5))
    out, ylabels = {}, []
    for ri, (name, dirs, col) in enumerate(RL_LOGS):
        y = len(RL_LOGS) - 1 - ri
        att, chip = {}, 0.0
        for d in dirs:
            a_d = rl_attempts(d)
            att |= a_d
            chip += rl_chip_hours(d, a_d)
        bugs = []
        for k, a in sorted(att.items(), key=lambda kv: kv[1]["claim"]):
            kind, note = RL_END[k]
            st = a.get("setup", a.get("launch", None if a.get("probe_stop") else a["stop"]))
            if st is not None and st > a["claim"]:   # staging from claim until setup, launch, or the stop                 # staging; true widths (an attempt lost before staging has no bar)
                ax.barh(y, st - a["claim"], left=a["claim"], height=0.42, color="#d9d9d9", edgecolor="black", lw=0.3)
            if "launch" in a and a["stop"] > a["launch"]:   # RL job from launch until the failure or loss was seen
                ax.barh(y, a["stop"] - a["launch"], left=a["launch"], height=0.42, color=col, edgecolor="black",
                        lw=0.3)
            if kind == "lost":                  # cross where the loss was logged, or at release if never logged
                ax.plot(a["lost_at"], y + 0.36, marker="x", ms=4, mew=0.9, color="black")
            elif bugs and a["stop"] - bugs[-1][0][2] < 3:      # failed within 3 h of the group's first failure
                bugs[-1].append((a["claim"], note, a["stop"]))
            else:
                bugs.append([(a["claim"], note, a["stop"])])
            out[k] = {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in a.items()} | {"end_kind": kind}
        for grp in bugs:                        # cause labels under the track, starting at the group's first claim
            notes = [n for _, n, _ in grp]
            txt = ", ".join(f"{n} ×{notes.count(n)}" if notes.count(n) > 1 else n for n in dict.fromkeys(notes))
            ax.plot([grp[0][0]] * 2, [y - 0.24, y - 0.4], color="black", lw=0.6)
            ax.text(grp[0][0], y - 0.44, txt, ha="left", va="top", fontsize=7)
        n_lost = sum(RL_END[k][0] == "lost" for k in att)
        ylabels.append((y, f"{name}\n{len(att)} attempts, {chip:.0f} chip-h\n{n_lost} lost, {len(att) - n_lost} failed",
                        col))
        out[name] = {"attempts": len(att), "lost": n_lost, "chip_hours": round(chip, 2)}
    ax.set_yticks([y for y, _, _ in ylabels], [t for _, t, _ in ylabels], fontsize=8)
    for t, (_, _, col) in zip(ax.get_yticklabels(), ylabels):
        t.set_color(col)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.9, len(RL_LOGS) - 0.45)
    ax.set_xlim(0, 48)
    ticks = range(0, 49, 6)
    ax.set_xticks(ticks, [{0: "Dec 4\n", 24: "Dec 5\n", 48: "Dec 6\n"}.get(h, "\n") + f"{h % 24:02d}:00" for h in ticks])
    ax.grid(axis="x", ls="--", lw=0.5, color="#cccccc")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("UTC (gray: staging; color: RL job running; ×: spot slice lost; labels: why the job failed)",
                  fontsize=8)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.97, bottom=0.27)
    save_figure(fig, HERE / "m10_rl_attempts", png=True)
    return out


# ---------------------------------------------------------------- m11 SFT data composition and AIME 1985-2025 overlap
def m11_data_composition():
    """Left: rows of the 26K and 60K SFT sets by OpenR1 source. Right: share of the AIME problems of each period found
    in each set, 1985-2025. Numbers come from data_composition.json (data_composition.py: pinned inputs, the audit's
    match rule, answer-only matches read by hand)."""
    d = load(HERE / "data_composition.json")
    comp = d["composition"]
    assert sum(comp["26K"].values()) == 25909 and sum(comp["60K"].values()) == 60000, comp
    big = ["cn_k12", "olympiads"]
    small = ["cn_contest", "aops_forum", "amc_aime"]
    assert set(comp["26K"]) | set(comp["60K"]) <= set(big + small) | {"inequalities", "olympiads_ref", "number_theory"}
    colors = {"cn_k12": "#b9d7ea", "olympiads": "#8a84b8", "cn_contest": "#c9c4e4", "aops_forum": "#e9b9a3",
              "amc_aime": TERRA, "other": "#e6e6e6"}
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.5), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    for yi, name in ((1, "26K"), (0, "60K")):
        c = comp[name]
        other = sum(v for s, v in c.items() if s not in big + small)
        left = 0
        for s, v in [(s, c.get(s, 0)) for s in big + small] + [("other", other)]:
            if v:
                ax.barh(yi, v / 1000, left=left / 1000, height=0.42, color=colors[s], edgecolor="black", lw=0.4)
                if s in big:
                    ax.text((left + v / 2) / 1000, yi, f"{s} {v / 1000:.1f}K", ha="center", va="center", fontsize=7)
                left += v
        rest = ", ".join(f"{s} {c[s] / 1000:.1f}K" for s in small) + f", other {other / 1000:.1f}K"
        ax.text(0, yi - 0.27, "+ " + rest, ha="left", va="top", fontsize=6.5)
    ax.set_yticks([1, 0], [f"26K\n{sum(comp['26K'].values()):,} rows", f"60K\n{sum(comp['60K'].values()):,} rows"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 60)
    round_ticks(ax, "x", step=20)
    ax.set_xlabel("Training rows (thousands), by OpenR1 source")
    ax.set_ylim(-0.75, 1.45)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax = axes[1]
    by = {int(y): v for y, v in d["aime_by_year"].items()}
    assert sorted(by) == list(range(1983, 2026)), sorted(by)
    bins = [(1985, 1994), (1995, 2004), (2005, 2014), (2015, 2023), (2024, 2025)]
    x = np.arange(len(bins))
    for k, (name, col) in enumerate((("26K", VIOLET), ("60K", TERRA))):
        hit = [sum(by[y][f"in_{name}"] for y in range(a, b + 1)) for a, b in bins]
        tot = [sum(by[y]["problems"] for y in range(a, b + 1)) for a, b in bins]
        pct = [100 * h / t for h, t in zip(hit, tot)]
        ax.bar(x + (k - 0.5) * 0.38, pct, 0.38, color=col, edgecolor="black", lw=0.4)
        for xi, p_ in zip(x, pct):
            ax.text(xi + (k - 0.5) * 0.38, p_ + 1.5, f"{p_ + 1e-9:.0f}", ha="center", va="bottom", fontsize=6.5)
        ax.text(0.98, 0.97 - 0.1 * k, f"{name}: {d['aime_1985_2025'][f'in_{name}']} of "
                f"{d['aime_1985_2025']['problems']}", transform=ax.transAxes, ha="right", va="top", color=col, fontsize=7.5)
    assert all(by[y][f"in_{n}"] == 0 for y in (2024, 2025) for n in ("26K", "60K"))
    ax.set_xticks(x, [f"{a}–{str(b)[2:]}" for a, b in bins], fontsize=7.5)
    ax.set_ylim(0, 75)
    round_ticks(ax, "y", ticks=[0, 25, 50, 75])
    ax.set_ylabel("AIME problems matched (%)")
    ax.set_xlabel("AIME years (archived problems)")
    ax.grid(axis="y", ls="--", lw=0.5, color="#cccccc")
    ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.0)
    save_figure(fig, HERE / "m11_data_composition", png=True)
    return {"composition": comp, "aime_1985_2025": d["aime_1985_2025"], "aime_1983_2025": d["aime_1983_2025"],
            "bins": {f"{a}-{b}": {n: [sum(by[y][f"in_{n}"] for y in range(a, b + 1)),
                                      sum(by[y]["problems"] for y in range(a, b + 1))] for n in ("26K", "60K")}
                     for a, b in bins}}


def main():
    apply_style(9)
    summary = {}
    for name, fn in [("m1", m1_trajectory), ("m1b", m1b_level5), ("m1c", m1c_aime), ("m2", m2_paired), ("m3", m3_decontam_direct),
                     ("m4", m4_gap_direct), ("m5", m5_loops_grouped), ("m6", m6_codeforces), ("m7", m7_in_progress), ("m7b", m7b_progress),
                     ("m8", m8_probe), ("m9", m9_olmicro_sft), ("m10", m10_rl_attempts),
                     ("m11", m11_data_composition)]:
        summary[name] = fn()
        plt.close("all")
    (HERE / "numbers.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
