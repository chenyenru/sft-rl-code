"""Benchmark scores of the OLMicro-2.7B SFT checkpoints evaluated so far (user 2026-12-07 'can you plot figures from
these first').

Reads every finished eval from the controller's driver logs (no bucket access): the 'EVAL_DONE label=L {...}' line that
the drivers write when an eval completes. Three log trees, each its own source, since the same label can name different
checkpoints in different regions (the us-east5 and us-central1 B=20K lr 1e-4 runs are separate trainings):
  ('us-east5', 'v6e-8')        olmicro-eval/<label>/driver.log         eval_driver.py, one v6e-8 host
  ('us-central1', 'v6e-32')    olmicro-evalmh/<label>/driver.log       mh_eval_driver.py, 8 v6e-32 hosts
  ('us-central1', 'v6e-8')     olmicro-evalmh/v6e8/<label>/driver.log  eval_driver.py launched by mh_auto_eval.py
Hatched bars are v6e-8 evals, solid bars v6e-32. Each value looks like '68.05+-1.68 (1361/2000) trunc 0.9%' (accuracy %, standard error over problems,
correct/samples, truncation at the token cap). The math base comes from olmicro27b-base-merged/result.json, the science
base from the science-olmicro27b-base-euw4 driver log (both bases ran on v6e-8). Within one region, a label that
appears in several logs must report the same numbers, or the script stops.

Two figures, written to runs/plots/:
  sft_eval_math_lr.{pdf,png}   B=20K SFT, epoch 1, one bar per LR on AIME 2026, MATH-500 and GSM8K-Platinum
                               (protocol olmicro-label-budget-math-v1, bfa94f857fc4); LRs not evaluated yet are marked.
  sft_eval_science.{pdf,png}   science SFT (lr 3e-5) by epoch on GPQA Diamond and MMLU-Pro science (protocol
                               399d0bafa4c3); epochs not evaluated yet are left out.

  python3 plot_sft_evals.py
"""
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches  # noqa: E402,F401

sys.path.insert(0, str(Path.home() / '.claude/skills/figure-guide/scripts'))
from paper_style import apply_style, round_ticks, save_figure  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
AN = REPO / 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis'
OUT = Path(__file__).resolve().parents[1] / 'runs/plots'
DONE_RE = re.compile(r'EVAL_DONE label=(\S+)[^{]*(\{.*\})')   # merged split evals put words before the JSON
SINGLE_HOST = ('v6e-8', 'v5p-8')   # hatched: one-host eval_driver path
CLAIM_RE = re.compile(r'\bclaimed \S+ (v6e-8|v5p-8|v6e-32|v5p-32|v6e-64) ')
VAL_RE = re.compile(r'^([0-9.]+)\+-([0-9.]+) \((\d+)/(\d+)\) trunc ([0-9.]+)%$')

MATH = [('aime26', 'AIME 2026'), ('math500', 'MATH-500'), ('gsm8k_platinum', 'GSM8K-Platinum')]
SCIENCE = [('gpqa_diamond', 'GPQA Diamond'), ('mmlu_pro_sci', 'MMLU-Pro science')]
# (bar label, eval label or None for the base, region of the trained checkpoint, color). lr 4e-5 trained only in
# us-east5; 1e-4, 3e-4 and 1e-3 are the us-central1 runs (the paused us-east5 lr 1e-4 run is a different checkpoint).
LRS = [('base', None, None, '#9e9e9e'),
       ('4e-5', 'sft-b20k-lr4e-05-ep1', 'us-east5', '#483e8c'),
       ('1e-4', 'sft-b20k-lr1e-04-ep1', 'us-central1', '#1b76d2'),
       ('3e-4', 'sft-b20k-lr3e-04-ep1', 'us-central1', '#dc8969'),
       ('1e-3', 'sft-b20k-lr1e-03-ep1', 'us-central1', '#b03a2e')]
SOURCES = [('olmicro-eval/*/driver.log', 'us-east5', 'v6e-8'),
           ('olmicro-evalmh/v6e8/*/driver.log', 'us-central1', 'v6e-8'),
           ('olmicro-evalmh/*/driver.log', 'us-central1', 'v6e-32')]


def parse(value):
  m = VAL_RE.match(value.strip())
  if not m:
    raise ValueError(f'unexpected eval value {value!r}')
  acc, se, c, n, tr = m.groups()
  return dict(acc=float(acc), se=float(se), correct=int(c), samples=int(n), trunc=float(tr))


def finished_evals():
  """{(label, region): dict(scores=..., acc=accelerator)}; stops if one label in one region reports two results."""
  found = {}
  for pattern, region, acc in SOURCES:
    for path in sorted(glob.glob(str(AN / pattern))):
      claimed = None   # accelerator of the latest claim in this log (eval_driver may fall back to v5p-8)
      with open(path, errors='replace') as f:
        for line in f:
          c = CLAIM_RE.search(line)
          if c:
            claimed = c.group(1)
          m = DONE_RE.search(line)
          if not m:
            continue
          label, scores = m.group(1), {k: parse(v) for k, v in json.loads(m.group(2)).items()}
          new = dict(scores=scores, acc=claimed or acc)
          old = found.get((label, region))
          if old and old != new:
            raise RuntimeError(f'{label} ({region}): two different results or accelerators ({path})')
          found[(label, region)] = new
  return found


def math_base():
  s = json.loads((AN / 'olmicro-eval/olmicro27b-base-merged/result.json').read_text())
  if not s['protocol_sha256'].startswith('bfa94f857fc4'):
    raise RuntimeError('math base result is not protocol bfa94f857fc4')
  return {k: dict(acc=v['accuracy'], se=v['se'], trunc=v['truncated']) for k, v in s['summary'].items()}


def science_base(evals):
  path = AN / 'olmicro-eval/science-olmicro27b-base-euw4/driver.log'
  with open(path, errors='replace') as f:
    hits = [DONE_RE.search(line) for line in f]
  hits = [h for h in hits if h]
  if not hits:
    raise RuntimeError(f'no EVAL_DONE in {path}')
  return {k: parse(v) for k, v in json.loads(hits[-1].group(2)).items()}


def bars(ax, xs, scores, colors, hatches=()):
  for x, s, c in zip(xs, scores, colors):
    if s is None:
      ax.text(x, 1.5, 'not yet\nevaluated', ha='center', va='bottom', fontsize=7, rotation=90)
      continue
    ax.bar(x, s['acc'], width=0.72, color=c, edgecolor='black', linewidth=0.5,
           hatch='////' if x in hatches else None, yerr=s['se'], error_kw=dict(lw=0.8, capsize=2, ecolor='black'))


def plot_math(evals):
  base = math_base()
  fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.3))
  xs = list(range(len(LRS)))
  found = [dict(scores=base, acc='v6e-8') if lab is None else evals.get((lab, region)) for _, lab, region, _ in LRS]
  hatches = {i for i, e in enumerate(found) if e and e['acc'] in SINGLE_HOST}
  for ax, (key, title) in zip(axes, MATH):
    scores = [(e or {}).get('scores', {}).get(key) for e in found]
    bars(ax, xs, scores, [c for *_, c in LRS], hatches=hatches)
    ax.set_xticks(xs, [n for n, *_ in LRS])
    ax.set_title(title)
    ax.set_xlabel('learning rate')
    top = 20 if key == 'aime26' else 100
    ax.set_ylim(0, top)
    round_ticks(ax, 'y', step=5 if key == 'aime26' else 25)
  axes[0].set_ylabel('accuracy (%)')
  hatch = matplotlib.patches.Patch(facecolor='white', edgecolor='black', linewidth=0.5, hatch='////',
                                   label='hatched: single-host eval\nsolid: 8-host v6e-32 eval')
  axes[0].legend(handles=[hatch], loc='upper right', frameon=False, fontsize=7, handlelength=1.2)
  fig.tight_layout(w_pad=1.2)
  save_figure(fig, str(OUT / 'sft_eval_math_lr'), png=True)


def plot_science(evals):
  base = science_base(evals)
  eps = sorted(int(m.group(1)) for lab, region in evals if region == 'us-central1'
               for m in [re.fullmatch(r'sft-science-lr3e-05-ep(\d+)', lab)] if m)
  groups = [('base', dict(scores=base, acc='v6e-8'))] + \
           [(f'epoch {e}', evals[(f'sft-science-lr3e-05-ep{e}', 'us-central1')]) for e in eps]
  hatches = {i for i, (_, g) in enumerate(groups) if g['acc'] in SINGLE_HOST}
  colors = ['#9e9e9e', '#483e8c', '#1b76d2', '#dc8969', '#b03a2e', '#5b8c5a', '#8c5b3e'][:len(groups)]
  fig, axes = plt.subplots(1, 2, figsize=(3.4 + 0.35 * len(groups), 2.2))
  xs = list(range(len(groups)))
  for ax, (key, title) in zip(axes, SCIENCE):
    bars(ax, xs, [g['scores'].get(key) for _, g in groups], colors, hatches=hatches)
    ax.set_xticks(xs, [n.replace('epoch ', 'ep ') for n, _ in groups])
    ax.set_title(title)
    ax.set_ylim(0, 60)
    round_ticks(ax, 'y', step=20)
  axes[0].set_ylabel('accuracy (%)')
  hatch = matplotlib.patches.Patch(facecolor='white', edgecolor='black', linewidth=0.5, hatch='////',
                                   label='hatched: single-host eval\nsolid: 8-host v6e-32 eval')
  axes[1].legend(handles=[hatch], loc='upper left', frameon=False, fontsize=7, handlelength=1.2)
  fig.tight_layout(w_pad=1.2)
  save_figure(fig, str(OUT / 'sft_eval_science'), png=True)


def main():
  apply_style()
  OUT.mkdir(parents=True, exist_ok=True)
  evals = finished_evals()
  for (lab, region), e in sorted(evals.items()):
    print(lab, region, e['acc'], {k: v['acc'] for k, v in e['scores'].items()})
  plot_math(evals)
  plot_science(evals)


if __name__ == '__main__':
  main()
