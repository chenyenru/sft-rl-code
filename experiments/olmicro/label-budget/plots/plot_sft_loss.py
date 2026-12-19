"""Training-loss curves of the OLMicro-2.7B SFT runs (user 2026-12-06 'plot those loss curves for each').

Reads the controller's per-update loss logs, runs/<supervisor run dir>/results/<run>-loss.jsonl (one row per optimizer
update, {"step", "loss"}; later attempts win), and draws one panel per data set with epochs on the x axis, so runs over
data of different sizes line up: B=20K (156 updates/epoch), the full pool (451) and science (31). Thin lines are the
per-update loss, thick lines a centered moving average. Writes runs/plots/sft_loss.{pdf,png}.

  python3 plot_sft_loss.py
"""
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path.home() / '.claude/skills/figure-guide/scripts'))
from paper_style import apply_style, round_ticks, save_figure  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / 'runs'
WINDOW = 15   # moving-average width in updates (science: 5)

# (panel title, updates per epoch, [(label, supervisor run dir, run name, color, dashed)])
PANELS = [
  ('B=20K problems (20,000 rows)', 156, [
    ('lr 4e-5', 'olmicro27b-sft-b20k-us-east5', 'olmicro27b-sft-b20k-lr4e-05', '#483e8c', False),
    ('lr 1e-4', 'olmicro27b-sft-b20k-us-central1', 'olmicro27b-sft-b20k-lr0.0001', '#1b76d2', False),
    # the paused us-east5 lr 1e-4 run (steps 1-180) restarted from step 0 in us-central1 and overlaps it: left out
    ('lr 3e-4', 'olmicro27b-sft-b20k-us-central1', 'olmicro27b-sft-b20k-lr0.0003', '#dc8969', False),
    ('lr 1e-3', 'olmicro27b-sft-b20k-us-central1', 'olmicro27b-sft-b20k-lr0.001', '#b03a2e', False),
  ]),
  ('Full pool (57,728 rows)', 451, [
    ('lr 4e-5', 'olmicro27b-sft-full-us-central1', 'olmicro27b-sft-full-lr4e-05', '#483e8c', False),
    ('lr 1e-4', 'olmicro27b-sft-full-us-central1', 'olmicro27b-sft-full-lr0.0001', '#1b76d2', False),
  ]),
  ('Science (3,968 rows)', 31, [
    ('lr 3e-5', 'olmicro27b-sft-science-us-central1', 'olmicro27b-sft-science-lr3e-05', '#483e8c', False),
  ]),
]
YMAX = 1.0


def load(run_dir, name):
  f = RUNS / run_dir / 'results' / f'{name}-loss.jsonl'
  rows = {}
  if f.exists():
    for line in f.read_text().splitlines():
      try:
        r = json.loads(line)
        rows[int(r['step'])] = float(r['loss'])
      except (ValueError, KeyError, TypeError):
        pass
  steps = sorted(rows)
  return steps, [rows[s] for s in steps]


def smooth(xs, ys, w):
  """Centered moving average over updates present in the log (gaps are skipped, not interpolated)."""
  out = []
  for i in range(len(ys)):
    lo, hi = max(0, i - w // 2), min(len(ys), i + w // 2 + 1)
    out.append(sum(ys[lo:hi]) / (hi - lo))
  return xs, out


def main():
  apply_style()
  fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.5))
  notes = []
  for ax, (title, per_epoch, curves) in zip(axes, PANELS):
    xmax, clipped = 0.0, []
    for label, run_dir, name, color, dashed in curves:
      steps, losses = load(run_dir, name)
      if not steps:
        notes.append(f'{name}: no loss log')
        continue
      ep = [s / per_epoch for s in steps]
      xmax = max(xmax, ep[-1])
      ls = '--' if dashed else '-'
      ax.plot(ep, losses, color=color, lw=0.4, alpha=0.35, ls=ls)
      w = 5 if per_epoch < 50 else WINDOW
      sx, sy = smooth(ep, losses, w)
      ax.plot(sx, sy, color=color, lw=1.3, ls=ls, label=f'{label}, step {steps[-1]}')
      peak = max(losses)
      if peak > YMAX:   # clipped by the y axis: say so in the figure itself
        clipped.append(f'{label} peaks at {peak:.2f} (step {steps[losses.index(peak)]})')
        notes.append(f'{title}, {label}: peak loss {peak:.2f} at step {steps[losses.index(peak)]} (off the axis)')
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('Epoch')
    ax.set_xlim(0, max(1.0, math.ceil(xmax * 2) / 2))   # always includes the last logged update
    if clipped:
      ax.text(0.97, 0.02, '; '.join(clipped) + ', off the axis', transform=ax.transAxes, ha='right', va='bottom',
              fontsize=6.5)
    ax.set_ylim(0.0, YMAX)
    round_ticks(ax, 'y', ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(True, ls='--', lw=0.4, alpha=0.5)
    # B=20K: its curves fill the left half, so the legend goes upper right; the others have an empty lower left
    ax.legend(frameon=False, fontsize=7, loc='upper right' if per_epoch == 156 else 'lower left')
  axes[0].set_ylabel('Training loss')
  fig.tight_layout()
  out = RUNS / 'plots' / 'sft_loss'
  out.parent.mkdir(exist_ok=True)
  save_figure(fig, str(out), png=True)
  for n in notes:
    print(n)
  print(f'wrote {out}.pdf and {out}.png')


if __name__ == '__main__':
  main()
