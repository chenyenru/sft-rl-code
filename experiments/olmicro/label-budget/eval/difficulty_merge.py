#!/usr/bin/env python3
"""Controller side of the base-difficulty labels (build_difficulty_protocol.py, difficulty_summary.py): checks the one
DIFFSUM line read back from a TPU VM, joins it with olmicro-pool-v1 and writes the per-problem file and two figures.
No Cloud Storage call.

  python3 difficulty_merge.py CAPTURE_FILE DATA_DIR OUT_DIR
CAPTURE_FILE holds the VM's output: the `pack` status line (its last DIFFSUM / DIFFSUM_FAIL line decides; a failure
stops here) and, after it, every `chunk` read (DIFFCHUNK lines, each index once; a repeat must be identical); DATA_DIR is build_difficulty_protocol.py's
OUT_DIR (manifest.json names the pool, its sha256, the partitions and n). Writes to OUT_DIR:
  per_problem.parquet / per_problem.csv  one row per B=20K problem, joinable to the SFT rows by problem_id:
      problem_id, pool_row, source, label (the eval label = partition), correct (one 0/1 per sample, e.g. 1001),
      n_samples, n_correct, pass_rate, truncated (samples that hit 16,384 tokens), format_valid, mean_new_tokens,
      max_new_tokens, prompt_tokens, sft_tokens, trace_tokens (= sft_tokens - prompt_tokens, the SFT trace length)
  difficulty_by_source.pdf/.png      share of problems at each pass rate (0/4 .. 4/4), all and by source
  difficulty_vs_trace_length.pdf/.png  mean pass rate (+- SE over problems) in trace-length deciles, all and by source
  summary.json                        the numbers the captions quote
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

STYLE = pathlib.Path.home() / '.claude/skills/figure-guide/scripts'
MIN_BIN = 30   # a decile point needs at least this many problems of its source


def read_table(path):
  """(meta, table) from a capture file: the last status line, then the chunks after it, reassembled and checked."""
  lines = pathlib.Path(path).read_text().splitlines()
  st = [i for i, l in enumerate(lines) if l.startswith(('DIFFSUM ', 'DIFFSUM_FAIL'))]
  if not st or lines[st[-1]].startswith('DIFFSUM_FAIL'):
    sys.exit(f'no successful DIFFSUM status as the last status line of {path}: {lines[st[-1]][:300] if st else ""}')
  _, want, length, chunks = lines[st[-1]].split(' ')
  got = {}
  for l in lines[st[-1] + 1:]:
    if l.startswith('DIFFCHUNK '):
      _, i, part = l.split(' ', 2)
      if got.setdefault(int(i), part) != part:
        sys.exit(f'chunk {i} read twice with different contents')
  if sorted(got) != list(range(int(chunks))):
    sys.exit(f'chunks {sorted(got)} read, want 0..{int(chunks) - 1}')
  b64 = ''.join(got[i] for i in range(int(chunks)))
  if len(b64) != int(length):
    sys.exit(f'{len(b64)} characters reassembled, want {length}')
  table = gzip.decompress(base64.b64decode(b64, validate=True))
  if hashlib.sha256(table).hexdigest() != want:
    sys.exit('the reassembled table does not match its sha256')
  first, rest = table.split(b'\n', 1)
  if not first.startswith(b'#meta '):
    sys.exit('no #meta line')
  return json.loads(first[6:]), pd.read_csv(io.BytesIO(rest), sep='\t', dtype=str, keep_default_na=False)


def check_meta(meta, manifest):
  """Every partition's result.json came from the manifest's checkpoint and its own protocol."""
  want = {l['label']: l for l in manifest['labels']}
  if set(meta) != set(want):
    sys.exit(f'labels {sorted(meta)} read back, manifest has {sorted(want)}')
  for label, m in meta.items():
    ps = m.get('protocol_sha256')
    if m.get('checkpoint') != manifest['ckpt'] or not (isinstance(ps, str) and re.fullmatch(r'[0-9a-f]{64}', ps)
                                                       and ps.startswith(want[label]['protocol_sha12'])):
      sys.exit(f'{label}: checkpoint {m.get("checkpoint")} protocol {m.get("protocol_sha256")} differ from the manifest')


def per_problem(t, manifest, pool):
  n = int(manifest['n'])
  b = pool.iloc[:int(manifest['problems'])].reset_index(drop=True)
  if hashlib.sha256(pathlib.Path(manifest['pool']).read_bytes()).hexdigest() != manifest['pool_sha256']:
    sys.exit('pool.parquet differs from the one the protocols were built from')
  if len(t) != len(b) or set(t.problem_id) != set(b.problem_id) or t.problem_id.duplicated().any():
    sys.exit(f'{len(t)} rows / {t.problem_id.nunique()} problems; want the {len(b)} B problems once each')
  labels = {l['label']: k for k, l in enumerate(manifest['labels'])}
  part = manifest['partition_of']
  bad = t[t.apply(lambda r: labels.get(r.label) != part[r.problem_id], axis=1)]
  if len(bad):
    sys.exit(f'{len(bad)} problems come from another partition label than the manifest says, e.g. {bad.iloc[0].problem_id}')
  for col in ('correct', 'finished', 'format_valid'):
    if not t[col].str.fullmatch(f'[01]{{{n}}}').all():
      sys.exit(f'{col}: not {n} 0/1 characters everywhere')
  toks = t.new_tokens.str.split(',').map(lambda xs: [int(x) for x in xs])
  if (toks.map(len) != n).any():
    sys.exit(f'new_tokens: not {n} numbers everywhere')
  if any(c == '1' and f == '0' for cs, fs in zip(t.correct, t.finished) for c, f in zip(cs, fs)):
    sys.exit('a correct sample that did not finish')
  d = pd.DataFrame(dict(
      problem_id=t.problem_id, label=t.label, correct=t.correct, n_samples=n,
      n_correct=t.correct.str.count('1'), truncated=n - t.finished.str.count('1'),
      format_valid=t.format_valid.str.count('1'), mean_new_tokens=toks.map(np.mean), max_new_tokens=toks.map(max)))
  d['pass_rate'] = d.n_correct / n
  d = b[['problem_id', 'source', 'tokens', 'prompt_tokens']].rename(columns={'tokens': 'sft_tokens'}).reset_index() \
      .rename(columns={'index': 'pool_row'}).merge(d, on='problem_id', validate='one_to_one')
  d['trace_tokens'] = d.sft_tokens - d.prompt_tokens
  cols = ['problem_id', 'pool_row', 'source', 'label', 'correct', 'n_samples', 'n_correct', 'pass_rate', 'truncated',
          'format_valid', 'mean_new_tokens', 'max_new_tokens', 'prompt_tokens', 'sft_tokens', 'trace_tokens']
  return d[cols].sort_values('pool_row').reset_index(drop=True)


def se(x):
  return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None


def finite(x):
  return x if x is not None and np.isfinite(x) else None


OUTPUTS = ('per_problem.parquet', 'per_problem.csv', 'summary.json', 'difficulty_by_source.pdf', 'difficulty_by_source.png',
           'difficulty_vs_trace_length.pdf', 'difficulty_vs_trace_length.png')


def check_plottable(d, n):
  """Everything the figures need, checked before any output is written."""
  if n != 4:
    raise SystemExit(f'the figures are drawn for n=4, not {n}')
  edges = np.unique(np.quantile(d.trace_tokens, np.linspace(0, 1, 11)))
  if len(edges) < 2:
    raise SystemExit('every trace has the same length: no deciles')
  b = np.clip(np.searchsorted(edges, d.trace_tokens, side='right') - 1, 0, len(edges) - 2)
  if not (pd.Series(b).value_counts() >= max(MIN_BIN, 2)).any():
    raise SystemExit(f'no trace-length decile holds {MIN_BIN} problems')


def plots(d, out, n):
  sys.path.insert(0, str(STYLE))
  import matplotlib  # pylint: disable=import-outside-toplevel
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
  from paper_style import apply_style, save_figure  # pylint: disable=import-outside-toplevel
  apply_style()
  if n != 4:
    raise SystemExit(f'the figures are drawn for n=4, not {n}')
  rows = [('All', d)] + [(s, d[d.source == s]) for s in d.source.value_counts().index]   # every source, largest first
  summary = dict(problems=len(d), samples=int(d.n_samples.sum()), n=n, rows={})

  # 1. share of problems at each pass rate, all and by source (stacked horizontal bars)
  shades = ['#dc8969', '#ecc3ad', '#d9d6ea', '#9b93cc', '#483e8c']   # 0/n terracotta .. n/n deep violet
  fig, ax = plt.subplots(figsize=(6.75, 0.36 * len(rows) + 0.9))
  for y, (name, s) in enumerate(rows):
    left = 0.0
    shares = [float((s.n_correct == k).mean()) for k in range(n + 1)]
    for k, w in enumerate(shares):
      ax.barh(y, 100 * w, left=100 * left, color=shades[k], height=0.7,
              edgecolor='black', linewidth=0.4, label=f'{k}/{n}' if y == 0 else None)
      if w >= 0.06:
        ax.text(100 * (left + w / 2), y, f'{100 * w:.0f}', ha='center', va='center', fontsize=7,
                color='white' if k in (0, n) else 'black')
      left += w
    summary['rows'][name] = dict(problems=len(s), mean_pass=round(100 * float(s.pass_rate.mean()), 2),
                                 se=finite(se(s.pass_rate) and round(100 * se(s.pass_rate), 2)), share_by_correct=[round(100 * x, 2) for x in shares],
                                 truncated=round(100 * float(s.truncated.sum() / s.n_samples.sum()), 2))
  ax.set_yticks(range(len(rows)))
  ax.set_yticklabels([f'{nm.replace("_", " ")} ({len(s):,}; mean {100 * s.pass_rate.mean():.1f}%)' for nm, s in rows])
  ax.invert_yaxis()
  ax.set_xlim(0, 100)
  ax.set_xticks([0, 25, 50, 75, 100])
  ax.set_xlabel('Share of problems (%)')
  ax.legend(title='Correct samples', ncol=n + 1, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False,
            handlelength=1.2, columnspacing=1.0)
  for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
  save_figure(fig, str(out / 'difficulty_by_source'), png=True)
  plt.close(fig)

  # 2. mean pass rate in trace-length deciles (bins from all problems), all and the two large sources
  edges = np.unique(np.quantile(d.trace_tokens, np.linspace(0, 1, 11)))
  if len(edges) < 2:
    raise SystemExit('every trace has the same length: no deciles')
  d = d.assign(bin=np.clip(np.searchsorted(edges, d.trace_tokens, side='right') - 1, 0, len(edges) - 2))
  fig, ax = plt.subplots(figsize=(5.5, 3.0))
  curves = {}
  for (name, s), color, marker in zip([('All', d), ('cn_k12', d[d.source == 'cn_k12']),
                                       ('olympiads', d[d.source == 'olympiads'])],
                                      ('black', '#1b76d2', '#dc8969'), ('o', 's', '^')):
    pts = [(float(b.trace_tokens.median()), 100 * float(b.pass_rate.mean()), 100 * se(b.pass_rate), len(b))
           for _, b in s.groupby('bin') if len(b) >= max(MIN_BIN, 2)]   # >= 2: every point has an SE
    if not pts:
      continue
    x, y, e, m = (np.array(v, dtype=float) for v in zip(*pts))
    ax.errorbar(x, y, yerr=e, color=color, marker=marker, markersize=3.5, linewidth=1.2, capsize=2,
                label=name.replace('_', ' '))
    rho = finite(float(s.trace_tokens.rank().corr(s.pass_rate.rank())))
    curves[name] = dict(median_trace=x.round().tolist(), mean_pass=y.round(2).tolist(),
                        se=[finite(v) for v in e.round(2).tolist()], problems=[int(v) for v in m],
                        spearman=None if rho is None else round(rho, 3))
  if not curves:
    raise SystemExit(f'no trace-length decile holds {MIN_BIN} problems')
  ax.set_xscale('log')
  ticks = [t for t in (250, 500, 1000, 2000, 4000, 8000, 16000) if edges[0] * 0.8 <= t <= edges[-1] * 1.25] or \
      [int(round(float(np.median(d.trace_tokens)), -2))]
  ax.set_xticks(ticks)
  ax.set_xticklabels([f'{t / 1000:g}K' if t >= 1000 else str(t) for t in ticks])
  ax.minorticks_off()
  top = max(10, int(np.ceil(max(max(y + (e or 0) for y, e in zip(c['mean_pass'], c['se']))
                                 for c in curves.values()) / 10) * 10))
  step = 10 if top <= 50 else 20
  ax.set_ylim(0, top)
  ax.set_yticks(np.arange(0, top + 1, step))
  ax.set_xlabel('SFT trace length (tokens, decile medians)')
  ax.set_ylabel('Base pass rate (%)')
  ax.grid(True, linestyle='--', linewidth=0.4, alpha=0.5)
  ax.legend(frameon=False)
  for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
  save_figure(fig, str(out / 'difficulty_vs_trace_length'), png=True)
  plt.close(fig)
  summary['trace_deciles'] = dict(edges=edges.round().tolist(), curves=curves)
  return summary


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('diffsum', type=pathlib.Path)
  ap.add_argument('data', type=pathlib.Path)
  ap.add_argument('out', type=pathlib.Path)
  a = ap.parse_args()
  manifest = json.loads((a.data / 'manifest.json').read_text())
  meta, t = read_table(a.diffsum)
  check_meta(meta, manifest)
  d = per_problem(t, manifest, pd.read_parquet(manifest['pool']))
  check_plottable(d, int(manifest['n']))
  a.out.mkdir(parents=True, exist_ok=True)
  for f in OUTPUTS:   # no file of an earlier run may survive beside this one's
    (a.out / f).unlink(missing_ok=True)
  d.to_parquet(a.out / 'per_problem.parquet', index=False)
  d.to_csv(a.out / 'per_problem.csv', index=False)
  s = plots(d, a.out, int(manifest['n']))
  s['by_label'] = {l: dict(problems=len(x), mean_pass=round(100 * float(x.pass_rate.mean()), 2),
                           se=finite(se(x.pass_rate) and round(100 * se(x.pass_rate), 2)),
                           truncated=round(100 * float(x.truncated.sum() / x.n_samples.sum()), 2))
                   for l, x in d.groupby('label')}
  s['meta'] = meta
  (a.out / 'summary.json').write_text(json.dumps(s, indent=1, allow_nan=False) + '\n')
  print(json.dumps({k: s['rows'][k] for k in s['rows']}, indent=1))


if __name__ == '__main__':
  main()
