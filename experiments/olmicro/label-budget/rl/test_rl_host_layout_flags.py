"""rl_host.sh's per-layout compiler flags: v6e-8 and v5p-16 (the FSDP 8 x TP 1 trainer, one sequence per chip) turn off
XLA's windowed einsum for the FSDP all-gather and reduce-scatter and use their own compile-cache path; every other layout
keeps LIBTPU_INIT_ARGS and the shared cache exactly as before (user 2026-12-12 'yes, prepare it and switch once it's free').

  python3 -I -m pytest -q test_rl_host_layout_flags.py
"""
import pathlib
import shlex
import subprocess

import pytest

HERE = pathlib.Path(__file__).resolve().parent
FLAGS = ('--xla_tpu_enable_windowed_einsum_for_reduce_scatter=false '
         '--xla_tpu_enable_windowed_einsum_for_all_gather=false')
BASE = 'gs://' + 'rebecca_east5/olmicro-label-budget/xla-cache/rl'


def _run(layout, inherited=None):
  lines = (HERE / 'rl_host.sh').read_text().splitlines()
  a = next(i for i, l in enumerate(lines) if l.startswith('xla_cache=') and l.endswith('/xla-cache/rl'))
  b = next(i for i in range(a, len(lines)) if lines[i] == 'fi')
  script = ('set -Euo pipefail\nbucket=rebecca_east5\nlayout=' + shlex.quote(layout) + '\n' +
            '\n'.join(lines[a:b + 1]) + '\necho "ARGS=${LIBTPU_INIT_ARGS:-}"\necho "CACHE=$xla_cache"\n')
  env = {'PATH': '/usr/bin:/bin'}
  if inherited:
    env['LIBTPU_INIT_ARGS'] = inherited
  out = subprocess.run(['bash', '-c', script], env=env, capture_output=True, text=True, check=True).stdout
  return dict(l.split('=', 1) for l in out.splitlines())


@pytest.mark.parametrize('layout,cache', [('v6e-8', BASE + '-v6e8-nowe'), ('v5p-16', BASE + '-v5p16-nowe')])
def test_fsdp8_layouts_turn_windowed_einsum_off(layout, cache):
  r = _run(layout)
  assert r['ARGS'] == FLAGS and r['CACHE'] == cache
  assert _run(layout, inherited='--x=1')['ARGS'] == '--x=1 ' + FLAGS


@pytest.mark.parametrize('layout', ['v6e-32', 'v6e-64', 'v5p-8', 'v5p-32', 'v5p-64'])
def test_other_layouts_are_unchanged(layout):
  r = _run(layout)
  assert r['ARGS'] == '' and r['CACHE'] == BASE
  assert _run(layout, inherited='--x=1')['ARGS'] == '--x=1'
