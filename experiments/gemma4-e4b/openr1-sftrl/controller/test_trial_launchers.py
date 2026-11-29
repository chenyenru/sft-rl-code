"""Pure logic of the trial launchers (no TPU, no Jobman). Run: python3 -I -m pytest -q controller/test_trial_launchers.py"""
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / 'open-r1-codeforces-sftrl'))
import packing_test_job as ptj  # noqa: E402
import supervise_packed as sp  # noqa: E402

EXP_DIR = HERE.parent
SWEEP = json.loads((EXP_DIR / 'sft/sweep.json').read_text())


def test_gate_waits_then_opens_only_on_a_counted_pass(tmp_path):
  r = tmp_path / 'result.json'
  assert sp.packing_gate(r)[:2] == (False, None)
  r.write_text(json.dumps({'pass': False, 'error': 'leak'}))
  assert sp.packing_gate(r)[0] is False and 'failed' in sp.packing_gate(r)[2]
  r.write_text(json.dumps({'pass': True}))
  assert sp.packing_gate(r)[0] is False and 'no packed-row count' in sp.packing_gate(r)[2]
  r.write_text(json.dumps({'pass': True, 'packed_rows': 18000}))
  assert sp.packing_gate(r)[:2] == (True, 18000)


def test_layouts_that_fit_32_packed_rows():
  names = {acc: [l['name'] for l in sp.valid_layouts(SWEEP['layouts'][acc], 32)] for acc in sp.V5P}
  assert 'fsdp32-pdbs2' not in names['v5p-64'] and 'fsdp32-pdbs1' in names['v5p-64']   # 2 x 32 = 64 rows > 32
  for acc, lays in names.items():
    for lay in SWEEP['layouts'][acc]:
      micro = lay['per_device_batch_size'] * lay['devices']
      assert (lay['name'] in lays) == (micro >= 1 and micro.is_integer() and 32 % int(micro) == 0 and micro <= 32), (acc, lay)
  assert any(names[a] for a in sp.V5P)


def test_packed_updates_use_the_shard_margin(monkeypatch):
  monkeypatch.setattr(sp, 'packing_gate', lambda *_: (True, 17067, 'ok'))
  s = sp.Supervisor.__new__(sp.Supervisor)
  sp.sweep.RECIPE = json.loads(sp.RECIPE_PATH.read_text())
  assert s.packed_rows() == int(17067 * 0.98)
  assert s.updates_per_epoch(60000) == int(17067 * 0.98) // 32
  assert s.extra_env() == {'SFT_PACKED_ROWS': str(int(17067 * 0.98))}


def test_verdict_parser_takes_the_last_result_line():
  log = 'noise\nPACKING_RESULT {"pass": false}\nmore\nPACKING_RESULT {"pass": true, "packed_rows": 5}\n'
  assert ptj.verdict_from_log(log) == {'pass': True, 'packed_rows': 5}
  assert ptj.verdict_from_log('ACTIVE\n') is None


def test_sample_rows_are_short(tmp_path):
  if not ptj.DATA.exists():
    pytest.skip('no local 60K data')
  out = ptj.build_sample(tmp_path / 's.jsonl')
  lines = out.read_text().splitlines()
  assert len(lines) == ptj.SAMPLE_ROWS and all(len(x) + 1 < ptj.SAMPLE_MAX_CHARS for x in lines)


@pytest.mark.parametrize('recipe', ['sft/recipe.json', 'sft/recipe-60k-constant.json', 'sft/recipe-60k-packed.json',
                                    'runs/gemma4-e4b-openr1-codeforces-lowdata-sft/recipe.json',
                                    'runs/gemma4-e4b-openr1-codeforces-lowdata-sft-b64/recipe.json'])
def test_recipe_packing_flag_matches_maxtext_args(recipe):
  p = EXP_DIR / recipe
  if not p.exists():
    pytest.skip(f'{recipe} not on this machine')
  r = json.loads(p.read_text())
  args = dict(a.split('=', 1) for a in r['maxtext_args'])
  assert args.get('packing', 'false') == str(bool(r.get('packing'))).lower()   # run_sft.py asserts the same


def test_batch64_recipe_is_the_codeforces_recipe_with_only_the_intended_changes():
  base = EXP_DIR / 'runs/gemma4-e4b-openr1-codeforces-lowdata-sft/recipe.json'
  b64 = EXP_DIR / 'runs/gemma4-e4b-openr1-codeforces-lowdata-sft-b64/recipe.json'
  if not (base.exists() and b64.exists()):
    pytest.skip('codeforces recipes not on this machine')
  a, b = json.loads(base.read_text()), json.loads(b64.read_text())
  changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
  # us-east5 since 2026-11-29: same bucket, base checkpoint and output prefix as the batch-128 run; the run name keeps
  # the two run folders under that prefix apart.
  assert changed == {'experiment', 'status', 'global_batch_size', 'optimizer_updates', 'updates_per_epoch',
                     'epoch_checkpoint_updates', 'batch64_trial'}
  assert b['global_batch_size'] == 64 and b['optimizer_updates'] == (b['training_rows'] // 64) * b['epochs'] == 561
  assert b['output_prefix'].startswith('gs://rebecca_east5/') and b['base_checkpoint'].startswith('gs://rebecca_east5/')
  assert b['epoch_checkpoint_updates'] == [b['updates_per_epoch'] * e for e in range(1, b['epochs'] + 1)]


def test_batch64_launcher_claims_only_us_east5_v6e8():
  import full_sft_b64 as b64  # noqa: E402  pylint: disable=import-outside-toplevel
  c = b64.Controller.__new__(b64.Controller)
  for acc, zone in (('v6e-8', 'europe-west4-a'), ('v6e-32', 'us-east5-b'), ('v6e-8', 'us-central1-b')):
    with pytest.raises(ValueError):
      c.claim('rid', {'zone': zone, 'tpu_name': 't'}, 'node', acc, [])


def test_packed_recipe_differs_from_the_60k_recipe_only_where_intended():
  a = json.loads((EXP_DIR / 'sft/recipe-60k-constant.json').read_text())
  b = json.loads((EXP_DIR / 'sft/recipe-60k-packed.json').read_text())
  changed = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
  assert changed == {'experiment', 'status', 'packing', 'global_batch_size', 'epochs', 'max_epochs', 'optimizer_updates',
                     'updates_per_epoch', 'epoch_checkpoint_updates', 'output_prefix', 'maxtext_args', 'packed_trial'}
  diff_args = set(a['maxtext_args']) ^ set(b['maxtext_args'])
  assert diff_args == {'packing=false', 'packing=true', 'num_epoch=3', 'num_epoch=1'}
  assert b['train_jsonl_sha256'] == a['train_jsonl_sha256'] and b['learning_rate'] == a['learning_rate']
