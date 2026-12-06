"""The user's packing decision opens the packed-trial gate only for the counted data. Run:
python3 -I -m pytest -q controller/test_packing_decision.py"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import supervise_packed as sp  # noqa: E402

RECIPE = json.loads(sp.RECIPE_PATH.read_text())
SWEEP = json.loads((HERE.parent / 'sft/sweep.json').read_text())


def decision(**over):
  d = dict(open=True, user_quote='yes use packing', date='2026-11-29', packed_rows=18401,
           data_sha256=RECIPE['train_jsonl_sha256'], count_len=RECIPE['max_length'])
  d.update(over)
  return d


def failed_result(rows=18401, **over):
  r = dict(pass_=False, packed_rows=rows, data_sha256=RECIPE['train_jsonl_sha256'], count_len=RECIPE['max_length'])
  r['pass'] = r.pop('pass_')
  r.update(over)
  return r


def write(path, obj):
  path.write_text(json.dumps(obj))
  return path


def test_valid_decision_opens_even_when_the_strict_test_failed(tmp_path):
  r = write(tmp_path / 'result.json', failed_result())
  d = write(tmp_path / 'user-decision.json', decision())
  assert sp.packing_gate(r, None)[0] is False   # no decision path: the test's verdict alone
  ok, rows, why = sp.packing_gate(r, d)
  assert ok is True and rows == 18401 and 'yes use packing' in why


def test_no_decision_file_keeps_the_test_verdict(tmp_path):
  r = write(tmp_path / 'result.json', {'pass': False})
  assert sp.packing_gate(r, tmp_path / 'absent.json')[0] is False
  write(r, {'pass': True, 'packed_rows': 100})
  assert sp.packing_gate(r, tmp_path / 'absent.json')[:2] == (True, 100)


def test_a_pass_on_other_data_or_length_does_not_open(tmp_path):
  r = write(tmp_path / 'result.json', failed_result(rows=100, **{'pass': True, 'data_sha256': '0' * 64}))
  assert sp.packing_gate(r, None)[:2] == (False, None)
  write(r, failed_result(rows=100, **{'pass': True, 'count_len': 4096}))
  assert sp.packing_gate(r, None)[:2] == (False, None)
  write(r, failed_result(rows=100, **{'pass': True}))
  assert sp.packing_gate(r, None)[:2] == (True, 100)


def test_invalid_decisions_keep_the_gate_closed(tmp_path):
  r = write(tmp_path / 'result.json', failed_result())
  d = tmp_path / 'user-decision.json'
  bad = [decision(open=False), decision(open='true'), decision(user_quote=''), decision(user_quote={'a': 1}),
         decision(date=None), decision(date=''), decision(packed_rows=0), decision(packed_rows=32),
         decision(packed_rows=18401.0), decision(packed_rows=True), decision(packed_rows='18401'),
         decision(data_sha256='0' * 64), decision(count_len=4096)]
  for b in bad:
    write(d, b)
    assert sp.packing_gate(r, d)[:2] == (False, None), b
  d.write_text('{not json')
  assert sp.packing_gate(r, d)[:2] == (False, None)
  write(d, [1, 2])
  assert sp.packing_gate(r, d)[:2] == (False, None)


def test_decision_needs_the_measured_result(tmp_path):
  d = write(tmp_path / 'user-decision.json', decision())
  assert sp.packing_gate(tmp_path / 'absent-result.json', d)[:2] == (False, None)
  r = write(tmp_path / 'result.json', failed_result(rows=18000))   # measured count differs
  assert sp.packing_gate(r, d)[:2] == (False, None)
  write(r, failed_result(data_sha256='f' * 64))   # measured on other data
  assert sp.packing_gate(r, d)[:2] == (False, None)
  write(r, {'pass': False, 'packed_rows': 18401})   # no data hash recorded
  assert sp.packing_gate(r, d)[:2] == (False, None)


def test_unreadable_files_close_the_gate_without_raising(tmp_path):
  r = write(tmp_path / 'result.json', failed_result())
  d = tmp_path / 'user-decision.json'
  d.mkdir()
  assert sp.packing_gate(r, d)[:2] == (False, None)
  write(tmp_path / 'ok.json', decision())
  rdir = tmp_path / 'rdir'
  rdir.mkdir()
  assert sp.packing_gate(rdir, tmp_path / 'ok.json')[:2] == (False, None)


def test_supervisor_reads_the_decision_file(monkeypatch, tmp_path):
  monkeypatch.setattr(sp, 'DECISION', write(tmp_path / 'user-decision.json', decision(packed_rows=17067)))
  monkeypatch.setattr(sp, 'RESULT', write(tmp_path / 'result.json', failed_result(rows=17067)))
  s = sp.Supervisor.__new__(sp.Supervisor)
  sp.sweep.RECIPE = RECIPE
  assert s.packed_rows() == int(17067 * 0.98)
  assert s.updates_per_epoch(60000) == int(17067 * 0.98) // 32


def test_types_without_a_fitting_layout_are_not_usable():
  rows = RECIPE['global_batch_size']
  fits = {acc: bool(sp.valid_layouts(SWEEP['layouts'][acc], rows)) for acc in sp.V5P if acc in SWEEP['layouts']}
  assert fits.get('v5p-128') is False   # 64/128-row microbatches never divide 32 packed rows
  assert fits['v5p-64'] and fits['v5p-32'] and fits['v5p-16']


def test_gate_checks_the_recipe_the_supervisor_loaded(tmp_path):
  r = write(tmp_path / 'result.json', failed_result())
  d = write(tmp_path / 'user-decision.json', decision())
  assert sp.packing_gate(r, d, RECIPE)[0] is True
  other = dict(RECIPE, train_jsonl_sha256='e' * 64)   # loaded recipe trains other data than the file on disk
  assert sp.packing_gate(r, d, other)[:2] == (False, None)


def test_legacy_pass_needs_a_positive_integer_count(tmp_path):
  r = tmp_path / 'result.json'
  for rows in ('invalid', -1, 0, 1.5, True):
    write(r, {'pass': True, 'packed_rows': rows})
    assert sp.packing_gate(r, None)[:2] == (False, None), rows


def test_usable_excludes_types_without_a_fitting_layout(monkeypatch):
  monkeypatch.setattr(sp.math.Supervisor, 'usable', lambda self: list(sp.V5P) + ['v6e-32'])
  monkeypatch.setattr(sp.sweep, 'RECIPE', RECIPE)
  s = sp.Supervisor.__new__(sp.Supervisor)
  got = s.usable()
  assert 'v5p-128' not in got and 'v6e-32' not in got and {'v5p-64', 'v5p-32', 'v5p-16'} <= set(got)


def test_override_needs_the_test_record_of_the_row_length(tmp_path):
  d = write(tmp_path / 'user-decision.json', decision())
  r = failed_result()
  r.pop('count_len')
  assert sp.packing_gate(write(tmp_path / 'result.json', r), d)[:2] == (False, None)


def test_count_is_fixed_once_and_survives_a_closed_gate(monkeypatch):
  monkeypatch.setattr(sp.sweep, 'RECIPE', RECIPE)
  s = sp.Supervisor.__new__(sp.Supervisor)
  s.state = {}
  monkeypatch.setattr(sp, 'packing_gate', lambda *_: (True, 18401, 'open'))
  assert s.packed_rows() == int(18401 * 0.98) and s.state['packed_rows_counted'] == 18401
  monkeypatch.setattr(sp, 'packing_gate', lambda *_: (False, None, 'closed'))
  assert s.packed_rows() == int(18401 * 0.98)
  assert s.updates_per_epoch(60000) == int(18401 * 0.98) // 32 and s.extra_env() == {'SFT_PACKED_ROWS': str(int(18401 * 0.98))}
  fresh = sp.Supervisor.__new__(sp.Supervisor)
  fresh.state = {}
  assert fresh.packed_rows() is None and 'packed_rows_counted' not in fresh.state
