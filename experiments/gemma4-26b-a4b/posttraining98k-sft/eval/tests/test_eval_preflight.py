"""Registration preflight for the PostTraining9.8k SFT eval supervisor (run with the eval venv: pytest eval/tests)."""
import hashlib
import json
from pathlib import Path
import py_compile
import subprocess
import sys

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
V1 = json.loads((EVAL / 'manifest-v1.json').read_text())
V2 = json.loads((EVAL / 'manifest-v2.json').read_text())
V3 = json.loads((EVAL / 'manifest-v3.json').read_text())


def test_sources_compile():
  for f in ('runner.py', 'supervisor.py', 'protocol.py', 'score.py', 'jobman_ops.py'):
    py_compile.compile(str(EVAL / f), doraise=True)
  subprocess.run(['bash', '-n', str(EVAL / 'runtime/host_setup.sh')], check=True)


def test_manifest_pins_working_tree_inputs_and_prompts():
  import supervisor  # pylint: disable=import-outside-toplevel
  supervisor.verify_manifest()  # evaluator files, submodule commits, MaxText files, inputs, rendered prompts


def test_v1_protocol_carried_unchanged():
  assert V2['supersedes']['sha256'] == hashlib.sha256((EVAL / 'manifest-v1.json').read_bytes()).hexdigest()
  assert V3['supersedes']['sha256'] == hashlib.sha256((EVAL / 'manifest-v2.json').read_bytes()).hexdigest()
  for m in (V2, V3):
    for key in ('datasets', 'prompt', 'comparison', 'diagnostics_per_checkpoint', 'inspection_before_full_run'):
      assert m[key] == V1[key], key
    for key, value in V1['decoding'].items():
      assert m['decoding'][key] == value, key
    for key in ('primary', 'secondary'):
      for k, v in V1['scoring'][key].items():
        assert m['scoring'][key][k] == v, (key, k)
    assert [(c['label'], c['optimizer_step']) for c in m['checkpoints']] == [(c['label'], c['optimizer_step']) for c in V1['checkpoints']]
    assert m['engine']['max_prefill_predict_length'] >= max(V1['prompt']['max_prompt_tokens'].values())


def test_v3_changes_only_the_disclosed_checkpoints():
  for key in V2:
    if key not in ('version', 'status', 'manifest_sha256', 'supersedes', 'checkpoints'):
      assert V3[key] == V2[key], key   # host_setup.sh reads prompt/evaluator from manifest-v2.json: identical in v3
  change = V3['checkpoint_change']['what']
  for old, new in zip(V2['checkpoints'], V3['checkpoints']):
    if change.get(old['label'], {}).get('v3', 'unchanged') == 'unchanged':
      assert new['uri'] == old['uri'], old['label']
    else:
      assert (old['uri'], new['uri']) == (change[old['label']]['v2'], change[old['label']]['v3'])
      assert new['load_parameters_path'] == new['uri'] + '/model_params' and new['trainer_step'] == old['trainer_step']


def test_layouts():
  devices_cap = {}
  for acc, lay in V3['engine']['layouts'].items():
    devices = lay['hosts'] * lay['local_devices']
    assert lay['fsdp'] * lay['ep'] * lay['tp'] == devices, acc
    assert lay['tp'] <= 2, 'Gemma 4 global layers have 2 KV heads'
    for bc, pdbs in lay['pdbs'].items():
      batch = pdbs * devices
      assert batch == int(batch) and batch % (lay['fsdp'] * lay['ep']) == 0, (acc, bc)
      target = V3['engine']['max_prefill_predict_length'] + V3['decoding']['max_new_tokens']['heldout445' if bc == 'heldout' else 'aime2024']
      devices_cap[(acc, bc)] = batch * target / lay['tp']   # cache positions per tensor-parallel group
      assert devices_cap[(acc, bc)] <= V3['engine']['kv_positions_per_tp_group_max'][acc.split('-')[0]], (acc, bc, devices_cap[(acc, bc)])
  assert 'v6e-32' not in V3['engine']['layouts']
  assert set(V3['engine']['accelerator_preference']) == set(V3['engine']['layouts'])


def test_units_and_inspection_first():
  import supervisor  # pylint: disable=import-outside-toplevel
  held, aime = supervisor.units('heldout'), supervisor.units('aime')
  assert len(held) == 28 and sum(len(u['indexes']) for u in held) == 445 and held[0]['unit'] == supervisor.INSPECTION_UNIT
  assert len(aime) == 8 and sum(len(u['indexes']) for u in aime) == 60
  assert held[0]['indexes'] == list(range(16))


def test_graders():
  import score  # pylint: disable=import-outside-toplevel
  answers = score.answers_module()
  mv = score.MathVerify()
  try:
    row = dict(label='t', dataset='aime2024', index=0, id='0', prompt_sha256='', prompt_tokens=1, completion_token_ids=[], generated_tokens=3,
               finish_reason='stop', stop_token_id=106, text='<think>\nx\n</think>\n\\boxed{25}', logprob_sum=None)
    r = score.score_row(row, 'q', '025', 'aime2024', mv, answers)
    assert r['primary']['correct'] and r['secondary']['correct'] and r['aime_int_correct'] and r['diagnostics']['format_ok']
    r = score.score_row(dict(row, dataset='heldout445', text='so \\boxed{3'), 'q', '3', 'heldout445', mv, answers)
    assert r['primary']['correct'] and not r['secondary']['correct'] and r['diagnostics']['stray_braces']
    r = score.score_row(dict(row, dataset='heldout445', text='สวัสดี ' + 'abcdefghij' * 300), 'q', '1', 'heldout445', mv, answers)
    assert r['diagnostics']['language_mixing'] and r['diagnostics']['repetition'] and not r['primary']['correct']
  finally:
    mv.close()
  base = [dict(dataset='h', index=i, primary=dict(correct=i < 5)) for i in range(20)]
  other = [dict(dataset='h', index=i, primary=dict(correct=i < 12)) for i in range(20)]
  assert score.mcnemar(base, other)['p_two_sided'] == 0.015625


def test_jobman_read_only_ops():
  import supervisor  # pylint: disable=import-outside-toplevel
  assert isinstance(supervisor.jobman('active_claims'), list)
  assert isinstance(supervisor.jobman('central_reservations'), dict)


def test_never_publishes_to_hugging_face():
  for f in ('runner.py', 'supervisor.py', 'score.py', 'protocol.py', 'runtime/host_setup.sh'):
    text = (EVAL / f).read_text()
    assert 'push_to_hub' not in text and 'upload_file' not in text and 'HfApi' not in text, f
