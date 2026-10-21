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
V4 = json.loads((EVAL / 'manifest-v4.json').read_text())
V5 = json.loads((EVAL / 'manifest-v5.json').read_text())
V6 = json.loads((EVAL / 'manifest-v6.json').read_text())
V7 = json.loads((EVAL / 'manifest-v7.json').read_text())
V8 = json.loads((EVAL / 'manifest-v8.json').read_text())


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
  assert V4['supersedes']['sha256'] == hashlib.sha256((EVAL / 'manifest-v3.json').read_bytes()).hexdigest()
  assert V5['supersedes']['sha256'] == hashlib.sha256((EVAL / 'manifest-v4.json').read_bytes()).hexdigest()
  assert V6['supersedes']['sha256'] == hashlib.sha256((EVAL / 'manifest-v5.json').read_bytes()).hexdigest()
  assert V7['supersedes']['sha256'] == hashlib.sha256((EVAL / 'manifest-v6.json').read_bytes()).hexdigest()
  assert V8['supersedes']['sha256'] == hashlib.sha256((EVAL / 'manifest-v7.json').read_bytes()).hexdigest()
  for m in (V2, V3, V4, V5, V6, V7, V8):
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


def test_v4_changes_only_layouts_and_runner():
  for key in V3:
    if key not in ('version', 'status', 'manifest_sha256', 'supersedes', 'evaluator', 'engine'):
      assert V4[key] == V3[key], key
  changed = {f for f in V3['evaluator']['files'] if V3['evaluator']['files'][f] != V4['evaluator']['files'][f]}
  assert changed == {'experiments/gemma4-26b-a4b/posttraining98k-sft/eval/runner.py'}, changed
  for key in ('maxtext_commit', 'tunix_commit', 'maxtext_file_sha256', 'runtime'):
    assert V4['evaluator'][key] == V3['evaluator'][key], key
  for key in ('maxtext_overrides', 'max_prefill_predict_length', 'max_target_length', 'synchronous_detokenization', 'precision', 'model_name'):
    assert V4['engine'][key] == V3['engine'][key], key
  assert V4['compatible_manifests'] == [] and set(V4['layout_change_v4']['what']) >= set(V4['engine']['layouts'])


def test_v5_adds_only_the_guarded_v6e32_layout():
  for key in V4:
    if key not in ('version', 'status', 'manifest_sha256', 'supersedes', 'evaluator', 'engine', 'compatible_manifests'):
      assert V5[key] == V4[key], key
  assert V5['compatible_manifests'] == [V5['supersedes']['sha256']]
  changed = {f for f in V4['evaluator']['files'] if V4['evaluator']['files'][f] != V5['evaluator']['files'][f]}
  assert changed == {'experiments/gemma4-26b-a4b/posttraining98k-sft/eval/runtime/host_setup.sh'}, changed
  assert V5['evaluator']['maxtext_fork_commits'][1:] == V4['evaluator']['maxtext_fork_commits']   # one new fork commit on top
  pins = {f for f in V4['evaluator']['maxtext_file_sha256'] if V4['evaluator']['maxtext_file_sha256'][f] != V5['evaluator']['maxtext_file_sha256'][f]}
  assert pins == {'inference/maxengine/maxengine.py', 'configs/base.yml'}, pins
  assert {k: v for k, v in V5['engine']['layouts'].items() if k != 'v6e-32'} == V4['engine']['layouts']
  v = V5['engine']['layouts']['v6e-32']
  assert v['guarded'] and v['extra_overrides'] == ['inference_kv_cache_batch_axes=[data,fsdp,fsdp_transpose,expert]'] and v['cache_batch_shards'] == v['fsdp'] * v['ep']
  for key in ('maxtext_overrides', 'max_prefill_predict_length', 'max_target_length', 'synchronous_detokenization', 'precision'):
    assert V5['engine'][key] == V4['engine'][key], key


def test_v6_adds_only_the_sensitivity_score():
  for key in V5:
    if key not in ('version', 'status', 'manifest_sha256', 'supersedes', 'evaluator', 'compatible_manifests'):
      assert V6[key] == V5[key], key
  changed = {f for f in V5['evaluator']['files'] if V5['evaluator']['files'][f] != V6['evaluator']['files'][f]}
  assert changed == {'experiments/gemma4-26b-a4b/posttraining98k-sft/eval/score.py'}, changed
  for key in ('maxtext_commit', 'tunix_commit', 'maxtext_file_sha256', 'runtime'):
    assert V6['evaluator'][key] == V5['evaluator'][key], key
  assert V6['compatible_manifests'] == [V6['supersedes']['sha256']] + V5['compatible_manifests']
  sa = V6['sensitivity_analysis']
  assert sa['label'] == 'disclosed post-hoc sensitivity analysis' and '2026-10-21' in sa['decided_by'] and '105' in sa['rule']


def test_turn_cut_sensitivity():
  import protocol, score  # pylint: disable=import-outside-toplevel
  tok = protocol.tokenizer()
  # the base-model pattern of q10: a correct short answer, then a fake user turn repeating a question (its last line is graded)
  ids = tok.encode('So $x = 6$.', add_special_tokens=False).ids + [105] + tok.encode('user\nFind $x$ such that $x + 2 = 10$.',
                                                                                   add_special_tokens=False).ids
  row = dict(label='t', dataset='heldout445', index=0, id='0', prompt_sha256='', prompt_tokens=1, completion_token_ids=ids, generated_tokens=len(ids),
             finish_reason='stop', stop_token_id=106, text=tok.decode(ids, skip_special_tokens=True), logprob_sum=None)
  answers = score.answers_module()
  mv = score.MathVerify()
  try:
    full = score.score_row(row, 'q', '6', 'heldout445', mv, answers)
    cut = score.turn_cut(full, 'q', '6', 'heldout445', mv, answers, tok)
    plain = score.turn_cut(dict(full, completion_token_ids=ids[:4]), 'q', '6', 'heldout445', mv, answers, tok)
  finally:
    mv.close()
  assert not full['primary']['correct']                                            # the repeated question's last line is graded
  assert cut['cut_at'] == ids.index(105) and cut['finish_reason'] == 'turn' and cut['primary']['correct'] and cut['secondary']['correct']
  assert plain['cut_at'] is None and plain['primary']['correct'] == full['primary']['correct']   # no <|turn>: recorded text kept
  rows = [dict(full, dataset='h', index=i, turn_cut=cut if i % 2 else dict(cut, primary=dict(correct=False))) for i in range(10)]
  base = [dict(r, turn_cut=dict(cut, primary=dict(correct=False))) for r in rows]
  assert score.mcnemar(base, rows, 'primary', scoring='turn_cut')['c_other_only'] == 5


def test_v7_changes_only_the_maxtext_pin_and_guard_notes():
  for key in V6:
    if key not in ('version', 'status', 'manifest_sha256', 'supersedes', 'evaluator', 'engine', 'compatible_manifests'):
      assert V7[key] == V6[key], key
  assert V7['compatible_manifests'] == [V7['supersedes']['sha256']] + V6['compatible_manifests']
  assert V7['evaluator']['files'] == V6['evaluator']['files']
  assert V7['evaluator']['maxtext_fork_commits'][1:] == V6['evaluator']['maxtext_fork_commits']
  pins = {f for f in V6['evaluator']['maxtext_file_sha256'] if V6['evaluator']['maxtext_file_sha256'][f] != V7['evaluator']['maxtext_file_sha256'][f]}
  assert pins == {'inference/maxengine/maxengine.py'}, pins
  assert {k for k in V6['engine'] if V6['engine'][k] != V7['engine'][k]} == {'kv_note', 'layout_probe'}
  assert {k for k in V6['engine']['layout_probe'] if V6['engine']['layout_probe'][k] != V7['engine']['layout_probe'][k]} == {'applies_to'}


def test_guarded_verdicts_hold_only_for_their_signature():
  s = _stub(dict(layouts={'v6e-32': dict(status='disabled', signature='old-maxtext')},
                 disabled_layouts={'v6e-32/heldout': dict(pdbs=1.0, signature='old-maxtext'), 'v6e-32/aime': dict(reason='x')}))
  assert s.layout_status('v6e-32') == 'unvalidated'           # the v5 failure named the old MaxText commit
  assert not s.layout_disabled('v6e-32', 'heldout') and not s.layout_disabled('v6e-32', 'aime')
  s.disable_layout('v6e-32', 'probe failed')
  assert s.layout_status('v6e-32') == 'disabled' and s.layout_disabled('v6e-32', 'aime')


def test_v8_adds_only_the_same_hardware_control():
  for key in V7:
    if key not in ('version', 'status', 'manifest_sha256', 'supersedes', 'evaluator', 'engine', 'compatible_manifests'):
      assert V8[key] == V7[key], key
  assert {k for k in V7['evaluator'] if V7['evaluator'][k] != V8['evaluator'][k]} == {'code_revision'}
  assert {k for k in V7['engine'] if V7['engine'][k] != V8['engine'][k]} == {'layout_probe'}
  assert {k: v for k, v in V8['engine']['layout_probe'].items() if k != 'control'} == V7['engine']['layout_probe']
  c = V8['engine']['layout_probe']['control']
  lay, v = c['layout'], V8['engine']['layouts'][c['accelerator']]
  assert (lay['hosts'], lay['local_devices'], lay['ep'], lay['tp'], lay['fsdp']) == (v['hosts'], v['local_devices'], v['ep'], v['tp'], v['fsdp'])
  batch = lay['pdbs']['heldout'] * lay['hosts'] * lay['local_devices']
  assert batch == 16 and batch % (lay['fsdp'] * lay['ep']) == 0 and 'extra_overrides' not in lay   # the v5p-64 reference layout, cache unsplit
  assert 'probe_outcome_v7' in V8 and '2026-10-21' in V8['probe_outcome_v7']['decided_by']


def test_control_offered_once_per_signature():
  import supervisor  # pylint: disable=import-outside-toplevel
  s = _stub({})
  s.inspection_open = lambda label: True
  sig = s.layout_signature('v6e-32')
  s.state['layouts'] = {'v6e-32': dict(status='disabled', signature=sig)}
  if (supervisor.RUN_DIR / supervisor.CONTROL['reference_probe']).exists():
    assert s.choose('v6e-32', [('sft-update618', 'heldout')])[0] == ('base-step0', 'heldout', 'control')
  s.state['controls'] = {'v6e-32': dict(for_signature=sig, passed=False)}
  choice, why = s.choose('v6e-32', [('sft-update618', 'heldout')])
  assert choice is None and 'disabled' in why


def test_layouts():
  e = V8['engine']
  for acc, lay in e['layouts'].items():
    devices = lay['hosts'] * lay['local_devices']
    assert lay['fsdp'] * lay['ep'] * lay['tp'] == devices, acc
    assert lay['tp'] <= 2, 'Gemma 4 global layers have 2 KV heads'
    for bc, pdbs in lay['pdbs'].items():
      batch = pdbs * devices
      assert batch == int(batch) and batch % (lay['fsdp'] * lay['ep']) == 0, (acc, bc)
      load = batch * e['max_target_length'][bc] / max(1, lay.get('cache_batch_shards', 1))
      limit = e['validated_kv_load'][acc] * (1.0 if bc == 'heldout' else e['aime_kv_load_ratio_max'])
      assert load <= limit, (acc, bc, load, limit)
  assert 'v6e-32' in e['layouts'] and 'v6e-32' not in e['excluded'] and 'v6e-16' in e['excluded']
  assert set(e['accelerator_preference']) == set(e['layouts'])


def test_v6e32_choice_and_probe_gate():
  s = _stub({})
  assert s.layout_status('v6e-32') == 'unvalidated'
  choice, why = s.choose('v6e-32', [('base-step0', 'heldout')])
  assert choice is None and 'probe needs' in why          # no reviewed base outputs yet
  s.state['layouts'] = {'v6e-32': dict(status='validated', signature=s.layout_signature('v6e-32'))}
  assert s.choose('v6e-32', [('sft-update103', 'aime')])[0] == ('sft-update103', 'aime', False)
  s.state['placements'] = {'x': dict(phase='RUNNING', accelerator='v6e-32', label='sft-update103', budget_class='aime')}
  assert s.choose('v6e-32', [('sft-update103', 'aime'), ('sft-update309', 'heldout')])[0] == ('sft-update309', 'heldout', False)
  s.disable_layout('v6e-32', 'test')
  assert s.choose('v6e-32', [('sft-update309', 'heldout')])[0] is None and s.layout_disabled('v6e-32', 'aime')


def _stub(state):
  import supervisor  # pylint: disable=import-outside-toplevel
  s = supervisor.Supervisor.__new__(supervisor.Supervisor)
  s.state = dict(dict(placements={}, node_failures={}, labels={}, disabled_layouts={}, wandb={}), **state)
  return s


def test_oom_disable_is_batch_specific():
  s = _stub(dict(disabled_layouts={'v5p-64/heldout': dict(pdbs=1.0, reason='RESOURCE_EXHAUSTED')}))
  assert not s.layout_disabled('v5p-64', 'heldout')       # v4 runs held-out at 0.5
  s.state['disabled_layouts']['v5p-64/aime'] = dict(pdbs=0.5)
  assert s.layout_disabled('v5p-64', 'aime')
  assert s.layout_status('v5p-64') == 'validated'


def test_probe_report():
  import protocol, supervisor  # pylint: disable=import-outside-toplevel
  ds = protocol.load_datasets()['heldout445'][:16]
  prompts = protocol.build_prompts()[0]['datasets']['heldout445']
  def row(i, toks, correct):
    q = ds[i]['question']
    return dict(index=i, question=q, prompt_sha256=hashlib.sha256(protocol.render(q).encode()).hexdigest(), completion_token_ids=toks,
                generated_tokens=len(toks), finish_reason='stop', stop_token_id=106, text=protocol.tokenizer().decode(toks, skip_special_tokens=True),
                primary=dict(correct=correct, parse_success=True), diagnostics=dict(extraction_failure=False))
  ref = [row(i, list(range(300, 340)), i < 8) for i in range(16)]
  same = [row(i, list(range(300, 340)), i < 8) for i in range(16)]
  late = [row(i, list(range(300, 336)) + [7, 7, 7, 7], i < 9) for i in range(16)]      # diverges after 36 tokens
  bad = [row(i, list(range(500, 540)), False) for i in range(16)]
  spec = V8['engine']['layout_probe']
  assert supervisor.probe_report(same, ref, spec, prompts, 8192)['passed']
  assert supervisor.probe_report(late, ref, spec, prompts, 8192)['passed']
  r = supervisor.probe_report(bad, ref, spec, prompts, 8192)
  assert not r['passed'] and r['metrics']['prefix_equal'] == 0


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


def test_assigned_slots_are_accepted():
  """Live board check: the eval's v6e-32 and v5p-32 capacity is drawn only from slots the user gave it, and each passes the
  supervisor's slot filters (region and zone, rebecca TPU, manifest layout, board and central reservation for the eval).
  v6e-32: the three requested us-east5-b slots (2026-10-20), the six from the completed SFT and the two from the completed
  RL-Zero r1 and the two of the new two-20261021 spot queue (2026-10-21); v5p-32: the r1 slot (2026-10-21). Any may be lent
  elsewhere."""
  import urllib.request  # pylint: disable=import-outside-toplevel
  import supervisor  # pylint: disable=import-outside-toplevel
  with urllib.request.urlopen(supervisor.BOARD, timeout=25) as r:
    rows = json.load(r)['resources']
  given = {
      'v6e-32': ({f'us-east5-b-v6e32-three-20261020:{i}' for i in range(3)} | {f'us-east5-v6e32-five-20260914:{i}' for i in range(5)}
                 | {'us-east5-b-v6e32-extra-20260915:0', 'us-east5-b-v6e32-two-20261016:0', 'us-east5-b-v6e32-two-20261016:1',
                    'us-east5-b-v6e32-two-20261021:0', 'us-east5-b-v6e32-two-20261021:1'}, 'us-east5-b'),
      'v5p-32': ({'east5-v5p32-extra-20260915:0'}, 'us-east5-a'),
  }
  central = supervisor.jobman('central_reservations')
  for acc, (slots, zone) in given.items():
    mine = [r for r in rows if r.get('accelerator') == acc and (r.get('reservation') or {}).get('experiment_id') == supervisor.EXPERIMENT_ID]
    assert {r['resource_id'] for r in mine} <= slots, (acc, sorted(r['resource_id'] for r in mine))
    for r in mine:
      assert r['region'] == supervisor.REGION and r['zone'] == zone and 'rebecca' in r['tpu_name'] and r['accelerator'] in supervisor.LAYOUTS
      assert central.get(r['tpu_name']) == supervisor.EXPERIMENT_ID, r['tpu_name']
  assert supervisor.LAYOUTS['v6e-32']['guarded'] and not supervisor.LAYOUTS['v5p-32'].get('guarded')   # v5p-32: validated layout
  lay = supervisor.LAYOUTS['v5p-32']
  assert lay['hosts'] * lay['local_devices'] == 16 and lay['tp'] <= 2 and lay['pdbs'] == {'heldout': 0.5, 'aime': 0.5}
