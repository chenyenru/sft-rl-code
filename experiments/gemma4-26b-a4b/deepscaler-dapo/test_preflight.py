"""Preflight for the DAPO supervisor: required files exist and the recovery decisions hold.

Run on registration and after every supervisor change:
  python3 -m pytest -q test_preflight.py
"""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'runtime'))
import layouts  # pylint: disable=wrong-import-position
import supervise  # pylint: disable=wrong-import-position


def worker(active, step, code=None):
  return dict(active=active, progress=dict(optimizer_step=step), status=dict(exit_code=code))


class PreflightTest(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.sup = supervise.Supervisor(types.SimpleNamespace(run_dir=self.tmp.name, shard='main', rollout_steps=200))
    self.sup.state['heads'] = ['a', 'b', 'c']
    self.node = dict(name='n', zone='us-east5-a', id='111', state='READY', health='HEALTHY')
    self.sup.state['attempt'] = dict(dir=self.tmp.name, run_id='r' * 32, run='/run', units=['u0', 'u1', 'u2', 'u3'],
                                     node=dict(self.node), started_at=0, claim=dict(claim_token='t'),
                                     progress_at=supervise.time.time())
    self.closed = []
    self.sup.close_attempt = lambda reason, failed, tpu_gone=False: self.closed.append((reason, failed, tpu_gone))
    self.sup.sync_wandb = lambda attempt: None
    self.observed = []
    self.patch = mock.patch.object(supervise.launch, 'jobman_observe',
                                   lambda st, state, detail: self.observed.append((state, detail)))
    self.patch.start()

  def tearDown(self):
    self.patch.stop()
    self.tmp.cleanup()

  def observe(self, workers, node=None):
    with mock.patch.object(self.sup, 'worker_states', lambda attempt: workers):
      self.sup.observe(node or dict(self.node))

  def test_required_files_exist(self):
    self.assertEqual(supervise.controller_guard.missing(self.tmp.name, self.sup.guard.required), [])
    for name in ('recipe.yml', 'deepscaler_grading.py', 'deepscaler_reward.py', 'deepscaler_data.py',
                 'chat_template.jinja', 'runtime/host_setup.sh', 'runtime/tracked_entry.py'):
      self.assertTrue((HERE / name).exists(), name)

  def test_layout_and_totals(self):
    layout = layouts.LAYOUTS[supervise.launch.ACCELERATOR]
    self.assertTrue(layouts.kv_capacity_ok(layout, layout['kv_blocks']))
    self.assertEqual(layout['hosts'], supervise.launch.HOSTS)
    self.assertEqual(self.sup.args.rollout_steps * 16 // layouts.PROMPTS_PER_UPDATE, 400)

  def test_progress_in_attempt_resets_failures(self):
    self.sup.state['failures_without_progress'] = {'111': 3}
    self.observe([worker(True, 10)] * 4)  # first observation: restored step, not progress
    self.assertEqual(self.sup.state['failures_without_progress'], {'111': 3})
    self.observe([worker(True, 12)] * 4)
    self.assertEqual(self.sup.state['failures_without_progress'], {'111': 0})
    self.assertEqual(self.sup.state['last_optimizer_step'], 12)
    self.assertEqual(self.observed[-1][0], 'RUNNING')
    self.assertEqual(self.closed, [])

  def test_resume_below_previous_step_is_reported(self):
    self.sup.state['last_optimizer_step'] = 20
    self.observe([worker(True, 16)] * 4)
    self.assertEqual(self.sup.state['lost_progress'][0]['resumed_at'], 16)
    self.assertEqual(self.sup.state['last_optimizer_step'], 20)

  def test_worker_exit_before_end_is_a_failure(self):
    self.observe([worker(False, 40, 1)] + [worker(True, 40)] * 3)
    self.assertEqual(len(self.closed), 1)
    self.assertTrue(self.closed[0][1])

  def test_completion_needs_final_step_and_clean_exit(self):
    with mock.patch.object(self.sup, 'complete') as complete:
      self.observe([worker(False, 400, 0)] * 4)
      complete.assert_called_once()
    self.observe([worker(False, 400, 0)] * 3 + [worker(False, 400, 1)])
    self.assertTrue(self.closed[-1][1])

  def test_replaced_or_gone_tpu_closes_without_failure(self):
    self.observe([], node=dict(self.node, id='222'))
    self.observe([], node=dict(self.node, state='NOT_FOUND', id=None))
    self.assertEqual([c[1:] for c in self.closed], [(False, True), (False, True)])

  def test_gone_tpu_claim_reported_until_lost(self):
    sup = supervise.Supervisor(types.SimpleNamespace(run_dir=self.tmp.name, shard='main', rollout_steps=200))
    sup.state['heads'] = ['a', 'b', 'c']
    sup.state['attempt'] = dict(self.sup.state['attempt'])
    states = iter(['UNKNOWN', 'LOST'])
    with mock.patch.object(supervise.launch, 'claim_state', lambda c: next(states)):
      sup.close_attempt('gone', failed=False, tpu_gone=True)
      self.assertEqual(len(sup.state['unclosed_claims']), 1)
      sup.close_claims()
    self.assertEqual(sup.state['unclosed_claims'], [])
    self.assertEqual([o[0] for o in self.observed], ['ABSENT', 'ABSENT'])
    self.assertNotIn('attempt', sup.state)
    self.assertFalse(sup.state['history'][-1]['failed'])

  def test_unknown_tpu_state_waits(self):
    self.observe([], node=dict(name='n', zone='us-east5-a', state='UNKNOWN'))
    self.assertEqual(self.closed, [])
    self.assertEqual(self.sup.state['phase'], 'WAITING_TPU_STATE')

  def test_stall_is_a_failure(self):
    self.sup.state['attempt']['progress_at'] = 0
    self.sup.state['attempt']['best_step'] = 30
    self.observe([worker(True, 30)] * 4)
    self.assertTrue(self.closed and self.closed[0][1])

  def test_retry_limit_only_when_set(self):
    self.sup.state.pop('attempt')
    self.sup.state['failures_without_progress'] = {'111': 50}
    with mock.patch.object(supervise.launch, 'devices_idle', lambda: ['IDLE'] * 4), \
         mock.patch.dict(supervise.os.environ, {'JOBMAN_RETRY_LIMIT': '5'}):
      self.sup.try_start(dict(self.node))
    self.assertEqual(self.sup.state['phase'], 'BLOCKED_RETRY_LIMIT')

  def test_busy_devices_stay_pending(self):
    self.sup.state.pop('attempt')
    with mock.patch.object(supervise.launch, 'devices_idle', lambda: ['IDLE', 'BUSY', 'IDLE', 'IDLE']):
      self.sup.try_start(dict(self.node))
    self.assertEqual(self.sup.state['phase'], 'PENDING_CAPACITY')
    self.assertEqual(self.sup.state['attempts'], 0)

  def test_status_reports_code_sha(self):
    self.sup.status('X')
    rec = json.loads((Path(self.tmp.name) / 'supervisor-status.json').read_text())
    self.assertEqual(rec['controller']['code_sha'], self.sup.guard.sha)


if __name__ == '__main__':
  unittest.main()
