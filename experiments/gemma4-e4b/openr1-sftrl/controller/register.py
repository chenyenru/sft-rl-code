"""Register gemma4-e4b-openr1-sftrl-20261112 on the control board and in Jobman (ACTIVE), and add its supervisor to the
shared us-east5 pool at top priority (user, 2026-11-12: "Join pool at top priority", "Yes, register ACTIVE").
Run with the Jobman venv. Idempotent; backs up the board registry and pool.json before the first change.
"""
import fcntl, json, time, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database

EXP_DIR = Path(__file__).resolve().parents[1]
SWEEP = json.loads((EXP_DIR / 'sft' / 'sweep.json').read_text())
E, RUN = SWEEP['experiment'], SWEEP['pool_run']
RUN_DIR = EXP_DIR / 'runs' / E
UNIT = 'gemma4-e4b-openr1-sftrl.service'
POOL_DIR = Path('/home/chenyenru/grpo-gsm8k-20260912/pt98k-rlvr-20261020')
RUN_DIR.mkdir(parents=True, exist_ok=True)

entry = dict(id=E, title='Gemma 4 E4B base · OpenR1-Math · SFT LR sweep (1e-5/3e-5/6e-5 x 1 epoch), then full SFT and RL-zero',
             task_kind='training', portable_task=str(EXP_DIR / 'supervisor.py'), compatible_accelerators=list(SWEEP['layouts']),
             allowed_regions=['us-east5'], artifact_buckets={'us-east5': [SWEEP['bucket']]}, assigned_resource_ids=[],
             priority='high', checkpoint_id=f'google/gemma-4-E4B@{SWEEP["model_revision"]}')
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    backup = RUN_DIR / 'control-board.before-register.yaml'
    if not backup.exists():
        backup.write_text(text)
    if not any(e['id'] == E for e in data['experiments']):
        data['experiments'].append(entry)
        BoardRegistry.model_validate(data)
        t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
        print('board: registered', E)
    else:
        print('board: already registered', E)
db.register_experiment_shards(E, ['sweep'])
db.set_experiment_lifecycle(E, 'ACTIVE', note=(
    'Registered 2026-11-12 ACTIVE (user: "Yes, register ACTIVE"). Gemma 4 E4B base @11b8250e, OpenR1-Math-220k default @e4e141ec, '
    'shared format (data/prompts/SHARED_FORMAT.md). Stage 1: SFT LR sweep 1e-5/3e-5/6e-5 x 1 epoch, batch 128, seq 17,408, '
    'cosine (warmup 3%, final 0.1), AdamW b2 0.95, bf16; one trace per problem; SFT/RL problem split 50/50 (seed 0). '
    f'Supervisor {UNIT} ({EXP_DIR / "supervisor.py"}), status {RUN_DIR / "supervisor-status.json"}; shared us-east5 pool run {RUN} at top '
    f'priority. Data and base checkpoint built on the TPU hosts into {SWEEP["prefix"]} and {SWEEP["base_checkpoint"]} (create-once). '
    'No HF publishing; no cross-region copies.'))
print('jobman: ACTIVE', E)

with (POOL_DIR / 'pool.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    pf = POOL_DIR / 'pool.json'; text = pf.read_text(); pool = json.loads(text)
    backup = RUN_DIR / 'pool.json.before-join'
    if not backup.exists():
        backup.write_text(text)
    pool['runs'][RUN] = dict(experiment=E, unit=UNIT, dir=str(RUN_DIR), external_controller=True, accelerators=list(SWEEP['layouts']),
                             note='Gemma 4 E4B OpenR1-Math SFT LR sweep (3 runs x 1 epoch); one pool placement per run; drains when the sweep is done')
    pool['priority'] = [RUN] + [r for r in pool['priority'] if r != RUN]
    pool['decided']['e4bsft_joins'] = dict(date='2026-11-12', choice='Join pool at top priority',
                                           meaning=f'{RUN} gets the next free pool slices ahead of {pool["priority"][1:]}; nothing running is stopped')
    t = pf.with_suffix('.tmp'); t.write_text(json.dumps(pool, indent=1)); t.replace(pf)
    fcntl.flock(lock, fcntl.LOCK_UN)
print('pool: priority', pool['priority'])
