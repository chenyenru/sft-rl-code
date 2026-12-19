#!/usr/bin/env python3
"""Controller-side driver for the Qwen3.5-4B v6e-8 fit smoke (DESIGN.md): one us-east5 v6e-8, SFT phase then RL phase.

The OLMicro-1.4B RL driver (experiments/olmicro/rlzero-1.4b/driver.py, on tpu-parity/tools/rl_driver.py: Jobman claims
through claim_slot.py, idle probe before staging, chip-hour cap counted across attempts, release only when the attempt
finished, a kill was confirmed or the TPU is gone, no automatic open-claim recovery) loaded unchanged, with:
  - us-east5 (rebecca_east5) and v6e-8 only (one host, 8 chips);
  - the launch step (`remote rl`) sent to remote_smoke.sh in this folder (smoke_host.sh on the VM); stage, setup
    (setup-base, setup-vllm), status and the kill/result reads still use tpu-parity's remote.sh;
  - the kill extended with smoke_host.sh, sft_smoke.py and smoke_host.sh's whole session, and confirmed only when no
    process holds a TPU chip;
  - the failure readout also carries the SMOKE_SFT / SMOKE_RL summary lines;
  - claims named qwen35-v6e8-fit-<UTC time>.
  driver.py STAGE_DIR OUT_DIR --run NAME --num-batches 2 --data PARQUET --max-target 5120 --region us-east5 --accs v6e-8
            --cap CHIP_HOURS --sft-data JSONL [--phases sft,rl|sft|rl] [--max-wait-h H]
  driver.py --clear-open NAME OUT_DIR    forget an open claim after it was checked and released by hand
STAGE_DIR: the OLMicro-1.4B RL bundle (patched MaxText tree with the qwen3.5-4b preset, tunix, plugin). OUT_DIR:
driver.log, state.json, result.txt.
"""
import importlib.util
import os
import re
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('_olmicro14b_driver', HERE.parents[1] / 'olmicro/rlzero-1.4b/driver.py')
d14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d14)   # installs its patches into rl_driver / probe_driver (its __main__ block does not run)
rl_driver, pd = d14.rl_driver, d14.pd

REGION, ACC = 'us-east5', 'v6e-8'
rl_driver.BUCKETS = {REGION: 'rebecca_east5'}
rl_driver.HOSTS = {ACC: 1}
rl_driver.RL_ACCS = (ACC,)
rl_driver.CLAIM_PREFIX = 'qwen35-v6e8-fit'
d14.REGION_ACCS = {REGION: (ACC,)}
d14.CHIPS_PER_WORKER = {ACC: 8}
# The kill: the 1.4B patterns plus smoke_host.sh and sft_smoke.py, and every process in smoke_host.sh's session (its id
# in logs/smoke.sid: inline python, multiprocessing helpers, reward workers; Codex c20261209-181249). KILLED only when no
# pattern or session process is left AND no process holds a TPU chip (/dev/vfio/N), so a release after a kill is safe.
_m = re.search(r"p='([^']*)'", d14.SHARED_KILL)
if not _m or '[g]ate14.py' not in _m.group(1):
  raise RuntimeError('the OLMicro-1.4B kill patterns changed shape; update this kill')
_PATTERNS = _m.group(1) + '|[s]moke_host.sh|[s]ft_smoke.py'
d14.SHARED_KILL = (
    # smoke.sid absent (killed before smoke_host.sh ran): patterns only; present but unreadable or empty: not confirmed
    f"p='{_PATTERNS}'; sf=\"$HOME/olmicro-parity/logs/smoke.sid\"; s=; sbad=0; "
    "if [ -e \"$sf\" ]; then s=$(tr -cd 0-9 < \"$sf\" 2>/dev/null); [ -n \"$s\" ] || sbad=1; fi; "
    "pkill -f \"$p\"; [ -n \"$s\" ] && pkill -s \"$s\"; sleep 5; "
    "pkill -KILL -f \"$p\"; [ -n \"$s\" ] && pkill -KILL -s \"$s\"; sleep 5; "
    # fail closed: both pgreps must answer 'none found' (exit 1); any other exit (found, error) is not a confirmed kill
    # (Codex c20261209-182256)
    "pgrep -f \"$p\" > /dev/null; r1=$?; r2=1; if [ -n \"$s\" ]; then pgrep -s \"$s\" > /dev/null; r2=$?; fi; "
    # chips: the idle probe's root scan of every process's open files (d14.idle_cmd: CHIPS_IDLE only with 8 chips listed,
    # sudo working and no /dev/vfio holder; errors print PROBE_ERROR), not fuser, whose exit 1 also means a failure
    # (Codex c20261209-182942)
    "if [ $sbad -ne 0 ]; then echo STILL_RUNNING unreadable smoke.sid; "
    "elif [ $r1 -ne 1 ] || [ $r2 -ne 1 ]; then echo STILL_RUNNING pgrep $r1/$r2; "
    f"else c=$({d14.idle_cmd(8)}); "
    "if [ \"$c\" = CHIPS_IDLE ]; then echo KILLED; else echo STILL_RUNNING chips $c; fi; fi")
rl_driver.DIAG_FIELDS = tuple(rl_driver.DIAG_FIELDS) + (('SMOKE_SFT', 400), ('SMOKE_RL', 400))
_shared_remote = d14._shared_remote   # tpu-parity remote.sh through rl_driver.run_group


def remote(op, claim_json, *args, hosts=1, timeout=600):
  """This smoke's launch for op 'rl'; every other op through the shared remote.sh."""
  if op != 'rl':
    return _shared_remote(op, claim_json, *args, hosts=hosts, timeout=timeout)
  if hosts != 1:
    raise RuntimeError(f'the Qwen3.5 smoke is single-host, got hosts={hosts}')
  return rl_driver.run_group(['bash', str(HERE / 'remote_smoke.sh'), 'rl', str(claim_json), *args], timeout,
                             env=dict(os.environ, OLMICRO_HOSTS='1'))


rl_driver.remote = remote


def take(argv, flag, default=None):
  """Remove `flag VALUE` (or flag=VALUE) from argv, exactly once and unabbreviated; return VALUE (default if absent)."""
  hits = [i for i, x in enumerate(argv) if x == flag or x.startswith(flag + '=')]
  if len(hits) > 1:
    raise SystemExit(f'{flag} given more than once')
  if not hits:
    return default
  i = hits[0]
  if argv[i].startswith(flag + '='):
    return argv.pop(i).split('=', 1)[1]
  if i + 1 >= len(argv):
    raise SystemExit(f'{flag} needs a value')
  argv.pop(i)
  return argv.pop(i)


def main():
  if len(sys.argv) == 4 and sys.argv[1] == '--clear-open':
    d14.clear_open(sys.argv[2], sys.argv[3])
    return 0
  argv = sys.argv[1:]
  phases = take(argv, '--phases', 'sft,rl')
  sft = take(argv, '--sft-data')
  if phases not in ('sft,rl', 'sft', 'rl'):
    raise SystemExit(f'--phases {phases}: one of sft,rl / sft / rl')
  if not sft or not Path(sft).is_file():
    raise SystemExit('--sft-data JSONL (an existing file) is required')
  raw = Path(sft).read_bytes()
  if raw.count(b'\n') != 512 or not raw.endswith(b'\n'):   # the host counts rows with wc -l
    raise SystemExit('--sft-data must be 512 newline-terminated rows (4 updates of 128)')
  # the shared main's argument checks, as the 1.4B driver's __main__ block: STAGE_DIR and OUT_DIR first, one --cap,
  # this region and accelerator only (the shared main defaults to europe-west4 and v6e-8)
  if len(argv) < 2 or argv[0].startswith('-') or argv[1].startswith('-'):
    raise SystemExit('usage: driver.py STAGE_DIR OUT_DIR --run NAME ... --cap CHIP_HOURS --sft-data JSONL')
  caps = [a for a in argv if a == '--cap' or a.startswith('--cap=')]
  cap = take(list(argv), '--cap')
  try:
    cap_ok = len(caps) == 1 and cap is not None and 0 < float(cap) <= d14.MAX_CAP
  except ValueError:
    cap_ok = False
  if not cap_ok:
    raise SystemExit('one positive --cap is required (inf for no limit)')
  region, accs = take(list(argv), '--region'), take(list(argv), '--accs')
  if region != REGION or accs != ACC:
    raise SystemExit(f'pass --region {REGION} --accs {ACC} explicitly (got {region} / {accs})')
  # no abbreviated flags reach argparse (--re, --ac, --ca would bypass the checks above), none twice (argparse keeps the
  # last), and the length and step count always explicit (the shared default is 33,792 tokens)
  known = ('--run', '--num-batches', '--data', '--max-target', '--cap', '--max-wait-h', '--region', '--accs')
  flags = [a.split('=', 1)[0] for a in argv[2:] if a.startswith('-')]
  short = [f for f in flags if f not in known]
  if short:
    raise SystemExit(f'unknown or abbreviated flags: {short}')
  twice = sorted({f for f in flags if flags.count(f) > 1})
  if twice:
    raise SystemExit(f'flags given more than once: {twice}')
  missing = [f for f in ('--run', '--num-batches', '--data', '--max-target') if f not in flags]
  if missing:
    raise SystemExit(f'required: {missing}')
  os.environ['QWEN_SFT_DATA'] = str(Path(sft).resolve())
  os.environ['QWEN_SMOKE_PHASES'] = phases
  out = Path(argv[1])
  pd.OUT = out
  out.mkdir(parents=True, exist_ok=True)
  if not pd.lock_out_dir(out):
    print(f'STOP another driver holds {out / "claims.lock"} or runs on {out}', file=sys.stderr)
    return 2
  if d14.open_claim_stop(str(out)):
    return 6
  if not d14.region_ok(str(out), REGION):
    return 6
  sys.argv = [sys.argv[0]] + argv
  return rl_driver.main()


if __name__ == '__main__':
  sys.exit(main())
