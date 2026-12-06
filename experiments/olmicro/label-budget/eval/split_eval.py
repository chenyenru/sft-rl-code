#!/usr/bin/env python3
"""One region's part of an OLMicro checkpoint eval split across regions (user 2026-12-04: 'fully use the v6e-8 in
us-east and europe-west to finish the eval faster', 'Yes, merge results': per-region results are merged on the
controller, no bucket-to-bucket copy).

Runs beside olmicro_eval.py in the same staged data dir and reuses it unchanged: the same requests, shards, sampler,
prefix layout, create-once shard commits and key (key_parts hashes only olmicro_eval.DATA_FILES, so staging this file
next to them changes nothing; a prefix written by a plain `olmicro_eval.py all` run is resumed). Two changes of what is
generated, both outside olmicro_eval.py:
  - the shards are taken in --order, and a shard listed in --skip-file (re-read before every shard; the controller
    writes the shards the other region has already committed there) is not generated here;
  - instead of grading all shards, `counts` grades every shard committed in this PREFIX and prints, per shard and per
    problem, [correct, samples, truncated, format_valid, new_tokens] as one 'SPLIT_COUNTS <base64 gzip json>' line,
    then 'SPLIT_DONE label=L shards=[...] sha=H'. merge_counts.py on the controller takes each shard from one region and
    computes the protocol's scores.
--done-file is rewritten (atomically) with the shards committed in PREFIX after the prefix sync and after every commit.

  split_eval.py all WORK --maxtext SRC/maxtext --data DIR --ckpt ITEMS --label LABEL --out PREFIX
                --order 7,6,5,4,3,2,1,0 --skip-file F --done-file F [--deadline-s N]
"""
import argparse
import base64
import gzip
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import olmicro_eval as oe  # noqa: E402
import parity  # noqa: E402
import step0_probe as sp  # noqa: E402

ORIG_SYNC, ORIG_UPLOAD = oe.sync_prefix, oe.upload_shard


def log(msg):
  print(msg, flush=True)


def parse_shards(text, n):
  text = text.strip()
  if not text or text == '-':
    return []
  if not re.fullmatch(r'[0-9]+(,[0-9]+)*', text):
    raise ValueError(f'bad shard list {text!r}')
  out = [int(x) for x in text.split(',')]
  if any(s >= n for s in out) or len(set(out)) != len(out):
    raise ValueError(f'bad shard list {text!r} for {n} shards')
  return out


def read_skip(args, n):
  """Shards the other region has committed. A missing file is none; an unreadable or malformed one stops the run
  (generating a shard the other region has would only waste the slice, but a wrong list must not pass silently)."""
  f = pathlib.Path(args.skip_file)
  return set(parse_shards(f.read_text(), n)) if f.exists() else set()


def write_done(args, shards):
  f = pathlib.Path(args.done_file)
  tmp = f.with_name(f.name + '.tmp')
  tmp.write_text(','.join(str(s) for s in sorted(shards)) + '\n')
  tmp.rename(f)


class Todo:
  """The shards cmd_gen walks: --order, minus the shards committed in PREFIX, minus the skip file at each step."""

  def __init__(self, args, n, base):
    self.args, self.n, self.base = args, n, set(base)
    self.order = parse_shards(args.order, n)
    if sorted(self.order) != list(range(n)):
      raise ValueError(f'--order must list every shard once, got {args.order}')

  def _left(self):
    skip = read_skip(self.args, self.n)
    return [s for s in self.order if s in self.base and s not in skip]

  def __len__(self):
    return len(self._left())

  def __iter__(self):
    for s in self.order:
      if s in self.base and s not in read_skip(self.args, self.n):
        log(f'SPLIT next shard {s}')
        yield s
      elif s in self.base:
        log(f'SPLIT skip shard {s} (committed in the other region)')


def cmd_gen(args):
  p = oe.proto(args.data)

  def sync(a, pp):
    todo = ORIG_SYNC(a, pp)
    write_done(a, set(range(pp['shards'])) - set(todo))
    return Todo(a, pp['shards'], todo)

  def upload(a, wd, s):
    ORIG_UPLOAD(a, wd, s)
    write_done(a, oe.remote_done(a).keys())

  oe.sync_prefix, oe.upload_shard = sync, upload
  oe.cmd_gen(args)
  write_done(args, oe.remote_done(args).keys())
  log(f'SPLIT gen finished; committed here {sorted(oe.remote_done(args))} of {p["shards"]}')


def cmd_counts(args):
  from concurrent.futures import ProcessPoolExecutor  # pylint: disable=import-outside-toplevel
  import multiprocessing as mp  # pylint: disable=import-outside-toplevel
  p = oe.proto(args.data)
  wd = oe.work_dir(args)
  ORIG_SYNC(args, p)                  # uploads any finished local shard, downloads every committed one
  done = oe.remote_done(args)
  write_done(args, done.keys())
  fmt = sp.load_fmt(args.data)
  reqs, by_pid = oe.requests(args)
  tok = parity.tok_load(sp.hf_dir(args.work))
  max_new = p['sampling']['max_new_tokens']
  recs, ids = [], {}
  for s in sorted(done):
    if oe.sha_file(wd / oe.shard_name(s)) != done[s]['sha256']:
      raise RuntimeError(f'shard {s} is not the one in {args.out}')
    exp = oe.shard_requests(reqs, p, s)
    ids[s] = hashlib.sha256(json.dumps([r[0] for r in exp]).encode()).hexdigest()
    for g in oe.check_rows((wd / oe.shard_name(s)).read_text().splitlines(), exp, max_new):
      finished = g['finish'] == 'stop'
      text = tok.decode(g['tokens'], skip_special_tokens=False)
      if finished and not text.endswith(oe.EOS_TEXT):
        raise RuntimeError(f"{g['id']}: EOS id did not decode to {oe.EOS_TEXT!r}")
      recs.append(dict(shard=s, benchmark=g['benchmark'], problem_id=g['problem_id'], finished=finished,
                       new_tokens=len(g['tokens']), text=text,
                       format_valid=bool(finished and fmt.parse(text, 'boxed', oe.EOS_TEXT).valid)))
  correct = []
  if recs:
    tasks = [(r['text'], by_pid[r['problem_id']]['answer'], oe.EOS_TEXT) for r in recs]
    with ProcessPoolExecutor(max_workers=min(32, os.cpu_count() or 4), mp_context=mp.get_context('spawn'),
                             initializer=sp._grade_init, initargs=(str(args.data),)) as ex:  # pylint: disable=protected-access
      correct = list(ex.map(sp._grade_one, tasks, chunksize=16))  # pylint: disable=protected-access
  shards = {}
  for r, ok in zip(recs, correct):
    sh = shards.setdefault(str(r['shard']), dict(meta=done[r['shard']], ids_sha256=ids[r['shard']], per={}))
    c = sh['per'].setdefault(r['benchmark'], {}).setdefault(r['problem_id'], [0, 0, 0, 0, 0])
    c[0] += int(bool(ok) and r['finished'])        # a truncated sample scores 0, as in olmicro_eval.cmd_grade
    c[1] += 1
    c[2] += int(not r['finished'])
    c[3] += int(r['format_valid'])
    c[4] += r['new_tokens']
  for s in done:                                   # a committed shard with no rows cannot happen (check_rows)
    shards.setdefault(str(s), dict(meta=done[s], ids_sha256=ids[s], per={}))
  out = dict(schema='olmicro-split-counts-v1', label=args.label, checkpoint=args.ckpt, prefix=args.out,
             key=oe.key(args), protocol=p['schema'],
             protocol_sha256=oe.sha_file(pathlib.Path(args.data) / 'protocol.json'),
             benchmark_file_sha256=p['benchmark_file_sha256'], revision=oe.REVISION, shards_total=p['shards'],
             shards=shards)
  blob = json.dumps(out, sort_keys=True, separators=(',', ':')).encode()
  (wd / 'split-counts.json').write_bytes(blob)
  oe.gs('cp', '-q', str(wd / 'split-counts.json'), f'{args.out}/split-counts.json')
  log('SPLIT_COUNTS ' + base64.b64encode(gzip.compress(blob, mtime=0)).decode())
  log(f'SPLIT_DONE label={args.label} shards={sorted(done)} sha={hashlib.sha256(blob).hexdigest()[:16]}')


def cmd_all(args):
  t_all = time.time()
  work = pathlib.Path(args.work)
  (work / 'logs').mkdir(parents=True, exist_ok=True)
  me = [sys.executable, str(pathlib.Path(__file__).resolve())]
  common = [str(work), '--maxtext', args.maxtext, '--data', str(args.data), '--ckpt', args.ckpt, '--label', args.label,
            '--out', args.out, '--order', args.order, '--skip-file', args.skip_file, '--done-file', args.done_file]
  cpu = dict(os.environ, JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')
  keep = (9,) if oe.lock_fd_open() else ()   # remote.sh evalsplit holds logs/evalsplit.lock on fd 9
  left = lambda: args.deadline_s - (time.time() - t_all)

  def step(name, env):
    if left() <= 0:
      raise SystemExit(f'deadline before {name}')
    lf = work / 'logs' / f'evalsplit-{name}.log'
    with open(lf, 'w') as f:
      pr = subprocess.Popen(me + [name] + common, env=env, stdout=f, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, pass_fds=keep)
      try:
        rc = pr.wait(timeout=max(1, left()))
      except subprocess.TimeoutExpired:
        pr.kill()
        pr.wait()
        raise SystemExit(f'{name} failed: deadline')   # pylint: disable=raise-missing-from
    if rc:
      raise SystemExit(f'{name} failed: {lf.read_text()[-600:]}')
    return lf

  # fetch also keeps fd 9 (the evalsplit lock), so the controller's kill check sees it as part of the eval
  fl = work / 'logs' / 'evalsplit-fetch.log'
  with open(fl, 'w') as f:
    frc = subprocess.run([sys.executable, str(HERE / 'olmicro_eval.py'), 'fetch', str(work), '--maxtext', args.maxtext,
                          '--data', str(args.data), '--ckpt', args.ckpt, '--label', args.label, '--out', args.out],
                         env=cpu, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, pass_fds=keep,
                         check=False, timeout=max(1, left())).returncode
  if frc:
    raise SystemExit(f'fetch failed: {fl.read_text()[-600:]}')
  step('gen', None)
  lf = step('counts', cpu)
  for l in lf.read_text().splitlines():
    if l.startswith(('SPLIT_COUNTS ', 'SPLIT_DONE ')):
      log(l)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('cmd', choices=['all', 'gen', 'counts'])
  ap.add_argument('work')
  ap.add_argument('--maxtext', required=True)
  ap.add_argument('--data', required=True, type=pathlib.Path)
  ap.add_argument('--ckpt', required=True)
  ap.add_argument('--label', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--order', required=True)
  ap.add_argument('--skip-file', required=True)
  ap.add_argument('--done-file', required=True)
  ap.add_argument('--deadline-s', type=int, default=oe.GEN_DEADLINE_S)
  args = ap.parse_args()
  os.environ.setdefault('OLMICRO_MAXTEXT', args.maxtext)
  try:
    {'all': cmd_all, 'gen': cmd_gen, 'counts': cmd_counts}[args.cmd](args)
  except BaseException as e:  # pylint: disable=broad-except
    if args.cmd == 'all':
      log(f'SPLIT_FAIL label={args.label} {type(e).__name__}: {str(e)[-600:]}')
    raise


if __name__ == '__main__':
  main()
