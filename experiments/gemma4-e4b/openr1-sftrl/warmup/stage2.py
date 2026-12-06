"""Stage-2 distillation for the math-free warmup (DESIGN-WARMUP.md; user 2026-12-01: "Proceed to stage 2" after the
re-pilot's 136/500 accepted, 168 projected generation chip-hours for 40K rows). The same teacher, engine, prompt,
sampling and acceptance rules as the pilot (pilot.py), over the stage-1 survey's kept prompts. One engine per host
(tensor parallel over its 4 chips). Hosts share nothing but the run's bucket prefix.

The prompt pool: kept-prompts.parquet of the stage-1 survey (overlap-clean, deduplicated, at most 2,048 Gemma tokens),
less the 500 pilot prompts, less stem_content rows (gate 1 counts none). Two strata: short (short-reply subsets or
replies under 200 characters) and plain (the rest). Each stratum is sorted by key, shuffled with a fixed seed and cut
into chunks of --chunk prompts; the chunk list interleaves the strata evenly. Every host builds the same list from the
same parquet. The run's plan.json (created once, create-only: the first host wins, every other host must match it)
fixes the parquet hash, the chunk list's digest, the targets, the generation and acceptance settings, and the sha256 of
the code, the shared prompt files and both tokenizers; count records carry the digest of the whole plan, so a record
made under any other settings never counts. The number of workers is left out, so a relaunch may use another slice
size.

  run   Any number of hosts, on any number of slices, join and leave the run at any time; they share the run's
        chunk ledger in the bucket. A host takes a chunk by creating leases/<c>-<n>.json create-only (generation 0),
        n one above the chunk's latest lease; a lease is live for --lease-s seconds from its creation (the bucket's
        clock), so a preempted host's chunk is taken over once its lease expires, and two hosts can't hold the same
        lease. A chunk is done once counts/<c>.json exists. Its payloads go to attempt-specific paths
        (raw/<c>-<attempt>.jsonl.gz, accepted/<c>-<attempt>.jsonl); then counts/<c>.json, which names its accepted
        file, is created create-only. If another attempt created it first (a lease that expired under a slow host),
        this attempt's payloads are left unreferenced and its counts aren't used. Only records with the run's plan
        digest count. Before taking a chunk a host counts what the live leases will probably add (their stratum's
        acceptance rate so far) and leaves a stratum alone once that projection reaches its target. While the rest
        is covered by chunks in flight it waits (work/waiting exists) and re-checks every 30 s, taking over a chunk
        whose lease expires; it exits once the targets are met, or when no chunk is left to take and none is in
        flight (the pool is used up). The hosts re-check after each chunk, so the run ends at the targets,
        overshooting by at most the
        chunks in flight when the last one was needed. Prints one DISTILL line at the end; run_complete=yes once
        both targets are met.

Accepted rows: key, source, subset, license, stratum, chunk, prompt (the bare request, as the Gemma prompt holds it)
and target (from after the "<think>\\n" prefill through "</answer>"; Gemma's <eos> is added by the template as an id).
The teacher note (pilot.TEACHER_NOTE) is in the teacher's system turn only, never in a row.
"""
import argparse
import collections
import gzip
import hashlib
import json
import random
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilot  # noqa: E402

SEED = 0
TEACHER = "Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
STRATA = ("plain", "short")
PILOT_RATE = dict(plain=68 / 393, short=65 / 100)   # the re-pilot's acceptance, until the run has its own
TEMPLATE_FAIL_MAX = 0.01   # more broken renderings than this in one chunk means something systemic: stop
INPUT_FAULTS = ("teacher control markers",)   # check_template reasons caused by the request itself: skip the row


def stratum(r):
  return "short" if r["short"] else "plain"


def key_part(key, mod):
  return int(hashlib.sha256(key.encode()).hexdigest(), 16) % mod


def plan(rows, pilot_keys, chunk, mod=1, keep=(0,)):
  """[(chunk number, stratum, rows)]: the interleaved chunk list (deterministic for the same rows). With mod > 1, only
  prompts whose key hashes into keep (mod mod) are used: regions given disjoint parts never generate the same prompt."""
  pools = {s: [] for s in STRATA}
  for r in rows:
    if r["stem_content"] or r["key"] in pilot_keys or key_part(r["key"], mod) not in keep:
      continue
    pools[stratum(r)].append(r)
  pieces = []
  for s in STRATA:
    p = sorted(pools[s], key=lambda r: r["key"])
    random.Random(f"{SEED}-{s}").shuffle(p)
    n = (len(p) + chunk - 1) // chunk
    pieces += [((i + 0.5) / n, s, p[i * chunk:(i + 1) * chunk]) for i in range(n)]
  pieces.sort(key=lambda x: (x[0], STRATA.index(x[1])))
  return [(c, s, p) for c, (_, s, p) in enumerate(pieces)]


def plan_digest(chunks):
  h = hashlib.sha256()
  for c, s, p in chunks:
    h.update(f"{c}\t{s}\t{','.join(r['key'] for r in p)}\n".encode())
  return h.hexdigest()


NO_MATCH = "matched no objects"
# gcloud storage's create-only failure: "HTTPError 412: At least one of the pre-conditions you specified did not hold."
PRECONDITION = re.compile(r"HTTPError 412\b|\b412 Precondition Failed\b|pre-conditions you specified did not hold|"
                          r"PreconditionFailed")


class Bucket:
  """The run's prefix through the gcloud CLI (run on the TPU host, in the bucket's region). Every failure is retried;
  only a confirmed absence (gcloud's "matched no objects") or a failed create-only precondition is an answer."""

  def __init__(self, dest, timeout=300, tries=4):
    self.dest, self.timeout, self.tries = dest.rstrip("/"), timeout, tries

  def _run(self, args, absent_ok=False, exists_ok=False):
    """('ok' | 'absent' | 'exists', CompletedProcess)."""
    last = None
    for i in range(self.tries):
      try:
        r = subprocess.run(["gcloud", "storage", *args], capture_output=True, text=True, timeout=self.timeout)
      except subprocess.TimeoutExpired as e:
        last = f"timeout: {e}"
      else:
        if r.returncode == 0:
          return "ok", r
        if absent_ok and NO_MATCH in r.stderr:
          return "absent", r
        if exists_ok and PRECONDITION.search(r.stderr):
          return "exists", r
        last = r.stderr[-300:]
      time.sleep(10 * (i + 1))
    raise SystemExit(f"gcloud storage {args[0]} failed {self.tries} times: {last}")

  def put(self, local, rel, create_only=False):
    """True if written; False if create_only and the object already exists (another attempt made it, which a read
    confirms: a refused create with nothing there is an error)."""
    pre = ["--if-generation-match=0"] if create_only else []
    st, _ = self._run(["cp", "-q", *pre, str(local), f"{self.dest}/{rel}"], exists_ok=create_only)
    if st == "exists":
      probe = Path(str(local) + ".existing")
      if not self.get(rel, probe):
        raise SystemExit(f"create-only upload of {rel} was refused, but there is no object")
      probe.unlink()
    return st == "ok"

  def get(self, rel, local):
    """True if copied, False if the object doesn't exist."""
    st, _ = self._run(["cp", "-q", f"{self.dest}/{rel}", str(local)], absent_ok=True)
    return st == "ok"

  def ls(self, rel):
    """Object names (relative to the run's prefix) under rel/."""
    return [n for n, _ in self.ls_times(rel)]

  def ls_times(self, rel):
    """[(name relative to the run's prefix, creation time in epoch seconds, by the bucket's clock)] under rel/."""
    st, r = self._run(["ls", "-l", f"{self.dest}/{rel}/"], absent_ok=True)
    if st == "absent":
      return []
    pre, out = self.dest + "/", []
    for l in r.stdout.splitlines():
      f = l.split()   # "<size>  <YYYY-MM-DDTHH:MM:SSZ>  <url>"; the last line is a TOTAL summary
      if len(f) == 3 and f[2].startswith(pre) and not f[2].endswith("/"):
        out.append((f[2][len(pre):], parse_time(f[1])))
    return out

  def cat(self, rels):
    out = []
    for i in range(0, len(rels), 100):
      _, r = self._run(["cat", *[f"{self.dest}/{x}" for x in rels[i:i + 100]]])
      out += [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
    return out


def parse_time(t):
  import datetime
  return datetime.datetime.strptime(t.replace("+00:00", "Z"), "%Y-%m-%dT%H:%M:%SZ").replace(
      tzinfo=datetime.timezone.utc).timestamp()


LEASE = re.compile(r"^leases/(\d+)-(\d+)\.json$")


class Leases:
  """The run's chunk leases: leases/<c>-<n>.json; the highest n per chunk is its current lease."""

  def __init__(self, bucket, ttl):
    self.bucket, self.ttl, self.latest = bucket, ttl, {}

  def refresh(self):
    self.latest = {}
    for name, t in self.bucket.ls_times("leases"):
      m = LEASE.match(name)
      if m:
        c, n = int(m.group(1)), int(m.group(2))
        if c not in self.latest or n > self.latest[c][0]:
          self.latest[c] = (n, t)
    return self

  def live(self, c, now):
    return c in self.latest and now - self.latest[c][1] < self.ttl

  def take(self, c, worker, local_dir):
    """True if this worker now holds chunk c's lease (create-only: of hosts racing for it, one wins)."""
    n = self.latest[c][0] + 1 if c in self.latest else 0
    p = Path(local_dir) / f"lease-{c}-{n}.json"
    p.write_text(json.dumps(dict(chunk=c, n=n, worker=worker, t=time.time())) + "\n")
    won = self.bucket.put(p, f"leases/{c}-{n}.json", create_only=True)
    p.unlink()
    if won:
      self.latest[c] = (n, time.time())
    return won


class Combined:
  """The run's records (a wrapper kept so an imported run could be added later; none is now)."""

  def __init__(self, own, imported=None):
    self.own, self.imported = own, imported

  def refresh(self):
    self.own.refresh()
    return self

  @property
  def by_chunk(self):
    return {**self.own.by_chunk, **(self.imported.by_chunk if self.imported else {})}

  def totals(self):
    acc = collections.Counter()
    for x in self.by_chunk.values():
      acc[x["stratum"]] += x["accepted"]
    return set(self.by_chunk), acc

  def rates(self):
    """Acceptance per stratum so far (per assigned prompt), or the re-pilot's while there are few records."""
    a, n = collections.Counter(), collections.Counter()
    for x in self.by_chunk.values():
      a[x["stratum"]] += x["accepted"]
      n[x["stratum"]] += x["assigned"]
    return {s: a[s] / n[s] if n[s] >= 3000 else PILOT_RATE[s] for s in STRATA}


def pick(chunks, rec, leases, target, worker, chunk_size):
  """(this worker's candidate chunks in the order to try them, or [] if no chunk is worth taking now;
  the number of chunks in flight under live leases)."""
  done, acc = rec.totals()
  now, rates = time.time(), rec.rates()
  inflight = collections.Counter(s for c, s, _ in chunks if c not in done and leases.live(c, now))
  proj = {s: acc[s] + inflight[s] * rates[s] * chunk_size for s in STRATA}
  cands = [x for x in chunks if x[0] not in done and not leases.live(x[0], now) and proj[x[1]] < target[x[1]]]
  if not cands:
    return [], sum(inflight.values())
  k = int(hashlib.sha256(worker.encode()).hexdigest(), 16) % len(cands)   # hosts start at different places
  return cands[k:] + cands[:k], sum(inflight.values())


class Records:
  """The run's finished-chunk records (counts/<c>.json), cached: each refresh reads only new ones."""

  def __init__(self, bucket, digest, chunks=None):
    self.bucket, self.digest, self.by_chunk, self.seen = bucket, digest, {}, set()
    self.plan = {c: (s, len(p)) for c, s, p in chunks} if chunks is not None else None

  def refresh(self):
    new = [n for n in self.bucket.ls("counts") if n not in self.seen]
    got = self.bucket.cat(new)
    if len(got) != len(new) or any(not isinstance(x, dict) or "chunk" not in x for x in got):
      raise SystemExit(f"{len(new)} new count objects held {len(got)} records: an empty or malformed counts/<c>.json "
                       "needs fixing by hand")
    for name, x in zip(new, got):   # gcloud cat prints the objects in the order given, one line each
      if x.get("plan_digest") != self.digest:   # a record of another plan never counts
        continue
      bad = self.invalid(name, x)
      if bad:
        raise SystemExit(f"{name}: {bad}; fix it by hand or start a new RUN")
      self.by_chunk.setdefault(x["chunk"], x)
    self.seen.update(new)
    return self

  def invalid(self, name, x):
    """Why a record of this plan can't be counted, or None."""
    if name != f"counts/{x.get('chunk')}.json":
      return f"names chunk {x.get('chunk')}"
    if self.plan is not None:
      if x["chunk"] not in self.plan or self.plan[x["chunk"]][0] != x.get("stratum"):
        return f"chunk {x['chunk']} / stratum {x.get('stratum')} is not in the plan"
      if x.get("assigned") != self.plan[x["chunk"]][1]:
        return f"assigned {x.get('assigned')} != the chunk's {self.plan[x['chunk']][1]} prompts"
    if not (isinstance(x.get("accepted"), int) and 0 <= x["accepted"] <= (x.get("assigned") or 0)):
      return f"accepted {x.get('accepted')} out of range"
    if not (re.fullmatch(r"[0-9a-f]{12}", str(x.get("attempt"))) and
            x.get("accepted_file") == f"accepted/{x['chunk']}-{x['attempt']}.jsonl"):
      return f"accepted file {x.get('accepted_file')!r} isn't chunk {x['chunk']}'s attempt {x.get('attempt')!r}"
    return None

  def totals(self):
    acc = collections.Counter()
    for x in self.by_chunk.values():
      acc[x["stratum"]] += x["accepted"]
    return set(self.by_chunk), acc


def file_sha(p):
  return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def settings(args, chunks, parquet_sha):
  """Everything that decides which rows a chunk yields. The workers count is left out (a relaunch may change it)."""
  prompts = Path(args.prompts_dir)
  return dict(parquet_sha256=parquet_sha, chunk=args.chunk, seed=SEED, key_mod=args.key_mod, key_keep=args.key_keep, chunks=len(chunks), digest=plan_digest(chunks),
              targets=dict(plain=args.target_plain, short=args.target_short), teacher=TEACHER,
              sizes={s: sum(len(p) for _, t, p in chunks if t == s) for s in STRATA},
              max_tokens=args.max_tokens, cap=args.cap, reasoning_effort=args.reasoning_effort,
              sampling=pilot.SAMPLING, max_model_len=pilot.MAX_MODEL_LEN, teacher_note=pilot.TEACHER_NOTE,
              code_sha256={n: file_sha(HERE / n) for n in ("pilot.py", "domain.py", "stage2.py")},
              prompts_sha256={n: file_sha(prompts / n) for n in ("shared_format.py", "shared_system_prompt.txt",
                                                                  "chat_template.jinja")},
              gemma_tokenizer_sha256=file_sha(args.gemma_tokenizer),
              teacher_manifest_sha256=file_sha(HERE / "teacher_qwen38.json") if (HERE / "teacher_qwen38.json").exists()
              else None,
              teacher_tokenizer_sha256={n: file_sha(Path(args.teacher_dir) / n) for n in
                                        ("tokenizer.json", "tokenizer_config.json", "generation_config.json",
                                         "chat_template.jinja", "special_tokens_map.json")
                                        if (Path(args.teacher_dir) / n).exists()})


def manifest_digest(me):
  return hashlib.sha256(json.dumps(me, sort_keys=True).encode()).hexdigest()


def check_plan(bucket, local_dir, me):
  """Create the run's plan.json if absent (create-only), then require every setting to match the one that won."""
  path = Path(local_dir) / "plan.json"
  path.write_text(json.dumps(me, indent=1))
  bucket.put(path, "plan.json", create_only=True)
  theirs_p = Path(local_dir) / "plan.theirs.json"
  if not bucket.get("plan.json", theirs_p):
    raise SystemExit("plan.json missing right after creating it")
  theirs = json.loads(theirs_p.read_text())
  if theirs != json.loads(json.dumps(me)):
    diff = sorted(k for k in set(me) | set(theirs) if theirs.get(k) != json.loads(json.dumps(me)).get(k))
    raise SystemExit(f"plan mismatch with the run's plan.json on {diff}")
  return me


def render_chunk(rows, tok, fmt, effort, markers, max_tokens):
  """(prompts for the engine, rows they belong to, rows skipped with a reason)."""
  prompts, todo, skipped = [], [], []
  system = pilot.teacher_system(fmt.SYSTEM)
  for r in rows:
    if pilot.note_echo(r["prompt"]):   # the bare prompt goes into the row: it may not carry the teacher note either
      skipped.append((r, "prompt_note_echo", "the request copies the teacher note"))
      continue
    text = pilot.teacher_prompt(tok, system, r["prompt"], reasoning_effort=effort)
    why = pilot.check_template(text, system, r["prompt"], effort, markers)
    if why:
      skipped.append((r, "input_markers" if any(f in why for f in INPUT_FAULTS) else "template_check", why))
      continue
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) + max_tokens > pilot.MAX_MODEL_LEN:
      skipped.append((r, "prompt_too_long", f"{len(ids)} teacher tokens"))
      continue
    prompts.append({"prompt_token_ids": ids})
    todo.append(r)
  broken = [w for _, k, w in skipped if k == "template_check"]
  if len(broken) > TEMPLATE_FAIL_MAX * max(len(rows), 1):
    raise SystemExit(f"TEMPLATE_CHECK_FAILED on {len(broken)}/{len(rows)} of a chunk: {broken[0]}")
  return prompts, todo, skipped


def run(args, bucket=None, make_llm=None, make_bucket=None):
  sys.path.insert(0, args.prompts_dir)
  import pyarrow.parquet as pq
  import shared_format as fmt
  from tokenizers import Tokenizer
  from transformers import AutoTokenizer
  make_bucket = make_bucket or Bucket
  bucket = bucket or make_bucket(args.dest)
  work = Path(args.out_dir)
  work.mkdir(parents=True, exist_ok=True)
  parquet_sha = hashlib.sha256(Path(args.kept).read_bytes()).hexdigest()
  rows = pq.read_table(args.kept, columns=["key", "source", "subset", "prompt", "stem_content", "short",
                                           "license"]).to_pylist()
  pilot_keys = {json.loads(l)["key"] for l in open(args.pilot_prompts)}
  keep = tuple(sorted({int(x) for x in args.key_keep.split(",")}))
  chunks = plan(rows, pilot_keys, args.chunk, args.key_mod, keep)
  del rows
  meta = check_plan(bucket, work, settings(args, chunks, parquet_sha))
  target = dict(plain=args.target_plain, short=args.target_short)
  full = lambda acc: all(acc[k] >= target[k] for k in STRATA)
  worker = args.worker_id
  tok = AutoTokenizer.from_pretrained(args.teacher_dir)
  gemma = Tokenizer.from_file(args.gemma_tokenizer)
  specials = sorted(set(tok.all_special_tokens), key=len, reverse=True)
  markers = sorted({*tok.all_special_tokens, pilot.IM_START, pilot.IM_END} - set(pilot.KEEP_TOKENS))
  stops = pilot.eos_ids(args.teacher_dir, tok)
  digest = manifest_digest(meta)   # count records carry it: a record made under other settings never counts
  rec = Combined(Records(bucket, digest, chunks))
  leases = Leases(bucket, args.lease_s)
  waiting = work / "waiting"   # exists while this host waits on chunks in flight (the fleet loop reads it)
  waiting.unlink(missing_ok=True)
  llm, params, init = None, None, None
  mine_done = collections.Counter()
  gen_s, lost = 0.0, 0
  def report():   # this run's (this region's) accepted totals, read by the fleet controller
    _, acc_ = rec.totals()
    p = work / "totals.json"
    p.with_suffix(".tmp").write_text(json.dumps(dict(plain=acc_["plain"], short=acc_["short"], t=time.time())))
    p.with_suffix(".tmp").replace(p)

  while True:
    rec.refresh()
    leases.refresh()
    report()
    if full(rec.totals()[1]):
      break
    order, inflight = pick(chunks, rec, leases, target, worker, args.chunk)
    if not order:
      if not inflight:
        break   # no chunk left to take and none in flight: the pool is used up
      # the rest is covered by chunks in flight: wait for them (or for their leases to expire, then take over)
      waiting.touch()
      time.sleep(30)
      continue
    waiting.unlink(missing_ok=True)
    got = next((x for x in order[:20] if leases.take(x[0], worker, work)), None)
    if got is None:   # other hosts took those first
      time.sleep(5)
      continue
    c, s, prows = got
    done, acc = rec.refresh().totals()
    if c in done or acc[s] >= target[s]:   # finished, or the stratum filled, since the listing: the lease just expires
      continue
    prompts, todo, skipped = render_chunk(prows, tok, fmt, args.reasoning_effort, markers, args.max_tokens)
    if llm is None:
      t0 = time.time()
      if make_llm is None:
        from vllm import LLM, SamplingParams
        make_llm = lambda: (LLM(model=args.teacher_dir, tensor_parallel_size=args.tp,
                                max_model_len=pilot.MAX_MODEL_LEN, seed=pilot.SAMPLING["seed"],
                                generation_config="vllm", trust_remote_code=False, disable_log_stats=True,
                                **(pilot.ENGINE | dict(max_num_seqs=args.max_num_seqs))), SamplingParams)
      llm, SP = make_llm()
      init = time.time() - t0
      print(f"ENGINE_READY worker={worker} tp={args.tp} {init:.0f}s", flush=True)
      params = SP(n=1, temperature=pilot.SAMPLING["temperature"], top_p=pilot.SAMPLING["top_p"],
                  top_k=pilot.SAMPLING["top_k"], min_p=pilot.SAMPLING["min_p"], max_tokens=args.max_tokens,
                  stop=[pilot.ANSWER_CLOSE], include_stop_str_in_output=True, stop_token_ids=stops,
                  skip_special_tokens=False)
    t1 = time.time()
    outs = llm.generate(prompts, sampling_params=params, use_tqdm=False) if prompts else []
    t2 = time.time()
    if len(outs) != len(prompts):
      raise SystemExit(f"chunk {c}: {len(outs)} outputs for {len(prompts)} prompts")
    odd = collections.Counter(o.outputs[0].finish_reason for o in outs) - collections.Counter(stop=10**9, length=10**9)
    if odd:   # an aborted or errored request is not an answer: the chunk is not committed, so it is done again
      raise SystemExit(f"chunk {c}: unfinished requests {dict(odd)}")
    attempt = uuid.uuid4().hex[:12]
    reasons = collections.Counter(k for _, k, _ in skipped)
    raw_p, acc_p, cnt_p = (work / f"{c}-{attempt}.raw.jsonl.gz", work / f"{c}-{attempt}.accepted.jsonl",
                           work / f"{c}-{attempt}.count.json")
    accepted, gen_tokens = 0, 0
    with gzip.open(raw_p, "wt") as fr, open(acc_p, "w") as fa:
      for r, p, o in zip(todo, prompts, outs):
        if list(o.prompt_token_ids) != p["prompt_token_ids"]:
          raise SystemExit(f"chunk {c}: output order mismatch at key {r['key']}")
        q = o.outputs[0]
        gen_tokens += len(q.token_ids)
        row = dict(key=r["key"], prompt=r["prompt"], text=q.text, finish_reason=q.finish_reason,
                   stop_reason=None if q.stop_reason is None else str(q.stop_reason),
                   completion_tokens=len(q.token_ids), max_tokens=args.max_tokens)
        why, tgt, _, _ = pilot.accept(row, fmt, gemma, specials, args.cap)
        reasons[why or "accepted"] += 1
        fr.write(json.dumps(row | dict(reason=why or "accepted"), ensure_ascii=False) + "\n")
        if why is None:
          accepted += 1
          fa.write(json.dumps(dict(key=r["key"], source=r["source"], subset=r["subset"], license=r["license"],
                                   stratum=s, chunk=c, prompt=r["prompt"], target=tgt), ensure_ascii=False) + "\n")
      for r, k, w in skipped:
        fr.write(json.dumps(dict(key=r["key"], prompt=r["prompt"], text="", reason=k, detail=w),
                            ensure_ascii=False) + "\n")
    raw_rel, acc_rel = f"raw/{c}-{attempt}.jsonl.gz", f"accepted/{c}-{attempt}.jsonl"
    record = dict(chunk=c, stratum=s, attempt=attempt, accepted_file=acc_rel, raw_file=raw_rel, assigned=len(prows),
                  generated=len(prompts), accepted=accepted, reasons=dict(reasons.most_common()),
                  gen_tokens=gen_tokens, gen_seconds=round(t2 - t1, 1), tp=args.tp, accelerator=args.accelerator,
                  max_num_seqs=args.max_num_seqs, worker=worker,
                  engine_init_seconds=round(init or 0), finished=time.time(), plan_digest=digest)
    cnt_p.write_text(json.dumps(record) + "\n")
    bucket.put(raw_p, raw_rel)
    bucket.put(acc_p, acc_rel)
    won = bucket.put(cnt_p, f"counts/{c}.json", create_only=True)   # last, create-only: the chunk is done
    for p in (raw_p, acc_p, cnt_p):
      p.unlink()
    gen_s += t2 - t1
    if won:
      mine_done[s] += accepted
      rec.own.by_chunk.setdefault(c, record)
    else:
      lost += 1
    rec.own.seen.discard(f"counts/{c}.json")   # read the winning record now: it must belong to this plan
    if not won and c not in rec.refresh().by_chunk:
      raise SystemExit(f"counts/{c}.json exists but is not a record of this plan (digest {digest[:12]}): fix or remove "
                       "it by hand, or start a new RUN")
    print(f"CHUNK {c} {s} accepted={accepted}/{len(prows)} gen_s={t2 - t1:.0f} tokens={gen_tokens}"
          f"{'' if won else ' (another attempt finished it first; not counted)'}", flush=True)
  waiting.unlink(missing_ok=True)
  done, acc = rec.refresh().totals()
  report()
  # chunks still worth doing anywhere in the run (not done, stratum not full): run_complete=no with none left means
  # the pool ran out; a relaunch can't help
  left = collections.Counter(s for c, s, _ in chunks if c not in done and acc[s] < target[s])
  print(f"DISTILL worker={worker} acc={args.accelerator} seqs={args.max_num_seqs} "
        f"run_complete={'yes' if full(acc) else 'no'} mine_plain={mine_done['plain']} mine_short={mine_done['short']} "
        f"lost_races={lost} gen_chip_h={args.tp * gen_s / 3600:.2f} init_s={round(init or 0)} "
        f"chunks_done={len(done)}/{len(chunks)} total_plain={acc['plain']}/{target['plain']} "
        f"total_short={acc['short']}/{target['short']} left_plain_chunks={left['plain']} "
        f"left_short_chunks={left['short']}", flush=True)


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  r = sub.add_parser("run")
  r.add_argument("--kept", required=True, help="the stage-1 survey's kept-prompts.parquet")
  r.add_argument("--pilot-prompts", required=True, help="the stage-1 pilot-prompts.jsonl (left out)")
  r.add_argument("--dest", required=True, help="this stage-2 run's gs:// prefix")
  r.add_argument("--teacher-dir", required=True)
  r.add_argument("--gemma-tokenizer", required=True)
  r.add_argument("--prompts-dir", required=True, help="the repo's data/prompts (shared_format.py)")
  r.add_argument("--out-dir", required=True)
  r.add_argument("--worker-id", required=True, help="this host's name in leases and records (slice host + launch)")
  r.add_argument("--lease-s", type=int, default=2700, help="seconds a chunk lease holds before another host may take it")
  r.add_argument("--tp", type=int, default=4)
  r.add_argument("--accelerator", required=True, help="the slice type, v5p-N or v6e-N (4 chips per host)")
  r.add_argument("--max-num-seqs", type=int, required=True)
  r.add_argument("--reasoning-effort", default="low")
  r.add_argument("--max-tokens", type=int, default=2048)
  r.add_argument("--cap", type=int, default=2048)
  r.add_argument("--chunk", type=int, default=500)   # ~5 min on a v6e host: a short tail at the end
  # short replies at most 20% of the 40K rows (DESIGN-WARMUP.md mix caps); stem_content rows are not generated
  r.add_argument("--key-mod", type=int, default=1, help="with --key-keep: use only prompts whose key hash mod this is kept")
  r.add_argument("--key-keep", default="0", help="comma-separated residues kept (this region's part of the pool)")
  r.add_argument("--target-plain", type=int, default=32000)
  r.add_argument("--target-short", type=int, default=8000)
  a = ap.parse_args()
  if not (1 <= a.key_mod <= 16 and re.fullmatch(r"[0-9]+(,[0-9]+)*", a.key_keep)
          and all(int(x) < a.key_mod for x in a.key_keep.split(","))):
    raise SystemExit(f"bad --key-mod/--key-keep {a.key_mod} {a.key_keep!r}")
  if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", a.worker_id):
    raise SystemExit(f"bad --worker-id {a.worker_id!r}")
  if not re.fullmatch(r"v(5p-(8|16|32|64|128|256|512)|6e-(16|32|64|128|256))", a.accelerator):
    raise SystemExit(f"--accelerator {a.accelerator}: v5p-8..512 or v6e-16..256 (4 chips per host)")
  run(a)


if __name__ == "__main__":
  main()
