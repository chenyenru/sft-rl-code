"""Stage-1 source survey for the math-free warmup (DESIGN-WARMUP.md, gate 1). Runs on worker 0 of a us-east5 TPU VM:
it downloads from Hugging Face, which the controller must not do.

Route A prompt pools (general single-turn requests; the teacher writes the targets later), read in full:
  tulu3     allenai/tulu-3-sft-mixture        subset = the row's `source`
  smoltalk  HuggingFaceTB/smoltalk             subset = the file's directory ("all" skipped); rows' `category` used
Route B (reusing existing R1 traces) is not surveyed: the user chose route A, Qwen3.8-27B generating every target
(2026-11-30, "ok keep qwen3.8 generation, 40k").
Each repository is pinned at the revision dataset_info reports when the survey starts; the revision, licence (and
row-level licences where a column has them) and the files read are recorded. Layouts and columns are discovered, not
assumed: a file whose first row can't be parsed is recorded with its column names; a file that fails is recorded
with the error and the survey goes on.

Per row: the first user turn and the reply right after it. A system message (in the turns or a top-level `system` /
`system_prompt` field) drops the row, except format-only ones (Nemotron's "detailed thinking on/off", AM's standard
<think>/<answer> instruction); a Nemotron input with tool or assistant turns is dropped; Alpaca rows join
instruction + input.
  tag/category  domain.excluded_tag(subset/source), and the row's own metadata (source, category, short labels such
                as AM's "instruction_constrain") through the same rules -> dropped
  prompt        domain.classify_prompt: code / math / science -> dropped; stem_content kept and counted
  response      domain.response_reason on the reference reply -> dropped
  dup           exact normalized prompt seen in another row; the copy kept is the one whose reply hashes lowest, so
                the result (prompt text, short flag) doesn't depend on file or row order
  long          prompt over --max-prompt-tokens Gemma tokens -> dropped
  overlap       math test/dev panels (eval/devset/overlap.py: a test problem covered by the prompt; no gold answer, so
                the answer-assisted rule is off) and exact keys of the 60K SFT set, RL split and held-out problems
Code, science and IFEval/IFBench decontamination, and the overlap check on targets, are stage 2's.

`kept` is before the design's mix caps; `gate1_eligible` applies them in integers (stem_content at most 5%, short
replies at most 20% of the total; a row that is both counts against both caps). It is a prompt-side count: no
answer-assisted overlap and no target checks (stage 2). After the route-A pools it writes pilot-prompts.jsonl (500
prompts, stratified by subset and refilled from the rest, short replies at most 20%, stem_content at most 5%: the
mix gate 1 assumes) and uploads it so the teacher
host can start; if it can't reach 500 it uploads pilot-prompts.shortfall instead, and the teacher host stops. The
SURVEY line says status=partial if a route-A file failed or the pilot cohort is short.

    python3 survey_sources.py --refs refs.json.gz --tokenizer GEMMA_TOKENIZER_JSON --out OUT --dest gs://.../RUN
"""
import argparse
import collections
import gzip
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import domain  # noqa: E402
import overlap  # noqa: E402

ROUTE_A = [("tulu3", "allenai/tulu-3-sft-mixture"), ("smoltalk", "HuggingFaceTB/smoltalk")]
DATA_EXT = (".parquet", ".jsonl", ".json", ".jsonl.zst", ".jsonl.gz", ".json.gz", ".zst")
SHORT_ANSWER_SUBSETS = ("flan",)   # short-answer task collections
PILOT_N, PILOT_SEED, SHORT_SHARE, STEM_SHARE = 500, 0, 0.20, 0.05
def key(text):
  t = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "").lower()).strip()
  return hashlib.sha1(t.encode()).hexdigest()[:16]


def pct(xs):
  if not xs:
    return {}
  xs = sorted(xs)
  return {p: xs[min(len(xs) - 1, int(p / 100 * len(xs)))] for p in (50, 90, 99)} | {"max": xs[-1], "n": len(xs)}


def repo_info(repo):
  from huggingface_hub import HfApi
  info = HfApi().dataset_info(repo, files_metadata=True)
  files = {s.rfilename: s.size for s in info.siblings}
  card = info.card_data.to_dict() if info.card_data else {}
  return dict(sha=info.sha, license=card.get("license"), gated=getattr(info, "gated", None), files=files)


def fetch(repo, rev, name, work):
  from huggingface_hub import hf_hub_download
  for attempt in range(5):
    try:
      return Path(hf_hub_download(repo, name, repo_type="dataset", revision=rev, cache_dir=str(work / "hf")))
    except Exception as e:  # pylint: disable=broad-except
      if attempt == 4:
        raise
      print(f"retry {name}: {str(e)[:200]}", file=sys.stderr, flush=True)
      time.sleep(30 * (attempt + 1))


def drop_file(path):
  for p in (path, path.resolve()):
    try:
      os.remove(p)
    except OSError:
      pass


ROW_KEYS = ("messages", "conversations", "instruction", "input", "prompt", "question")


def _row_like(obj):
  """A row by its keys, whether or not it normalizes (a tool conversation is still one row, not a list of turns)."""
  return isinstance(obj, dict) and any(k in obj for k in ROW_KEYS)


def _unwrap(obj):
  """The rows in one parsed JSON value: an array, an object holding exactly one list of row objects, or the object
  itself (a standalone row such as {"messages": [...]} is kept whole)."""
  if isinstance(obj, list):
    return obj
  if isinstance(obj, dict) and not _row_like(obj):
    lists = [v for v in obj.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
    if len(lists) == 1:
      return lists[0]
  return [obj]


def rows_of(path):
  """(row, fraction of the file read so far) for a parquet / (compressed) JSON-lines / JSON file. A row that isn't a
  JSON object comes back as None (counted as a bad row by the caller). JSON lines are streamed, also under a .json
  name; a file whose first line isn't a complete JSON object is parsed whole (a pretty-printed JSON document)."""
  name = path.name
  if name.endswith(".parquet"):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    total, n = max(f.metadata.num_rows, 1), 0
    for i in range(f.num_row_groups):
      for r in f.read_row_group(i).to_pylist():
        n += 1
        yield (r if isinstance(r, dict) else None), n / total
    return
  size = max(path.stat().st_size, 1)
  with open(path, "rb") as fh:
    if name.endswith(".zst"):
      import zstandard
      raw = zstandard.ZstdDecompressor().stream_reader(fh)
    elif name.endswith(".gz"):
      raw = gzip.GzipFile(fileobj=fh)
    else:
      raw = fh
    text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")   # bad bytes are one odd row, not a dead shard
    first = ""
    for first in text:
      if first.strip():
        break
    jsonl_name = ".jsonl" in name
    try:
      head, lines_mode = (json.loads(first), True) if first.strip() else (None, False)
    except (ValueError, RecursionError):
      head, lines_mode = None, jsonl_name   # a .jsonl file stays JSON lines; a bad first record is one bad row
    if isinstance(head, list) and not jsonl_name:   # a one-line array under a .json name: a document
      lines_mode = False
    if not lines_mode:   # the first line isn't a whole JSON value: one (pretty-printed) JSON document
      whole = first + text.read()
      if not whole.strip():
        return
      try:
        items = _unwrap(json.loads(whole))
      except (ValueError, RecursionError):   # not one document either: JSON lines whose first record is broken
        items = None
      if items is not None:
        for i, r in enumerate(items):
          yield (r if isinstance(r, dict) else None), (i + 1) / max(len(items), 1)
        return
      lines = whole.splitlines()
      for i, line in enumerate(lines):
        if line.strip():
          try:
            v = json.loads(line)
          except (ValueError, RecursionError):
            v = None
          for r in (_unwrap(v) if isinstance(v, dict) else [None]):   # the per-line rule of the JSON-lines path
            yield (r if isinstance(r, dict) else None), (i + 1) / len(lines)
      return
    # JSON lines (any first value, even a malformed record such as null, keeps the file in this mode); a one-line
    # document ({"data": [...]} or [...]) unwraps, a row stays whole
    def line_rows(v):   # the same rule for every line: a row, a one-line {"data": [rows]} wrapper, or one bad row
      return _unwrap(v) if isinstance(v, dict) else [None]
    for r in line_rows(head):   # the first line, already parsed (None if it didn't parse: one bad row)
      yield (r if isinstance(r, dict) else None), min(fh.tell() / size, 1.0)
    for line in text:
      if not line.strip():
        continue
      try:
        v = json.loads(line)
      except (ValueError, RecursionError):
        v = None
      for r in line_rows(v):
        yield (r if isinstance(r, dict) else None), min(fh.tell() / size, 1.0)


CONTROL_MARKER = re.compile(r"<\|[\w\"]{1,30}\|?>|<[\w\"]{1,30}\|>|</?(think|answer)>|<(bos|eos|pad|unk|mask)>")
NONTEXT = object()   # a turn with image, audio or other non-text parts: the request depends on what was dropped
TOOL_ROLES = ("tool", "function", "ipython", "tool_call", "tool_response", "observation")


def _content(m):
  c = m.get("content", m.get("value", ""))
  if isinstance(c, list):   # [{"type": "text", "text": ...}]
    if any(not isinstance(x, dict) or x.get("type", "text") != "text" for x in c):
      return NONTEXT
    c = "".join(x["text"] if isinstance(x.get("text"), str) else "" for x in c)
  if c is None:
    return ""
  return c if isinstance(c, str) else NONTEXT   # a structured content object: something the text alone doesn't carry


def _tool_turn(m):
  return _role(m) in TOOL_ROLES or bool(m.get("tool_calls") or m.get("function_call"))


def _role(m):
  r = str(m.get("role") or m.get("from") or "").lower()
  return {"human": "user", "gpt": "assistant", "model": "assistant"}.get(r, r)


def split_think(text):
  """(reasoning, answer) from '<think>R</think> A' (A may be wrapped in <answer>...</answer>); (None, text) if no think."""
  m = re.match(r"\s*<think>(.*?)</think>(.*)\Z", text or "", re.S)
  if not m:
    return None, text or ""
  ans = m.group(2).strip()
  a = re.match(r"<answer>(.*)</answer>\s*\Z", ans, re.S)
  return m.group(1).strip(), (a.group(1).strip() if a else ans)


GENERIC_SYSTEM = re.compile(r"you are a helpful( and harmless)? (ai )?assistant[.!]?", re.I)
NEMOTRON_SYSTEM = re.compile(r"detailed thinking (on|off)[.]?", re.I)
# AM's standard format prompt: the generic opening, then only an instruction about <think>/<answer> tags
# AM's standard format prompt, exactly (whitespace and case aside): nothing may be added to it
FORMAT_SYSTEM = re.compile(re.escape(
    "you are a helpful assistant. to answer the user's question, you first think about the reasoning process and then "
    "provide the user with the answer. the reasoning process and answer are enclosed within <think> </think> and "
    "<answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here "
    "</answer>.").replace("\\ ", " "), re.I)


def _system(text):
  """A system prompt the request may depend on. Format-only and generic ones are not: exactly Nemotron's "detailed
  thinking on/off", a bare "You are a helpful assistant.", or AM's standard <think>/<answer> instruction. Anything
  else (a persona, a task) counts, even if it also mentions the format."""
  if text is None or text == "" or text == [] or text == {}:
    return False
  if not isinstance(text, str):   # NONTEXT parts, or a structured system field: something the request may need
    return True
  if not text.strip():
    return False
  t = " ".join(text.split())
  return not (NEMOTRON_SYSTEM.fullmatch(t) or GENERIC_SYSTEM.fullmatch(t) or FORMAT_SYSTEM.fullmatch(t))


def normalize(row):
  """(prompt, reply, reasoning, info), "system_prompt", or None (unparsed or empty). info: multiturn, source,
  category, license, reasoning_flag."""
  if not isinstance(row, dict):
    return None
  info = {"source": row.get("source") if isinstance(row.get("source"), str) else None,
          "category": row.get("category"), "license": row.get("license"),
          "labels": [row[k] for k in ("task", "type", "subset", "domain") if isinstance(row.get(k), str)]}
  top_info = row.get("info") if isinstance(row.get("info"), dict) else {}   # row-level metadata, as in AM
  info["source"] = info["source"] or (top_info.get("source") if isinstance(top_info.get("source"), str) else None)
  info["category"] = info["category"] or top_info.get("category")
  info["labels"] += [v for v in top_info.values() if isinstance(v, str) and len(v) <= 80]
  if _system(row.get("system")) or _system(row.get("system_prompt")):
    return "system_prompt"
  if any(row.get(k) for k in ("tools", "functions", "tool_definitions")):   # the exchange may refer to the schema
    return None
  msgs = row.get("messages") or row.get("conversations")
  if isinstance(msgs, str):
    try:
      msgs = json.loads(msgs)
    except (ValueError, RecursionError):
      msgs = None
  reasoning = None
  if isinstance(msgs, list) and msgs:
    msgs = [m for m in msgs if isinstance(m, dict)]
    roles = [_role(m) for m in msgs]
    if any(r == "system" and _system(_content(m)) for m, r in zip(msgs, roles)):
      return "system_prompt"
    if any(_tool_turn(m) for m in msgs):   # tool data: the request or reply depends on tool turns
      return None
    turns = [(r, m) for r, m in zip(roles, msgs) if r != "system"]
    if len(turns) < 2 or turns[0][0] != "user" or turns[1][0] != "assistant":
      return None
    prompt, reply = _content(turns[0][1]), _content(turns[1][1])
    info["multiturn"] = len(turns) > 2
    u_info = turns[0][1].get("info") if isinstance(turns[0][1].get("info"), dict) else {}
    a_info = turns[1][1].get("info") if isinstance(turns[1][1].get("info"), dict) else {}
    info["source"] = info["source"] or u_info.get("source") or a_info.get("source")
    info["category"] = info["category"] or u_info.get("category") or a_info.get("category")
    # every short string label in the turn metadata (AM keeps e.g. "instruction_constrain" there), for the tag rules
    info["labels"] += [v for d in (u_info, a_info) for k, v in d.items()
                       if isinstance(v, str) and len(v) <= 80 and k not in ("think_content", "answer_content")]
    info["labels"] += [t[1].get(k) for t in turns[:2] for k in ("category", "source", "task", "domain", "type", "subset")
                       if isinstance(t[1].get(k), str)]   # labels set on the turn itself, outside "info"
    if (isinstance(reply, str) and isinstance(a_info.get("think_content"), str)
        and isinstance(a_info.get("answer_content"), str)):   # never over a non-text reply
      reasoning, reply = a_info["think_content"], a_info["answer_content"]
  elif "input" in row and "output" in row and not isinstance(row.get("instruction"), str):   # Llama-Nemotron
    inp = row["input"]
    if isinstance(inp, list):
      inp = [m for m in inp if isinstance(m, dict)]
      if any(_role(m) == "system" and _system(_content(m)) for m in inp):
        return "system_prompt"
      users = [_content(m) for m in inp if _role(m) == "user"]
      if len(users) != 1 or any(_role(m) not in ("user", "system") or _tool_turn(m) for m in inp):   # tool or
        return None                                                                   # assistant turns: depended on
      prompt = users[0]
    else:
      prompt = inp if isinstance(inp, str) else ""
    reply = row["output"] if isinstance(row["output"], str) else ""
    info["reasoning_flag"] = row.get("reasoning")
  elif isinstance(row.get("instruction"), str) and isinstance(row.get("output"), str):   # Alpaca
    extra = row.get("input") if isinstance(row.get("input"), str) else ""
    prompt = row["instruction"] + ("\n\n" + extra if extra.strip() else "")
    reply = row["output"]
  else:
    for p, r in (("prompt", "response"), ("question", "answer")):
      if isinstance(row.get(p), str) and isinstance(row.get(r), str):
        prompt, reply = row[p], row[r]
        break
    else:
      return None
  if not isinstance(prompt, str) or not isinstance(reply, str):   # NONTEXT: an image or other part was in the turn
    return None
  if reasoning is None:
    reasoning, reply = split_think(reply)
  if not prompt.strip() or not reply.strip():
    return None
  return prompt, reply, reasoning, info


def meta_tag(info):
  """An exclusion from the row's own metadata: its source, category, or any short label (domain tag rules)."""
  return (domain.excluded_tag(str(info.get("source") or "")) or domain.excluded_category(info.get("category"))
          or next((t for t in map(domain.excluded_category, info.get("labels") or []) if t), None))


class Overlap:
  def __init__(self, refs):
    self.match = {n: overlap.Matcher([r["problem"] for r in refs[n]], [r["answer"] for r in refs[n]])
                  for n in ("tests", "dev")}
    self.keys = set(refs["s60k"]) | set(refs["s26k"]) | set(refs["rl"]) | set(refs["heldout"])

  def flag(self, k, prompt):
    if k in self.keys:
      return "math_set_exact"
    for n, m in self.match.items():
      if any(overlap.flagged(*h[1:]) for h in m.scan(prompt, "")):
        return f"math_{n}"
    return None


def eligible(plain, stem, short, both):
  """The most rows usable under the mix caps (integers): every plain row, plus stem_content-only, short-only and
  stem-and-short rows such that stem rows (both included) are at most 5% and short rows (both included) at most 20%
  of the total. A row that is both counts against both caps, so it is used only after the single-cap rows."""
  return eligible_mix(plain, stem, short, both)[0]


def eligible_mix(plain, stem, short, both):
  """(total, stem-only, short-only, both) of eligible()'s solution: the mix gate 1 counts."""
  for total in range(plain + stem + short + both, plain - 1, -1):
    cs, ch = total * 5 // 100, total * 20 // 100
    xs, xh = min(stem, cs), min(short, ch)
    xb = min(both, cs - xs, ch - xh)
    if xs + xh + xb >= total - plain:
      need = total - plain   # use exactly what the total needs, single-cap rows first
      xs = min(xs, need)
      xh = min(xh, need - xs)
      return total, xs, xh, need - xs - xh
  return plain, 0, 0, 0


class Survey:
  def __init__(self, args):
    self.args, self.work = args, Path(args.out) / "work"
    self.work.mkdir(parents=True, exist_ok=True)
    from tokenizers import Tokenizer
    self.tok = Tokenizer.from_file(args.tokenizer)
    self.ov = Overlap(json.load(gzip.open(args.refs, "rt")))
    self.kept = []   # every candidate until finish_a dedups them
    self.report = {"started": time.time(), "sources": {}}

  def ntok(self, texts):
    return [len(e.ids) for e in self.tok.encode_batch(texts, add_special_tokens=False)]

  def route_a(self, name, repo):
    meta = repo_info(repo)
    files = sorted(f for f in meta["files"] if f.endswith(DATA_EXT) and not f.startswith("."))
    if name == "smoltalk":   # per-subset directories; skip the concatenated "all" config
      files = [f for f in files if "/" in f and "all" not in f.split("/")[:-1]]
    rep = dict(repo=repo, sha=meta["sha"], license=meta["license"], gated=meta["gated"], files=len(files),
               bytes=sum(meta["files"][f] or 0 for f in files), subsets={}, unparsed=[], file_errors=[])
    if not files:
      rep["file_errors"].append(dict(file=None, rows_read=0, error="no data files selected"))
    for f in files:
      n, bad, columns, path = 0, 0, collections.Counter(), None
      try:
        path = fetch(repo, meta["sha"], f, self.work)
        for row, _frac in rows_of(path):
          n += 1
          sub = (row or {}).get("source") if name == "tulu3" else (f.split("/")[-2] if "/" in f else name)
          self.row_a(rep, name, str(sub or name), row)
          try:
            unparsed = normalize(row) is None
          except Exception:  # pylint: disable=broad-except
            unparsed = True
          if unparsed:
            bad += 1
            columns.update(sorted(row or {})[:20])
        # a file is unparsed if most of its rows are (counted over the whole file, so row order doesn't matter)
        if n == 0 or bad * 2 > n:
          rep["unparsed"].append(dict(file=f, rows=n, unparsed_rows=bad, columns=[c for c, _ in columns.most_common(20)]))
      except Exception as e:  # pylint: disable=broad-except
        rep["file_errors"].append(dict(file=f, rows_read=n, error=f"{type(e).__name__}: {str(e)[:200]}"))
      finally:
        if path is not None:
          drop_file(path)
      print(f"{name}: {f} {n} rows; kept so far {len(self.kept)}", file=sys.stderr, flush=True)
    self.report["sources"][name] = rep

  def row_a(self, rep, name, sub, row):
    s = rep["subsets"].setdefault(sub, collections.Counter())
    s["rows"] += 1
    tag = domain.excluded_tag(sub)
    if tag:
      s[f"drop_tag_{tag}"] += 1
      return
    try:
      norm = normalize(row)
    except Exception:  # pylint: disable=broad-except
      norm = None
    if norm is None or norm == "system_prompt":
      s["drop_" + ("system_prompt" if norm else "unparsed_or_empty")] += 1
      return
    prompt, reply, _reasoning, info = norm
    try:   # a lone surrogate ("\ud800") parses as JSON but can't be encoded, hashed or tokenized
      (prompt + reply + sub + str(info.get("license") or "")).encode("utf-8")
    except UnicodeEncodeError:
      s["drop_unparsed_or_empty"] += 1
      return
    cat = meta_tag(info)
    if cat:
      s[f"drop_category_{cat}"] += 1
      return
    if CONTROL_MARKER.search(prompt):   # chat-template control text would collide with the teacher's or Gemma's tokens
      s["drop_control_markers"] += 1
      return
    label = domain.classify_prompt(prompt)
    if label in ("code", "math", "science"):
      s[f"drop_prompt_{label}"] += 1
      return
    why = domain.response_reason(reply)
    if why:
      s[f"drop_response_{why}"] += 1
      return
    self.kept.append(dict(key=key(prompt), source=name, subset=sub, prompt=prompt, stem_content=label == "stem_content",
                          short=any(x in sub.lower() for x in SHORT_ANSWER_SUBSETS) or len(reply) < 200,
                          multiturn=bool(info.get("multiturn")),
                          license=str(info["license"]) if info.get("license") else None,
                          reply_sha1=hashlib.sha1(reply.encode()).hexdigest()))

  def finish_a(self):
    """Gemma token lengths and the long-prompt cut, then dedup: among rows with the same normalized prompt that fit,
    the fewest tokens win, then the lowest hash of the whole row. Rows end sorted by key. None of it depends on file or
    row order."""
    lengths = []
    for i in range(0, len(self.kept), 4096):
      lengths += self.ntok([r["prompt"] for r in self.kept[i:i + 4096]])
    best = {}
    for r, n in zip(self.kept, lengths):
      if n > self.args.max_prompt_tokens:
        self.report["sources"][r["source"]]["subsets"][r["subset"]]["drop_long"] += 1
        continue
      r = r | {"prompt_tokens": n}
      rank = (n, hashlib.sha1(json.dumps(r, sort_keys=True).encode()).hexdigest())
      if r["key"] not in best or rank < best[r["key"]][0]:
        best[r["key"]] = (rank, r)
    self.report["duplicate_rows"] = sum(n <= self.args.max_prompt_tokens for n in lengths) - len(best)
    self.kept = [r for _, (_, r) in sorted(best.items())]

  def overlap_all(self):
    """The overlap check on every kept prompt (after the pilot sample is out), then the counts."""
    out = []
    for r in self.kept:
      s = self.report["sources"][r["source"]]["subsets"][r["subset"]]
      flag = self.ov.flag(r["key"], r["prompt"])
      if flag:
        s[f"drop_overlap_{flag}"] += 1
        continue
      s["kept"] += 1
      out.append(r)
    self.kept = out
    for r in out:   # per-subset counts from the final rows, so they don't depend on row order either
      s = self.report["sources"][r["source"]]["subsets"][r["subset"]]
      s["stem_content"] += r["stem_content"]
      s["multiturn_first_turn"] += r["multiturn"]
    for name in self.report["sources"]:
      mine = [r for r in out if r["source"] == name]
      self.report["sources"][name]["kept"] = len(mine)
      self.report["sources"][name]["prompt_tokens"] = pct([r["prompt_tokens"] for r in mine])
    stem = sum(r["stem_content"] for r in out)
    short = sum(r["short"] for r in out)
    both = sum(r["stem_content"] and r["short"] for r in out)
    self.report.update(kept_total=len(out), kept_stem_content=stem, kept_short=short, kept_stem_and_short=both,
                       kept_multiturn_first_turn=sum(r["multiturn"] for r in out),
                       kept_licenses=dict(collections.Counter(str(r.get("license") or "missing") for r in out)),
                       gate1_eligible=eligible(len(out) - stem - short + both, stem - both, short - both, both),
                       # gate 1's yield: plain x plain acceptance + min(short x short acceptance, plain accepted / 4),
                       # the short cap applied to accepted rows; stem_content rows counted as none (a lower bound)
                       gate1_plain=len(out) - stem - short + both, gate1_short_only=short - both,
                       pilot_pool=getattr(self, "pool_counts", None),
                       gate1_note="prompt-side checks only: no answer-assisted overlap (no gold answers) and no "
                                  "target checks; those are stage 2's")

  def pilot_sample(self):
    """500 prompts from the overlap-clean pool, in the mix gate 1 counts (stem_content at most 5%, short replies at most
    20%): per-stratum quotas drawn uniformly, then refilled from the rest. Also writes pilot-pool.json, the clean pool's
    plain and short-only counts (= the survey's gate1_plain and gate1_short_only), which pilot.py score needs."""
    rng = random.Random(PILOT_SEED)
    pool = [r for r in self.kept if not self.ov.flag(r["key"], r["prompt"])]   # before quotas, so the mix is the
    short_cap, stem_cap = int(PILOT_N * SHORT_SHARE), int(PILOT_N * STEM_SHARE)
    picked, used, n_short, n_stem = [], set(), 0, 0

    def take(r):
      nonlocal n_short, n_stem
      if r["key"] in used or (r["short"] and n_short >= short_cap) or (r["stem_content"] and n_stem >= stem_cap):
        return False
      used.add(r["key"])
      n_short += r["short"]
      n_stem += r["stem_content"]
      picked.append(r)
      return True

    # The pilot mirrors the mix gate 1 counts (eligible_mix): its acceptance rate is applied to that pool. Quotas per
    # stratum (plain, stem-only, short-only, both), each a uniform random draw (unbiased for the pool's acceptance,
    # whatever the subsets accept); then the rest refills in the
    # order that reaches 500 whenever eligible() says it is reachable: plain, stem-only, short-only, both.
    stratum = lambda r: ("both" if r["short"] and r["stem_content"] else "short" if r["short"]
                         else "stem" if r["stem_content"] else "plain")
    counts = collections.Counter(stratum(r) for r in pool)
    e, xs, xh, xb = eligible_mix(counts["plain"], counts["stem"], counts["short"], counts["both"])
    quota = {k: round(PILOT_N * x / max(e, 1)) for k, x in (("stem", xs), ("short", xh), ("both", xb))}
    quota["plain"] = PILOT_N - sum(quota.values())
    got = collections.Counter()
    rest = [r for r in pool if r["key"] not in used]
    rng.shuffle(rest)
    rest.sort(key=lambda r: ("plain", "stem", "short", "both").index(stratum(r)))   # stable: keeps the shuffle
    for r in rest:   # fill each stratum to its quota first
      if got[stratum(r)] < quota[stratum(r)] and len(picked) < PILOT_N and take(r):
        got[stratum(r)] += 1
    for r in rest:   # then refill anything still missing (overlap-flagged rows, rounding)
      if len(picked) >= PILOT_N:
        break
      take(r)
    rng.shuffle(picked)
    self.pool_counts = dict(gate1_plain=counts["plain"], gate1_short_only=counts["short"], stem_only=counts["stem"],
                            stem_and_short=counts["both"])
    (Path(self.args.out) / "pilot-pool.json").write_text(json.dumps(self.pool_counts))
    path = Path(self.args.out) / "pilot-prompts.jsonl"
    with open(path, "w") as f:
      for i, r in enumerate(picked):
        f.write(json.dumps(dict(idx=i, key=r["key"], source=r["source"], subset=r["subset"], prompt=r["prompt"],
                                prompt_tokens=r["prompt_tokens"], short=r["short"],
                                stem_content=r["stem_content"]), ensure_ascii=False) + "\n")
    self.report["pilot"] = dict(n=len(picked), shortfall=PILOT_N - len(picked), short=n_short, stem_content=n_stem,
                                quota=quota, by_stratum=dict(collections.Counter(stratum(r) for r in picked)),
                                by_subset=collections.Counter(f'{r["source"]}/{r["subset"]}' for r in picked))
    return path

def upload(paths, dest):
  r = subprocess.run(["gcloud", "storage", "cp", *map(str, paths), dest + "/"], capture_output=True, text=True,
                     timeout=900)
  if r.returncode:
    raise RuntimeError(f"upload failed: {r.stderr[-300:]}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--refs", required=True)
  ap.add_argument("--tokenizer", required=True, help="Gemma tokenizer.json (google/gemma-4-E4B @ the base revision)")
  ap.add_argument("--out", required=True)
  ap.add_argument("--dest", required=True, help="this run's gs:// prefix")
  ap.add_argument("--max-prompt-tokens", type=int, default=2048)
  args = ap.parse_args()
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  sv = Survey(args)
  for name, repo in ROUTE_A:
    sv.route_a(name, repo)
  sv.finish_a()
  pilot = sv.pilot_sample()
  if sv.report["pilot"]["shortfall"]:   # a short cohort is no pilot: tell the teacher host to stop instead
    note = out / "pilot-prompts.shortfall"
    note.write_text(f"{sv.report['pilot']['n']} of {PILOT_N} pilot prompts\n")
    upload([note], args.dest)
  else:
    upload([out / "pilot-pool.json"], args.dest)   # first: once the prompts exist, the counts do too
    upload([pilot], args.dest)
  print(f"PILOT_PROMPTS {sv.report['pilot']['n']} of {PILOT_N}"
        f"{' (shortfall: not uploaded)' if sv.report['pilot']['shortfall'] else ' uploaded'}", file=sys.stderr,
        flush=True)
  sv.overlap_all()
  import pyarrow as pa
  import pyarrow.parquet as pq
  pq.write_table(pa.Table.from_pylist([{k: v for k, v in r.items() if k != "rank"} for r in sv.kept]),
                 out / "kept-prompts.parquet")
  rng = random.Random(1)
  with open(out / "samples.txt", "w") as f:   # for reading on the VM
    for r in rng.sample(sv.kept, min(60, len(sv.kept))):
      f.write(f'--- {r["source"]}/{r["subset"]} stem={r["stem_content"]} short={r["short"]}\n{r["prompt"][:600]}\n')
  sv.report["finished"] = time.time()
  (out / "survey.json").write_text(json.dumps(sv.report, indent=1))
  upload([out / "survey.json", out / "kept-prompts.parquet", out / "samples.txt"], args.dest)
  a = {n: r["kept"] for n, r in sv.report["sources"].items()}
  a_errs = sum(len(r.get("file_errors", [])) + len(r.get("unparsed", [])) for r in sv.report["sources"].values())
  # partial: a route-A file failed or had an unparsed layout (the pools and the gate-1 count are short), or the pilot
  # cohort is short
  status = "partial" if a_errs or sv.report["pilot"]["shortfall"] else "complete"
  print(f"SURVEY status={status} kept={sv.report['kept_total']} {a} gate1_eligible={sv.report['gate1_eligible']} "
        f"stem={sv.report['kept_stem_content']} short={sv.report['kept_short']} "
        f"pilot={sv.report['pilot']['n']}/{PILOT_N} file_errors_or_unparsed={a_errs} "
        f"minutes={(sv.report['finished'] - sv.report['started']) / 60:.0f}", flush=True)


if __name__ == "__main__":
  main()
