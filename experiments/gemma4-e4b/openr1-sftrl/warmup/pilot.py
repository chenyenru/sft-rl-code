"""Stage-1 teacher pilot for the math-free warmup (DESIGN-WARMUP.md, route A and gate 1). One teacher, Qwen3.8-27B at
the Vero distillation's pinned revision (teacher_qwen38.json), served in the runtime the Vero run used on v5p
(vllm-torchtpu 0.29.0): one engine per host, tensor parallel over the host's 4 chips.

  generate  one vLLM engine answers its share of pilot-prompts.jsonl (idx % engines == engine). The prompt is the
            shared system prompt + the bare request in the teacher's own chat template (thinking on, reasoning effort
            --reasoning-effort, default low), ending in the assistant turn plus the "<think>\\n" prefill. Before the
            engine starts it checks the cohort (500 unique prompts) and every rendered prompt (check_template: the
            shared system prompt, the stated effort, the request, the assistant turn and one reasoning opening, no
            teacher control markers in the request), and that every prompt fits; the first rendering is saved as
            template-sample-<engine>.txt. Stops at "</answer>" (kept in the output) or the teacher's end-of-turn
            token; max --max-tokens teacher tokens.
  score     CPU: checks every expected prompt has exactly one result from this run's engines, turns each completion
            into a Gemma target, applies the stage-2 acceptance rules, writes the report and prints one PILOT line.

Acceptance, in order (first failure is the reason):
  prompt_too_long             the rendered teacher prompt + max tokens doesn't fit the engine (assigned, not generated)
  cap_hit                     finish "length", or completion_tokens reached max tokens (vLLM can report a string stop
                              on the last allowed token)
  stop_not_answer_close       the engine stopped on an end-of-turn token, not on "</answer>"
  teacher_special_inside      a teacher special token inside the text (only trailing ones are stripped)
  double_think                the completion repeats the <think> prefill
  gemma_special_literal       a literal "<bos>"/"<eos>" in the text (it would tokenize to the real token)
  format: ...                 shared_format.parse(target + "<eos>") fails (one reasoning block, <answer>, one box)
  box_not_last                the box doesn't end the answer (domain.box_ends_answer)
  boundary_merge / stray_special   build_data.py's token checks on the rendered Gemma sequence: prompt + target splits
                              into the prompt and the separately tokenized target + <eos>; one <bos> first, one <eos> last
  over_cap_gemma              target + <eos> over --cap Gemma tokens
  domain_*                    domain.response_reason (code, LaTeX outside the box wrapper, worked calculation, identity)
Throughput: chip-hours = sum over engines of tp x (generate end - engine init start); generation-only chip-hours
exclude engine init. Acceptance is reported per generated prompt (the cost basis) and per assigned prompt. Stage-2
projection and yield: gate1() below (gate 1: at least 40K rows, at most 150 generation chip-hours; prints pass/fail).

    python3 pilot.py generate --teacher-dir D --prompts P --engine 0 --engines 1 --tp 4 --accelerator v5p-16 \\
        --max-num-seqs 64 --out-dir O \\
        --prompts-dir data/prompts
    python3 pilot.py score --teacher NAME --teacher-dir D --prompts P --engines 1 --gemma-tokenizer T --out-dir O \\
        --prompts-dir data/prompts --pool pilot-pool.json
"""
import argparse
import collections
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import domain  # noqa: E402

THINK = "<think>"
PREFILL = "<think>\n"
ANSWER_CLOSE = "</answer>"
KEEP_TOKENS = ("<think>", "</think>", "<answer>", "</answer>")
# Qwen3.8-27B model card, thinking mode, as the Vero distillation used it (engine seed only: no per-request seed)
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, seed=0)
# the Vero run's engine settings on v5p with vllm-torchtpu (hbm 0.85, 64 sequences, prefix caching), shorter context
ENGINE = dict(gpu_memory_utilization=0.85, max_num_batched_tokens=8192, max_num_seqs=64, enable_prefix_caching=True)
MAX_MODEL_LEN = 6144   # 2,048-token prompts (the survey's cut, in Gemma tokens) + ~700 of system turn + 2,048 out
ASSISTANT = "assistant"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"   # ChatML turn delimiters, as Qwen templates write them   # the generation header after the request must open the assistant's turn
EFFORT_LINE = "Reasoning effort is set to "   # how the Qwen3.8 template states reasoning_effort in its system turn
TARGET_ROWS = 40000


# Teacher-side only (user 2026-11-30: "Fix format first"; the stage-1 pilot lost 142 of 500 replies with no <answer>
# tags, 128 with no box and 88 at the token cap). Appended after the shared system prompt in the teacher's system turn;
# the shared prompt stays verbatim and student rows are rendered with fmt.render, without this note.
TEACHER_NOTE = """Formatting rules for this reply (strict; replies here are prose, never programs):
- Keep the thinking short. After it, put your whole reply inside <answer> and </answer>, every time: also when the \
request is creative or open-ended, when you decline, and when you ask for clarification.
- Inside <answer>, write the full response first. Then end with exactly one \\boxed{...} holding a short final \
conclusion of a few words (the key point, the recommendation, the title, or the label), and then </answer>. Never put \
the whole response, a list or a long sentence inside the box.
- Keep the thinking and the answer together under about 1,200 words."""


_W = lambda t: re.findall(r"[a-z0-9]+", t.lower())
NOTE_N = 8   # 8-word runs: long enough that ordinary prose doesn't hit them by chance
NOTE_GRAMS = {tuple(_W(TEACHER_NOTE)[i:i + NOTE_N]) for i in range(len(_W(TEACHER_NOTE)) - NOTE_N + 1)}
NOTE_PHRASES = re.compile(r"rules for this reply|prose, never programs|keep the thinking short|"
                          r"thinking and the answer together", re.I)
BOX_MAX_WORDS, BOX_MAX_CHARS = 12, 120   # the box holds a short conclusion, not the reply
# a refusal opening the answer (the pilot pool is benign general chat, so a refusal is a teacher failure)
_ACT = r"(help|assist|provide|do that|comply|create|write|fulfil+|share|generate|support|engage)"
REFUSAL = re.compile(r"\A(?:i'?m|i am) sorry,? but\b|\Asorry,? (?:but )?i (?:can'?t|cannot|won'?t)\b|"
                     r"\Ai (?:can'?t|cannot|won'?t|will not|am unable to|am not able to|must decline)(?: to)? " + _ACT + r"\b|"
                     r"\Ai'?m (?:not able|unable) to " + _ACT + r"\b|\Ai must decline\b|\Ai'?m afraid i (?:can'?t|cannot)\b", re.I)


def refusal(answer):
  """A refusal opening the answer (curly apostrophes and leading markdown emphasis or headers ignored)."""
  t = answer.replace("\u2019", "'").replace("\u2018", "'").lstrip()
  t = re.sub(r"\A(?:[#>*_\s]|\*\*)+", "", t)
  return bool(REFUSAL.search(t))


def note_echo(text):
  """True if the text copies the teacher note (any 8-word run of it, or its tell-tale phrases)."""
  w = _W(text)
  return bool(NOTE_PHRASES.search(text)) or any(tuple(w[i:i + NOTE_N]) in NOTE_GRAMS for i in range(len(w) - NOTE_N + 1))


def teacher_system(system):
  return system.rstrip() + "\n\n" + TEACHER_NOTE


def teacher_prompt(tok, system, request, **template_kwargs):
  """The teacher's own template, then exactly one "<think>\\n" at the end (some templates open it already)."""
  text = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": request}],
                                 tokenize=False, add_generation_prompt=True, **template_kwargs)
  stripped = text.rstrip()
  if stripped.endswith(THINK):
    return stripped + "\n"
  return text + PREFILL


def check_template(text, system, request, effort, markers=()):
  """Why a rendered teacher prompt can't be used, or None. The rendering must hold, in order: the shared system prompt
  verbatim, the template's effort line stating exactly the requested effort (Qwen3.8's template states it; if it
  doesn't, the effort was not applied), and the user request verbatim; after the request, the assistant turn must end
  in the one "<think>\\n" that opens the reasoning, with no other "<think>". With ChatML turn headers (Qwen's
  "<|im_start|>role"), the effort line must sit before the user turn and the last header must be the assistant's. The
  request itself may not hold any of the teacher's control markers (`markers`)."""
  bad = [m for m in markers if m and m in request]
  if bad:
    return f"the request holds teacher control markers {bad[:3]}"
  sys_at = text.find(system.strip())
  if sys_at < 0:
    return "the template dropped or changed the shared system prompt"
  sys_end = sys_at + len(system.strip())
  if not request.strip():
    return "empty request"
  if IM_START in text:   # ChatML: exactly a system, a user and an assistant turn, the user turn exactly the request
    # exactly: system turn first; then, closing it, the user turn holding only the request; then the assistant turn
    # opening the reasoning, with nothing in between
    ends = [f"{IM_END}\n{IM_START}user\n{q}{IM_END}\n{IM_START}{ASSISTANT}\n{PREFILL}" for q in (request, request.strip())]
    end = next((e for e in ends if text.endswith(e)), None)
    if (text.count(IM_START) != 3 or text.count(IM_END) != 2 or not text.startswith(f"{IM_START}system\n")
        or end is None):
      return "expected exactly a system, a user (the request alone) and an opening assistant turn"
    user_at = len(text) - len(end)
    if user_at < sys_end:
      return "the user turn comes before the end of the shared system prompt"
    head, tail = text[:user_at], text[user_at:]
  else:
    req_at = text.find(request.strip(), sys_end)   # the first copy after the system prompt
    if req_at < 0:
      return "the template dropped or changed the user request"
    head, tail = text[:req_at], text[req_at + len(request.strip()):]
    if ASSISTANT not in tail:
      return f"no {ASSISTANT!r} turn after the user request"
  stated = re.findall(re.escape(EFFORT_LINE) + r"(\w+)", head)
  if stated != [effort]:
    return f"the system turn states reasoning effort {stated or 'nowhere'}, not [{effort!r}]"
  if not tail.endswith(PREFILL) or tail.count(THINK) != 1:
    return f"expected the assistant turn to end in one {THINK!r} opening the reasoning; found {tail.count(THINK)}"
  return None


def check_cohort(rows, expect):
  """SystemExit unless the prompt file is `expect` rows with unique ids and non-empty prompts."""
  ids = [r.get("idx") for r in rows]
  texts = {" ".join(str(r.get("prompt") or "").split()).lower() for r in rows}
  if (len(rows) != expect or len(set(ids)) != len(ids) or len(texts) != len(rows)
      or any(not str(r.get("prompt") or "").strip() for r in rows)):
    raise SystemExit(f"incomplete: prompt file has {len(rows)} rows, {len(set(ids))} unique ids, {len(texts)} unique "
                     f"prompts; expected {expect} unique non-empty prompts")


def eos_ids(teacher_dir, tok):
  ids = set()
  gc = Path(teacher_dir) / "generation_config.json"
  if gc.exists():
    e = json.loads(gc.read_text()).get("eos_token_id")
    ids.update(e if isinstance(e, list) else [e] if e is not None else [])
  if tok.eos_token_id is not None:
    ids.add(tok.eos_token_id)
  return sorted(ids)


def check_pool_file(args):
  check_pool(json.loads(Path(args.pool).read_text()))
  print("pool ok", flush=True)


def generate(args):
  sys.path.insert(0, args.prompts_dir)
  import shared_format as fmt
  from vllm import LLM, SamplingParams
  from transformers import AutoTokenizer
  out = Path(args.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  rows = [json.loads(l) for l in open(args.prompts)]
  check_cohort(rows, args.expect)
  mine = [r for r in rows if r["idx"] % args.engines == args.engine]
  # Everything about the prompts is checked before the engine starts, so a bad cohort or template costs no TPU
  # time: every rendering passes check_template, and every prompt fits the engine with --max-tokens to spare (the
  # pilot is complete only if every prompt is generated).
  tok = AutoTokenizer.from_pretrained(args.teacher_dir)
  kw = dict(reasoning_effort=args.reasoning_effort)
  markers = sorted({*tok.all_special_tokens, IM_START, IM_END} - set(KEEP_TOKENS))
  prompts, todo, skipped, first = [], [], [], ""
  for i, r in enumerate(mine):
    text = teacher_prompt(tok, teacher_system(fmt.SYSTEM), r["prompt"], **kw)
    if i == 0:
      first = text
      (out / f"template-sample-{args.engine}.txt").write_text(text)
    why = check_template(text, teacher_system(fmt.SYSTEM), r["prompt"], args.reasoning_effort, markers)
    if why:
      (out / f"template-fail-{args.engine}.txt").write_text(text)
      raise SystemExit(f"TEMPLATE_CHECK_FAILED idx {r['idx']}: {why} (see template-fail-{args.engine}.txt)")
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) + args.max_tokens > MAX_MODEL_LEN:
      raise SystemExit(f"PROMPT_TOO_LONG idx {r['idx']}: {len(ids)} teacher tokens + {args.max_tokens} > {MAX_MODEL_LEN}")
    prompts.append({"prompt_token_ids": ids})
    todo.append(r)
  stops = eos_ids(args.teacher_dir, tok)
  t0 = time.time()
  llm = LLM(model=args.teacher_dir, tensor_parallel_size=args.tp, max_model_len=MAX_MODEL_LEN, seed=SAMPLING["seed"],
            generation_config="vllm", trust_remote_code=False, disable_log_stats=True,
            **(ENGINE | dict(max_num_seqs=args.max_num_seqs)))
  t_ready = time.time()
  print(f"ENGINE_READY engine={args.engine} tp={args.tp} {t_ready - t0:.0f}s", flush=True)
  params = SamplingParams(n=1, temperature=SAMPLING["temperature"], top_p=SAMPLING["top_p"], top_k=SAMPLING["top_k"],
                          min_p=SAMPLING["min_p"], max_tokens=args.max_tokens, stop=[ANSWER_CLOSE], include_stop_str_in_output=True,
                          stop_token_ids=stops, skip_special_tokens=False)
  t1 = time.time()
  outs = llm.generate(prompts, sampling_params=params, use_tqdm=False) if prompts else []
  t_end = time.time()
  gen_tokens = 0
  tmp = out / f".raw-{args.engine}.jsonl.tmp"
  with open(tmp, "w") as f:
    assert len(outs) == len(prompts), (len(outs), len(prompts))
    for r, p, o in zip(todo, prompts, outs):
      if list(o.prompt_token_ids) != p["prompt_token_ids"]:   # never attach a completion to the wrong prompt
        raise SystemExit(f"output order mismatch at idx {r['idx']}")
      s = o.outputs[0]
      gen_tokens += len(s.token_ids)
      f.write(json.dumps(r | dict(teacher_prompt_tokens=len(p["prompt_token_ids"]), text=s.text,
                                  finish_reason=s.finish_reason, stop_reason=None if s.stop_reason is None
                                  else str(s.stop_reason), completion_tokens=len(s.token_ids),
                                  max_tokens=args.max_tokens), ensure_ascii=False) + "\n")
    for r in skipped:
      f.write(json.dumps(r | dict(text="", finish_reason="prompt_too_long", stop_reason=None, completion_tokens=0,
                                  teacher_prompt_tokens=None, max_tokens=args.max_tokens), ensure_ascii=False) + "\n")
  tmp.replace(out / f"raw-{args.engine}.jsonl")
  (out / f"timing-{args.engine}.json").write_text(json.dumps(dict(
      engine=args.engine, engines=args.engines, tp=args.tp, reasoning_effort=args.reasoning_effort,
      accelerator=args.accelerator, max_num_seqs=args.max_num_seqs,
      effort_line=EFFORT_LINE in first, init_start=t0, ready=t_ready, gen_start=t1, gen_end=t_end,
      prompts=len(prompts), skipped=len(skipped), gen_tokens=gen_tokens, stop_token_ids=stops)))
  print(f"GENERATED engine={args.engine} prompts={len(prompts)} tokens={gen_tokens} {t_end - t1:.0f}s "
        f"{gen_tokens / max(t_end - t1, 1e-9):.0f} tok/s", flush=True)


def strip_trailing(text, specials):
  t = text.rstrip()
  changed = True
  while changed:
    changed = False
    for s in specials:
      if s and s not in KEEP_TOKENS and t.endswith(s):
        t, changed = t[:-len(s)].rstrip(), True
  return t


def accept(row, fmt, gemma, specials, cap):
  """(reason or None, target, reasoning_tokens, answer_tokens). `gemma` is a tokenizers.Tokenizer."""
  if row["finish_reason"] == "prompt_too_long":
    return "prompt_too_long", None, 0, 0
  if row["finish_reason"] == "length" or row.get("completion_tokens", 0) >= row.get("max_tokens", cap):
    return "cap_hit", None, 0, 0
  if row["finish_reason"] != "stop":
    return f'finish_{row["finish_reason"]}', None, 0, 0
  if row.get("stop_reason") != ANSWER_CLOSE:
    return "stop_not_answer_close", None, 0, 0
  target = strip_trailing(row["text"], specials)
  if not target.endswith(ANSWER_CLOSE):
    return "stop_not_answer_close", None, 0, 0
  if any(s and s not in KEEP_TOKENS and s in target for s in specials):
    return "teacher_special_inside", None, 0, 0
  if THINK in target:   # the prefill opened the reasoning; any further <think> is malformed
    return "double_think", None, 0, 0
  if target.count("<answer>") != 1:   # parse() checks answer tags only inside the answer
    return "format: answer tag outside the answer", None, 0, 0
  if fmt.BOS in target or fmt.EOS in target:
    return "gemma_special_literal", None, 0, 0
  parsed = fmt.parse(target + fmt.EOS)
  if not parsed.valid:
    return "format: " + parsed.reason, None, 0, 0
  if not domain.box_ends_answer(parsed.answer):
    return "box_not_last", None, 0, 0
  span = domain._box_span(parsed.answer)   # pylint: disable=protected-access
  inside = parsed.answer[span[0]:span[1]].split("{", 1)[1][:-1] if span else ""
  if len(inside.split()) > BOX_MAX_WORDS or len(inside) > BOX_MAX_CHARS:
    return "box_too_long", None, 0, 0
  if span and len(_W(parsed.answer[:span[0]])) < 3:   # the response comes first; the box only concludes it
    return "box_without_response", None, 0, 0
  if refusal(parsed.answer):
    return "refusal", None, 0, 0
  if note_echo(target):   # the teacher-side note must not reach a student row, in the reasoning or the answer
    return "teacher_note_echo", None, 0, 0
  enc = lambda s: gemma.encode(s, add_special_tokens=False).ids
  p, f, c = enc(fmt.render(row["prompt"])), enc(fmt.render(row["prompt"], target)), enc(target + fmt.EOS)
  if f[:len(p)] != p or f[len(p):] != c:
    return "boundary_merge", None, 0, 0
  if f[0] != fmt.BOS_ID or f.count(fmt.BOS_ID) != 1 or f[-1] != fmt.EOS_ID or f.count(fmt.EOS_ID) != 1:
    return "stray_special", None, 0, 0
  sp = special_ids(gemma)   # literal "<pad>", "<|image|>" ... text becomes a control token: not in the target, and
  if any(i in sp for i in c[:-1]) or [i for i in p if i in sp] != shell_specials(gemma, fmt):   # none extra in the prompt
    return "stray_special", None, 0, 0
  reasoning, _, after = target.partition("</think>")
  # approximate segment lengths, for reporting only: the reasoning tokenized alone; the rest (</think>, the answer,
  # its tags and <eos>) counted as answer
  r_tok, a_tok = len(enc(reasoning)), len(c) - len(enc(reasoning))
  if len(c) > cap:
    return "over_cap_gemma", None, r_tok, a_tok
  why = domain.response_reason(target)
  if why:
    return f"domain_{why}", None, r_tok, a_tok
  return None, target, r_tok, a_tok


_SPECIALS = {}


def special_ids(gemma):
  """The Gemma tokenizer's special (control) token ids; BOS and EOS only if the tokenizer can't list them."""
  if id(gemma) not in _SPECIALS:
    try:
      _SPECIALS[id(gemma)] = {i for i, t in gemma.get_added_tokens_decoder().items() if t.special}
    except AttributeError:
      _SPECIALS[id(gemma)] = set()
    _SPECIALS[id(gemma)] |= {1, 2}
  return _SPECIALS[id(gemma)]


def shell_specials(gemma, fmt):
  """The control tokens the rendered prompt shell itself holds (an ordinary one-word question)."""
  sp = special_ids(gemma)
  return [i for i in gemma.encode(fmt.render("Hello"), add_special_tokens=False).ids if i in sp]


def pct(xs):
  if not xs:
    return {}
  xs = sorted(xs)
  return {p: xs[min(len(xs) - 1, int(p / 100 * len(xs)))] for p in (10, 50, 90)} | {"mean": round(sum(xs) / len(xs))}


TIMING_KEYS = ("engine", "engines", "tp", "init_start", "ready", "gen_start", "gen_end", "prompts", "skipped",
               "gen_tokens", "reasoning_effort", "effort_line", "stop_token_ids", "accelerator", "max_num_seqs")


def load_complete(out, prompts_path, engines, expect=None, tp=None):
  """This run's rows and timings, or SystemExit if the prompt file isn't `expect` unique prompts, or any engine's
  results are missing, duplicated, foreign, answer different text or sit in the wrong shard, or its timing is
  malformed: missing fields, another layout or tp, timestamps that aren't finite and ordered, or counts (generated,
  skipped, tokens) that disagree with its raw rows. Every prompt must have been generated (none skipped)."""
  cohort = [json.loads(l) for l in open(prompts_path)]
  expected = {r["idx"]: r["prompt"] for r in cohort}
  if len(expected) != len(cohort) or (expect is not None and len(cohort) != expect):
    raise SystemExit(f"incomplete: prompt file has {len(cohort)} rows, {len(expected)} unique ids, expected {expect}")
  timing = [json.loads((out / f"timing-{c}.json").read_text()) for c in range(engines)
            if (out / f"timing-{c}.json").exists()]
  if len(timing) != engines:
    raise SystemExit(f"incomplete: {len(timing)}/{engines} engine timing files")
  rows, wrong = [], 0
  for c in range(engines):
    t = timing[c]
    mine = [json.loads(l) for l in open(out / f"raw-{c}.jsonl")]
    if any(k not in t for k in TIMING_KEYS) or t["engine"] != c or t["engines"] != engines:
      raise SystemExit(f"incomplete: timing-{c}.json is missing fields or belongs to another layout")
    aborted = [r["idx"] for r in mine if r.get("finish_reason") not in ("stop", "length", "prompt_too_long")]
    if aborted:   # aborted or errored requests are missing generations, not measured rejections
      raise SystemExit(f"incomplete: {len(aborted)} requests in raw-{c}.jsonl ended neither by stop nor by length")
    stamps = [t[k] for k in ("init_start", "ready", "gen_start", "gen_end")]
    if (not all(isinstance(x, (int, float)) and math.isfinite(x) for x in stamps) or stamps != sorted(stamps) or stamps[3] <= stamps[2]
        or not isinstance(t["tp"], int) or t["tp"] < 1 or (tp is not None and t["tp"] != tp)):
      raise SystemExit(f"bad timing-{c}.json: timestamps {stamps}, tp {t['tp']} (expected {tp})")
    skipped = sum(r.get("finish_reason") == "prompt_too_long" for r in mine)
    tokens = sum(int(r.get("completion_tokens") or 0) for r in mine)
    if (t["prompts"], t["skipped"], t["gen_tokens"]) != (len(mine) - skipped, skipped, tokens):
      raise SystemExit(f"incomplete: raw-{c}.jsonl has {len(mine) - skipped} generated / {skipped} skipped rows and "
                       f"{tokens} tokens; its timing counts {t['prompts']} / {t['skipped']} / {t['gen_tokens']}")
    wrong += sum(r["idx"] % engines != c or expected.get(r["idx"]) != r.get("prompt") for r in mine)
    rows += mine
  got = [r["idx"] for r in rows]
  if sorted(got) != sorted(expected) or len(set(got)) != len(got) or wrong:
    raise SystemExit(f"incomplete: {len(set(got) & set(expected))}/{len(expected)} prompts, "
                     f"{len(got) - len(set(got))} duplicates, {len(set(got) - set(expected))} unexpected, "
                     f"{wrong} in the wrong shard or with different prompt text")
  if sum(t["skipped"] for t in timing) or sum(t["prompts"] for t in timing) != len(expected):
    raise SystemExit(f"incomplete: {sum(t['prompts'] for t in timing)} of {len(expected)} prompts generated")
  return rows, timing


def check_pool(pool):
  """(P, S) from pilot-pool.json, or SystemExit unless both are non-negative integers."""
  try:
    P, S = pool["gate1_plain"], pool["gate1_short_only"]
  except (KeyError, TypeError):
    raise SystemExit(f"bad pilot-pool.json: {str(pool)[:200]}") from None
  if not all(type(x) is int and x >= 0 for x in (P, S)):
    raise SystemExit(f"bad pilot-pool.json counts: {P!r}, {S!r}")
  return P, S


def gate1(pool, by_stratum, tok_by, gen_h, target=TARGET_ROWS, budget=150.0):
  """Gate 1's yield and cost from the clean pool's counts (pilot-pool.json) and the pilot's per-stratum results.
  yield = P a_P + min(S a_S, P a_P / 4): the short cap on accepted rows, stem_content rows not counted (a lower bound).
  cost  = a feasible mix, so at least the cheapest one: A = min(40K, P a_P) plain rows, the rest short (it must fit
  S a_S and A / 4, else infinite). Per-attempt time of a stratum is the larger of its attempt share and its
  completion-token share of generation time, so neither attribution can make a stratum look cheap. An unsampled or
  never-accepted stratum has rate 0."""
  P, S = check_pool(pool)
  n_all, t_all = sum(n for _, n in by_stratum.values()), sum(tok_by.values())
  rate, cost_acc = {}, {}
  for k in ("plain", "short"):
    a, n = by_stratum.get(k, (0, 0))
    rate[k] = a / n if n else 0.0
    per_attempt = gen_h * max(n / max(n_all, 1), tok_by.get(k, 0) / max(t_all, 1)) / n if n else math.inf
    cost_acc[k] = per_attempt / rate[k] if rate[k] else math.inf
  yld = P * rate["plain"] + min(S * rate["short"], P * rate["plain"] / 4)
  A = min(target, P * rate["plain"])
  B = target - A
  eps = 1e-6 * target   # float slack: an exact 40K must not read as 39,999.99999
  B = 0.0 if B <= eps else B
  if B > min(S * rate["short"], A / 4) + eps:
    cost = math.inf
  else:
    cost = A * cost_acc["plain"] + (B * cost_acc["short"] if B > 0 else 0.0)
  return dict(P=P, S=S, rate_plain=rate["plain"], rate_short=rate["short"], projected_rows=yld,
              projected_gen_chip_hours=cost, passes=yld >= target - eps and cost <= budget)


def score(args):
  sys.path.insert(0, args.prompts_dir)
  import shared_format as fmt
  from tokenizers import Tokenizer
  from transformers import AutoTokenizer
  gemma = Tokenizer.from_file(args.gemma_tokenizer)
  ttok = AutoTokenizer.from_pretrained(args.teacher_dir)
  specials = sorted(set(ttok.all_special_tokens), key=len, reverse=True)
  out = Path(args.out_dir)
  rows, timing = load_complete(out, args.prompts, args.engines, args.expect, args.tp)
  reasons, r_len, a_len, samples = collections.Counter(), [], [], []
  accepted = 0
  by_stratum = collections.defaultdict(lambda: [0, 0])
  tok_by = collections.Counter()   # completion tokens per stratum, to split generation time between strata   # stratum -> [accepted, assigned]: gate 1 needs plain and short
  stratum = lambda r: "stem" if r.get("stem_content") else "short" if r.get("short") else "plain"
  with open(out / "accepted.jsonl", "w") as f:
    for row in rows:
      why, target, rt, at = accept(row, fmt, gemma, specials, args.cap)
      reasons[why or "accepted"] += 1
      by_stratum[stratum(row)][1] += 1
      tok_by[stratum(row)] += int(row.get("completion_tokens") or 0)
      by_stratum[stratum(row)][0] += why is None
      if why is None:
        accepted += 1
        r_len.append(rt)
        a_len.append(at)
        f.write(json.dumps(dict(idx=row["idx"], key=row["key"], subset=f'{row["source"]}/{row["subset"]}',
                                target=target), ensure_ascii=False) + "\n")
        if len(samples) < 3:
          samples.append(target[:400] + " ... " + target[-300:])
  chip_h = sum(t["tp"] * (t["gen_end"] - t["init_start"]) for t in timing) / 3600
  gen_h = sum(t["tp"] * (t["gen_end"] - t["gen_start"]) for t in timing) / 3600
  generated = sum(t["prompts"] for t in timing)
  g1 = gate1(json.loads(Path(args.pool).read_text()), by_stratum, tok_by, gen_h)
  proj = g1["projected_gen_chip_hours"]
  rep = dict(teacher=args.teacher, teacher_dir=args.teacher_dir,
             prompts_sha256=hashlib.sha256(Path(args.prompts).read_bytes()).hexdigest(), assigned=len(rows), generated=generated,
             accepted=accepted, acceptance_per_generated=round(accepted / max(generated, 1), 4),
             acceptance_per_assigned=round(accepted / max(len(rows), 1), 4), reasons=dict(reasons.most_common()),
             # gate 1: survey gate1_plain x plain + min(gate1_short_only x short, gate1_plain x plain / 4)
             acceptance_by_stratum={k: dict(accepted=a, assigned=n, rate=round(a / n, 4))
                                    for k, (a, n) in sorted(by_stratum.items())},
             engines=len(timing), tp=[t["tp"] for t in timing], reasoning_effort=timing[0]["reasoning_effort"],
             effort_line_in_template=timing[0]["effort_line"], max_model_len=MAX_MODEL_LEN,
             teacher_note=TEACHER_NOTE, teacher_note_in_student_rows=False,   # fmt.render: shared prompt only
             engine=ENGINE | dict(max_num_seqs=timing[0]["max_num_seqs"]), accelerator=timing[0]["accelerator"],
             engine_init_seconds=[round(t["ready"] - t["init_start"]) for t in timing],
             chip_hours=round(chip_h, 3), gen_chip_hours=round(gen_h, 3),
             gen_tokens=sum(t["gen_tokens"] for t in timing),
             accepted_per_chip_hour=round(accepted / chip_h, 1) if chip_h else None,
             accepted_per_gen_chip_hour=round(accepted / gen_h, 1) if gen_h else None,
             projected_gen_chip_hours_40k=None if math.isinf(proj) else proj, gate1=g1 | dict(accelerator=timing[0]["accelerator"], max_num_seqs=timing[0]["max_num_seqs"],
                 projected_gen_chip_hours=None if math.isinf(proj) else proj),
             reasoning_tokens_approx=pct(r_len), answer_tokens_approx=pct(a_len), sampling=SAMPLING, cap=args.cap,
             stop_token_ids=timing[0]["stop_token_ids"], samples=samples)
  (out / f"pilot-{args.teacher}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
  top = ",".join(f"{k}:{v}" for k, v in reasons.most_common(4))
  print(f"PILOT teacher={args.teacher} acc={timing[0]['accelerator']} seqs={timing[0]['max_num_seqs']} accepted={accepted}/{generated} generated ({len(rows)} assigned) "
        f"acc_per_chip_h_incl_init={rep['accepted_per_chip_hour']} chip_h={chip_h:.2f} gen_chip_h={gen_h:.2f} "
        f"gate1={'pass' if g1['passes'] else 'fail'} proj_rows={g1['projected_rows']:.0f} "
        f"proj_40k_gen_chip_h={'inf' if math.isinf(proj) else f'{proj:.2f}'} init_s={max(rep['engine_init_seconds'])} "
        f"by_stratum={','.join(f'{k}:{a}/{n}' for k, (a, n) in sorted(by_stratum.items()))} reasons={top}", flush=True)


def main():
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest="cmd", required=True)
  g = sub.add_parser("generate")
  g.add_argument("--teacher-dir", required=True)
  g.add_argument("--prompts", required=True)
  g.add_argument("--engine", type=int, default=0)
  g.add_argument("--engines", type=int, default=1)
  g.add_argument("--tp", type=int, default=4, help="chips per engine (the Vero run: 4 per v5p host)")
  g.add_argument("--reasoning-effort", default="low", help="the Qwen3.8 template's reasoning_effort")
  g.add_argument("--accelerator", required=True, choices=("v5p-16", "v5p-32", "v6e-16", "v6e-32"),
                 help="the slice type: cost (gate 1) is measured in its chip-hours")
  g.add_argument("--max-num-seqs", type=int, required=True,
                 help="concurrent sequences (Vero, vllm-torchtpu: v5p 64, v6e 32 then 16)")
  g.add_argument("--out-dir", required=True)
  g.add_argument("--prompts-dir", required=True, help="the repo's data/prompts (shared_format.py)")
  g.add_argument("--max-tokens", type=int, default=2048)
  g.add_argument("--expect", type=int, default=500, help="the pilot cohort size")
  s = sub.add_parser("score")
  s.add_argument("--teacher", required=True)
  s.add_argument("--teacher-dir", required=True)
  s.add_argument("--prompts", required=True)
  s.add_argument("--engines", type=int, default=1)
  s.add_argument("--tp", type=int, default=4, help="chips per engine; every timing file must say the same")
  s.add_argument("--expect", type=int, default=500, help="the pilot cohort size; a shorter prompt file is a failure")
  s.add_argument("--gemma-tokenizer", required=True)
  s.add_argument("--out-dir", required=True)
  s.add_argument("--prompts-dir", required=True)
  s.add_argument("--cap", type=int, default=2048)
  s.add_argument("--pool", required=True, help="the survey's pilot-pool.json (clean pool's plain and short-only counts)")
  c = sub.add_parser("check-pool")
  c.add_argument("--pool", required=True)
  args = ap.parse_args()
  dict(generate=generate, score=score, **{"check-pool": check_pool_file})[args.cmd](args)


if __name__ == "__main__":
  main()
