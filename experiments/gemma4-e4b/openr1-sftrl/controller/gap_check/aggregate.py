"""AIME 2026 gap check (controller/gap_check.py): one run's summary, on TPU host 0 with plain python3. The controller reads only
the printed line (a few KB); every sample stays in the bucket.

argv: OUT LABEL CHUNKS PROBLEMS SAMPLES MAX_TOKENS RESCORE_CAP KIND PROTOCOL_SHA256
Reads OUT/chunk-*.json (eval/grade.py's counts) with one gcloud call, then OUT/chunk-NN.jsonl.gz of every chunk, checked against
the jsonl_gz_sha256 its chunk-NN.json records, and for KIND=sft OUT/conversion-*.json. Reports:
  accuracy             avg@SAMPLES: mean over all samples; accuracy_se: standard error over problems (as eval/aggregate.py)
  pass_at_n            share of problems with at least one correct sample; all_n_correct likewise for all samples correct
  truncated            share of samples that stopped at the token limit (finish_reason "length")
  completion tokens    mean, median, 95th percentile (nearest rank), max
  extraction_failures  samples whose graded text has no \\boxed{} (grade.py's predicted is empty): nothing for Math-Verify to check;
                       a grading timeout also leaves predicted empty, so timeouts are counted apart (timeouts), not here
  length_short         samples that stopped at "length" before MAX_TOKENS new tokens (the engine's max_model_len cut them): must be 0
  format_valid (sft)   share of samples in the full SFT format (grade.py's valid), as the pinned protocol reports
  think (KIND=it)      thought channel opened / closed / opened and never closed
  strict (KIND=it)     the 2026-10-25 reference run's own scorer on full_text (runner.py score_sample + aime_score.py): the
                       last balanced \\boxed{} of the text after the last <channel|> (the whole text when it never closed),
                       an integer 0..999 after stripping $...$ and \\text/\\mathrm/\\mathbf/\\mathsf/\\mathtt; correct when it
                       equals the answer; parse_failures when there is none. The controller's validation gate compares it with
                       the reference's 233/480
  rescore (CAP > 0)    the same accuracy with every sample that would not have finished within CAP new tokens counted wrong
                       (more than CAP tokens, or exactly CAP and stopped at "length"); the samples that did keep their grade
Writes OUT/summary.json, reads it back and prints SUMMARY <json>; INCOMPLETE <json> when chunks are missing; FAILED <why> on any
other problem (the controller fails the attempt on every line but SUMMARY).
"""
import gzip
import hashlib
import json
import math
import re
import subprocess
import sys

CONVERSION_KEYS = ('checkpoint', 'checkpoint_metadata_sha256', 'converted', 'kept_prefixes', 'max_abs_diff', 'tensors_differing')
THOUGHT_CLOSE = '<channel|>'
FONT_WRAPPERS = ('\\text', '\\mathrm', '\\mathbf', '\\mathsf', '\\mathtt')
INTEGER = re.compile(r'^[+-]?\d{1,3}$')
BOX_START = re.compile(r'\\boxed\s*\{')


# --- the reference scorer: _balanced_box_contents, _unwrap_entire_command, normalize_boxed_integer and
# extract_last_boxed_integer of /home/chenyenru/jobman-controller/experiments/gemma4-e4b-it-aime26-repro-20261025/code/aime_score.py
def balanced_box_contents(text):
  boxes = []
  for match in BOX_START.finditer(text):
    start = match.end()
    depth, pos = 1, start
    while pos < len(text) and depth:
      if text[pos] == '{' and (pos == 0 or text[pos - 1] != '\\'):
        depth += 1
      elif text[pos] == '}' and (pos == 0 or text[pos - 1] != '\\'):
        depth -= 1
      pos += 1
    if depth == 0:
      boxes.append(text[start:pos - 1])
  return boxes


def unwrap_entire_command(value, command):
  prefix = command + '{'
  if not value.startswith(prefix) or not value.endswith('}'):
    return None
  depth = 0
  for index in range(len(command), len(value)):
    char = value[index]
    if char == '{' and (index == 0 or value[index - 1] != '\\'):
      depth += 1
    elif char == '}' and (index == 0 or value[index - 1] != '\\'):
      depth -= 1
      if depth == 0 and index != len(value) - 1:
        return None
  return value[len(prefix):-1] if depth == 0 else None


def normalize_boxed_integer(boxed):
  value = boxed.strip()
  if value.startswith('$') and value.endswith('$') and len(value) >= 2:
    value = value[1:-1].strip()
  changed = True
  while changed:
    changed = False
    for command in FONT_WRAPPERS:
      unwrapped = unwrap_entire_command(value, command)
      if unwrapped is not None:
        value = unwrapped.strip()
        changed = True
        break
  value = re.sub(r'\s+', '', value)
  if not INTEGER.fullmatch(value):
    return None
  parsed = int(value, 10)
  return parsed if 0 <= parsed <= 999 else None


def extract_last_boxed_integer(response):
  boxes = balanced_box_contents(response)
  return normalize_boxed_integer(boxes[-1]) if boxes else None
# --- end of the reference scorer


def strict_prediction(full_text):
  """The reference runner's prediction: the last boxed integer of the text after the last <channel|> (whole text if none)."""
  final = full_text.rsplit(THOUGHT_CLOSE, 1)[1] if THOUGHT_CLOSE in full_text else full_text
  return extract_last_boxed_integer(final)


def mean_se(values):
  mean = sum(values) / len(values)
  se = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values)) if len(values) > 1 else 0.0
  return mean, se


def extraction_failed(sample):
  """No \\boxed{} in the graded text (a grading timeout, which also leaves predicted empty, is not an extraction failure)."""
  predicted = sample.get('predicted')
  return sample.get('reason') != 'timeout' and (predicted is None or not str(predicted).strip())


def cut_at(sample, cap):
  """True when the sample would not have finished within cap new tokens."""
  tokens = sample['completion_tokens']
  return tokens > cap or (tokens == cap and sample['finish_reason'] == 'length')


def accuracy_block(per_problem_correct, samples):
  """accuracy, its SE over problems, pass@n and all-n-correct from per-problem correct counts (samples each)."""
  accuracy, se = mean_se([c / samples for c in per_problem_correct])
  return dict(accuracy=accuracy, accuracy_se=se, pass_at_n=sum(1 for c in per_problem_correct if c) / len(per_problem_correct),
              all_n_correct=sum(1 for c in per_problem_correct if c == samples) / len(per_problem_correct))


def summarize(records, problems, samples, max_tokens, cap, kind):
  """The summary of graded records (one per problem, eval/grade.py's jsonl.gz rows). ValueError on missing or extra samples."""
  if len(records) != problems:
    raise ValueError(f'{len(records)} problems, not {problems}')
  per_problem, flat = {}, []
  for record in records:
    pid = record['problem_id']
    if pid in per_problem:
      raise ValueError(f'problem {pid} appears twice')
    indices = sorted(s['sample'] for s in record['samples'])
    if indices != list(range(samples)):
      raise ValueError(f'problem {pid} has samples {indices[:20]}, not 0..{samples - 1}')
    correct = sum(bool(s['correct']) for s in record['samples'])
    within = sum(bool(s['correct']) and not cut_at(s, cap) for s in record['samples']) if cap else None
    per_problem[pid] = [correct, samples] + ([within] if cap else [])
    flat += record['samples']
  n = len(flat)
  tokens = sorted(s['completion_tokens'] for s in flat)
  out = dict(problems=len(per_problem), samples=n, samples_per_problem=samples,
             **accuracy_block([v[0] for v in per_problem.values()], samples),
             correct=sum(bool(s['correct']) for s in flat),
             truncated=sum(s['finish_reason'] == 'length' for s in flat) / n,
             mean_completion_tokens=sum(tokens) / n, median_completion_tokens=(tokens[(n - 1) // 2] + tokens[n // 2]) / 2,
             p95_completion_tokens=tokens[math.ceil(0.95 * n) - 1], max_completion_tokens=tokens[-1],
             extraction_failures=sum(extraction_failed(s) for s in flat),
             length_short=sum(s['finish_reason'] == 'length' and s['completion_tokens'] < max_tokens for s in flat),
             timeouts=sum(s.get('reason') == 'timeout' for s in flat),
             eos_appended=sum(bool(s.get('eos_appended')) for s in flat),
             per_problem_fields=['correct', 'samples'] + (['correct_within_cap'] if cap else []), per_problem=per_problem)
  if kind == 'sft':   # the pinned scoring's format-valid rate (the SFT format; it does not apply to the IT model)
    out['format_valid'] = sum(bool(s.get('valid')) for s in flat) / n
  if kind == 'it':
    opened = [bool(s['think_opened']) for s in flat]
    closed = [bool(s['think_closed']) for s in flat]
    out['think'] = dict(opened=sum(opened), closed=sum(closed), unclosed=sum(o and not c for o, c in zip(opened, closed)))
    strict = [[strict_prediction(s['full_text']) for s in record['samples']] for record in records]
    hits = [sum(pred == int(record['answer']) for pred in preds) for record, preds in zip(records, strict)]
    out['strict'] = dict(rule='the reference run scorer (runner.py score_sample, aime_score.py) on full_text', correct=sum(hits),
                         parse_failures=sum(pred is None for preds in strict for pred in preds),
                         **accuracy_block(hits, samples))
  if cap:
    out['rescore'] = dict(cap=cap, rule=f'a sample that would not have finished within {cap} new tokens counts wrong',
                          **accuracy_block([v[2] for v in per_problem.values()], samples),
                          correct=sum(v[2] for v in per_problem.values()),
                          cut=sum(cut_at(s, cap) for s in flat) / n)
  return out


def objects(text):
  """The JSON objects of a concatenation (gcloud storage cat of several files)."""
  dec, i, out = json.JSONDecoder(), 0, []
  while i < len(text):
    while i < len(text) and text[i].isspace():
      i += 1
    if i < len(text):
      obj, i = dec.raw_decode(text, i)
      out.append(obj)
  return out


def cat(uri):
  """The bytes of one object or pattern, or None when gcloud fails (no match included)."""
  r = subprocess.run(['gcloud', 'storage', 'cat', uri], capture_output=True, timeout=600)
  return None if r.returncode else r.stdout


def main(argv):
  out, label = argv[1], argv[2]
  chunks, problems, samples, max_tokens, cap = (int(x) for x in argv[3:8])
  kind, protocol_sha = argv[8], argv[9]
  if kind not in ('it', 'sft'):
    raise ValueError(f'kind {kind}')
  listed = cat(f'{out}/chunk-*.json')
  parts = {}
  for part in objects(listed.decode()) if listed is not None else []:
    if part['chunk'] in parts:
      raise ValueError(f'chunk {part["chunk"]} listed twice')
    parts[part['chunk']] = part
  missing = sorted(set(range(chunks)) - set(parts))
  if missing:
    print('INCOMPLETE ' + json.dumps(dict(label=label, missing_chunks=missing)))
    return 0
  if set(parts) != set(range(chunks)):
    raise ValueError(f'unexpected chunks {sorted(set(parts) - set(range(chunks)))}')
  shas = sorted({part['protocol_sha256'] for part in parts.values()})
  if shas != [protocol_sha] or {part['label'] for part in parts.values()} != {label}:
    raise ValueError(f'chunks of protocol {[s[:12] for s in shas]} / labels {sorted({p["label"] for p in parts.values()})}, '
                     f'not {protocol_sha[:12]} / {label}')
  if sum(part.get('grader_errors', 0) for part in parts.values()):
    raise ValueError(f'grader errors in chunks {sorted(c for c, p in parts.items() if p.get("grader_errors"))}')
  records = []
  for c in range(chunks):
    body = cat(f'{out}/chunk-{c:02d}.jsonl.gz')
    if body is None or hashlib.sha256(body).hexdigest() != parts[c]['jsonl_gz_sha256']:
      raise ValueError(f'chunk-{c:02d}.jsonl.gz is missing or differs from the sha256 its chunk-{c:02d}.json records')
    # split at newlines only: grade.py writes literal non-ASCII text, and splitlines() would also split at a U+2028 in a string
    rows = [json.loads(line) for line in gzip.decompress(body).decode().split('\n') if line.strip()]
    if len(rows) != parts[c]['problems'] or any(row['idx'] % chunks != c for row in rows):
      raise ValueError(f'chunk {c} holds {len(rows)} rows, not its {parts[c]["problems"]} problems of chunk {c}')
    records += rows
  summary = summarize(records, problems, samples, max_tokens, cap, kind)
  if kind == 'sft':
    conversions = cat(f'{out}/conversion-*.json')
    conversions = objects(conversions.decode()) if conversions is not None else []
    summary['conversion'] = [{k: item.get(k) for k in CONVERSION_KEYS} for item in conversions][:1]
    summary['conversion_checkpoints'] = sorted({str(item.get('checkpoint')) for item in conversions})
  summary.update(label=label, kind=kind, protocol_sha256=shas, chunks=chunks, max_tokens=max_tokens)
  body = (json.dumps(summary, sort_keys=True) + '\n').encode()
  r = subprocess.run(['gcloud', 'storage', 'cp', '-q', '-', f'{out}/summary.json'], input=body, capture_output=True, timeout=300)
  if r.returncode or cat(f'{out}/summary.json') != body:
    raise ValueError(f'summary.json upload or read-back failed: {r.stderr.decode(errors="replace")[-300:]}')
  summary['summary_sha256'] = hashlib.sha256(body).hexdigest()
  print('SUMMARY ' + json.dumps(summary, sort_keys=True))
  return 0


if __name__ == '__main__':
  try:
    sys.exit(main(sys.argv))
  except Exception as exc:  # pylint: disable=broad-except
    print(f'FAILED {type(exc).__name__}: {" ".join(str(exc).split())[:600]}')   # one line: the controller reads the last
    sys.exit(1)
