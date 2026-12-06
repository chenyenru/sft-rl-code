"""Stage 0 rollout census (controller/census.py): one run's per-problem counts, on TPU host 0 with plain python3. The controller
reads only the printed line (base64 of gzipped JSON, well under 64 KB for 512 problems); every sample stays in the bucket.

argv: OUT LABEL CHUNKS PROBLEMS SAMPLES MAX_TOKENS KIND PROTOCOL_SHA256 BENCHMARKS BENCHMARKS_SHA256
Reads OUT/chunk-*.json (eval/grade.py's counts) with one gcloud call, then OUT/chunk-NN.jsonl.gz of every chunk, checked against
the jsonl_gz_sha256 its chunk-NN.json records, and for KIND=sft OUT/conversion-*.json. BENCHMARKS is the run's staged
benchmarks.jsonl (SHA-256 checked here): every problem of it must come back once, with its answer and SAMPLES samples.
Per sample: correct (grade.py: Math-Verify), finished (finish_reason "stop" with stop_reason <eos>, or for KIND=it <eos> or
<turn|>; FINISH_STOPS), truncated (finish_reason "length"), stopped_other (a stop at any other token: neither), length = completion_tokens + 1 when generate.py appended the <eos> that vLLM left out of token_ids
(eos_appended), so that it counts the stop token as a generated token in both cases.
Per problem (per_problem[problem_id], fields per_problem_fields): correct, finished, truncated, correct_finished, correct and
finished with length <= 8,192 and <= 12,288, mean and max length, and the samples in sample order: lengths, finished bits,
correct bits, truncated bits. stopped_other_reasons keeps the stop_reason values as vLLM gave them (int token id or str). Totals: the same counts, mean / median / p95 (nearest rank) / max length, extraction failures (no \\boxed{} in the
graded text), grader timeouts, length_short (stopped at "length" before MAX_TOKENS: must be 0), other finish reasons, and
format_valid (sft) or the thought-channel counts (it).
Writes OUT/census.json, reads it back and prints CENSUS <base64 gzip json>; INCOMPLETE <json> when chunks are missing; FAILED <why>
on any other problem (the controller fails the attempt on every line but CENSUS).
"""
import base64
import gzip
import hashlib
import json
import math
import subprocess
import sys

CONVERSION_KEYS = ('checkpoint', 'checkpoint_metadata_sha256', 'converted', 'kept_prefixes', 'max_abs_diff', 'tensors_differing')
CAPS = (8192, 12288)
LINE_LIMIT = 60_000   # characters of base64 the controller accepts
# Stops that end the answer: <eos> (1) and, for the IT model, <turn|> (106); None is vLLM's stop at the model's own eos. A stop at
# another eos_token_id of the IT snapshot's generation_config.json (e.g. 50, <|tool_response>) is a tool request: neither
# finished nor truncated (stopped_other).
FINISH_STOPS = {'sft': (None, 1), 'it': (None, 1, 106)}
PER_PROBLEM_FIELDS = ['correct', 'finished', 'truncated', 'correct_finished', 'correct_finished_le_8192',
                      'correct_finished_le_12288', 'mean_length', 'max_length', 'lengths', 'finished_bits', 'correct_bits',
                      'truncated_bits']


def length(sample):
  return sample['completion_tokens'] + (1 if sample.get('eos_appended') else 0)


def extraction_failed(sample):
  predicted = sample.get('predicted')
  return sample.get('reason') != 'timeout' and (predicted is None or not str(predicted).strip())


def finished(sample, kind):
  return sample['finish_reason'] == 'stop' and sample.get('stop_reason') in FINISH_STOPS[kind]


def summarize(records, problems, samples, max_tokens, kind):
  """The census summary of graded records against the problem list {problem_id: answer}. ValueError on any mismatch."""
  if len(records) != len(problems):
    raise ValueError(f'{len(records)} problems, not {len(problems)}')
  per_problem, flat = {}, []
  for record in records:
    pid = record['problem_id']
    if pid not in problems or pid in per_problem:
      raise ValueError(f'problem {pid} is not in the benchmarks or appears twice')
    if str(record['answer']) != problems[pid]:
      raise ValueError(f'problem {pid}: answer {record["answer"]!r}, benchmarks say {problems[pid]!r}')
    ordered = sorted(record['samples'], key=lambda s: s['sample'])
    if [s['sample'] for s in ordered] != list(range(samples)):
      raise ValueError(f'problem {pid} has samples {[s["sample"] for s in ordered][:20]}, not 0..{samples - 1}')
    lengths = [length(s) for s in ordered]
    done = [finished(s, kind) for s in ordered]
    correct = [bool(s['correct']) for s in ordered]
    cf = [c and f for c, f in zip(correct, done)]
    per_problem[pid] = [sum(correct), sum(done), sum(s['finish_reason'] == 'length' for s in ordered), sum(cf)] + \
        [sum(x and n <= cap for x, n in zip(cf, lengths)) for cap in CAPS] + \
        [round(sum(lengths) / samples, 1), max(lengths), lengths, ''.join('1' if f else '0' for f in done),
         ''.join('1' if c else '0' for c in correct), ''.join('1' if s['finish_reason'] == 'length' else '0' for s in ordered)]
    flat += [dict(s, length=n, done=f) for s, n, f in zip(ordered, lengths, done)]
  n = len(flat)
  tokens = sorted(s['length'] for s in flat)
  cf_lengths = [s['length'] for s in flat if s['correct'] and s['done']]
  out = dict(
      problems=len(per_problem), samples=n, samples_per_problem=samples,
      correct=sum(bool(s['correct']) for s in flat), finished=sum(s['done'] for s in flat),
      truncated=sum(s['finish_reason'] == 'length' for s in flat),
      stopped_other=sum(s['finish_reason'] == 'stop' and not s['done'] for s in flat),
      stopped_other_reasons=sorted({s.get('stop_reason') for s in flat if s['finish_reason'] == 'stop' and not s['done']}, key=repr),
      other_finish=sum(s['finish_reason'] not in ('stop', 'length') for s in flat),
      correct_finished=len(cf_lengths), **{f'correct_finished_le_{cap}': sum(x <= cap for x in cf_lengths) for cap in CAPS},
      mean_length=sum(tokens) / n, median_length=(tokens[(n - 1) // 2] + tokens[n // 2]) / 2,
      p95_length=tokens[math.ceil(0.95 * n) - 1], max_length=tokens[-1],
      extraction_failures=sum(extraction_failed(s) for s in flat), timeouts=sum(s.get('reason') == 'timeout' for s in flat),
      length_short=sum(s['finish_reason'] == 'length' and s['completion_tokens'] < max_tokens for s in flat),
      eos_appended=sum(bool(s.get('eos_appended')) for s in flat),
      per_problem_fields=PER_PROBLEM_FIELDS, per_problem=per_problem)
  if kind == 'sft':
    out['format_valid'] = sum(bool(s.get('valid')) for s in flat) / n
  else:
    opened = [bool(s.get('think_opened')) for s in flat]
    closed = [bool(s.get('think_closed')) for s in flat]
    out['think'] = dict(opened=sum(opened), closed=sum(closed), unclosed=sum(o and not c for o, c in zip(opened, closed)))
  return out


def objects(text):
  dec, i, out = json.JSONDecoder(), 0, []
  while i < len(text):
    while i < len(text) and text[i].isspace():
      i += 1
    if i < len(text):
      obj, i = dec.raw_decode(text, i)
      out.append(obj)
  return out


def cat(uri):
  r = subprocess.run(['gcloud', 'storage', 'cat', uri], capture_output=True, timeout=600)
  return None if r.returncode else r.stdout


def load_problems(path, want_sha, problems, samples):
  data = open(path, 'rb').read()
  if hashlib.sha256(data).hexdigest() != want_sha:
    raise ValueError(f'{path} does not match its SHA-256')
  rows = [json.loads(line) for line in data.decode().split('\n') if line.strip()]
  if len(rows) != problems or any(r['n'] != samples for r in rows) or [r['idx'] for r in rows] != list(range(problems)):
    raise ValueError(f'{path}: {len(rows)} rows, not {problems} with n={samples} and idx 0..{problems - 1}')
  return {r['problem_id']: str(r['answer']) for r in rows}


def encode_line(summary):
  body = (json.dumps(summary, sort_keys=True) + '\n').encode()
  line = base64.b64encode(gzip.compress(body, mtime=0)).decode()
  if len(line) > LINE_LIMIT:
    raise ValueError(f'census line of {len(line)} characters > {LINE_LIMIT}')
  return body, line


def main(argv):
  out, label = argv[1], argv[2]
  chunks, n_problems, samples, max_tokens = (int(x) for x in argv[3:7])
  kind, protocol_sha, bench_path, bench_sha = argv[7], argv[8], argv[9], argv[10]
  if kind not in ('it', 'sft'):
    raise ValueError(f'kind {kind}')
  problems = load_problems(bench_path, bench_sha, n_problems, samples)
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
    rows = [json.loads(line) for line in gzip.decompress(body).decode().split('\n') if line.strip()]
    if len(rows) != parts[c]['problems'] or any(row['idx'] % chunks != c for row in rows):
      raise ValueError(f'chunk {c} holds {len(rows)} rows, not its {parts[c]["problems"]} problems of chunk {c}')
    records += rows
  summary = summarize(records, problems, samples, max_tokens, kind)
  if kind == 'sft':
    conversions = cat(f'{out}/conversion-*.json')
    conversions = objects(conversions.decode()) if conversions is not None else []
    summary['conversion'] = [{k: item.get(k) for k in CONVERSION_KEYS} for item in conversions][:1]
    summary['conversion_checkpoints'] = sorted({str(item.get('checkpoint')) for item in conversions})
  summary.update(label=label, kind=kind, protocol_sha256=shas, benchmarks_sha256=bench_sha, chunks=chunks, max_tokens=max_tokens)
  body, line = encode_line(summary)
  r = subprocess.run(['gcloud', 'storage', 'cp', '-q', '-', f'{out}/census.json'], input=body, capture_output=True, timeout=300)
  if r.returncode or cat(f'{out}/census.json') != body:
    raise ValueError(f'census.json upload or read-back failed: {r.stderr.decode(errors="replace")[-300:]}')
  print('CENSUS ' + line)
  return 0


if __name__ == '__main__':
  try:
    sys.exit(main(sys.argv))
  except Exception as exc:  # pylint: disable=broad-except
    print(f'FAILED {type(exc).__name__}: {" ".join(str(exc).split())[:600]}')
    sys.exit(1)
