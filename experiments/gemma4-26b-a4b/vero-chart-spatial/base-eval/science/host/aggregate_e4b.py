# AGGREGATE of experiments/scp116k-science/eval_science.py (E4B science runner), SOURCES substituted, written by
# base-eval/science/make_manifest.py; byte for byte after these two lines. On a VM: python3 aggregate_e4b.py OUT CHUNKS

import gzip, json, math, re, subprocess, sys
out, chunks = sys.argv[1], int(sys.argv[2])
SOURCES = {"gpqa": "gpqa_diamond", "mmlupro": "mmlu_pro_sci"}
def cat(pattern):
    r = subprocess.run(['gcloud', 'storage', 'cat', pattern], capture_output=True, text=True, timeout=600)
    if r.returncode:
        print('FAILED cat ' + pattern + ' ' + ' '.join(r.stderr.split())[-300:]); sys.exit(1)
    dec, s, i, objs = json.JSONDecoder(), r.stdout, 0, []
    while i < len(s):
        while i < len(s) and s[i].isspace():
            i += 1
        if i < len(s):
            o, i = dec.raw_decode(s, i); objs.append(o)
    return objs
parts = {}
for o in cat(out + '/chunk-*.json'):
    if o['chunk'] in parts:
        print('FAILED duplicate chunk %d' % o['chunk']); sys.exit(1)
    parts[o['chunk']] = o
if sorted(parts) != list(range(chunks)):
    print('FAILED chunks ' + json.dumps(sorted(set(range(chunks)) - set(parts)))); sys.exit(1)
keys = ('samples', 'correct', 'valid', 'truncated', 'eos_appended', 'timeouts', 'grader_errors', 'completion_tokens')
tot = {k: sum(p.get(k, 0) for p in parts.values()) for k in keys}
if tot['grader_errors']:
    print('FAILED grader_errors %d' % tot['grader_errors']); sys.exit(1)
per_problem = {}
for p in parts.values():
    for pid, v in p['per_problem'].items():
        if pid in per_problem:
            print('FAILED duplicate problem ' + pid[:80]); sys.exit(1)
        per_problem[pid] = v
counts = {}
for p in parts.values():
    for src, c in p['per_source'].items():
        x = counts.setdefault(src, dict.fromkeys(c, 0))
        for k, v in c.items():
            x[k] += v
# Strict letter check: the pinned grader is Math-Verify, which can also credit an expression equal to a letter read as a
# symbol (e.g. \\sqrt{-1} for I). Re-score every graded sample by its extracted box: the box (after \\text/\\textbf/
# \\mathrm/\\mathbf, $, outer parentheses and a final period are removed) must be one option letter equal to the answer.
def letter(pred):
    t = (pred or '').strip()
    for _ in range(4):
        m = re.fullmatch(r'\\(?:text|textbf|mathrm|mathbf)\s*\{(.*)\}', t) or re.fullmatch(r'\$(.*)\$', t) or re.fullmatch(r'\((.*)\)', t)
        if m:
            t = m.group(1).strip()
    t = t.rstrip('.').strip()
    return t.upper() if re.fullmatch(r'[A-Ja-j]', t) else None
g = subprocess.run(['gcloud', 'storage', 'cat', out + '/chunk-*.jsonl.gz'], capture_output=True, timeout=1200)
if g.returncode:
    print('FAILED cat samples ' + ' '.join(g.stderr.decode(errors='replace').split())[-300:]); sys.exit(1)
letter_pp, disagree = {}, {}
for line in gzip.decompress(g.stdout).decode().splitlines():
    if not line.strip():
        continue
    rec = json.loads(line)
    if rec['problem_id'] in letter_pp:
        print('FAILED duplicate graded problem ' + rec['problem_id'][:80]); sys.exit(1)
    ok = [letter(x.get('predicted')) == rec['answer'] for x in rec['samples']]
    letter_pp[rec['problem_id']] = [sum(ok), len(ok)]
    src = SOURCES.get(rec['problem_id'].split('-', 1)[0])
    disagree[src] = disagree.get(src, 0) + sum(a != bool(x.get('correct')) for a, x in zip(ok, rec['samples']))
if set(letter_pp) != set(per_problem) or any(letter_pp[k][1] != per_problem[k][2] for k in per_problem):
    print('FAILED graded samples do not match the chunk counts'); sys.exit(1)
benchmarks = {}
for src, c in sorted(counts.items()):
    pp = [v for pid, v in per_problem.items() if SOURCES.get(pid.split('-', 1)[0]) == src]
    if not pp or len(pp) != c['problems'] or sum(v[2] for v in pp) != c['samples']:
        print('FAILED per-problem counts do not match per-source counts for ' + src); sys.exit(1)
    acc = [v[0] / v[2] for v in pp]
    mean = sum(acc) / len(acc)
    se = math.sqrt(sum((a - mean) ** 2 for a in acc) / (len(acc) - 1) / len(acc)) if len(acc) > 1 else 0.0
    benchmarks[src] = dict(problems=len(pp), samples=c['samples'], samples_per_problem=c['samples'] // len(pp),
                           correct=c['correct'], accuracy=c['correct'] / c['samples'], accuracy_se=se,
                           pass_at_n=sum(1 for v in pp if v[0]) / len(pp), all_n_correct=sum(1 for v in pp if v[0] == v[2]) / len(pp),
                           format_valid=c['valid'] / c['samples'], truncated=c['truncated'] / c['samples'],
                           mean_completion_tokens=c['completion_tokens'] / c['samples'])
    lp = [v for pid, v in letter_pp.items() if SOURCES.get(pid.split('-', 1)[0]) == src]
    lacc = [v[0] / v[1] for v in lp]
    lmean = sum(lacc) / len(lacc)
    lse = math.sqrt(sum((a - lmean) ** 2 for a in lacc) / (len(lacc) - 1) / len(lacc)) if len(lacc) > 1 else 0.0
    benchmarks[src].update(letter_correct=sum(v[0] for v in lp), letter_accuracy=sum(v[0] for v in lp) / c['samples'],
                           letter_accuracy_se=lse, scorer_disagreements=disagree.get(src, 0))
reasons = {}
for p in parts.values():
    for r, n in p['invalid_reasons'].items():
        reasons[r] = reasons.get(r, 0) + n
conv = cat(out + '/conversion-*.json')
s = tot['samples']
summary = dict(
    problems=len(per_problem), samples=s, protocol_sha256=sorted({p['protocol_sha256'] for p in parts.values()}),
    labels=sorted({p['label'] for p in parts.values()}), benchmarks=benchmarks, format_valid=tot['valid'] / s,
    truncated=tot['truncated'] / s, mean_completion_tokens=tot['completion_tokens'] / s, timeouts=tot['timeouts'],
    eos_appended=tot['eos_appended'], invalid_reasons=dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8]),
    conversion=sorted({json.dumps({k: c.get(k) for k in ('checkpoint', 'checkpoint_metadata_sha256', 'converted', 'max_abs_diff',
                                                          'tensors_differing')}, sort_keys=True) for c in conv}),
    per_problem=per_problem, per_problem_letter=letter_pp)
text = json.dumps(summary, separators=(',', ':'))
r = subprocess.run(['gcloud', 'storage', 'cp', '-q', '-', out + '/summary.json'], input=text, text=True, capture_output=True,
                   timeout=300)
if r.returncode:
    print('FAILED summary upload ' + ' '.join(r.stderr.split())[-300:]); sys.exit(1)
print('SUMMARY ' + text)
