"""CPU test fakes shared by the science and code suite tests (no TPU, no bucket, no network): a character-level tokenizer and
vLLM, a gcloud storage stand-in that maps gs:// to a local directory, a Math-Verify stub, and a scanner for benchmark text.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import types


def sha(b):
  return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


class FakeTok:
  """Char-level stand-in: <bos> -> 2, <eos> -> 1, other characters -> ord + 10."""

  def encode(self, text, add_special_tokens=False):
    assert not add_special_tokens
    ids = []
    while text:
      if text.startswith('<bos>'):
        ids.append(2)
        text = text[5:]
      elif text.startswith('<eos>'):
        ids.append(1)
        text = text[5:]
      else:
        ids.append(ord(text[0]) + 10)
        text = text[1:]
    return ids

  def decode(self, ids, skip_special_tokens=False):
    assert not skip_special_tokens
    return ''.join('<bos>' if i == 2 else '<eos>' if i == 1 else chr(i - 10) for i in ids)


def science_body(k):
  if k % 5 == 0:
    return f'reason {k}</think><answer>no box here</answer>'
  return f'reason {k}</think><answer>\\boxed{{{"ABCD"[k % 4]}}}</answer>'


class FakeLLM:
  """Records every engine it is built with; answers deterministically from the prompt ids. body(k) -> completion text."""
  built = []
  body = staticmethod(science_body)

  def __init__(self, **kw):
    FakeLLM.built.append(kw)
    self.tok = FakeTok()
    self.prompts = []

  def get_tokenizer(self):
    return self.tok

  def generate(self, prompts, sampling_params, use_tqdm=False):
    outs = []
    for p, sp in zip(prompts, sampling_params):
      ids = p['prompt_token_ids']
      self.prompts.append(ids)
      key = sha(json.dumps(ids))
      samples = []
      for i in range(sp.n):
        k = int(key[i % 60:i % 60 + 4], 16)
        body = self.tok.encode(FakeLLM.body(k))
        if k % 3 == 0:   # truncated
          samples.append(types.SimpleNamespace(token_ids=body[:50], finish_reason='length', stop_reason=None))
        elif k % 3 == 1:   # stopped, <eos> kept in token_ids
          samples.append(types.SimpleNamespace(token_ids=body + [1], finish_reason='stop', stop_reason=None))
        else:   # stopped, <eos> left out (generate.py appends it)
          samples.append(types.SimpleNamespace(token_ids=body, finish_reason='stop', stop_reason=None))
      outs.append(types.SimpleNamespace(prompt_token_ids=list(ids), outputs=samples))
    return outs


class FakeSamplingParams:
  def __init__(self, **kw):
    assert 'seed' not in kw and 'top_k' not in kw and 'min_p' not in kw
    self.__dict__.update(kw)


def fake_vllm():
  m = types.ModuleType('vllm')
  m.LLM, m.SamplingParams = FakeLLM, FakeSamplingParams
  return m


GCLOUD = r'''
import glob, json, os, shutil, sys
root = os.environ['FAKE_GCS_ROOT']
args = sys.argv[1:]
with open(os.path.join(root, '.calls.jsonl'), 'a') as f:
  f.write(json.dumps(args) + '\n')
assert args[0] == 'storage', args
op, rest = args[1], [a for a in args[2:] if a != '-q']
def local(uri):
  assert uri.startswith('gs://'), uri
  return os.path.join(root, uri[5:])
def matches(pattern):
  return sorted(p for p in glob.glob(local(pattern)) if os.path.isfile(p))
def none(pattern):
  sys.stderr.write('ERROR: (gcloud.storage.%s) One or more URLs matched no objects.\n' % op)
  sys.exit(1)
if op == 'cp':
  pre = '--if-generation-match=0' in rest
  src, dst = [a for a in rest if not a.startswith('--')]
  if src == '-':
    data = sys.stdin.buffer.read()
  elif src.startswith('gs://'):
    if not os.path.exists(local(src)):
      none(src)
    data = open(local(src), 'rb').read()
  else:
    data = open(src, 'rb').read()
  if dst.startswith('gs://'):
    p = local(dst)
    if pre and os.path.exists(p):
      sys.stderr.write('ERROR: HTTPError 412: At least one of the pre-conditions you specified did not hold. Precondition Failed\n')
      sys.exit(1)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + '.uploading'
    open(tmp, 'wb').write(data)
    os.replace(tmp, p)
  else:
    open(dst, 'wb').write(data)
elif op == 'ls':
  got = matches(rest[0])
  if not got:
    none(rest[0])
  print('\n'.join('gs://' + os.path.relpath(p, root) for p in got))
elif op == 'cat':
  got = matches(rest[0])
  if not got:
    none(rest[0])
  for p in got:
    sys.stdout.buffer.write(open(p, 'rb').read())
else:
  sys.exit('fake gcloud: unsupported ' + op)
'''

MATH_VERIFY = r'''
import re
def parse(s):
  m = re.fullmatch(r'\\boxed\{(.*)\}', s.strip(), re.S)
  return [m.group(1).strip()] if m else []
def verify(gold, pred):
  return bool(gold) and bool(pred) and gold[0] == pred[0]
'''


def install_fake_gcloud(tmp, monkeypatch):
  """A gcloud on PATH whose `storage` commands work on <tmp>/gcs; returns that directory."""
  bin_dir, root = tmp / 'fakebin', tmp / 'gcs'
  bin_dir.mkdir()
  root.mkdir()
  g = bin_dir / 'gcloud'
  g.write_text(f'#!{sys.executable}\n' + GCLOUD)
  g.chmod(g.stat().st_mode | stat.S_IEXEC)
  monkeypatch.setenv('PATH', f'{bin_dir}{os.pathsep}{os.environ["PATH"]}')
  monkeypatch.setenv('FAKE_GCS_ROOT', str(root))
  return root


def install_math_verify_stub(tmp, monkeypatch):
  d = tmp / 'stubs' / 'math_verify'
  d.mkdir(parents=True)
  (d / '__init__.py').write_text(MATH_VERIFY)
  monkeypatch.setenv('PYTHONPATH', str(tmp / 'stubs') + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))


def launcher_starts(suite, tmp, monkeypatch, layout):
  """launcher/supervisor.py with this suite: builds the bundle, then starts the worker of group 0 on a faked placement (SSH
  faked). Returns (supervisor, the task JSON sent to the host, the bundle's {name: bytes})."""
  import importlib.util  # pylint: disable=import-outside-toplevel
  import io  # pylint: disable=import-outside-toplevel
  import re  # pylint: disable=import-outside-toplevel
  import subprocess  # pylint: disable=import-outside-toplevel
  import tarfile  # pylint: disable=import-outside-toplevel
  path = Path(__file__).resolve().parents[1] / 'launcher' / 'supervisor.py'
  spec = importlib.util.spec_from_file_location(f'base_eval_supervisor_{suite.NAME}_{layout}', path)
  S = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(S)
  sent = []

  def ssh(p, command, timeout=300, stdin=None, check=True):  # pylint: disable=unused-argument
    sent.append((command, stdin))
    m = re.search(r'echo (\S+)$', command)
    return subprocess.CompletedProcess([], 0, stdout=m.group(1) if m else '', stderr='')

  monkeypatch.setattr(S, 'ssh', ssh)
  sup = S.Supervisor(suite, 'test-exp', layout=layout, run_dir=tmp)
  p = dict(session='abc', run='/run/x', src='/src/x', layout=dict(sup.layout), zone=S.ZONE, tpu_name='rebecca-x', claim=dict(run_id='r'),
           groups={str(g): dict(g=g, chips=chips, phase='WAITING', jobs={}, next_seq=0, restarts=0) for g, chips in enumerate(sup.layout['groups'])})
  sup.start_group(p, 0)
  with tarfile.open(fileobj=io.BytesIO(sup.bundle['tar'])) as t:
    bundle = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
  return sup, json.loads(sent[-1][1]), bundle


def stage(files, src):
  for rel, b in files.items():
    (src / rel).parent.mkdir(parents=True, exist_ok=True)
    (src / rel).write_bytes(b)
  return src


def needles(rows, sources):
  """{problem_id: [substrings]}: pieces of each problem of the given sources (question head and long options) in the forms they
  would take inside a JSON file (raw, ASCII-escaped, unicode kept)."""
  out = {}
  for r in rows:
    if r['source'] not in sources:
      continue
    question = r['problem'].split('\n\n(A) ', 1)[0]
    pieces = [question[:60]] if len(question) >= 30 else [question]
    pieces += [line[4:] for line in r['problem'].split('\n') if line[:1] == '(' and line[2:4] == ') ' and len(line) >= 30]
    forms = set()
    for p in pieces:
      forms |= {p, json.dumps(p)[1:-1], json.dumps(p, ensure_ascii=False)[1:-1]}
    out[r['problem_id']] = sorted(forms)
  return out


def leaked(blob, needle_map):
  """Problem ids whose text appears in blob (bytes; gzip members are decompressed first). Only ids are returned."""
  if blob[:2] == b'\x1f\x8b':
    blob = gzip.decompress(blob)
  text = blob.decode(errors='replace')
  return sorted(pid for pid, forms in needle_map.items() if any(f in text for f in forms))


def scan_tree(root, needle_map):
  """{relative path: [problem ids]} for every file under root holding any of the problems' text."""
  out = {}
  for p in Path(root).rglob('*'):
    if p.is_file():
      hit = leaked(p.read_bytes(), needle_map)
      if hit:
        out[str(p.relative_to(root))] = hit
  return out
