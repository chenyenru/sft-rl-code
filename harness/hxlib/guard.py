"""PreToolUse policy guard. Every rule cites where it comes from (see harness/POLICIES.md).

check(tool, tool_input, ctx) returns None (no opinion), ('ask', why) or ('deny', why). In orchestrator mode (headless,
no human present) every 'ask' becomes 'deny'. The guard parses shell commands with shlex, so quoted text such as a
commit message or a grep pattern is not mistaken for a command; `gcloud ... tpu-vm ssh --command "..."` is checked
again as a command that runs on the TPU VM in that zone.
"""
import os
import re
import shlex
import subprocess

from . import store

OPS = {';', '&&', '||', '|', '&', '\n', '|&', ';;', '(', ')'}
WRAPPERS = {'sudo', 'nohup', 'time', 'nice', 'exec', 'command', 'builtin', 'xargs', 'stdbuf'}
READERS = {'cat', 'head', 'tail', 'less', 'more', 'base64', 'xxd', 'od', 'strings', 'cp', 'scp', 'rsync', 'grep', 'rg',
           'awk', 'sed', 'vim', 'vi', 'nano', 'curl', 'jq', 'python', 'python3', 'tar', 'zip', 'gpg', 'source', '.'}
SECRET_VARS = ('CLAUDE_CODE_OAUTH_TOKEN', 'ANTHROPIC_API_KEY', 'WANDB_API_KEY', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN',
               'GOOGLE_APPLICATION_CREDENTIALS', 'OPENAI_API_KEY', 'NRP_API_KEY')
CRED_RE = re.compile(
    r'(\.netrc$|application_default_credentials\.json$|/\.config/gcloud/(credentials\.db|access_tokens\.db|legacy_credentials)'
    r'|/\.ssh/(?!.*\.pub$)(?!known_hosts)(?!config$)[^/]+$|(^|/)[^/]*\.env$|(^|/)\.env(\.|$)|sftrl-harness/env$'
    r'|/\.git-credentials$|/\.docker/config\.json$|/\.huggingface/token$|/huggingface/token$|/\.config/gh/hosts\.yml$'
    r'|/proc/[^/]+/environ$)')
MULTI_REGION = {'us', 'eu', 'asia', 'nam4', 'eur4', 'asia1', 'eur5', 'eur7', 'eur8', 'us-central1+us-east1'}


def _expand(p, cwd=None):
  p = os.path.expanduser(os.path.expandvars(p))
  if cwd and not os.path.isabs(p):
    p = os.path.join(cwd, p)
  return os.path.normpath(p)


def is_credential_path(p, cwd=None):
  return bool(CRED_RE.search(_expand(p, cwd)))


def tokenize(cmd):
  lex = shlex.shlex(cmd, posix=True, punctuation_chars=';&|()<>')
  lex.whitespace_split = True
  lex.commenters = ''
  try:
    return list(lex)
  except ValueError:  # unbalanced quotes: fall back to a plain split so rules still see the words
    return cmd.split()


def segments(cmd):
  seg, out = [], []
  for t in tokenize(cmd.replace('\n', ' ; ')):
    if t in OPS:
      if seg:
        out.append(seg)
      seg = []
    else:
      seg.append(t)
  if seg:
    out.append(seg)
  return out


def strip_prefix(seg):
  i = 0
  while i < len(seg):
    t = seg[i]
    if re.match(r'^[A-Za-z_][A-Za-z0-9_]*=', t):
      i += 1
    elif os.path.basename(t) in WRAPPERS:
      i += 1
    elif os.path.basename(t) == 'timeout':
      i += 1
      while i < len(seg) and (seg[i].startswith('-') or re.match(r'^\d+[smhd]?$', seg[i])):
        i += 1
    elif os.path.basename(t) == 'env':
      i += 1
      while i < len(seg) and (seg[i].startswith('-') or '=' in seg[i]):
        i += 1
      if i == len(seg):
        return ['env']
    else:
      break
  return seg[i:]


def flag(args, name):
  for i, a in enumerate(args):
    if a == name and i + 1 < len(args):
      return args[i + 1]
    if a.startswith(name + '='):
      return a[len(name) + 1:]
  return None


def words(args):
  """Positional words, skipping --flag=value and the value of known value-taking flags."""
  out, skip = [], False
  takes = {'--zone', '--project', '--worker', '--command', '--ssh-key-file', '--accelerator-type', '--version',
           '--runtime-version', '--node-id', '--location', '--format', '--region', '-o', '--soft-delete-duration'}
  for a in args:
    if skip:
      skip = False
      continue
    if a.startswith('-'):
      if a in takes:
        skip = True
      continue
    out.append(a)
  return out


def region_of(zone):
  return zone.rsplit('-', 1)[0] if zone and zone.count('-') >= 2 else zone


class Ctx:
  def __init__(self, cfg=None, reg=None, orchestrator=None, cwd=None, active_units=None):
    self.cfg = cfg if cfg is not None else store.config()
    self.reg = reg if reg is not None else store.registry()
    self.orchestrator = store.orchestrator_mode() if orchestrator is None else orchestrator
    self.cwd = cwd or os.getcwd()
    self._active = active_units  # tests inject {unit: state}

  def unit_active(self, unit):
    if self._active is not None:
      return self._active.get(unit) == 'active'
    try:
      return subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True,
                            timeout=10).stdout.strip() == 'active'
    except (OSError, subprocess.TimeoutExpired):
      return True  # cannot tell: assume running, which is the safe reading for state edits

  def buckets(self):
    return self.cfg.get('buckets', {})

  def user(self):
    return self.cfg.get('user', 'rebecca')

  def known_units(self):
    units = {e.get('unit') for e in self.reg.values() if e.get('unit')}
    return units | set(self.cfg.get('orchestrator_units', []))


def worst(results):
  results = [r for r in results if r]
  for kind in ('deny', 'ask'):
    for r in results:
      if r[0] == kind:
        return r
  return None


# ---------------------------------------------------------------- rules

def bucket_rule(op, paths, args, ctx, remote_zone):
  """op: storage verb; paths: positional words after it; args: every argument (for flags)."""
  gs = [a for a in paths if a.startswith('gs://')]
  names = {a[5:].split('/')[0] for a in gs}
  if op == 'mount' and paths:  # gcsfuse BUCKET MOUNTPOINT
    names = {paths[0]}
    gs = [paths[0]]
  known = ctx.buckets()
  if remote_zone is None:
    return ('deny', 'No Cloud Storage calls from the controller (memory vis-della-no-bucket-reads; egress is billed). '
                    'Run bucket work on a TPU VM in the bucket\'s region through `gcloud compute tpus tpu-vm ssh --zone=... '
                    '--command "..."` and bring back only a short line.')
  for n in names:
    if n not in known:
      return ('deny', f'Bucket {n} is not in harness/config.json "buckets", so its region is unknown. '
                      'Never copy across regions (AGENTS.md, cluster guide Cost rule 8); add the bucket with its region first.')
    if remote_zone != '?' and known[n] != region_of(remote_zone):
      return ('deny', f'Cross-region bucket access: bucket {n} is in {known[n]}, the TPU VM is in {remote_zone}. '
                      'No cross-region transfers (AGENTS.md "Cloud Storage", cluster guide Cost rules 2 and 8).')
  if remote_zone == '?' and gs:
    return ('deny', 'tpu-vm ssh without --zone: pass --zone so the guard can check the bucket and the VM share a region.')
  if op in ('cp', 'mv', 'rsync') and len(gs) >= 2 and len(gs) == len(paths):
    return ('deny', 'Bucket-to-bucket copy. Do not transfer data between buckets or process data inside a bucket; '
                    'write from the VM instead (cluster guide Cost rule 5).')
  if op in ('rm',) or (op == 'rsync' and any(a in ('-d', '--delete-unmatched-destination-objects') for a in args)):
    return ('ask', 'Deleting bucket objects is irreversible. Retention keeps the latest two verified checkpoints, all '
                   'unverified ones and anything an active run needs (AGENTS.md "Checkpoints").')
  return None


def gcloud_rule(args, ctx, remote_zone):
  w = words(args)
  while w and w[0] in ('alpha', 'beta'):
    w = w[1:]
  if w[:1] == ['storage']:
    if w[1:3] == ['buckets', 'create']:
      return buckets_create_rule(args, w, ctx)
    return bucket_rule(w[1] if len(w) > 1 else '', w[2:], args, ctx, remote_zone)
  if w[:2] == ['compute', 'tpus']:
    kind, verb = (w[2:3] or [''])[0], (w[3:4] or [''])[0]
    if kind == 'tpu-vm' and verb == 'ssh':
      cmd = flag(args, '--command')
      zone = flag(args, '--zone') or '?'
      if cmd:
        return worst([check_command(cmd, ctx, remote_zone=zone), pull_rule(cmd, ctx)])
      return None
    if kind == 'tpu-vm' and verb == 'scp':
      paths = w[4:]
      if paths and ':' in paths[0] and not paths[0].startswith(('/', '.', '~')):
        return ('deny', 'scp from a TPU to the controller is billed internet egress (~$0.12/GB; the egress shim refuses it '
                        'too). Have the TPU write outputs to the regional bucket and send back one status line '
                        '(MIGRATION-VIS-DELLA.md section 5).')
      return None
    if kind in ('tpu-vm', 'queued-resources') and verb in ('delete', 'stop'):
      return ('ask', f'`gcloud compute tpus {kind} {verb}` releases capacity. Never stop or delete Jobman capacity holds; '
                     'that is the user\'s decision (memory keep-capacity-requests-reassign-only, MIGRATION-VIS-DELLA.md).')
    if kind in ('tpu-vm', 'queued-resources') and verb == 'create':
      name = (w[4:5] or [''])[0]
      acc = flag(args, '--accelerator-type') or ''
      if ctx.orchestrator:
        return ('deny', 'Do not provision new TPUs (AGENTS.md "Capacity and recovery"); use existing Jobman capacity.')
      tpu_name = flag(args, '--node-id') if kind == 'queued-resources' else name
      if tpu_name and not tpu_name.startswith(f'{ctx.user()}-{acc}-'):
        return ('deny', f'TPU VM names must be {{user}}-{{accelerator}}-{{suffix}}, e.g. {ctx.user()}-{acc or "v6e-32"}-exp1 '
                        '(cluster guide "Job Requirements").')
      return ('ask', 'Provisioning a TPU costs money and AGENTS.md says not to provision for recovery. Confirm.')
  return None


DUMPERS = {'cat', 'zcat', 'bzcat', 'xzcat', 'base64', 'xxd', 'od', 'strings', 'dd', 'less', 'more'}


def pipelines(cmd):
  """[[cmd tokens, ...] per pipeline], splitting chains on ; && || & and pipes on |."""
  out, pipe, seg = [], [], []
  for t in tokenize(cmd.replace('\n', ' ; ')):
    if t in (';', '&&', '||', '&', ';;'):
      if seg:
        pipe.append(seg)
      if pipe:
        out.append(pipe)
      pipe, seg = [], []
    elif t in ('|', '|&'):
      if seg:
        pipe.append(seg)
      seg = []
    elif t not in ('(', ')'):
      seg.append(t)
  if seg:
    pipe.append(seg)
  if pipe:
    out.append(pipe)
  return out


def _count(args, opt):
  v = flag(args, opt)
  if v is None:
    for a in args:
      m = re.match(rf'^{opt}(\d+)$', a) or (re.match(r'^-(\d+)$', a) if opt == '-n' else None)
      if m:
        v = m.group(1)
  try:
    return int(str(v).lstrip('+')) if v is not None else None
  except ValueError:
    return None


def pull_rule(remote_cmd, ctx):
  """SSH output that comes back to the controller is billed egress. Flag pipelines that end in a bulk dump of a file."""
  cap = int(ctx.cfg.get('ssh_output_cap_bytes', 65536))
  for pipe in pipelines(remote_cmd):
    last = strip_prefix(pipe[-1])
    if not last or any(t in ('>', '>>') for t in pipe[-1]):
      continue
    prog, args = os.path.basename(last[0]), last[1:]
    files = [a for a in words(args) if not a.startswith('-')]
    big = None
    if prog in DUMPERS and files:
      big = f'`{prog} {files[0]}` sends the whole file back'
    elif prog == 'tar' and args and re.match(r'^-?[a-zA-Z]*c', args[0]):
      out = (args[1] if len(args) > 1 else '-') if 'f' in args[0] else (flag(args, '-f') or flag(args, '--file') or '-')
      if out == '-':
        big = 'a tar stream to stdout sends whole directories back'
    elif prog in ('tail', 'head'):
      n = _count(args, '-n')
      c = _count(args, '-c')
      if c is not None and c <= cap:
        continue
      if '-f' in args or '-F' in args or (c is not None and c > cap) or (n is not None and n > 200):
        big = f'`{prog} {" ".join(args)}` returns more than a short tail'
    elif prog == 'journalctl' and _count(args, '-n') is None:
      big = '`journalctl` without -n returns the whole journal'
    elif prog in ('gsutil', 'gcloud') and 'cat' in words(args):
      big = 'a bucket object streamed back through SSH crosses the internet'
    if big:
      return ('ask', f'{big}. SSH output returning to this controller is billed egress (~$0.12/GB). Cap it with '
                     f'`| head -c {cap}` or `tail -n 50`, or have the TPU summarize and print one line '
                     '(MIGRATION-VIS-DELLA.md section 5: 64 KB per status read).')
  return None


def buckets_create_rule(args, w, ctx):
  if ctx.orchestrator:
    return ('deny', 'The orchestrator does not create buckets.')
  name = (w[3:4] or [''])[0].removeprefix('gs://').strip('/')
  loc = (flag(args, '--location') or '').lower()
  if not loc or loc in MULTI_REGION or '+' in loc:
    return ('deny', 'Buckets must be single-region, in the TPU VMs\' region (cluster guide Cost rules 2 and 4); pass --location=<region>.')
  if not name.startswith(f'{ctx.user()}-'):
    return ('deny', f'Bucket names must be {{user}}-{{bucket_name}}, e.g. {ctx.user()}-data (cluster guide "Job Requirements").')
  if flag(args, '--soft-delete-duration') not in ('0', '0s', '0d'):
    return ('deny', 'Disable soft delete: add --soft-delete-duration=0 (cluster guide Cost rule 3).')
  return ('ask', f'Create bucket gs://{name} in {loc}?')


def gsutil_rule(args, ctx, remote_zone):
  w = words(args)
  return bucket_rule(w[0] if w else '', w[1:], args, ctx, remote_zone)


def jobman_rule(args, ctx):
  w = words(args)
  if w[:1] == ['cancel']:
    return ('ask', '`jobman cancel` can delete a capacity request still waiting for capacity '
                   '(memory keep-capacity-requests-reassign-only). Reassign instead.')
  if w[:2] == ['queue', 'stop']:
    return ('deny' if ctx.orchestrator else 'ask',
            '`jobman queue stop` drains work and deletes capacity. Never stop or delete Jobman holds; the user decides '
            '(memory jobman-stopped-20261113: hard-kill was chosen to keep holds).')
  if w[:2] == ['checkpoint', 'publish'] or (w[:1] == ['checkpoint'] and 'publish' in w):
    return ('deny', 'Never publish anything to Hugging Face (user, 2026-10-09; memory never-publish-to-huggingface).')
  return None


def hf_rule(prog, args, full):
  if prog in ('huggingface-cli', 'hf') and any(a in ('upload', 'upload-large-folder', 'repo') for a in words(args)):
    return ('deny', 'Never publish anything to Hugging Face (user, 2026-10-09).')
  if re.search(r'push_to_hub|upload_folder|upload_large_folder|HfApi\([^)]*\)\.(upload|create_repo)|create_repo\(', full):
    return ('deny', 'Never publish anything to Hugging Face (user, 2026-10-09).')
  return None


def systemctl_rule(args, ctx):
  w = words(args)
  if not w:
    return None
  verb, units = w[0], [u if u.endswith(('.service', '.timer')) else u + '.service' for u in w[1:]]
  protected = set(ctx.cfg.get('protected_units', []))
  if verb in ('stop', 'disable', 'kill', 'mask') and protected & set(units):
    return ('deny' if ctx.orchestrator else 'ask',
            f'{sorted(protected & set(units))} run Jobman recovery and the board for every experiment; stopping them is '
            'the user\'s call (memory jobman-stopped-20261113).')
  if ctx.orchestrator and verb in ('start', 'enable', 'restart', 'reload-or-restart', 'try-restart', 'reenable', 'unmask'):
    unknown = [u for u in units if u not in ctx.known_units() and u not in protected]
    if unknown:
      return ('deny', f'{unknown} is not a supervisor registered in harness/experiments.json. Register the experiment '
                      '(through a ready plan item and `hx plan start`) before starting its unit.')
  return None


def git_rule(args, ctx):
  w = words(args)
  if w[:1] != ['push']:
    return None
  force = any(a in ('-f', '--force', '--force-with-lease', '--mirror', '--delete', '-d') or a.startswith('--force')
              for a in args) or any(r.startswith('+') or r.startswith(':') for r in w[1:])
  if force:
    return ('deny' if ctx.orchestrator else 'ask', 'Force pushes and remote branch deletions rewrite shared history.')
  if not ctx.orchestrator:
    return None
  refs = w[2:] if len(w) > 2 else []
  if not refs:
    try:
      refs = [subprocess.run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], capture_output=True, text=True, cwd=ctx.cwd,
                             timeout=10).stdout.strip()]
    except (OSError, subprocess.TimeoutExpired):
      refs = ['?']
  dests = [r.split(':')[-1].removeprefix('refs/heads/') for r in refs]
  bad = [d for d in dests if not d.startswith('harness/')]
  if bad:
    return ('deny', f'The orchestrator pushes only harness/* branches (not {bad}); the user merges into main. '
                    'Commit and push to main only when the user asks (HANDOFF rules).')
  return None


def rm_rule(args, ctx):
  rec = any(re.match(r'^-[a-zA-Z]*[rR]', a) or a == '--recursive' for a in args)
  targets = [a for a in args if not a.startswith('-')]
  hits = [t for t in targets if re.search(r'(^|/)(runs|results|checkpoints?|controller|experiments)(/|$)|supervisor-state', t)
          or _expand(t, ctx.cwd) in (os.path.expanduser('~'), str(store.REPO))]
  if hits and (rec or any('supervisor-state' in h for h in hits)):
    return ('ask', f'Deleting {hits}: run folders hold supervisor state, results and evidence.')
  return None


def state_write_rule(path, ctx):
  path = _expand(path, ctx.cwd)
  if path.endswith('supervisor-state.json'):
    for key, e in ctx.reg.items():
      sp = e.get('status_path') or ''
      if sp and os.path.dirname(sp) == os.path.dirname(path) and e.get('unit') and ctx.unit_active(e['unit']):
        return ('deny', f'{e["unit"]} is running. Stop it, copy supervisor-state.json to supervisor-state.json.bak-<date>-<why>, '
                        'edit, then start it (HANDOFF "Editing state"). Never edit state while the service runs.')
  if ctx.orchestrator and path == str(store.HARNESS / 'plan.json'):
    return ('deny', 'Change the plan with `harness/hx.py plan ...` (propose, start, set); it enforces the budget and keeps '
                    '`ready` for the user.')
  if ctx.orchestrator and path in (str(store.HARNESS / 'config.json'), str(store.REPO / '.claude' / 'settings.json')) \
     or ctx.orchestrator and path.startswith(str(store.HARNESS / 'hxlib')):
    return ('deny', 'The orchestrator does not edit the harness, its config or its hooks.')
  return None


def redirect_targets(seg):
  out = []
  for i, t in enumerate(seg):
    if t in ('>', '>>', '>|') and i + 1 < len(seg):
      out.append(seg[i + 1])
  return out


def segment_rule(seg, ctx, remote_zone, full):
  results = [state_write_rule(t, ctx) for t in redirect_targets(seg)]
  cmd = strip_prefix([t for t in seg if t not in ('>', '>>', '>|', '<')])
  if not cmd:
    return worst(results)
  prog, args = os.path.basename(cmd[0]), cmd[1:]
  # secrets
  if prog in ('printenv', 'env', 'set', 'export', 'declare') and (not args or args in (['-p'], ['-x'])):
    results.append(('deny', 'Dumping the environment would print tokens (never read credentials; AGENTS.md, MIGRATION ground rules).'))
  if any(v in t for t in cmd for v in SECRET_VARS) and prog not in ('unset',):
    results.append(('deny', 'Commands may not reference token variables (never read or print credentials).'))
  if prog in READERS or prog == 'tee':
    for a in args:
      if not a.startswith('-') and is_credential_path(a, ctx.cwd) and not (prog == 'source' and remote_zone is not None):
        results.append(('deny', f'{a} holds credentials. Never read, print or copy credential files; diagnose auth from '
                                'error messages (MIGRATION-VIS-DELLA.md ground rules, memory never-read-credential-files).'))
  if prog == 'gcloud':
    results.append(gcloud_rule(args, ctx, remote_zone))
  elif prog == 'gsutil':
    results.append(gsutil_rule(args, ctx, remote_zone))
  elif prog == 'jobman' or cmd[0].endswith('/jobman'):
    results.append(jobman_rule(args, ctx))
  elif prog == 'systemctl':
    results.append(systemctl_rule(args, ctx))
  elif prog == 'git':
    results.append(git_rule(args, ctx))
  elif prog == 'rm':
    results.append(rm_rule(args, ctx))
  elif prog in ('sed', 'perl') and any(a.startswith('-i') or a.startswith('-pi') for a in args):
    results += [state_write_rule(a, ctx) for a in args if not a.startswith('-')]
  elif prog in ('tee', 'truncate'):
    results += [state_write_rule(a, ctx) for a in args if not a.startswith('-')]
  elif prog in ('cp', 'mv', 'install') and len(words(args)) >= 2:
    results.append(state_write_rule(words(args)[-1], ctx))
  elif prog in ('gcsfuse',):
    results.append(bucket_rule('mount', words(args), args, ctx, remote_zone))
  results.append(hf_rule(prog, args, ' '.join(cmd)))
  return worst(results)


def check_command(cmd, ctx, remote_zone=None):
  results = []
  for seg in segments(cmd):
    results.append(segment_rule(seg, ctx, remote_zone, cmd))
  # python one-liners that talk to Cloud Storage from the controller
  if remote_zone is None and re.search(r'storage\.Client\(|from google\.cloud import storage', cmd):
    results.append(('deny', 'No Cloud Storage client calls from the controller (memory vis-della-no-bucket-reads).'))
  return worst(results)


def check(tool, tool_input, ctx=None):
  ctx = ctx or Ctx()
  tool_input = tool_input or {}
  if tool == 'Bash':
    r = check_command(tool_input.get('command', ''), ctx)
  elif tool in ('Read', 'NotebookRead'):
    p = tool_input.get('file_path') or tool_input.get('notebook_path') or ''
    r = ('deny', f'{p} holds credentials; never read credential files.') if p and is_credential_path(p, ctx.cwd) else None
  elif tool == 'Grep':
    p = tool_input.get('path') or ''
    r = ('deny', f'{p} holds credentials; never read credential files.') if p and is_credential_path(p, ctx.cwd) else None
  elif tool in ('Edit', 'Write', 'MultiEdit', 'NotebookEdit'):
    p = tool_input.get('file_path') or tool_input.get('notebook_path') or ''
    r = state_write_rule(p, ctx) if p else None
    if not r and p and is_credential_path(p, ctx.cwd):
      r = ('deny', f'{p} holds credentials; the user edits credential files.')
  else:
    r = None
  if r and r[0] == 'ask' and ctx.orchestrator:
    r = ('deny', r[1] + ' (No human is present in a headless orchestrator run: notify the user instead.)')
  return r
