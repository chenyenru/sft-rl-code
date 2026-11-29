"""PreToolUse policy guard. Every rule cites where it comes from (see harness/POLICIES.md).

check(tool, tool_input, ctx) returns None (no opinion), ('ask', why) or ('deny', why). In orchestrator mode (headless,
no human present) every 'ask' becomes 'deny'.

How shell commands are read. They are tokenized with shlex, so quoted text such as a commit message or a grep pattern
is not mistaken for a command. Each segment is analyzed after:
- dropping shell keywords (`do`, `then`, `!`, `{` ...) and wrappers (`sudo`, `timeout`, `env` ...);
- following `cd` from one segment to the next;
- re-analyzing nested command strings: `bash -c`, `sh -lc`, `eval`, `$(...)` and backticks;
- re-analyzing remote commands as running on that host: `tpu-vm ssh --command`, `tpu-vm ssh VM -- cmd`, plain
  `ssh host cmd`.

A pattern guard cannot be airtight against an agent that tries to evade it. What it aims to catch is every shape a
well-meaning agent plausibly types. In headless runs, a bucket command it could not examine is refused.
"""
import copy
import os
import re
import shlex
import subprocess

from . import store

OPS = {';', '&&', '||', '|', '&', '|&', ';;', '(', ')'}
WRAPPERS = {'sudo', 'nohup', 'time', 'nice', 'exec', 'command', 'builtin', 'stdbuf', 'ionice', 'chrt', 'setsid'}
KEYWORDS = {'do', 'then', 'else', 'elif', 'if', 'while', 'until', '{', '}', '!', 'done', 'fi', 'esac', 'function'}
HEADER_KEYWORDS = {'for', 'select', 'case'}  # `for x in a b` is a header, not a command
SHELLS = {'bash', 'sh', 'zsh', 'dash', 'ksh'}
CODE_RUNNERS = {'python', 'python3', 'node', 'perl', 'ruby', 'ipython'}
READERS = {'cat', 'head', 'tail', 'less', 'more', 'base64', 'xxd', 'od', 'strings', 'cp', 'scp', 'rsync', 'sftp', 'grep',
           'rg', 'awk', 'gawk', 'sed', 'vim', 'vi', 'nano', 'curl', 'wget', 'jq', 'tar', 'zip', 'gzip', 'xz', 'bzip2', 'gpg',
           'openssl', 'source', '.', 'diff', 'cmp', 'sort', 'uniq', 'cut', 'paste', 'comm', 'nl', 'tac', 'rev', 'fold',
           'split', 'zcat', 'nc', 'tee', 'dd', 'install'} | CODE_RUNNERS
TEXT_PROGS = {'grep', 'rg', 'git', 'echo', 'printf', 'awk', 'sed', 'less', 'cat', 'head', 'tail', 'wc', 'find', 'ls', 'jq',
              'sort', 'diff', 'python3', 'python'}
SECRET_VARS = ('CLAUDE_CODE_OAUTH_TOKEN', 'ANTHROPIC_API_KEY', 'WANDB_API_KEY', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN',
               'GOOGLE_APPLICATION_CREDENTIALS', 'OPENAI_API_KEY', 'NRP_API_KEY', 'GITHUB_TOKEN', 'GH_TOKEN')
_CRED_ALTS = [
    r'\.netrc', r'application_default_credentials\.json', r'/\.config/gcloud(?:/[^\s\'"]*)?',
    r'/\.ssh/(?![^\s\'"/]*\.pub\b)(?!known_hosts)(?!config\b)[^\s\'"/]+', r'/[^\s\'"/]*\.env', r'/\.env(?:\.[^\s\'"/]+)?',
    r'sftrl-harness/env', r'/\.git-credentials', r'/\.docker/config\.json', r'/\.huggingface/token', r'/huggingface/token',
    r'/\.config/gh/hosts\.yml', r'/proc/[^/\s]+/environ', r'/\.codex/auth\.json', r'/\.claude/\.credentials\.json',
    r'/\.boto', r'/\.kaggle/kaggle\.json', r'/\.aws/credentials', r'/\.pypirc', r'/\.npmrc', r'/\.config/sftrl-harness/',
]
CRED_DIRS = tuple(os.path.expanduser(d) for d in ('~/.config/gcloud', '~/.ssh', '~/.codex', '~/.aws', '~/.kaggle',
                                                  '~/.docker', '~/.config/gh', '~/.config/sftrl-harness', '~/.huggingface'))
CRED_RE = re.compile(r'(?:^|(?<=[\s\'"=(]))?(?:' + '|'.join(_CRED_ALTS) + r')$')
CRED_IN_TEXT_RE = re.compile(r'(?:' + '|'.join(_CRED_ALTS) + r')(?=$|[\s\'"),;:])')
SECRET_EXPANSION_RE = re.compile(r'\$\{?(?:' + '|'.join(SECRET_VARS) + r')\b|environ\s*\[\s*[\'"](?:' + '|'.join(SECRET_VARS)
                                 + r')|getenv\(\s*[\'"](?:' + '|'.join(SECRET_VARS) + r')')
ENV_DUMP_RE = re.compile(r'print\(\s*(?:dict\()?os\.environ\s*\)|os\.environ\.(?:items|copy|keys|values)\(|json\.dumps\(\s*dict\(os\.environ'
                         r'|pprint\(\s*(?:dict\()?os\.environ|process\.env\s*\)|ENV\.to_h')
HF_PUBLISH_RE = re.compile(r'push_to_hub|upload_folder|upload_large_folder|upload_file\(|HfApi\([^)]*\)\.(?:upload|create_repo)'
                           r'|create_repo\(|create_commit\(')
GCS_IN_CODE_RE = re.compile(r'gs://|storage\.Client\(|from google\.cloud import storage|google\.cloud\.storage|gcsfs|tf\.io\.gfile'
                            r'|storage\.googleapis\.com|storage\.cloud\.google\.com')
GCS_URL_RE = re.compile(r'storage\.googleapis\.com|storage\.cloud\.google\.com|\.storage\.googleapis')
BUCKET_CMD_RE = re.compile(r'\bgsutil\b|\bgcloud\b[^|;&]*\bstorage\b|\bgcsfuse\b')
MULTI_REGION = {'us', 'eu', 'asia', 'nam4', 'eur4', 'asia1', 'eur5', 'eur7', 'eur8', 'us-central1+us-east1'}
VALUE_FLAGS = {'--zone', '--project', '--worker', '--command', '--ssh-key-file', '--accelerator-type', '--version',
               '--runtime-version', '--node-id', '--location', '--format', '--region', '-o', '--soft-delete-duration',
               '--account', '--configuration', '--impersonate-service-account', '--verbosity', '--billing-project',
               '--flags-file', '--trace-token', '--filter', '--limit', '--internal-ip', '--ssh-flag', '--strict-host-key-checking'}
HARNESS_ENV_RE = re.compile(r'(?:^|\s)(?:HARNESS_[A-Z_]+=|unset\s+HARNESS_|env\s+(?:-\S+\s+)*-u\s*HARNESS_|--unset[= ]HARNESS_)')


def _expand(p, cwd=None):
  p = os.path.expanduser(os.path.expandvars(p))
  if cwd and not os.path.isabs(p):
    p = os.path.join(cwd, p)
  return os.path.normpath(p)


def is_credential_path(p, cwd=None):
  return bool(CRED_RE.search(_expand(p, cwd)))


def credential_target(p, cwd=None):
  """A credential file, or a credential folder or anything under one (for cp -r, tar, rsync, grep -r)."""
  e = _expand(p, cwd)
  if e.startswith(os.path.expanduser('~/.ssh/')) and re.search(r'(\.pub|/known_hosts(\.old)?|/google_compute_known_hosts|/config)$', e):
    return False  # public keys and host lists
  return bool(CRED_RE.search(e)) or any(e == d or e.startswith(d + '/') for d in CRED_DIRS)


def inline_code(prog, args):
  """The code an interpreter runs from its arguments: python -c CODE, node/perl/ruby -e CODE."""
  if prog not in CODE_RUNNERS:
    return ''
  for i, a in enumerate(args):
    if a in ('-c', '-e', '--eval') or re.fullmatch(r'-[a-zA-Z]*[ce]', a):
      return ' '.join(args[i + 1:])
    if not a.startswith('-'):
      return ''  # a script path: what follows are its arguments
  return ''


def mentions_credential(text):
  return bool(CRED_IN_TEXT_RE.search(os.path.expanduser(text)))


FD_REDIRECT_RE = re.compile(r'(^|[\s;&|(])(\d)(?=[<>])')


def tokenize(cmd):
  cmd = FD_REDIRECT_RE.sub(lambda m: f'{m.group(1)}__FD{m.group(2)}__ ', cmd)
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


HEREDOC_RE = re.compile(r'(?<!<)<<(?!<)(-?)\s*(\\?)([\'"]?)([A-Za-z_][A-Za-z0-9_]*)\3')


def unquoted(line, pos):
  """True when position pos of line is outside single and double quotes."""
  single = double = False
  i = 0
  while i < pos:
    ch = line[i]
    if ch == '\\' and not single:
      i += 2
      continue
    if ch == "'" and not double:
      single = not single
    elif ch == '"' and not single:
      double = not double
    i += 1
  return not single and not double


def heredocs(cmd):
  """(command with heredoc bodies removed, [(text before <<, text after it, body, delimiter quoted?)]).

  A body is stdin for the command on its line: data for `git commit -F -` or `cat > f`, but code for `python3 -`,
  `bash`, or `ssh host bash -s`. The caller decides which. A heredoc whose delimiter never appears is not one: its
  lines stay in the command."""
  lines, out, docs, i = cmd.split('\n'), [], [], 0
  while i < len(lines):
    line = lines[i]
    out.append(line)
    pending = [(m, m.group(4), m.group(1) == '-', bool(m.group(3) or m.group(2)))
               for m in HEREDOC_RE.finditer(line) if unquoted(line, m.start())]
    i += 1
    for m, delim, dash, quoted in pending:
      j, body = i, []
      while j < len(lines) and (lines[j].lstrip('\t') if dash else lines[j]) != delim:
        body.append(lines[j])
        j += 1
      if j >= len(lines):  # no closing delimiter: not a heredoc after all
        continue
      docs.append((line[:m.start()], line[m.end():], '\n'.join(body), quoted))
      i = j + 1
  return '\n'.join(out), docs


def split_heredocs(cmd):
  """(command without heredoc bodies, bodies whose $(...) the shell expands)."""
  body_free, docs = heredocs(cmd)
  return body_free, [b for _, _, b, quoted in docs if not quoted]


def substitutions(text):
  """Bodies of $(...) and `...` that the shell would run: outside single quotes (double quotes still expand)."""
  out, i, n, single, double = [], 0, len(text), False, False
  while i < n:
    ch = text[i]
    if ch == '\\' and not single:
      i += 2
      continue
    if ch == "'" and not double:
      single = not single
    elif ch == '"' and not single:
      double = not double
    elif not single and text.startswith('$(', i) and not text.startswith('$((', i):
      depth, j = 1, i + 2
      while j < n and depth:
        depth += {'(': 1, ')': -1}.get(text[j], 0)
        j += 1
      out.append(text[i + 2:j - 1])
      i = j
      continue
    elif not single and ch == '`':
      j = text.find('`', i + 1)
      if j < 0:
        break
      out.append(text[i + 1:j])
      i = j + 1
      continue
    i += 1
  return [b for b in out if b.strip()]


REDIRECTS = {'>', '>>', '>|', '&>', '&>>', '<', '<<', '<<<', '>&', '<&'}


def split_redirects(seg):
  """(tokens without redirections, stdout file targets, whether stdout goes to a file)."""
  toks, targets, stdout_file = [], [], False
  i = 0
  while i < len(seg):
    t = seg[i]
    if t in REDIRECTS:
      m = re.fullmatch(r'__FD(\d)__', toks[-1]) if toks else None
      fd = m.group(1) if m else None
      if fd is not None:
        toks.pop()
      target = seg[i + 1] if i + 1 < len(seg) else ''
      if t in ('>', '>>', '>|', '&>', '&>>') and fd in (None, '1') and not re.fullmatch(r'&?\d', target):
        targets.append(target)
        stdout_file = True
      i += 2
      continue
    toks.append(t)
    i += 1
  return [re.sub(r'^__FD(\d)__$', r'\1', t) for t in toks], targets, stdout_file


def strip_prefix(seg):
  i = 0
  while i < len(seg):
    t = seg[i]
    if t in KEYWORDS:
      i += 1
    elif re.match(r'^[A-Za-z_][A-Za-z0-9_]*=', t):
      i += 1
    elif os.path.basename(t) in WRAPPERS:
      i += 1
    elif os.path.basename(t) in ('timeout', 'flock'):
      i += 1
      while i < len(seg) and (seg[i].startswith('-') or re.match(r'^\d+(\.\d+)?[smhd]?$', seg[i])):
        i += 1
    elif os.path.basename(t) == 'xargs':
      i += 1
      while i < len(seg) and seg[i].startswith('-'):
        i += 2 if seg[i] in ('-I', '-n', '-P', '-d', '-L', '-s') else 1
    elif os.path.basename(t) == 'env':
      i += 1
      while i < len(seg) and (seg[i].startswith('-') or '=' in seg[i]):
        i += 2 if seg[i] in ('-u', '--unset', '-C', '--chdir') else 1
      if i >= len(seg):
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
  for a in args:
    if skip:
      skip = False
      continue
    if a == '--':
      break
    if a.startswith('-'):
      if a in VALUE_FLAGS:
        skip = True
      continue
    out.append(a)
  return out


def after_dashdash(args):
  return args[args.index('--') + 1:] if '--' in args else []


def region_of(zone):
  return zone.rsplit('-', 1)[0] if zone and zone.count('-') >= 2 else zone


def parse_size(v):
  m = re.fullmatch(r'\+?(\d+)\s*([kKmMgGtT]?)(i?[bB])?', str(v or ''))
  if not m:
    return None
  return int(m.group(1)) * {'': 1, 'k': 1024, 'm': 1024 ** 2, 'g': 1024 ** 3, 't': 1024 ** 4}[m.group(2).lower()]


class Ctx:
  def __init__(self, cfg=None, reg=None, orchestrator=None, cwd=None, active_units=None):
    self.cfg = cfg if cfg is not None else store.config()
    self.reg = reg if reg is not None else store.registry()
    self.orchestrator = store.orchestrator_mode() if orchestrator is None else orchestrator
    self.cwd = cwd or os.getcwd()
    self._active = active_units  # tests inject {unit: state}
    self.seen = set()  # rule families that examined something ('bucket')

  def at(self, cwd):
    c = copy.copy(self)
    c.cwd = cwd
    return c

  def unit_active(self, unit):
    if self._active is not None:
      return self._active.get(unit) == 'active'
    try:
      return subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True,
                            timeout=10).stdout.strip() == 'active'
    except (OSError, subprocess.TimeoutExpired):
      return True  # cannot tell: assume running, which is the safe reading for state edits

  def supervisor_live(self, e):
    """A supervisor counts as running when its unit is active or its status file is fresh (units get renamed)."""
    if e.get('unit') and self.unit_active(e['unit']):
      return True
    sp = e.get('status_path')
    if self._active is None and sp and os.path.exists(sp):
      try:
        import time  # pylint: disable=import-outside-toplevel
        return time.time() - os.path.getmtime(sp) < 15 * 60
      except OSError:
        return True
    return False

  def buckets(self):
    return self.cfg.get('buckets', {})

  def user(self):
    return self.cfg.get('user', 'rebecca')

  def known_units(self):
    units = {e.get('unit') for e in self.reg.values() if e.get('unit')}
    return units | set(self.cfg.get('orchestrator_units', []))

  def rev_has_harness(self, rev, cwd=None):
    try:
      return subprocess.run(['git', 'cat-file', '-e', f'{rev}:harness/hx.py'], capture_output=True, cwd=cwd or self.cwd,
                            timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
      return False

  def git_branch(self, cwd=None):
    try:
      return subprocess.run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], capture_output=True, text=True,
                            cwd=cwd or self.cwd, timeout=10).stdout.strip() or '?'
    except (OSError, subprocess.TimeoutExpired):
      return '?'


def worst(results):
  results = [r for r in results if r]
  for kind in ('deny', 'ask'):
    for r in results:
      if r[0] == kind:
        return r
  return None


def strict(ctx, why):
  return ('deny' if ctx.orchestrator else 'ask', why)


# ---------------------------------------------------------------- buckets

def bucket_rule(op, paths, args, ctx, remote_zone):
  """op: storage verb; paths: positional words after it; args: every argument (for flags)."""
  ctx.seen.add('bucket')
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
    if '$' in n:
      return ('deny', f'Bucket name {n!r} is built from a variable, so its region cannot be checked; write it out.')
    if n not in known:
      return ('deny', f'Bucket {n} is not in harness/config.json "buckets", so its region is unknown. '
                      'Never copy across regions (AGENTS.md, cluster guide Cost rule 8); add the bucket with its region first.')
    if remote_zone != '?' and known[n] != region_of(remote_zone):
      return ('deny', f'Cross-region bucket access: bucket {n} is in {known[n]}, the TPU VM is in {remote_zone}. '
                      'No cross-region transfers (AGENTS.md "Cloud Storage", cluster guide Cost rules 2 and 8).')
  if remote_zone == '?' and gs:
    return ('deny', 'This remote command has no known zone (use `gcloud compute tpus tpu-vm ssh --zone=...`), so the guard '
                    'cannot check that the bucket and the VM share a region.')
  if op in ('cp', 'mv', 'rsync') and len(gs) >= 2 and len(gs) == len(paths):
    return ('deny', 'Bucket-to-bucket copy. Do not transfer data between buckets or process data inside a bucket; '
                    'write from the VM instead (cluster guide Cost rule 5).')
  if op in ('rm',) or (op == 'rsync' and any(a in ('-d', '--delete-unmatched-destination-objects') for a in args)):
    return ('ask', 'Deleting bucket objects is irreversible. Retention keeps the latest two verified checkpoints, all '
                   'unverified ones and anything an active run needs (AGENTS.md "Checkpoints").')
  return None


def buckets_create_rule(args, w, ctx):
  ctx.seen.add('bucket')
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


# ---------------------------------------------------------------- egress over SSH

DUMPERS = {'cat', 'zcat', 'bzcat', 'xzcat', 'base64', 'xxd', 'od', 'strings', 'dd', 'less', 'more', 'tac'}
EGRESS_WHY = ('SSH output returning to this controller is billed egress (~$0.12/GB). Cap it with `| head -c {cap}` or '
              '`tail -n 50`, or have the remote host summarize and print one line (MIGRATION-VIS-DELLA.md section 5: '
              '64 KB per status read).')


def pull_rule(remote_cmd, ctx):
  """Flag pipelines whose output, coming back over SSH, is a bulk dump."""
  cap = int(ctx.cfg.get('ssh_output_cap_bytes', 65536))
  for pipe in pipelines(remote_cmd):
    toks, _, to_file = split_redirects(pipe[-1])
    last = strip_prefix(toks)
    if not last or to_file:
      continue
    prog, args = os.path.basename(last[0]), last[1:]
    files = [a for a in words(args) if not a.startswith('-')]
    big = None
    if prog in SHELLS or prog == 'eval':  # sudo bash -c 'cat /big': look inside
      inner = ' '.join(args) if prog == 'eval' else next(
          (args[i + 1] for i, a in enumerate(args) if re.fullmatch(r'-[a-zA-Z]*c[a-zA-Z]*', a) and i + 1 < len(args)), None)
      r = pull_rule(inner, ctx) if inner else None
      if r:
        return r
      continue
    joined = ' '.join(args)
    if prog == 'sed' and not any(a.startswith('-i') for a in args) and len(files) >= 2:
      rng = re.search(r'(\d+)\s*,\s*(\d+|\$)\s*p', joined)
      small = '-n' in args and (re.search(r'(?:^|[\s\'"])\d+p\b', joined) and not rng
                                or rng and rng.group(2) != '$' and int(rng.group(2)) - int(rng.group(1)) <= 200)
      if not small:
        big = '`sed` printing more than a short range sends the file back'
    elif prog in CODE_RUNNERS and re.search(r'\.read\(\)|\.readlines\(|print\(\s*open\(|copyfileobj\(|sys\.stdout\.write\(\s*open',
                                            inline_code(prog, args)):
      big = 'an inline script that prints a file sends it back'
    elif prog == 'ls' and any(re.match(r'^-[a-zA-Z]*R', a) or a == '--recursive' for a in args):
      big = '`ls -R` can list whole trees'
    elif prog == 'find' and '-maxdepth' not in args and (not files or files[0] in ('/', '~', '$HOME', '/home', '/mnt')):
      big = '`find` from a top-level directory without -maxdepth can list whole trees'
    if big:
      pass
    elif prog in DUMPERS and files:
      big = f'`{prog} {files[0]}` sends the whole file back'
    elif prog == 'tar' and args and re.match(r'^-?[a-zA-Z]*c', args[0]):
      out = (args[1] if len(args) > 1 else '-') if 'f' in args[0] else (flag(args, '-f') or flag(args, '--file') or '-')
      if out == '-':
        big = 'a tar stream to stdout sends whole directories back'
    elif prog in ('tail', 'head'):
      n_raw = flag(args, '-n') or flag(args, '--lines') or next((a[2:] for a in args if re.match(r'^-n\+?\d', a)), None) \
          or next((a[1:] for a in args if re.fullmatch(r'-\d+', a)), None)
      c_raw = flag(args, '-c') or flag(args, '--bytes') or next((a[2:] for a in args if re.match(r'^-c\+?\d', a)), None)
      c = parse_size(c_raw)
      if c is not None and not str(c_raw).startswith('+') and c <= cap:
        continue
      plus = str(n_raw or '').startswith('+') or str(c_raw or '').startswith('+')
      n = parse_size(n_raw)
      if '-f' in args or '-F' in args or '--follow' in args or plus or (c is not None and c > cap) or (n is not None and n > 200) \
         or (c_raw is not None and c is None):
        big = f'`{prog} {" ".join(args)}` returns more than a short tail'
    elif prog == 'journalctl' and flag(args, '-n') is None and flag(args, '--lines') is None \
        and not any(re.fullmatch(r'-n\d+', a) for a in args):
      big = '`journalctl` without -n returns the whole journal'
    elif prog in ('grep', 'rg', 'egrep', 'zgrep') and (prog == 'rg' or any(re.match(r'^-[a-zA-Z]*[rR]', a) or a == '--recursive' for a in args)) \
        and not any(re.match(r'^-[a-zA-Z]*[lLcq]', a) or a.startswith(('-m', '--max-count', '--count', '--files-with')) for a in args):
      big = f'a recursive `{prog}` can return whole files'
    elif prog in ('gsutil', 'gcloud') and 'cat' in words(args):
      big = 'a bucket object streamed back through SSH crosses the internet'
    if big:
      return ('ask', f'{big}. ' + EGRESS_WHY.format(cap=cap))
  return None


def remote_host_path(t):
  return (':' in t and not t.startswith(('/', '.', '~', 'gs://', 'http://', 'https://', 's3://'))
          and '/' not in t.split(':', 1)[0] and not re.fullmatch(r'\w+=.*', t))


def download_rule(prog, args, ctx):
  paths = [a for a in words(args)]
  if len(paths) >= 2 and any(remote_host_path(p) for p in paths[:-1]) and not remote_host_path(paths[-1]):
    return strict(ctx, f'`{prog}` from a remote host to this controller: if the host is in Google Cloud, every byte is billed '
                       'egress (~$0.12/GB). Keep outputs in the regional bucket and read one status line instead '
                       '(MIGRATION-VIS-DELLA.md section 5).')
  return None


def remote_exec(cmd, zone, ctx):
  return worst([analyze(cmd, ctx, remote_zone=zone), pull_rule(cmd, ctx)])


# ---------------------------------------------------------------- programs

def gcloud_rule(args, ctx, remote_zone):
  w = words(args)
  while w and w[0] in ('alpha', 'beta'):
    w = w[1:]
  if w[:1] == ['storage']:
    if w[1:3] == ['buckets', 'create']:
      return buckets_create_rule(args, w, ctx)
    return bucket_rule(w[1] if len(w) > 1 else '', w[2:], args, ctx, remote_zone)
  if w[:2] in (['compute', 'tpus'], ['compute', 'ssh'], ['compute', 'scp']):
    kind, verb = ((w[2:3] or [''])[0], (w[3:4] or [''])[0]) if w[1] == 'tpus' else ('vm', w[1])
    if verb == 'ssh':
      cmd = flag(args, '--command') or (shlex.join(after_dashdash(args)) if after_dashdash(args) else None)
      zone = flag(args, '--zone') or '?'
      if cmd:
        return remote_exec(cmd, zone, ctx)
      return strict(ctx, 'An interactive SSH session cannot be checked by the guard; pass the remote command with --command.')
    if verb == 'scp':
      paths = [p for p in w[4 if kind != 'vm' else 2:]]
      if paths and any(remote_host_path(p) for p in paths[:-1]) and not remote_host_path(paths[-1]):
        return ('deny', 'scp from a TPU or VM to the controller is billed internet egress (~$0.12/GB; the egress shim refuses '
                        'it too). Have the remote host write outputs to the regional bucket and send back one status line '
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


def ssh_rule(args, ctx):
  """Plain ssh: the command after the host runs remotely, in an unknown zone."""
  i, opts_with_value = 0, set('BbcDEeFIiJLlmOopQRSWw')
  while i < len(args) and args[i].startswith('-'):
    i += 2 if len(args[i]) == 2 and args[i][1] in opts_with_value else 1
  rest = args[i + 1:] if i < len(args) else []
  if not rest:
    return strict(ctx, 'An interactive SSH session cannot be checked by the guard; give the remote command.')
  return remote_exec(' '.join(rest), '?', ctx)


def jobman_rule(args, ctx):
  w = words(args)
  if w[:1] == ['cancel']:
    return ('ask', '`jobman cancel` can delete a capacity request still waiting for capacity '
                   '(memory keep-capacity-requests-reassign-only). Reassign instead.')
  if w[:2] in (['queue', 'stop'], ['queue', 'delete']):
    return strict(ctx, '`jobman queue stop` drains work and deletes capacity. Never stop or delete Jobman holds; the user '
                       'decides (memory jobman-stopped-20261113: hard-kill was chosen to keep holds).')
  if w[:1] == ['checkpoint'] and 'publish' in w:
    return ('deny', 'Never publish anything to Hugging Face (user, 2026-10-09; memory never-publish-to-huggingface).')
  return None


KILL_BY_NAME_RE = re.compile(r'\bkill\b[^;&|\n]*(?:\$\(|`)\s*(?:pgrep|pidof)\b[^)`]*(?:jobman|supervise|recover)')


def kill_rule(prog, args, ctx):
  pattern = ' '.join(a for a in args if not a.startswith('-'))
  if re.search(r'jobman|_supervise|supervise|recover', pattern):
    return strict(ctx, 'Signalling Jobman or supervisor processes: SIGTERM/SIGINT makes a Jobman queue supervisor cancel '
                       'and delete every capacity hold still waiting (memory keep-capacity-requests-reassign-only). '
                       'Stopping supervisors is the user\'s call.')
  return None


def hf_rule(prog, args, code):
  if prog in ('huggingface-cli', 'hf') and any(a in ('upload', 'upload-large-folder', 'repo') for a in words(args)):
    return ('deny', 'Never publish anything to Hugging Face (user, 2026-10-09).')
  if code and HF_PUBLISH_RE.search(code):
    return ('deny', 'Never publish anything to Hugging Face (user, 2026-10-09).')
  return None


def systemctl_rule(args, ctx):
  w = words(args)
  if not w:
    return None
  verb, units = w[0], [u if u.endswith(('.service', '.timer')) else u + '.service' for u in w[1:]]
  protected = set(ctx.cfg.get('protected_units', []))
  if verb in ('stop', 'disable', 'kill', 'mask') and protected & set(units):
    return strict(ctx, f'{sorted(protected & set(units))} run Jobman recovery and the board for every experiment; stopping '
                       'them is the user\'s call (memory jobman-stopped-20261113).')
  if ctx.orchestrator and verb in ('start', 'enable', 'restart', 'reload-or-restart', 'try-restart', 'reenable', 'unmask'):
    unknown = [u for u in units if u not in ctx.known_units() and u not in protected]
    if unknown:
      return ('deny', f'{unknown} is not a supervisor registered in harness/experiments.json. Register the experiment '
                      '(through a ready plan item and `hx plan start`) before starting its unit.')
  return None


def systemd_run_rule(args, ctx):
  if not ctx.orchestrator:
    return None
  unit = flag(args, '--unit') or flag(args, '-u')
  if not unit or (unit if unit.endswith('.service') else unit + '.service') not in ctx.known_units():
    return ('deny', 'systemd-run starts a unit the harness does not know. Register the experiment (harness/experiments.json, '
                    'via a ready plan item) and pass its --unit.')
  return None


GIT_GLOBAL_VALUE = {'-C', '-c', '--git-dir', '--work-tree', '--namespace', '--exec-path', '--config-env'}
HARNESS_PATHS = ('harness', '.claude', '.codex')


def git_rule(args, ctx):
  i, cwd = 0, ctx.cwd
  while i < len(args) and args[i].startswith('-'):
    a = args[i]
    if a in GIT_GLOBAL_VALUE and i + 1 < len(args):
      if a == '-C':
        cwd = _expand(args[i + 1], cwd)
      i += 2
    else:
      i += 1
  if i >= len(args):
    return None
  verb, rest = args[i], args[i + 1:]
  w = words(rest)
  in_repo = (cwd + '/').startswith(str(store.REPO) + '/')
  if verb == 'push':
    force = any(a in ('-f', '--force', '--force-with-lease', '--mirror', '--delete', '-d', '--prune') or a.startswith('--force')
                for a in rest) or any(r.startswith('+') or r.startswith(':') for r in w[1:])
    if force:
      return strict(ctx, 'Force pushes, mirrors and remote branch deletions rewrite shared history.')
    if not ctx.orchestrator:
      return None
    if any(a in ('--all', '--tags', '--branches') for a in rest):
      return ('deny', 'Headless runs push one harness/* branch at a time, not --all or --tags.')
    refs = w[1:] or ['HEAD']
    dests = []
    for r in refs:
      d = r.split(':')[-1].removeprefix('refs/heads/')
      dests.append(ctx.git_branch(cwd) if d in ('HEAD', '@') else d)
    bad = [d for d in dests if not d.startswith('harness/')]
    if bad:
      return ('deny', f'The orchestrator pushes only harness/* branches (not {bad}); the user merges into main. '
                      'Commit and push to main only when the user asks (HANDOFF rules).')
    return None
  if not in_repo:
    return None
  why_switch = ('The harness (harness/, .claude/, .codex/) exists only on its branch until it is merged into main. Switching '
                'this checkout to a branch without it removes the harness: hooks fail and the watcher timer stops.')
  if verb in ('checkout', 'switch'):
    paths = after_dashdash(rest)
    if paths:
      if any(_expand(p, cwd).startswith(tuple(str(store.REPO / h) for h in HARNESS_PATHS)) for p in paths):
        return strict(ctx, 'Restoring harness files from another revision overwrites the harness.')
      return None
    if any(a in ('-b', '-B', '-c', '-C', '--orphan') for a in rest) and verb == 'checkout' or (verb == 'switch' and any(a in ('-c', '-C') for a in rest)):
      return None if '--orphan' not in rest else strict(ctx, why_switch)
    if w:
      if verb == 'checkout' and all(x == '.' or os.path.exists(_expand(x, cwd)) for x in w):  # restoring files
        if any(_expand(x, cwd).startswith(tuple(str(store.REPO / h) for h in HARNESS_PATHS)) or x == '.' and cwd == str(store.REPO)
               for x in w):
          return strict(ctx, 'Restoring files over the harness (harness/, .claude/, .codex/) discards its uncommitted edits.')
        return None
      if ctx.rev_has_harness(w[0], cwd):  # the target branch carries the harness too
        return None
      return strict(ctx, why_switch)
  if verb == 'restore' and any(_expand(p, cwd).startswith(tuple(str(store.REPO / h) for h in HARNESS_PATHS)) for p in w):
    return strict(ctx, 'Restoring harness files overwrites the harness.')
  if verb == 'stash' and not (w[:1] and w[0] in ('list', 'show')):
    return strict(ctx, '`git stash` in this shared checkout sets aside other sessions\' uncommitted work and the harness edits.')
  if verb == 'reset' and '--hard' in rest:
    return strict(ctx, '`git reset --hard` discards uncommitted work in a checkout other sessions share.')
  if verb == 'clean' and any(re.match(r'^-[a-zA-Z]*f', a) for a in rest):
    return strict(ctx, '`git clean -f` deletes untracked files, including run folders and data.')
  return None


def rm_rule(args, ctx):
  rec = any(re.match(r'^-[a-zA-Z]*[rR]', a) or a == '--recursive' for a in args)
  targets = [a for a in args if not a.startswith('-')]
  home, repo = os.path.expanduser('~'), str(store.REPO)
  hits = []
  for t in targets:
    p = _expand(t, ctx.cwd)
    parts = p.split('/')
    if os.path.basename(p) in ('__pycache__', '.pytest_cache', '.mypy_cache', '.ipynb_checkpoints') or p.endswith('.pyc'):
      continue
    whole_experiment = p.startswith(repo + '/experiments') and len(os.path.relpath(p, repo).split('/')) <= 3
    ours = p.startswith((repo, home + '/')) and not p.startswith(('/tmp/', '/var/tmp/'))
    if (ours and any(x in ('runs', 'results', 'checkpoints', 'checkpoint') for x in parts) or 'supervisor-state' in p
        or p in (home, repo, os.path.dirname(repo)) or whole_experiment or p.startswith(str(store.HARNESS))):
      hits.append(t)
  if hits and (rec or any('supervisor-state' in h for h in hits)):
    return ('ask', f'Deleting {hits}: run folders hold supervisor state, results and evidence.')
  return None


def find_rule(args, ctx):
  if '-delete' in args or ('-exec' in args and any(os.path.basename(a) in ('rm', 'shred') for a in args)):
    roots = [a for a in args[:3] if not a.startswith('-')] or ['.']
    if any(re.search(r'(^|/)(runs|results|checkpoints?)(/|$)', _expand(r, ctx.cwd)) or _expand(r, ctx.cwd) == str(store.REPO)
           for r in roots):
      return ('ask', f'`find {" ".join(roots)} -delete` removes files from run folders.')
  return None


# ---------------------------------------------------------------- writes

PROTECTED_FILES = ('harness/config.json', 'harness/hx.py', 'harness/ORCHESTRATOR.md', 'harness/POLICIES.md',
                   '.claude/settings.json', '.claude/settings.local.json', '.codex/hooks.json', '.codex/config.toml')
PROTECTED_DIRS = ('harness/hxlib', 'harness/systemd', 'harness/tests', '.claude/agents', '.codex/agents')


def state_write_rule(path, ctx):
  path = _expand(path, ctx.cwd)
  if os.path.basename(path) == 'supervisor-state.json':
    matched = False
    for e in ctx.reg.values():
      sp = e.get('status_path') or ''
      if sp and os.path.dirname(sp) == os.path.dirname(path):
        matched = True
        if ctx.supervisor_live(e):
          return ('deny', f'{e.get("unit")} is running. Stop it, copy supervisor-state.json to '
                          'supervisor-state.json.bak-<date>-<why>, edit, then start it (HANDOFF "Editing state"). Never edit '
                          'state while the service runs.')
    if not matched and any(ctx.supervisor_live(e) for e in ctx.reg.values()):
      return ('deny', f'Cannot tell which supervisor owns {path}, and a registered supervisor is running. Use the full path; '
                      'never edit supervisor-state.json while its service runs (HANDOFF "Editing state").')
  repo = str(store.REPO)
  if ctx.orchestrator and path == str(store.HARNESS / 'plan.json'):
    return ('deny', 'Change the plan with `harness/hx.py plan ...` (propose, start, set); it enforces the budget and keeps '
                    '`ready` for the user.')
  if ctx.orchestrator and (path in {os.path.join(repo, f) for f in PROTECTED_FILES}
                           or path.startswith(tuple(os.path.join(repo, d) + '/' for d in PROTECTED_DIRS))):
    return ('deny', 'Headless runs do not edit the harness, its config, its hooks or the agent definitions.')
  return None


PY_WRITE_RE = re.compile(r'open\(\s*([\'"])([^\'"]+)\1\s*,\s*[\'"][^\'"]*[wax+]|Path\(\s*([\'"])([^\'"]+)\3\s*\)\s*\.\s*'
                         r'(?:write_text|write_bytes|open\(\s*[\'"][wax])')


def write_targets(prog, args):
  """Paths a command writes, beyond shell redirections."""
  w = words(args)
  if prog in ('sed', 'perl') and any(a.startswith('-i') or a.startswith('-pi') or a == '--in-place' for a in args):
    return [a for a in w[1:]] if prog == 'sed' and not any(a in ('-e', '-f') for a in args) else w
  if prog in ('tee', 'truncate'):
    return w
  if prog in ('cp', 'mv', 'install', 'ln', 'rsync') and len(w) >= 2:
    return [w[-1]]
  if prog == 'dd':
    return [a[3:] for a in args if a.startswith('of=')]
  if prog in CODE_RUNNERS:
    code = inline_code(prog, args)
    return [m[1] or m[3] for m in PY_WRITE_RE.findall(code)] + (
        ['supervisor-state.json'] if 'supervisor-state.json' in code and re.search(r'json\.dump\(|\.write\(|write_text|\.dump\(', code) else [])
  return []


# ---------------------------------------------------------------- analysis

def segment_rule(seg, ctx, remote_zone, depth):
  toks, redir_targets, _ = split_redirects(seg)
  results = [state_write_rule(t, ctx) for t in redir_targets]
  if toks and toks[0] in HEADER_KEYWORDS:
    return worst(results)
  if ctx.orchestrator and HARNESS_ENV_RE.search(' ' + ' '.join(seg)):
    results.append(('deny', 'Headless runs may not change HARNESS_* variables; they select the guard\'s strict mode.'))
  cmd = strip_prefix(toks)
  if not cmd:
    return worst(results)
  prog, args = os.path.basename(cmd[0]), cmd[1:]
  code = inline_code(prog, args)  # only code the interpreter runs inline (-c/-e), never a script's arguments

  # nested command strings
  if prog in SHELLS:
    for i, a in enumerate(args):
      if re.fullmatch(r'-[a-zA-Z]*c[a-zA-Z]*', a) and i + 1 < len(args):
        results.append(analyze(args[i + 1], ctx, remote_zone, depth + 1))
        break
  elif prog == 'eval':
    results.append(analyze(' '.join(args), ctx, remote_zone, depth + 1))

  # secrets
  if (prog == 'printenv' and not words(args)) or (prog == 'env' and not args) or (prog == 'set' and not args) \
     or (prog in ('export', 'declare', 'typeset') and (not args or set(args) <= {'-p', '-x', '-px', '-xp'})):
    results.append(('deny', 'Dumping the environment would print tokens (never read credentials; AGENTS.md, MIGRATION ground rules).'))
  if any(SECRET_EXPANSION_RE.search(t) for t in seg) or (prog in ('printenv', 'echo', 'printf') and any(v in a for a in args for v in SECRET_VARS)):
    results.append(('deny', 'Commands may not expand or print token variables (never read or print credentials).'))
  if code and ENV_DUMP_RE.search(code):
    results.append(('deny', 'Printing the whole environment would print tokens (never read credentials).'))
  if prog in READERS:
    cred_why = (' holds credentials. Never read, print or copy credential files or folders; diagnose auth from error '
                'messages (MIGRATION-VIS-DELLA.md ground rules, memory never-read-credential-files).')
    if prog in CODE_RUNNERS:
      # a script's arguments count only when one is itself a credential path; inline code counts when it mentions one
      hit = next((a for a in words(args) if credential_target(a.split('=', 1)[-1], ctx.cwd)), None)
      if hit is None and code and mentions_credential(code):
        hit = 'inline code'
      if hit:
        results.append(('deny', f'{hit[:80]}' + cred_why))
    else:
      skip_next, pattern_pending = False, prog in ('grep', 'rg', 'egrep', 'zgrep') and not any(
          a in ('-e', '-f', '--regexp', '--file') or a.startswith(('-e', '--regexp=')) for a in args)
      for a in args:
        if skip_next:  # ssh identity files are used, not read: scp -i KEY, rsync -e "ssh -i KEY"
          skip_next = False
          continue
        if prog in ('scp', 'sftp', 'rsync') and a in ('-i', '-e', '-F'):
          skip_next = True
          continue
        if a.startswith('-') and '=' not in a:
          continue
        if pattern_pending:  # grep's first positional is the pattern, not a file
          pattern_pending = False
          continue
        if (credential_target(a.split('=', 1)[-1], ctx.cwd) or mentions_credential(a)) and not (prog == 'source' and remote_zone is not None):
          results.append(('deny', f'{a[:80]}' + cred_why))
          break

  # programs
  if prog == 'gcloud':
    results.append(gcloud_rule(args, ctx, remote_zone))
  elif prog == 'gsutil':
    w = words(args)
    results.append(bucket_rule(w[0] if w else '', w[1:], args, ctx, remote_zone))
  elif prog == 'gcsfuse':
    results.append(bucket_rule('mount', words(args), args, ctx, remote_zone))
  elif prog == 'jobman' or cmd[0].endswith('/jobman'):
    results.append(jobman_rule(args, ctx))
  elif prog in CODE_RUNNERS and '-m' in args and args[args.index('-m') + 1:args.index('-m') + 2] == ['jobman']:
    results.append(jobman_rule(args[args.index('-m') + 2:], ctx))
  elif prog == 'systemctl':
    results.append(systemctl_rule(args, ctx))
  elif prog == 'systemd-run':
    results.append(systemd_run_rule(args, ctx))
  elif prog in ('pkill', 'killall'):
    results.append(kill_rule(prog, args, ctx))
  elif prog == 'git':
    results.append(git_rule(args, ctx))
  elif prog == 'rm':
    results.append(rm_rule(args, ctx))
  elif prog == 'find':
    results.append(find_rule(args, ctx))
  elif prog == 'ssh':
    results.append(ssh_rule(args, ctx))
  elif prog in ('scp', 'rsync', 'sftp'):
    results.append(download_rule(prog, args, ctx))
  elif prog in ('curl', 'wget', 'http', 'aria2c') and any(GCS_URL_RE.search(a) for a in args) and remote_zone is None:
    results.append(('deny', 'Cloud Storage over HTTP from the controller is still a Cloud Storage call (memory '
                            'vis-della-no-bucket-reads).'))
  if code and remote_zone is None and GCS_IN_CODE_RE.search(code) and prog not in SHELLS and prog != 'eval':
    ctx.seen.add('bucket')
    results.append(('deny', 'No Cloud Storage access from the controller, including client libraries and gs:// paths in code '
                            '(memory vis-della-no-bucket-reads).'))
  results += [state_write_rule(t, ctx) for t in write_targets(prog, args)]
  if ctx.orchestrator and prog in CODE_RUNNERS and re.search(r'hx\.py\b.*\bplan\b.*\bset\b.*\bready\b', ' '.join(cmd)):
    results.append(('deny', 'Only the user moves a plan item to ready.'))
  results.append(hf_rule(prog, args, code))
  return worst(results)


def heredoc_rule(prefix, suffix, body, ctx, remote_zone, depth):
  """A heredoc body is code when its command runs stdin: a shell without -c, `python3 -` (or no script), a pipe into
  one of those, or an ssh whose remote command reads stdin."""
  segs = segments(prefix)
  head = strip_prefix(split_redirects(segs[-1])[0]) if segs else []
  if suffix.lstrip().startswith('|'):
    after = segments(suffix.lstrip()[1:])
    if after:
      head = strip_prefix(split_redirects(after[0])[0])
  if not head:
    return None
  prog, args = os.path.basename(head[0]), head[1:]
  if prog in SHELLS and not any(re.fullmatch(r'-[a-zA-Z]*c[a-zA-Z]*', a) for a in args):
    return analyze(body, ctx, remote_zone, depth + 1)
  if prog in CODE_RUNNERS:
    pos = [a for a in args if not a.startswith('-') or a == '-']
    if not pos or pos[0] == '-':
      return segment_rule([head[0], '-c', body], ctx, remote_zone, depth + 1)
    return None
  if prog == 'gcloud' and 'ssh' in words(args):
    return remote_exec(body, flag(args, '--zone') or '?', ctx)
  if prog == 'ssh':
    return remote_exec(body, '?', ctx)
  return None


def analyze(cmd, ctx, remote_zone=None, depth=0):
  if depth > 4:
    return strict(ctx, 'Command nests shells too deeply for the guard to check.')
  cmd, docs = heredocs(cmd)
  results, cwd = [], ctx.cwd
  for prefix, suffix, body, quoted in docs:
    results.append(heredoc_rule(prefix, suffix, body, ctx, remote_zone, depth))
  expanding = [b for _, _, b, quoted in docs if not quoted]
  if KILL_BY_NAME_RE.search(cmd):
    results.append(kill_rule('kill', ['jobman'], ctx))
  for body in substitutions(cmd) + [b for e in expanding for b in substitutions(e)]:
    results.append(analyze(body, ctx, remote_zone, depth + 1))  # $(...) and backticks run as commands too
  for seg in segments(cmd):
    c = ctx.at(cwd)
    c.seen = ctx.seen
    results.append(segment_rule(seg, c, remote_zone, depth))
    head = strip_prefix(split_redirects(seg)[0])
    if head and head[0] == 'cd' and remote_zone is None:
      target = next((a for a in head[1:] if not a.startswith('-')), '~')
      cwd = _expand(target, cwd) if target != '-' else cwd
  return worst(results)


def check_command(cmd, ctx, remote_zone=None):
  r = analyze(cmd, ctx, remote_zone)
  body_free, expanding = split_heredocs(cmd)
  scan = body_free + '\n' + '\n'.join(expanding)
  if r is None and remote_zone is None and BUCKET_CMD_RE.search(scan) and 'bucket' not in ctx.seen:
    progs = {os.path.basename((strip_prefix(split_redirects(s)[0]) or [''])[0]) for s in segments(body_free)}
    if not progs <= TEXT_PROGS:
      r = strict(ctx, 'This command mentions Cloud Storage in a form the guard could not examine. Write the bucket command '
                      'out plainly, inside `gcloud compute tpus tpu-vm ssh --zone=... --command "..."`.')
  return r


PATCH_FILE_RE = re.compile(r'^\*\*\* (?:Add|Update|Delete) File: (.+?)\s*$|^\*\*\* Move to: (.+?)\s*$', re.M)


def patch_paths(patch):
  """Files a Codex apply_patch touches (paths as written, usually relative to the session cwd)."""
  return [a or b for a, b in PATCH_FILE_RE.findall(patch or '')]


def check(tool, tool_input, ctx=None):
  ctx = ctx or Ctx()
  tool_input = tool_input or {}
  if tool == 'apply_patch':  # Codex file edits
    results = []
    for p in patch_paths(tool_input.get('command') or tool_input.get('patch') or tool_input.get('input') or ''):
      results.append(state_write_rule(p, ctx))
      if is_credential_path(p, ctx.cwd):
        results.append(('deny', f'{p} holds credentials; the user edits credential files.'))
    r = worst(results)
  elif tool == 'Bash':
    r = check_command(str(tool_input.get('command') or ''), ctx)
  elif tool in ('Read', 'NotebookRead'):
    p = tool_input.get('file_path') or tool_input.get('notebook_path') or ''
    r = ('deny', f'{p} holds credentials; never read credential files.') if p and is_credential_path(p, ctx.cwd) else None
  elif tool in ('Grep', 'Glob'):
    p = _expand(tool_input.get('path') or '', ctx.cwd) if tool_input.get('path') else ''
    r = None
    if p and (is_credential_path(p) or any(p == d or p.startswith(d + '/') for d in CRED_DIRS)):
      r = ('deny', f'{p} holds credentials; never search credential files or folders.')
  elif tool in ('Edit', 'Write', 'MultiEdit', 'NotebookEdit'):
    p = tool_input.get('file_path') or tool_input.get('notebook_path') or ''
    r = state_write_rule(p, ctx) if p else None
    if not r and p and is_credential_path(p, ctx.cwd):
      r = ('deny', f'{p} holds credentials; the user edits credential files.')
  else:
    r = None
  if r and r[0] == 'ask' and ctx.orchestrator:
    r = ('deny', r[1] + ' (No human is present in a headless run: notify the user instead.)')
  return r
