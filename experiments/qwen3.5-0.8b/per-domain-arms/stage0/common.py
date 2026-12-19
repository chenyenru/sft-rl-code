"""Shared helpers of the Qwen3.5-0.8B stage-0 code: hashing, the seeded order every split uses, jsonl I/O, the protocol.

The split rule (every domain): items are ordered by order_key(domain, group) = sha256("qwen35-08b-v1:<domain>:<group>"),
where the group is what must never be split across dev and train (the problem, the image, the page, the paper). Dev takes
whole groups from the front of that order until it has DEV items; train takes the next groups. The stage-0 subset is the
first SUBSET items of dev in the same order. So a split never depends on file order or on Python's hash seed.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SALT = 'qwen35-08b-v1'
PROTOCOL_PATH = HERE / 'protocol.json'


def sha256_bytes(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for block in iter(lambda: f.read(1 << 20), b''):
      h.update(block)
  return h.hexdigest()


def order_key(domain: str, group: str) -> str:
  return sha256_bytes(f'{SALT}:{domain}:{group}'.encode())


def load_protocol(path=PROTOCOL_PATH) -> dict:
  return json.loads(Path(path).read_text())


def mode_sampling(protocol, mode_name, domain):
  """The sampling of a mode for a domain (by the domain's modality, text or vl), or None when the mode does not run on
  that modality."""
  return protocol['modes'][mode_name]['sampling'].get(protocol['domains'][domain]['modality'])


def mode_applies(protocol, mode_name, item):
  """A mode runs on an item when it has sampling for the item's modality; a diagnostic mode only on the dev subset."""
  mode = protocol['modes'][mode_name]
  return mode_sampling(protocol, mode_name, item['domain']) is not None and (not mode['diagnostic'] or item['set'] == 'subset')


def read_jsonl(path):
  with open(path, encoding='utf-8') as f:
    return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(path.suffix + '.tmp')
  with open(tmp, 'w', encoding='utf-8') as f:
    for row in rows:
      f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
  tmp.replace(path)


def write_json(path, obj):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(path.suffix + '.tmp')
  tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True) + '\n')
  tmp.replace(path)


def split_groups(domain, items, group_of, dev, train, subset):
  """items: list of dicts with 'id'; group_of(item) -> group string. Returns dict(dev=[ids], train=[ids], subset=[ids]).

  Groups are taken in order. A group goes wholly to dev while dev has room, then wholly to train; when a group does not
  fit in what is left of a set, only the members that fit are taken and the rest of that group is dropped (never moved
  to the other set), so dev and train have exact sizes and share no group. train=None takes every remaining group.
  Ids are unique (checked)."""
  ids = [it['id'] for it in items]
  if len(set(ids)) != len(ids):
    raise ValueError(f'{domain}: duplicate item ids')
  groups = {}
  for it in items:
    groups.setdefault(group_of(it), []).append(it['id'])
  order = sorted(groups, key=lambda g: (order_key(domain, g), g))
  dev_ids, train_ids = [], []
  for g in order:
    members = sorted(groups[g], key=lambda i: (order_key(domain, 'item:' + i), i))
    if len(dev_ids) < dev:
      dev_ids += members[:dev - len(dev_ids)]
    elif train is None:
      train_ids += members
    elif len(train_ids) < train:
      train_ids += members[:train - len(train_ids)]
    else:
      break
  if len(dev_ids) < dev:
    raise ValueError(f'{domain}: only {len(dev_ids)} items for a dev set of {dev}')
  if train is not None and len(train_ids) < train:
    raise ValueError(f'{domain}: only {len(train_ids)} items left for a train set of {train}')
  return dict(dev=dev_ids, train=train_ids, subset=dev_ids[:subset])
