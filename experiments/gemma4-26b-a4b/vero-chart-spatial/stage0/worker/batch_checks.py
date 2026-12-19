# Stage-0 overlay copy (Gemma 4 26B-A4B image SFT gate; staged as worker/batch_checks.py beside the overlay run_sft.py).
# Source: experiments/gemma4-e4b/openr1-sftrl/sft/worker/batch_checks.py
#         (sha256 6034e15cb7727dd7fa36010fc44df2d7a0d61bffa8fa39b0f77693dc13219951, last commit db9d8b85).
# Changes: none besides this note. With images the rules still hold as written: the vision pipeline shifts with
# ShiftData(ignored_ids=[pad]) (the note below says [pad, bos]; the prompt, <bos> included, is masked to <pad> either
# way), the image token ids (255999, 258880, 258882) are not <bos> or <eos>, and a placeholder row of a host that loads
# no real data (targets_segmentation -1 everywhere) has no positive weight, so it is skipped as a padding row.
"""Checks on the batches MaxText's SFT pipeline actually feeds the trainer (numpy only, so tests run without jax).

run_sft.py applies check_sft_batch to the first optimizer update's microbatches after every start or resume. Each host
checks the rows it holds (the addressable shards of the global arrays). A row is the MaxText SFT layout after
SFTPromptMasking, PadOrTrimToMaxLength and ShiftData(ignored_ids=[pad, bos]):
  inputs                <bos> prompt completion <eos> <pad>...
  targets               inputs shifted left by one, with the prompt replaced by <pad>
  targets_segmentation  1 where the loss counts the target, 0 where the target is <pad> or <bos>
What must hold for every non-padding row (build_data.py guarantees it for the file; this checks MaxText kept it):
  - the last target the loss counts is <eos>, and <eos> is counted exactly once (the model is trained to stop);
  - the inputs start with the only <bos> and hold exactly one <eos> (no double <bos>, no stray or missing <eos>).
"""
import os

import numpy as np

# gemma-4 tokenizer ids by default (runtime/host_setup.sh asserts them). A launcher for another model sets SFT_EOS_ID
# and SFT_BOS_ID; SFT_BOS_ID=none is a model without BOS (OLMicro: eos <|endoftext|> 100257), for which the rule is that
# no input token is a BOS at all, so only the <eos> rules apply.
EOS_ID = int(os.environ.get('SFT_EOS_ID', '1'))
_BOS = os.environ.get('SFT_BOS_ID', '2')
BOS_ID = None if _BOS.lower() == 'none' else int(_BOS)


def host_rows(x):
  """The rows of a (possibly global, sharded) [batch, length] array that this process holds, as one numpy array.
  Replicated shards are taken once; a row split along the length axis is put back together."""
  if not hasattr(x, 'addressable_shards'):
    return np.asarray(x)
  pieces = {}
  for s in x.addressable_shards:
    b, t = s.index[0], s.index[1] if len(s.index) > 1 else slice(None)
    pieces.setdefault((b.start or 0, b.stop), {}).setdefault(t.start or 0, np.asarray(s.data))
  rows = [np.concatenate([parts[k] for k in sorted(parts)], axis=1) for _, parts in sorted(pieces.items())]
  return np.concatenate(rows, axis=0) if rows else np.zeros((0, 0), dtype=np.int32)


def check_sft_batch(batch):
  """Raises ValueError naming the first bad rows; returns the number of non-padding rows checked."""
  inputs, targets, weight = (host_rows(batch[k]) for k in ('inputs', 'targets', 'targets_segmentation'))
  assert inputs.shape == targets.shape == weight.shape, (inputs.shape, targets.shape, weight.shape)
  checked, bad = 0, []
  for i in range(inputs.shape[0]):
    w = weight[i] > 0
    if not w.any():
      continue   # a padding row (a host past the end of its data)
    checked += 1
    trained = targets[i][w]
    why = []
    if trained[-1] != EOS_ID:
      why.append(f'last trained target {int(trained[-1])}, not <eos>')
    if (trained == EOS_ID).sum() != 1:
      why.append(f'<eos> trained {int((trained == EOS_ID).sum())} times')
    if BOS_ID is not None and (inputs[i][0] != BOS_ID or (inputs[i] == BOS_ID).sum() != 1):
      why.append(f'inputs start with {int(inputs[i][0])} and hold {int((inputs[i] == BOS_ID).sum())} <bos>')
    if (inputs[i] == EOS_ID).sum() != 1:
      why.append(f'inputs hold {int((inputs[i] == EOS_ID).sum())} <eos>')
    if why:
      bad.append(f'row {i}: ' + '; '.join(why))
  if bad:
    raise ValueError(f'{len(bad)} of {checked} SFT rows break the <bos>/<eos> layout: ' + ' | '.join(bad[:4]))
  return checked


def check_sft_batch_packed(batch):
  """The same rules per example inside packed rows (recipes with "packing": true). MaxText marks each example's tokens
  with its segment id in inputs_segmentation; within one segment the inputs start with the only <bos> and hold one
  <eos>, and the last trained target is that <eos>, trained once. Positions must restart at 0 in every segment, which
  is what keeps examples from seeing each other. Returns the number of examples checked."""
  inputs, targets, weight, segs = (host_rows(batch[k]) for k in ('inputs', 'targets', 'targets_segmentation', 'inputs_segmentation'))
  pos = host_rows(batch['inputs_position']) if 'inputs_position' in batch else None
  assert inputs.shape == targets.shape == weight.shape == segs.shape, (inputs.shape, targets.shape, weight.shape, segs.shape)
  checked, bad = 0, []
  for i in range(inputs.shape[0]):
    for s in sorted(set(segs[i][segs[i] > 0].tolist())):
      idx = segs[i] == s
      w = idx & (weight[i] > 0)
      if not w.any():
        continue
      checked += 1
      trained, ins = targets[i][w], inputs[i][idx]
      why = []
      if trained[-1] != EOS_ID:
        why.append(f'last trained target {int(trained[-1])}, not <eos>')
      if (trained == EOS_ID).sum() != 1:
        why.append(f'<eos> trained {int((trained == EOS_ID).sum())} times')
      if BOS_ID is not None and (ins[0] != BOS_ID or (ins == BOS_ID).sum() != 1):
        why.append(f'segment starts with {int(ins[0])} and holds {int((ins == BOS_ID).sum())} <bos>')
      if (ins == EOS_ID).sum() != 1:
        why.append(f'segment holds {int((ins == EOS_ID).sum())} <eos>')
      if pos is not None:
        p = pos[i][idx]
        if p[0] != 0 or not (p[1:] - p[:-1] == 1).all():
          why.append('positions do not restart at 0 and count up within the segment')
      if why:
        bad.append(f'row {i} segment {s}: ' + '; '.join(why))
  if bad:
    raise ValueError(f'{len(bad)} of {checked} packed SFT examples break the <bos>/<eos> layout: ' + ' | '.join(bad[:4]))
  return checked
