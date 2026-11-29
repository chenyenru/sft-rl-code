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
import numpy as np

EOS_ID, BOS_ID = 1, 2   # gemma-4 tokenizer ids (runtime/host_setup.sh asserts them)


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
    if inputs[i][0] != BOS_ID or (inputs[i] == BOS_ID).sum() != 1:
      why.append(f'inputs start with {int(inputs[i][0])} and hold {int((inputs[i] == BOS_ID).sum())} <bos>')
    if (inputs[i] == EOS_ID).sum() != 1:
      why.append(f'inputs hold {int((inputs[i] == EOS_ID).sum())} <eos>')
    if why:
      bad.append(f'row {i}: ' + '; '.join(why))
  if bad:
    raise ValueError(f'{len(bad)} of {checked} SFT rows break the <bos>/<eos> layout: ' + ' | '.join(bad[:4]))
  return checked
