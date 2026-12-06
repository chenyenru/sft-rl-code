"""worker/batch_checks.py on rows built the way MaxText's SFT pipeline builds them. Run: python -I -m pytest -q tests"""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker"))
from batch_checks import BOS_ID, EOS_ID, check_sft_batch, host_rows  # noqa: E402

PAD, L = 0, 16


def maxtext_row(prompt, completion):
  """SFTPromptMasking -> PadOrTrimToMaxLength -> ShiftData(ignored_ids=[pad, bos]) for one row."""
  inputs = np.array(prompt + completion + [PAD] * (L - len(prompt) - len(completion)))
  targets = np.array([PAD] * len(prompt) + completion + [PAD] * (L - len(prompt) - len(completion)))
  seg = (inputs != PAD).astype(int)
  targets, seg = np.append(targets[1:], PAD), np.append(seg[1:], 0)
  seg = np.where((targets != PAD) & (targets != BOS_ID), seg, 0)
  return inputs, targets, seg


def batch(rows):
  return {k: np.stack([r[j] for r in rows]) for j, k in enumerate(("inputs", "targets", "targets_segmentation"))}


GOOD = maxtext_row([BOS_ID, 10, 11, 12], [20, 21, 22, EOS_ID])


def test_good_rows_and_padding_rows_pass():
  pad_row = (np.zeros(L, int), np.zeros(L, int), np.zeros(L, int))
  assert check_sft_batch(batch([GOOD, GOOD, pad_row])) == 2


@pytest.mark.parametrize("prompt, completion, why", [
    ([BOS_ID, 10, 11, 12], [20, 21, 22], "not <eos>"),                    # <eos> missing
    ([BOS_ID, 10, 11, 12], [20, EOS_ID, 22, EOS_ID], "trained 2 times"),  # stray <eos> inside the completion
    ([BOS_ID, BOS_ID, 10, 11], [20, 21, 22, EOS_ID], "<bos>"),            # double <bos>
    ([10, 11, 12], [20, 21, 22, EOS_ID], "<bos>"),                        # no <bos>
])
def test_bad_rows_fail(prompt, completion, why):
  with pytest.raises(ValueError, match=why):
    check_sft_batch(batch([GOOD, maxtext_row(prompt, completion)]))


def test_eos_masked_out_of_the_loss_fails():
  inputs, targets, seg = GOOD
  seg = np.where(targets == EOS_ID, 0, seg)   # e.g. a pipeline that treats <eos> as padding
  with pytest.raises(ValueError, match="not <eos>"):
    check_sft_batch(batch([(inputs, targets, seg)]))


class Shard:
  def __init__(self, data, index):
    self.data, self.index = data, index


class Global:
  """A stand-in for a jax.Array: rows split over two shards, each replicated, the second split along the length."""
  def __init__(self, x):
    h = L // 2
    self.addressable_shards = [Shard(x[0:1], (slice(0, 1), slice(None))), Shard(x[0:1], (slice(0, 1), slice(None))),
                               Shard(x[1:2, h:], (slice(1, 2), slice(h, L))), Shard(x[1:2, :h], (slice(1, 2), slice(0, h)))]


def test_host_rows_reassembles_shards():
  x = np.arange(2 * L).reshape(2, L)
  assert (host_rows(Global(x)) == x).all()
  b = batch([GOOD, GOOD])
  assert check_sft_batch({k: Global(v) for k, v in b.items()}) == 2


# ---- packed rows (recipes with "packing": true)

from batch_checks import check_sft_batch_packed  # noqa: E402


def packed_row(examples, length=24):
  """Several (prompt, completion) examples in one row, MaxText-style: segment ids 1..k, positions restart per example."""
  inputs, targets, iseg, tseg, pos = [], [], [], [], []
  for s, (prompt, completion) in enumerate(examples, start=1):
    ins = prompt + completion
    tg = [PAD] * len(prompt) + completion
    tg = tg[1:] + [PAD]                              # shift left within the example
    inputs += ins
    targets += tg
    iseg += [s] * len(ins)
    tseg += [s if t not in (PAD, BOS_ID) else 0 for t in tg]
    pos += list(range(len(ins)))
  pad = length - len(inputs)
  return dict(inputs=inputs + [PAD] * pad, targets=targets + [PAD] * pad, inputs_segmentation=iseg + [0] * pad,
              targets_segmentation=tseg + [0] * pad, inputs_position=pos + [0] * pad)


def packed_batch(rows):
  return {k: np.array([r[k] for r in rows]) for k in rows[0]}


EX1 = ([BOS_ID, 10, 11], [20, 21, EOS_ID])
EX2 = ([BOS_ID, 12], [22, 23, 24, EOS_ID])


def test_packed_examples_pass_and_are_counted():
  assert check_sft_batch_packed(packed_batch([packed_row([EX1, EX2]), packed_row([EX2])])) == 3


def test_packed_example_missing_eos_fails():
  bad = ([BOS_ID, 10, 11], [20, 21, 22])
  with pytest.raises(ValueError, match="segment 2"):
    check_sft_batch_packed(packed_batch([packed_row([EX1, bad])]))


def test_packed_positions_must_restart_per_example():
  row = packed_row([EX1, EX2])
  row["inputs_position"] = list(range(len(row["inputs"])))   # positions run on across examples: a leak
  with pytest.raises(ValueError, match="positions"):
    check_sft_batch_packed(packed_batch([row]))


def test_unpacked_check_rejects_a_packed_row():
  row = packed_row([EX1, EX2])
  with pytest.raises(ValueError):
    check_sft_batch({k: np.array([row[k]]) for k in ("inputs", "targets", "targets_segmentation")})


def test_no_bos_model(monkeypatch):
  """SFT_BOS_ID=none, SFT_EOS_ID=100257 (OLMicro): rows without a BOS pass; the <eos> rules still apply."""
  import importlib
  import numpy as np
  monkeypatch.setenv('SFT_EOS_ID', '100257')
  monkeypatch.setenv('SFT_BOS_ID', 'none')
  import batch_checks
  bc = importlib.reload(batch_checks)
  try:
    pad = 100277
    inputs = np.array([[11, 12, 13, 14, 100257, pad, pad]])
    targets = np.array([[pad, pad, 14, 100257, pad, pad, pad]])
    weight = np.array([[0, 0, 1, 1, 0, 0, 0]])
    assert bc.check_sft_batch(dict(inputs=inputs, targets=targets, targets_segmentation=weight)) == 1
    bad = np.array([[pad, pad, 14, 15, pad, pad, pad]])
    try:
      bc.check_sft_batch(dict(inputs=inputs, targets=bad, targets_segmentation=weight))
      raise AssertionError('missing <eos> was not caught')
    except ValueError:
      pass
  finally:
    monkeypatch.delenv('SFT_EOS_ID')
    monkeypatch.delenv('SFT_BOS_ID')
    importlib.reload(batch_checks)
