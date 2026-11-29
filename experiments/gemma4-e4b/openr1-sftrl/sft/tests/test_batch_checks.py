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
