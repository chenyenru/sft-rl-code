"""The 2-epoch MaxText data order is the same on every layout (CPU; needs `datasets`, skipped otherwise).

Replicates MaxText's HF SFT path at the pinned revision: streaming json, one full-buffer shuffle per epoch (seeds 42,
43), concatenate_datasets, then HFDataSource's split_dataset_by_node across the data-loading hosts. Every microbatch
must hold the same 16 rows of the global order for every allowed host count, and each epoch must be a permutation.
With 1 or 2 loading hosts the 2-shard stream is split by shard (one epoch per host); worker/run_train.py refuses that.
"""
import json
import pytest

datasets = pytest.importorskip('datasets')
from datasets.distributed import split_dataset_by_node  # noqa: E402

N, ROWS = 9888, 16


def stream(path):
  original = datasets.IterableDataset.shuffle

  def full(self, seed=None, generator=None, buffer_size=1000):
    return original(self, seed=seed, generator=generator, buffer_size=N)
  datasets.IterableDataset.shuffle = full
  try:
    ds = datasets.load_dataset('json', data_files=str(path), split='train', streaming=True)
    return datasets.concatenate_datasets([ds.shuffle(seed=42 + i) for i in range(2)])
  finally:
    datasets.IterableDataset.shuffle = original


def test_microbatches_identical_across_loading_hosts(tmp_path):
  path = tmp_path / 'rows.jsonl'
  path.write_text(''.join(json.dumps({'question': str(i), 'answer': 'a'}) + '\n' for i in range(N)))
  ref = [int(x['question']) for x in stream(path)]
  assert sorted(ref[:N]) == sorted(ref[N:]) == list(range(N))
  for hosts in (4, 8, 16):
    ds = stream(path)
    shards = max(getattr(ds, 'n_shards', 1), hosts) if getattr(ds, 'n_shards', 1) >= hosts else hosts
    per_host = [[int(x['question']) for x in split_dataset_by_node(ds, world_size=shards, rank=h)] for h in range(hosts)]
    per = ROWS // hosts
    for k in range(2 * N // ROWS):
      got = sorted(r for rows in per_host for r in rows[k * per:(k + 1) * per])
      assert got == sorted(ref[k * ROWS:(k + 1) * ROWS]), (hosts, k)
