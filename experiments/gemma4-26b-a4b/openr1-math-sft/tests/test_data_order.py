"""The unshuffled one-epoch MaxText data order is the file order on every layout (CPU; needs `datasets`, else skipped).

Replicates MaxText's HF SFT path at the pinned revision with enable_data_shuffling=false and num_epoch=1: streaming
json of one file (a 1-shard stream), then HFDataSource's split_dataset_by_node over the data-loading hosts
(world_size = hosts x 1 thread). With one shard and 2+ hosts the split is round-robin by row, so microbatch k must be
rows 16k..16k+15 of the file for every host count that divides 16. The grid's nested subsets are then exactly the
first 2,496 / 4,992 / 9,984 rows, i.e. the first 78 / 156 / 312 updates.
"""
import json
import pytest

datasets = pytest.importorskip('datasets')
from datasets.distributed import split_dataset_by_node  # noqa: E402

N, ROWS = 3200, 16


def test_microbatches_are_file_order_for_every_host_count(tmp_path):
  path = tmp_path / 'rows.jsonl'
  path.write_text(''.join(json.dumps({'question': str(i), 'answer': 'a'}) + '\n' for i in range(N)))
  ds = datasets.load_dataset('json', data_files=str(path), split='train', streaming=True)
  assert ds.n_shards == 1
  assert [int(x['question']) for x in ds] == list(range(N))
  for hosts in (1, 2, 4, 8, 16):
    per_host = [[int(x['question']) for x in split_dataset_by_node(ds, world_size=hosts, rank=h)] for h in range(hosts)]
    per = ROWS // hosts
    for k in range(N // ROWS):
      got = sorted(r for rows in per_host for r in rows[k * per:(k + 1) * per])
      assert got == list(range(k * ROWS, (k + 1) * ROWS)), (hosts, k)


def test_maxtext_pipeline_neither_shuffles_nor_repeats_with_the_recipe_flags():
  # hf_data_processing: shuffle only when enable_data_shuffling, repeat only when num_epoch > 1.
  from pathlib import Path  # pylint: disable=import-outside-toplevel
  src = (Path(__file__).resolve().parents[4] / 'third_party/maxtext/src/maxtext/input_pipeline/hf_data_processing.py').read_text()
  assert 'if config.enable_data_shuffling and config.num_epoch > 1:' in src
  assert 'elif config.enable_data_shuffling:' in src and 'elif config.num_epoch > 1:' in src
  assert 'if shuffle and num_epoch > 1:' in src and 'elif shuffle:' in src and 'elif num_epoch > 1:' in src  # the SFT path
