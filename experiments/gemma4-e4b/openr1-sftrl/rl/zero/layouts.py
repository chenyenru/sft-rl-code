"""Hardware layouts for the Gemma 4 E4B RL-Zero recipe, read from src/sftrl/hw/layouts/gemma4-e4b-rl.json.

That file holds the layouts, their reasoning ("notes") and the recipe settings they inherit; edit it, not this module.
LAYOUTS[acc] is the dict entry.py, rl_host.sh and the drivers read (the old table's form); command_args(acc) is the
shared translator's MaxText arguments (src/sftrl/hw/maxtext.py). On a TPU worker, remote_rl.sh stages the sftrl
package and the layout file beside this module (src/sftrl/hw/SWITCH_PLAN.md step 3).
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_FILE = 'gemma4-e4b-rl.json'


def _src():
  """Where the sftrl package is: staged beside this module on a worker, else the repo's src/."""
  if (_HERE / 'sftrl' / 'hw').is_dir():
    return _HERE
  parents = _HERE.parents
  src = parents[4] / 'src' if len(parents) > 4 else None
  if src is None or not (src / 'sftrl' / 'hw').is_dir():
    raise ImportError(f'sftrl: not beside {_HERE} (staged) and not in the repo ({src})')
  return src


_SRC = _src()
if str(_SRC) not in sys.path:
  sys.path.insert(0, str(_SRC))
from sftrl.hw import maxtext, rl_view  # noqa: E402  pylint: disable=wrong-import-position

_PATH = _HERE / _FILE if (_HERE / _FILE).exists() else _SRC / 'sftrl' / 'hw' / 'layouts' / _FILE
# always: entry.py reads rollout_ep and dp_attention unconditionally. unsupported: entry.py applies no vLLM engine
# overrides (block_size) and its config check requires the recipe's 108000 KV blocks (kv_blocks), so a layout that sets
# either differently is refused rather than dropped or failed on the worker. tail: the old table's key order.
_LAYOUTS, LAYOUTS = rl_view.tables(_PATH, 'gemma4-e4b', always=('rollout_ep', 'dp_attention'),
                                   unsupported=('block_size', 'kv_blocks'), tail=('split_axes', 'hbm'))


def command_args(acc):
  return maxtext.maxtext_args(_LAYOUTS[acc])
