"""Hardware layouts for the OLMicro-2.7B RL recipe, read from src/sftrl/hw/layouts/olmicro-2.7b-rl.json.

That file holds the layouts, their reasoning ("notes") and the recipe settings they inherit; edit it, not this module.
LAYOUTS[acc] is the dict entry.py, rl_host.sh and the drivers read (the old table's form); command_args(acc) is the
shared translator's MaxText arguments (src/sftrl/hw/maxtext.py), plus skip_jax_distributed_system=false on multi-host slices (entry.py initializes JAX there itself and checks it). On a TPU worker, tpu-parity remote.sh stages the sftrl
package and the layout file beside this module (src/sftrl/hw/SWITCH_PLAN.md step 3).
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_FILE = 'olmicro-2.7b-rl.json'


def _src():
  """Where the sftrl package is: staged beside this module on a worker, else the repo's src/."""
  if (_HERE / 'sftrl' / 'hw').is_dir():
    return _HERE
  parents = _HERE.parents
  src = parents[3] / 'src' if len(parents) > 3 else None
  if src is None or not (src / 'sftrl' / 'hw').is_dir():
    raise ImportError(f'sftrl: not beside {_HERE} (staged) and not in the repo ({src})')
  return src


_SRC = _src()
if str(_SRC) not in sys.path:
  sys.path.insert(0, str(_SRC))
from sftrl.hw import maxtext, rl_view  # noqa: E402  pylint: disable=wrong-import-position

_PATH = _HERE / _FILE if (_HERE / _FILE).exists() else _SRC / 'sftrl' / 'hw' / 'layouts' / _FILE
# tail: the old table's key order
_LAYOUTS, LAYOUTS = rl_view.tables(_PATH, 'olmicro-2.7b', tail=('block_size', 'hbm', 'split_axes', 'kv_blocks'))


def command_args(acc):
  return maxtext.maxtext_args(_LAYOUTS[acc]) + (
      ['skip_jax_distributed_system=false'] if LAYOUTS[acc]['hosts'] > 1 else [])
