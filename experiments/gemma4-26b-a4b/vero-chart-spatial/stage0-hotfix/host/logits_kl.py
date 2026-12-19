"""Read the per-prompt maximum KL out of a forward_pass_logit_checker log (system python3, standard library only).

    logits_kl.py kl LOG N_PROMPTS [GATE]   -> max=<m> each=<a>/<b>/<c> n=<measured> finite=<1|0> pass=<1|0>
    logits_kl.py meta GOLDEN_META.json     -> prompts= tokens= pix_maxdiff= ids= rows= hf_s=   (result-line tokens)

The checker logs, for each golden prompt, "--- Comparing forward pass for golden data index: I ---" and later
"max KL divergence = V at index P" (the largest per-position KL(golden || MaxText) of that prompt). `kl` takes the last
value of each prompt index, so a repeated log line does not count twice. finite=1 needs all N prompts measured with a
finite value each; pass=1 needs that and, with GATE, every value below it. Exit 0 when all N prompts were measured,
else 1 (the caller also looks at finite, pass and the checker's own exit code).
"""
import json
import math
import re
import sys

HEADER = re.compile(r'Comparing forward pass for golden data index: (\d+)')
VALUE = re.compile(r'max KL divergence = (\S+) at index \d+')


def parse(text):
  """{prompt index: max KL} from a checker log."""
  out, index = {}, None
  for line in text.splitlines():
    m = HEADER.search(line)
    if m:
      index = int(m.group(1))
      continue
    m = VALUE.search(line)
    if m and index is not None:
      try:
        out[index] = float(m.group(1).rstrip(',.;'))
      except ValueError:
        out[index] = float('nan')
  return out


def summarize(values, n, gate=None):
  """(line, complete): the result tokens for n expected prompts."""
  each = [values[i] for i in sorted(values)]
  complete = sorted(values) == list(range(n))
  worst = max(each, key=lambda v: float('inf') if v != v else v) if each else float('nan')   # a nan is the worst
  finite = complete and all(math.isfinite(v) for v in each)
  ok = finite and (gate is None or all(v < gate for v in each))
  fmt = lambda v: f'{v:.3g}'
  return (f"max={fmt(worst)} each={'/'.join(fmt(v) for v in each) or 'none'} n={len(each)} finite={int(finite)} "
          f"pass={int(ok)}"), complete


def meta_tokens(meta):
  """Result-line tokens of a golden meta file. Raises if a prompt was not built from the SFT pipeline's own ids."""
  ps = meta['prompts']
  if not ps or any(p.get('ids') != 'sft_pipeline' for p in ps):
    raise ValueError('golden logits whose token ids were not built as the SFT pipeline builds them')
  return (f"prompts={len(ps)} tokens={'/'.join(str(p['tokens']) for p in ps)} "
          f"pix_maxdiff={max(p['pix_maxdiff'] for p in ps):.3g} ids=sft_pipeline "
          f"rows={','.join(p['name'] for p in ps[1:])} hf_s={meta['seconds']}")


def main(argv):
  if len(argv) >= 4 and argv[1] == 'kl':
    with open(argv[2], errors='replace') as f:
      values = parse(f.read())
    line, complete = summarize(values, int(argv[3]), float(argv[4]) if len(argv) > 4 else None)
    print(line)
    return 0 if complete else 1
  if len(argv) == 3 and argv[1] == 'meta':
    with open(argv[2]) as f:
      print(meta_tokens(json.load(f)))
    return 0
  print(__doc__, file=sys.stderr)
  return 2


if __name__ == '__main__':
  sys.exit(main(sys.argv))
