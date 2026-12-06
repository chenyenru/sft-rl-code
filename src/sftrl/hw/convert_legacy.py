"""Write src/sftrl/hw/layouts/*.json from today's tables: PYTHONPATH=src python3 -m sftrl.hw.convert_legacy [--check]

Transitional: while the supervisors and entries still read their own tables, this keeps the JSON files in step with
them, and tests/test_store.py fails if the two drift. Comments above each accelerator in a layouts.py become that
layout's "notes"; the module docstring and the comments before the first key become the file's "notes". "verified"
comes from the EVIDENCE table below (run records, READMEs, the journal), cited per entry. --check writes nothing and
exits 1 if a file would change.
"""
import argparse
import json
import re
import sys

from . import legacy, store

REPO = legacy.REPO
STATE = 'experiments/gemma4-e4b/openr1-sftrl/runs/{}/supervisor-state.json'   # git-ignored, local to the controller

# (file, accelerator, layout name) -> runs. Only runs whose model matches the file; "differs" names any recipe
# difference from the file's sized_for that could change memory or speed.
EVIDENCE = {
    ('gemma4-e4b-sft', 'v6e-32', 'fsdp32-pdbs1'): [
        dict(run='full-fp32w-lr6e-5', evidence=STATE.format('gemma4-e4b-openr1-sftrl-20261112') + ' (DONE, 606 updates)',
             differs=''),
        dict(run='full-fp32w-sft60k-const-lr3e-5',
             evidence=STATE.format('full-fp32w-sft60k-const-lr3e-5') + ' (1,404 updates)',
             differs='60K-row data set; same length, batch and precision')],
    ('gemma4-e4b-sft', 'v5p-64', 'fsdp32-pdbs2'): [
        dict(run='full-fp32w-const-lr3e-5',
             evidence=STATE.format('gemma4-e4b-openr1-sftrl-20261112') + ' (DONE, 1,212 updates)', differs=''),
        dict(run='full-fp32w-const-lr3e-5-cooldown202-f10',
             evidence=STATE.format('gemma4-e4b-sft26k-cooldown') + ' (to update 1,414)', differs='')],
    ('gemma4-e4b-sft', 'v5p-32', 'fsdp16-pdbs2'): [
        dict(run='full-lr6e-5', evidence=STATE.format('gemma4-e4b-openr1-sftrl-20261112') + ' (DONE, 606 updates)',
             differs='weight_dtype bfloat16 (before 2026-11-18), so less memory than sized_for'),
        dict(run='lencap-cap10240-lr6e-5-2ep', evidence=STATE.format('gemma4-e4b-sft26k-lencap') + ' (346 updates)',
             differs='training responses filtered at 10,240 tokens; same 17,408-token padded length')],
    ('gemma4-e4b-sft', 'v6e-8', 'fsdp8-pdbs1'): [
        dict(run='full-fp32w-openr1-codeforces-lowdata-sft',
             evidence=STATE.format('gemma4-e4b-openr1-codeforces-lowdata-sft') + ' (279 updates)',
             differs='Codeforces SFT data (its runs/.../recipe.json: length 17,408, batch 128, fp32 weights, unpacked)')],
    ('gemma4-26b-a4b-rl', 'v5p-32', None): [
        dict(run='6e467b5e (verification run)',
             evidence="experiments/gemma4-26b-a4b/deepscaler-dapo/README.md 'Verification on v5p-32 (2026-10-09)': "
                      '2 rollout steps, 4 optimizer updates, checkpointing off',
             differs="that run's resolved config is not recorded; git shows this layout and recipe already in the "
                     'tree when the write-up was committed')],
}

# Converter notes appended to a file's notes, for facts found after the comments were written.
ADDENDA = {
    'olmicro-2.7b-rl': '2026-12-05 sizing check (journal): the recipe sends (32 + 16 extra) x 8 = 384 sequences per '
                       'generation call; these layouts admit 256 at once, so 128 queue. Notes that say "the 256 '
                       'sequences of a step" predate dynamic_sampling_extra_prompts 16, and some per-layout notes '
                       'still describe the earlier FSDP-only trainer shapes before the TP 4 change.',
}

SFT_NOTES = ('E4B SFT layouts from sft/sweep.json (the supervisor tries them in order; the next one after an OOM). '
             'OLMicro SFT reads the same table and keeps only whole-batch layouts.')


def _comments(path):
  """(file notes, {accelerator: notes}) from a layouts.py: docstring + comments before the first key, and the comment
  block right above each "'acc': dict(" line."""
  src = path.read_text()
  doc = re.match(r'\s*"""(.*?)"""', src, re.S)
  file_notes = [doc.group(1).strip()] if doc else []
  per_acc, block = {}, []
  seen_layouts = False
  for line in src.splitlines():
    stripped = line.strip()
    key = re.match(r"'([a-z0-9]+-\d+)':\s*dict\(", stripped)
    if stripped.startswith('#'):
      block.append(stripped.lstrip('#').strip())
    elif key and seen_layouts:
      per_acc[key.group(1)] = ' '.join(block)
      block = []
    elif stripped.startswith('LAYOUTS = {'):
      seen_layouts = True
      if block:
        file_notes.append(' '.join(block))
      block = []
    elif stripped:
      if block and not seen_layouts:      # a module-level comment above a constant is file context, keep it
        file_notes.append(' '.join(block))
      block = []
  return '\n\n'.join(file_notes), per_acc


def _rl_name(x):
  return f'fsdp{x.fsdp}x{x.tp}-micro{x.micro}-rollout{x.rollout_dp}x{x.rollout_tp}x{x.rollout_ep}'


def _entry(x, kind, file, notes=''):
  e = dict(name=x.name if kind == 'sft' else _rl_name(x), hosts=x.hosts, devices=x.devices, fsdp=x.fsdp, tp=x.tp)
  if kind == 'sft':
    e['per_device_batch'] = x.per_device_batch
  else:
    e.update(micro=x.micro, rollout_dp=x.rollout_dp, rollout_tp=x.rollout_tp, rollout_ep=x.rollout_ep,
             max_num_seqs=x.max_num_seqs, offload=x.offload, dp_attention=x.dp_attention, split_axes=x.split_axes,
             hbm_vllm=x.hbm_vllm)
    for k in ('block_size', 'kv_blocks'):
      if getattr(x, k) is not None:
        e[k] = getattr(x, k)
  if x.zones:
    e['zones'] = list(x.zones)
  if x.extra_args:
    e['extra_args'] = list(x.extra_args)
  ev = EVIDENCE.get((file, x.accelerator, x.name if kind == 'sft' else None))
  if ev:
    e['verified'] = ev
  if notes:
    e['notes'] = notes
  return e


def build():
  """{file stem: document} for every table."""
  docs = {}
  lays, model, recipe, _, _ = legacy.e4b_sft()
  sft = json.load(open(legacy.E4B / 'sft/recipe.json'))
  file = f'{model.name}-sft'
  out = {}
  for x in lays:
    out.setdefault(x.accelerator, []).append(_entry(x, 'sft', file))
  docs[file] = dict(schema_version=store.SCHEMA_VERSION, model=model.name, kind='sft',
                    sized_for=dict(global_batch=recipe.global_batch, max_length=sft['max_length'],
                                   weight_dtype=sft['precision']['weight_dtype']),
                    notes=SFT_NOTES, source='experiments/gemma4-e4b/openr1-sftrl/sft/sweep.json', layouts=out)

  rl_tables = [(legacy.e4b_rl, legacy.E4B / 'rl/zero/layouts.py', 1024 + 16384),
               (legacy.olmicro_rl, legacy.OLMICRO / 'rl/layouts.py', 1024 + 32768),
               (legacy.deepscaler_rl, legacy.DEEPSCALER / 'runtime/layouts.py', 1024 + 8192)]
  for loader, path, max_target in rl_tables:
    lays, model, recipe, _, top = loader()
    file_notes, per_acc = _comments(path)
    file = f'{model.name}-rl'
    out = {}
    for x in lays:
      out.setdefault(x.accelerator, []).append(_entry(x, 'rl', file, per_acc.get(x.accelerator, '')))
    if file in ADDENDA:
      file_notes += '\n\n' + ADDENDA[file]
    docs[file] = dict(schema_version=store.SCHEMA_VERSION, model=model.name, kind='rl',
                      sized_for=dict(prompts_per_update=recipe.prompts_per_update, generations=recipe.generations,
                                     extra_prompts=recipe.extra_prompts, max_target_length=max_target),
                      recipe_settings={k: top[k] for k in store.RECIPE_SETTINGS if k in top},
                      notes=file_notes, source=str(path.relative_to(REPO)) + ' (+ recipe.yml for recipe-level settings)',
                      layouts=out)
  return docs


def render(doc):
  return json.dumps(doc, indent=2, ensure_ascii=False) + '\n'


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument('--check', action='store_true', help='write nothing; exit 1 if any file would change')
  args = ap.parse_args(argv)
  stale = []
  for stem, doc in build().items():
    store.parse(doc, where=stem)            # refuse to write a file the loader would reject
    path = store.DIR / f'{stem}.json'
    text = render(doc)
    if not path.exists() or path.read_text() != text:
      stale.append(path.name)
      if not args.check:
        store.DIR.mkdir(exist_ok=True)
        path.write_text(text)
  print(('stale: ' if args.check else 'wrote: ') + (', '.join(stale) or 'nothing'))
  return 1 if args.check and stale else 0


if __name__ == '__main__':
  sys.exit(main())
