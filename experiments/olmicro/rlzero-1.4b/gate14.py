#!/usr/bin/env python3
"""Port gate for the OLMicro-1.4B RL-Zero run (DESIGN.md "Stages"), on the single-host TPU VM after tpu-parity's
setup-base and setup-vllm and after rl_host.sh converted the base into the region's bucket.

  gate14.py all WORK --maxtext SRC/maxtext --ckpt gs://.../0/items

  fetch   allenai/olmicro-1.4b-base @ fa0993b5 from Hugging Face read-only (no token; SHA256SUMS checked); its modeling
          code must equal the staged AI2 plugin's (as tpu-parity's step-0 probe checks), and its config.json the
          olmicro-1.4b preset dict on every key tpu-parity's parity check compares.
  logits  on one chip: 8 corpus prompts x 1,024 tokens, teacher-forced fp32 logits of the bucket checkpoint loaded with the
          olmicro-1.4b preset (what train_rl loads) against the HF plugin in fp32 on the VM's CPU. Pass: top-1 agreement
          >= 99.9%, mean KL(HF || MaxText) < 1e-5 and max per-position KL < 1e-3 (tpu-parity M1 at 275M: 100%, < 7e-7).
`all` runs both and ends with one GATE line (or exits non-zero). The HF snapshot stays in WORK on the VM.
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parity  # noqa: E402  pylint: disable=wrong-import-position  (tpu-parity/tools/parity.py, staged next to this file)

REPO_ID = 'allenai/olmicro-1.4b-base'
REVISION = 'fa0993b51e6b1d0152332f4988edb7ddf9c66aeb'
MODEL = 'olmicro-1.4b'
N, LENGTH = 8, 1024
GATE = dict(top1=0.999, mean_kl=1e-5, max_kl=1e-3)


def log(msg):
  print(msg, flush=True)


def hf_dir(work):
  return pathlib.Path(work) / 'hf' / REVISION


def cmd_fetch(args):
  from huggingface_hub import snapshot_download  # pylint: disable=import-outside-toplevel
  import transformers_plugin  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils import hf_model_configs  # pylint: disable=import-outside-toplevel
  d = hf_dir(args.work)
  snapshot_download(REPO_ID, revision=REVISION, local_dir=str(d), token=False,
                    allow_patterns=['config.json', 'model.safetensors', 'SHA256SUMS', 'tokenizer.json', 'tokenizer_config.json',
                                    'special_tokens_map.json', 'modeling_olmicro.py', 'configuration_olmicro.py'])
  need = ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json')
  entry = re.compile(r'^[0-9a-f]{64} [ *](.+)$')   # sha256sum's own format: hash, space, ' ' or '*', the exact name
  lines = [l for l in (d / 'SHA256SUMS').read_text().splitlines() if entry.match(l) and entry.match(l).group(1) in need]
  if sorted(entry.match(l).group(1) for l in lines) != sorted(need):   # every required file listed exactly once
    raise SystemExit(f'GATE_FAIL SHA256SUMS lists {sorted(entry.match(l).group(1) for l in lines)}, needs {sorted(need)}')
  sums = subprocess.run(['sha256sum', '--check', '--quiet', '--strict'], input='\n'.join(lines) + '\n', cwd=d,
                        capture_output=True, text=True, check=False)
  if sums.returncode != 0:
    raise SystemExit(f'GATE_FAIL checksum: {sums.stdout[-200:]} {sums.stderr[-200:]}')
  plugin_dir = pathlib.Path(transformers_plugin.__file__).parent
  code = {n: (d / n).exists() and (d / n).read_bytes() == (plugin_dir / n).read_bytes()
          for n in ('modeling_olmicro.py', 'configuration_olmicro.py')}
  if not all(code.values()):
    raise SystemExit(f'GATE_FAIL model repo code differs from the plugin: {code}')
  hf_cfg = json.loads((d / 'config.json').read_text())
  preset = hf_model_configs.olmicro_1_4b_dict
  bad = {k: (hf_cfg.get(k), preset.get(k)) for k in parity.CONFIG_KEYS if hf_cfg.get(k) != preset.get(k)}
  if bad:
    raise SystemExit(f'GATE_FAIL config.json differs from the {MODEL} preset: {bad}')
  log(f'FETCH {REVISION[:12]} code_matches_plugin={code}')


def cmd_logits(args):
  parity.assert_one_chip()
  import torch  # pylint: disable=import-outside-toplevel
  torch.set_num_threads(max(1, (os.cpu_count() or 8) - 4))
  work = pathlib.Path(args.work)
  d = hf_dir(work)
  tok = parity.tok_load(d)
  prompts = parity.make_prompts(tok, N, LENGTH, seed=LENGTH)
  hf = parity.hf_load(d)
  o = dict(model_name=MODEL, scan_layers='false', per_device_batch_size=1, max_target_length=LENGTH,
           max_prefill_predict_length=128, skip_jax_distributed_system='true', enable_checkpointing='true',
           async_checkpointing='false', run_name='gate14-logits', base_output_directory=str(work / 'logits-run'),
           ici_fsdp_parallelism=1, load_parameters_path=args.ckpt, checkpoint_storage_use_ocdbt='false',
           checkpoint_storage_use_zarr3='false', **parity.FP32)
  fwd = parity.mt_forward_fn(parity.mt_config(args.maxtext, o))
  kls, agree = [], []
  t0 = time.time()
  for ids in prompts:
    with torch.no_grad():
      ref = hf(torch.from_numpy(ids[None]).long(), use_cache=False).logits[0].float().numpy()
    kl, ag = parity.kl_top1(ref, fwd(ids))
    kls.append(kl)
    agree.append(ag)
  kl, ag = np.concatenate(kls), np.concatenate(agree)
  res = dict(top1=float(ag.mean()), mean_kl=float(kl.mean()), max_kl=float(kl.max()), positions=int(kl.size),
             seconds=round(time.time() - t0))
  res['pass'] = res['top1'] >= GATE['top1'] and res['mean_kl'] < GATE['mean_kl'] and res['max_kl'] < GATE['max_kl']
  (work / 'gate14.json').write_text(json.dumps(res, indent=1))
  log('LOGITS ' + json.dumps(res))
  if not res['pass']:
    raise SystemExit(f'GATE_FAIL logits outside {GATE}')


def cmd_all(args):
  os.environ['JAX_PLATFORMS'] = 'cpu'   # this process only fetches; the logits worker gets one TPU chip
  os.environ['TPU_VISIBLE_DEVICES'] = ''
  pathlib.Path(args.work).mkdir(parents=True, exist_ok=True)
  cmd_fetch(args)
  out = pathlib.Path(args.work) / 'logits.log'
  with open(out, 'w') as f:
    try:
      rc = subprocess.run([sys.executable, '-u', str(pathlib.Path(__file__).resolve()), 'logits', args.work,
                           '--maxtext', args.maxtext, '--ckpt', args.ckpt], env=parity.chip_env(0), stdout=f,
                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=args.timeout_s, check=False).returncode
    except subprocess.TimeoutExpired:
      raise SystemExit(f'GATE_FAIL logits worker passed its {args.timeout_s}s timeout') from None
  if rc != 0:
    raise SystemExit(f'GATE_FAIL logits worker rc {rc}: {out.read_text()[-300:]}')
  res = json.loads((pathlib.Path(args.work) / 'gate14.json').read_text())
  log('GATE ' + json.dumps(dict(top1=round(res['top1'], 5), mean_kl=float(f"{res['mean_kl']:.1e}"),
                                max_kl=float(f"{res['max_kl']:.1e}")), separators=(',', ':')))


def main():
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest='cmd', required=True)
  for name in ('all', 'fetch', 'logits'):
    p = sub.add_parser(name)
    p.add_argument('work')
    p.add_argument('--maxtext', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--timeout-s', type=int, default=3600)
  args = ap.parse_args()
  os.environ.setdefault('OLMICRO_MAXTEXT', args.maxtext)
  {'all': cmd_all, 'fetch': cmd_fetch, 'logits': cmd_logits}[args.cmd](args)


if __name__ == '__main__':
  main()
