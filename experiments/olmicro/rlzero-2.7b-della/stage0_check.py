#!/usr/bin/env python3
"""Stage 0 checks for the OLMicro-2.7B RL-Zero on Della (DESIGN.md "Stages", stage 0). Run by stage0.slurm.

Copied from ../rlzero-1.4b-gpu/stage0_check.py; the changes are raw log-probs, two completions forced past
LONG_FORCED tokens with a gate on tokens past LATE2, the A100 check, and format-valid counts reported for the tiny run.

Each subcommand writes <out>/<name>.json and prints one line, "STAGE0 <name> PASS|FAIL {...}".
  env       Installed versions equal constraints.txt, both OLMicro plugins come from OLMICRO_REF, torch sees a GPU of
            compute capability >= 8.0 (the name, driver and CUDA build are recorded; Della's gpu80 nodes are A100).
  template  The tokenizer verl loads (AutoTokenizer on setup_env.sh's tokenizer dir, whose chat template is
            data/prompts/chat_template.jinja) against tokenizer.json, and its default chat template against
            shared_format.render, on all 512 census problems. Special tokens: no BOS, EOS 100257, pad 100277.
  reward    reward_verl.self_test, in this process and in a Ray worker (where verl's reward loop runs managers).
  vllm      Samples N_PROBLEMS completions (T 1.0, top-p 1.0, up to 16,384 tokens) with vLLM + AI2's plugin, with raw
            log-probs (the recipe's logprobs_mode, as the TPU), keeping each sampled token's log-prob and the top-1
            token. The last N_FORCED requests set min_tokens=LONG_FORCED (EOS is blocked until then; raw log-probs are
            taken before that masking), so the 16K end is always compared. The attention backend is pinned to
            FLASH_ATTN (offline nodes; the job log shows the backend each engine selected).
  hf        Teacher-forces those sequences through the HF model + fla kernels in bf16 (noise floor) and fp32
            (Triton fp32 dots in IEEE precision by default and TF32 off in torch; fla 0.5.2's GDN triangular solve
            still asks for TF32 explicitly on Ampere, so the fp32 reference is not pure fp32 there. That raises the
            bf16 noise floor and vLLM's error alike, and the padding checks compare fp32 with fp32 on the same kernels)
            (reference), gathering fp32 log-probs of the sampled token, of vLLM's top-1 and of bf16's top-1 (for a
            tie-aware top-1 agreement). Padding checks on 2,048-token prefixes in fp32: right padding in a batch of 2
            (verl's actor batches) and left padding in batches of 2 and 1.
  compare   The parity gate, vLLM against HF fp32 beside HF bf16 against HF fp32, all on sampled tokens:
              lengths and token ids line up exactly, every value is finite, at least N_FORCED completions have
              >= LONG_FORCED tokens;
              top-1 agreement (tie-aware) >= max(bf16's - 0.01, 0.95);
              mean |dlogp| <= T = min(max(3 x bf16's, 0.01), 0.05), overall, per request (<= 2T), on tokens past
              positions LONG and LATE2 pooled (<= T), and past LATE2 per request (<= 2T, each request with >= 1,024
              tokens there; at least N_FORCED such requests);
              padding: right pad and left pad (batch 2) max |dlogp| <= 1e-3; left pad at batch 1 is reported only.
            The TPU port's gate (top-1 >= 99.9%, KL < 1e-5) compared fp32 with fp32; vLLM samples in bf16, so this
            one is set against the bf16 noise floor, with absolute caps.
  tiny      A 2-step verl run on RLGPU_TINY_GPUS GPUs (1 on Della, 2 on Neuronic; recipe.tiny_overrides): real dataset, chat template, vLLM rollout with
            the weight sync from FSDP, and the reward manager in the reward loop. Passes when both steps log, the
            rollout-vs-actor mismatch is small at both (|rollout_corr/kl| < 0.05, rollout_corr/k3_kl < 0.05; a
            failed sync makes them large), every prompt the reward manager saw equals shared_format's, and no grader
            failed. Format-valid and correct counts are reported, not gated: at 1,024 tokens a base model rarely
            closes its answer, and the reward check above covers both cases through the real decode path.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = Path(os.environ.get('OLMICRO_PROMPTS_DIR') or HERE / 'prompts')
sys.path[:0] = [str(HERE), str(PROMPTS)]
import shared_format  # noqa: E402  pylint: disable=wrong-import-position

OLM = shared_format.OLMICRO
PAD_ID = 100277
CENSUS = HERE / 'data' / 'census-smoke.parquet'
N_PROBLEMS = 16
GEN_TOKENS = 16384
LONG = 4096
LATE2 = 12288
N_FORCED = 2
LONG_FORCED = 15360
PAD_PREFIX = 2048
SEED = 20261211
PLUGINS = ['olmicro-transformers-plugin', 'olmicro-vllm-plugin']


def model_dir():
  return os.environ['RLGPU_MODEL']


def tokenizer_dir():
  return os.environ['RLGPU_TOKENIZER']


def problems(n=None):
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  rows = pq.read_table(CENSUS).to_pylist()
  return rows if n is None else rows[:n]


def finish(out, name, ok, res):
  res = dict(check=name, ok=bool(ok), **res)
  (out / f'{name}.json').write_text(json.dumps(res, indent=1, default=str))
  brief = {k: v for k, v in res.items() if k not in ('per_problem', 'rows', 'ray_rows', 'versions', 'mismatches',
                                                       'metrics', 'keys')}
  print(f'STAGE0 {name} {"PASS" if ok else "FAIL"} ' + json.dumps(brief, default=str)[:2000], flush=True)
  return 0 if ok else 1


def pins():
  out = {}
  for line in (HERE / 'constraints.txt').read_text().splitlines():
    line = line.split('#')[0].strip()
    if line:
      name, ver = line.split('==')
      out[name.strip()] = ver.strip()
  return out


def check_env(out):
  import torch  # pylint: disable=import-outside-toplevel
  want = pins()
  versions, wrong = {}, {}
  for p in list(want) + PLUGINS:
    try:
      versions[p] = metadata.version(p)
    except metadata.PackageNotFoundError:
      versions[p] = None
  for p, v in want.items():
    if versions[p] is None or versions[p].split('+')[0] != v:
      wrong[p] = dict(want=v, got=versions[p])
  ref = os.environ.get('OLMICRO_REF', '')
  plugin_refs = {}
  for p in PLUGINS:
    try:
      plugin_refs[p] = json.loads(metadata.distribution(p).read_text('direct_url.json') or '{}').get(
          'vcs_info', {}).get('commit_id')
    except metadata.PackageNotFoundError:
      plugin_refs[p] = None
  refs_ok = bool(ref) and all(c == ref for c in plugin_refs.values())
  smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                       capture_output=True, text=True, check=False).stdout.strip()
  cuda = torch.cuda.is_available()
  cap = torch.cuda.get_device_capability(0) if cuda else None
  name = torch.cuda.get_device_name(0) if cuda else None
  ok = cuda and cap >= (8, 0) and not wrong and refs_ok
  return finish(out, 'env', ok, dict(gpu=name, cluster=os.environ.get('RLGPU_CLUSTER'), nvidia_smi=smi, torch_cuda=torch.version.cuda,
                                     capability=cap, wrong_versions=wrong, plugin_refs=plugin_refs, refs_ok=refs_ok,
                                     versions=versions))


def check_template(out):
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
  tok = AutoTokenizer.from_pretrained(tokenizer_dir())
  raw = Tokenizer.from_file(str(Path(model_dir()) / 'tokenizer.json'))
  special = dict(cls=type(tok).__name__, bos=tok.bos_token_id, eos=tok.eos_token_id, pad=tok.pad_token_id,
                 template_is_shared=(tok.chat_template or '').strip() == shared_format.CHAT_TEMPLATE.strip())
  special_ok = (special['bos'] is None and special['eos'] == OLM.eos_id and special['pad'] == PAD_ID
                and special['template_is_shared'])
  mismatches = []
  rows = problems()
  for r in rows:
    want = shared_format.render(r['problem'], tokens=OLM)
    got = tok.apply_chat_template(shared_format.messages(r['problem']), add_generation_prompt=True, tokenize=False)
    ids_auto = list(tok.encode(got, add_special_tokens=False))
    ids_raw = raw.encode(want, add_special_tokens=False).ids
    ids_ref = shared_format.prompt_ids(r['problem'], raw, tokens=OLM)
    if got != want or ids_auto != ids_raw or ids_raw != ids_ref:
      mismatches.append(dict(problem_id=r['problem_id'], text_equal=got == want, auto_vs_raw=ids_auto == ids_raw,
                             raw_vs_ref=ids_raw == ids_ref, got_head=got[:80], want_head=want[:80]))
  sample = 'x = 2024, y = 3.14159\t\\frac{1}{2} </think>\n<answer>\\boxed{42}</answer>'
  round_trip = tok.decode(list(tok.encode(sample, add_special_tokens=False)) + [OLM.eos_id], skip_special_tokens=False)
  sample_ok = (list(tok.encode(sample, add_special_tokens=False)) == raw.encode(sample, add_special_tokens=False).ids
               and round_trip == sample + OLM.eos)
  ok = special_ok and not mismatches and sample_ok
  return finish(out, 'template', ok, dict(special=special, special_ok=special_ok, problems=len(rows),
                                          n_mismatches=len(mismatches), mismatches=mismatches[:20],
                                          sample_ok=sample_ok))


def _reward_self_test(tok_dir, here, prompts):
  """Also runs in a Ray worker, so it takes everything it needs as arguments."""
  sys.path[:0] = [here, prompts]
  from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel
  import reward_verl  # pylint: disable=import-outside-toplevel
  return reward_verl.self_test(AutoTokenizer.from_pretrained(tok_dir))


def check_reward(out):
  import ray  # pylint: disable=import-outside-toplevel
  args = (tokenizer_dir(), str(HERE), str(PROMPTS))
  ok, rows = _reward_self_test(*args)
  ray.init(num_cpus=4, include_dashboard=False, runtime_env=dict(env_vars=dict(OLMICRO_PROMPTS_DIR=str(PROMPTS))))
  try:
    ray_ok, ray_rows = ray.get(ray.remote(_reward_self_test).remote(*args), timeout=600)
  except Exception as e:  # pylint: disable=broad-except
    ray_ok, ray_rows = False, [dict(case='ray worker', ok=False, reason=f'{type(e).__name__}: {e}'[:500])]
  finally:
    ray.shutdown()
  return finish(out, 'reward', ok and ray_ok, dict(rows=rows, ray_rows=ray_rows, ray_ok=ray_ok,
                                                   failed=[r['case'] for r in rows + ray_rows if not r['ok']]))


def check_vllm(out):
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  from vllm import LLM, SamplingParams  # pylint: disable=import-outside-toplevel
  from vllm.inputs import TokensPrompt  # pylint: disable=import-outside-toplevel
  raw = Tokenizer.from_file(str(Path(model_dir()) / 'tokenizer.json'))
  rows = problems(N_PROBLEMS)
  prompts = [shared_format.prompt_ids(r['problem'], raw, tokens=OLM) for r in rows]
  t0 = time.time()
  llm = LLM(model=model_dir(), dtype='bfloat16', mamba_ssm_cache_dtype='float32', seed=SEED,
            max_model_len=max(map(len, prompts)) + GEN_TOKENS, gpu_memory_utilization=0.85,
            logprobs_mode='raw_logprobs', attention_backend='FLASH_ATTN')
  base = dict(temperature=1.0, top_p=1.0, max_tokens=GEN_TOKENS, logprobs=1)
  params = [SamplingParams(**base, seed=SEED + i, min_tokens=LONG_FORCED if i >= N_PROBLEMS - N_FORCED else 0)
            for i in range(N_PROBLEMS)]
  outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params)
  seqs, problems_seen = [], []
  for r, p, o in zip(rows, prompts, outs, strict=True):
    c = o.outputs[0]
    ids = list(c.token_ids)
    if len(c.logprobs) != len(ids) or list(o.prompt_token_ids) != p:
      problems_seen.append(dict(problem_id=r['problem_id'], logprobs=len(c.logprobs), tokens=len(ids),
                                prompt_equal=list(o.prompt_token_ids) == p))
      continue
    lps, top1 = [], []
    for tid, d in zip(ids, c.logprobs, strict=True):
      lps.append(float(d[tid].logprob))
      top1.append(int(min(d.items(), key=lambda kv: kv[1].rank)[0]))
    seqs.append(dict(problem_id=r['problem_id'], prompt_ids=p, completion_ids=ids, logprob=lps, top1=top1,
                     finish_reason=c.finish_reason))
  (out / 'vllm_seqs.json').write_text(json.dumps(seqs))
  lens = [len(s['completion_ids']) for s in seqs]
  ok = not problems_seen and len(seqs) == N_PROBLEMS and all(lens)
  return finish(out, 'vllm', ok, dict(seconds=round(time.time() - t0), completion_tokens=lens, problems=problems_seen,
                                      finish=[s['finish_reason'] for s in seqs],
                                      ends_with_eos=[s['completion_ids'][-1:] == [OLM.eos_id] for s in seqs]))


def _forward(model, torch, ids_batch, mask=None, chunk=2048, gather=None):
  """Per row and per position t in 0..T-2: log p(ids[t+1]), argmax, max log p, and log p of each id in gather[row][t]
  (lists of candidate ids). The LM head and log-softmax run in fp32, in chunks."""
  x = torch.tensor(ids_batch, device='cuda')
  kw = dict(use_cache=False)
  if mask is not None:
    kw['attention_mask'] = torch.tensor(mask, device='cuda')
  h = model.model(input_ids=x, **kw).last_hidden_state
  rows = []
  for b in range(x.shape[0]):
    lp, top1, mx, cand = [], [], [], []
    for s in range(0, x.shape[1] - 1, chunk):
      e = min(s + chunk, x.shape[1] - 1)
      lsm = torch.log_softmax(model.lm_head(h[b, s:e]).float(), -1)
      lp.append(lsm.gather(-1, x[b, s + 1:e + 1, None])[:, 0])
      m, a = lsm.max(-1)
      top1.append(a)
      mx.append(m)
      if gather is not None:
        g = torch.tensor(gather[b][s:e], device='cuda')
        cand.append(lsm.gather(-1, g))
    row = dict(logprob=torch.cat(lp).cpu().tolist(), top1=torch.cat(top1).cpu().tolist(),
               maxlp=torch.cat(mx).cpu().tolist())
    if gather is not None:
      row['cand'] = torch.cat(cand).cpu().tolist()
    rows.append(row)
  return rows


def check_hf(out):
  # The fp32 reference must be fp32: Triton (fla's GDN kernels) defaults fp32 tl.dot to TF32 on tensor cores, and
  # torch matmuls may use TF32 too (Codex c20261211-075827). Set before any kernel compiles in this process. fla's
  # GDN solve requests TF32 explicitly on Ampere, which this can't change (Codex c20261211-081023).
  os.environ['TRITON_F32_DEFAULT'] = 'ieee'
  import torch  # pylint: disable=import-outside-toplevel
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False
  from transformers import AutoModelForCausalLM  # pylint: disable=import-outside-toplevel
  seqs = json.loads((out / 'vllm_seqs.json').read_text())
  t0 = time.time()
  # the model code shipped in the snapshot (trust_remote_code), the same implementation verl's actor loads
  model = AutoModelForCausalLM.from_pretrained(model_dir(), dtype=torch.bfloat16, attn_implementation='sdpa',
                                               trust_remote_code=True)
  model = model.cuda().eval()
  modeling = sys.modules[type(model).__module__]
  res = dict(triton_f32_default=os.environ['TRITON_F32_DEFAULT'], model_module=type(model).__module__, fla_fast_path=bool(getattr(modeling, 'is_fast_path_available', False)),
             sdpa_flash=torch.backends.cuda.flash_sdp_enabled(), sdpa_mem_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
             sdpa_math=torch.backends.cuda.math_sdp_enabled())
  hf = dict(bf16=[], fp32=[])
  with torch.no_grad():
    for s in seqs:
      p = len(s['prompt_ids'])
      r = _forward(model, torch, [s['prompt_ids'] + s['completion_ids']])[0]
      hf['bf16'].append(dict(logprob=r['logprob'][p - 1:], top1=r['top1'][p - 1:]))
    res['bf16_peak_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    model = model.to(torch.float32)
    torch.cuda.reset_peak_memory_stats()
    for s, b in zip(seqs, hf['bf16'], strict=True):
      p = len(s['prompt_ids'])
      n = len(s['completion_ids'])
      gather = [[0, 0]] * (p - 1) + [[v, w] for v, w in zip(s['top1'], b['top1'], strict=True)]
      r = _forward(model, torch, [s['prompt_ids'] + s['completion_ids']], gather=[gather])[0]
      hf['fp32'].append(dict(problem_id=s['problem_id'], ids_hash=_ids_hash(s),
                             logprob=r['logprob'][p - 1:], top1=r['top1'][p - 1:], maxlp=r['maxlp'][p - 1:],
                             lp_vllm_top1=[c[0] for c in r['cand'][p - 1:]],
                             lp_bf16_top1=[c[1] for c in r['cand'][p - 1:]]))
      assert len(hf['fp32'][-1]['logprob']) == n, (len(hf['fp32'][-1]['logprob']), n)
    res['fp32_peak_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    # padding checks on 2,048-token prefixes (fp32): two sequences of different lengths, batch of 2 and of 1
    longest = sorted(seqs, key=lambda q: -len(q['prompt_ids'] + q['completion_ids']))[:2]
    a = (longest[0]['prompt_ids'] + longest[0]['completion_ids'])[:PAD_PREFIX]
    b = (longest[1]['prompt_ids'] + longest[1]['completion_ids'])[:len(a) * 3 // 4]   # shorter than a, so k > 0
    ref_a, ref_b = (_forward(model, torch, [q])[0]['logprob'] for q in (a, b))
    k = len(a) - len(b)

    def diff(*pairs):   # max |difference| over all pairs; NaN when any difference isn't finite (max() hides NaN)
      d = [abs(u - v) for x, y in pairs for u, v in zip(x, y, strict=True)]
      return max(d) if d and all(math.isfinite(v) for v in d) else float('nan')
    right = _forward(model, torch, [a, b + [PAD_ID] * k], mask=[[1] * len(a), [1] * len(b) + [0] * k])
    left = _forward(model, torch, [a, [PAD_ID] * k + b], mask=[[1] * len(a), [0] * k + [1] * len(b)])
    left1 = _forward(model, torch, [[PAD_ID] * k + b], mask=[[0] * k + [1] * len(b)])
    res.update(pad_tokens=[len(a), len(b)],
               pad_right_b2=diff((right[0]['logprob'], ref_a), (right[1]['logprob'][:len(b) - 1], ref_b)),
               pad_left_b2=diff((left[0]['logprob'], ref_a), (left[1]['logprob'][k:], ref_b)),
               pad_left_b1=diff((left1[0]['logprob'][k:], ref_b)))
  (out / 'hf_logprobs.json').write_text(json.dumps(hf))
  res['seconds'] = round(time.time() - t0)
  return finish(out, 'hf', res['fla_fast_path'], res)


def _ids_hash(s):
  import hashlib  # pylint: disable=import-outside-toplevel
  return hashlib.sha256(json.dumps([s['prompt_ids'], s['completion_ids']]).encode()).hexdigest()[:16]


def _metrics(lp_a, lp_b, agree):
  n = len(lp_a)
  d = [abs(a - b) for a, b in zip(lp_a, lp_b, strict=True)]
  return dict(tokens=n, top1=sum(agree) / n, mean_abs=sum(d) / n, max_abs=max(d),
              mean_diff=sum(a - b for a, b in zip(lp_a, lp_b, strict=True)) / n)


def check_compare(out, tie=1e-4):
  seqs = json.loads((out / 'vllm_seqs.json').read_text())
  hf = json.loads((out / 'hf_logprobs.json').read_text())
  hf_res = json.loads((out / 'hf.json').read_text())
  aligned = len(seqs) == len(hf['fp32']) == len(hf['bf16']) and all(
      f['problem_id'] == s['problem_id'] and f['ids_hash'] == _ids_hash(s)
      and len(s['completion_ids']) == len(s['logprob']) == len(s['top1']) == len(f['logprob']) == len(f['maxlp'])
      == len(f['lp_vllm_top1']) == len(f['lp_bf16_top1']) == len(f['top1']) == len(b['logprob']) == len(b['top1'])
      for s, f, b in zip(seqs, hf['fp32'], hf['bf16']))
  if not aligned:
    return finish(out, 'compare', False, dict(error='vLLM and HF sequences do not line up'))
  values = [x for s in seqs for x in s['logprob']] + [x for h in hf['bf16'] for x in h['logprob']] + [
      x for f in hf['fp32'] for k in ('logprob', 'maxlp', 'lp_vllm_top1', 'lp_bf16_top1') for x in f[k]] + [
      hf_res['pad_right_b2'], hf_res['pad_left_b2'], hf_res['pad_left_b1']]
  finite = all(math.isfinite(x) for x in values)
  v_lp, f_lp, b_lp, v_agree, b_agree = [], [], [], [], []
  late, late2 = dict(v=[], f=[], a=[]), dict(v=[], f=[], a=[])
  late2_per = []
  per_problem = []
  for s, f, b in zip(seqs, hf['fp32'], hf['bf16']):
    va = [m - c <= tie for m, c in zip(f['maxlp'], f['lp_vllm_top1'])]   # vLLM's top-1 is (tied for) fp32's argmax
    ba = [m - c <= tie for m, c in zip(f['maxlp'], f['lp_bf16_top1'])]
    v_lp += s['logprob']
    f_lp += f['logprob']
    b_lp += b['logprob']
    v_agree += va
    b_agree += ba
    late['v'] += s['logprob'][LONG:]
    late['f'] += f['logprob'][LONG:]
    late['a'] += va[LONG:]
    late2['v'] += s['logprob'][LATE2:]
    late2['f'] += f['logprob'][LATE2:]
    late2['a'] += va[LATE2:]
    if len(s['logprob']) - LATE2 >= 1024:
      late2_per.append(dict(problem_id=s['problem_id'],
                            **_metrics(s['logprob'][LATE2:], f['logprob'][LATE2:], va[LATE2:])))
    per_problem.append(dict(problem_id=s['problem_id'], **_metrics(s['logprob'], f['logprob'], va)))
  vllm_vs_fp32 = _metrics(v_lp, f_lp, v_agree)
  bf16_vs_fp32 = _metrics(b_lp, f_lp, b_agree)
  thresh = min(max(3 * bf16_vs_fp32['mean_abs'], 0.01), 0.05)
  late_res = _metrics(late['v'], late['f'], late['a']) if late['v'] else None
  late2_res = _metrics(late2['v'], late2['f'], late2['a']) if late2['v'] else None
  n_long = sum(len(s['completion_ids']) >= LONG_FORCED for s in seqs)
  gates = dict(finite=finite,
               long_completions=n_long >= N_FORCED,
               top1=vllm_vs_fp32['top1'] >= max(bf16_vs_fp32['top1'] - 0.01, 0.95),
               mean_abs=vllm_vs_fp32['mean_abs'] <= thresh,
               per_request=all(p['mean_abs'] <= 2 * thresh for p in per_problem),
               late_tokens=late_res is not None and late_res['mean_abs'] <= thresh,
               late2_tokens=late2_res is not None and late2_res['mean_abs'] <= thresh,
               late2_per_request=len(late2_per) >= N_FORCED and all(p['mean_abs'] <= 2 * thresh for p in late2_per),
               pad_right_b2=hf_res['pad_right_b2'] <= 1e-3,
               pad_left_b2=hf_res['pad_left_b2'] <= 1e-3)
  return finish(out, 'compare', all(gates.values()), dict(
      gates=gates, threshold=thresh, vllm_vs_fp32=vllm_vs_fp32, bf16_vs_fp32=bf16_vs_fp32, late_tokens=late_res,
      late2_tokens=late2_res, late2_per_request=late2_per, n_long=n_long,
      pad=dict(right_b2=hf_res['pad_right_b2'], left_b2=hf_res['pad_left_b2'], left_b1=hf_res['pad_left_b1']),
      per_problem=per_problem))


def check_tiny(out):
  import recipe  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  data = out / 'tiny-train.parquet'
  subprocess.run([sys.executable, str(HERE / 'prepare_data.py'), str(CENSUS), str(data), '--limit', '64'], check=True)
  metrics_file, prompt_file = out / 'tiny-metrics.jsonl', out / 'tiny-prompts.jsonl'
  for f in (metrics_file, prompt_file):
    f.unlink(missing_ok=True)
  env = dict(os.environ, VERL_FILE_LOGGER_PATH=str(metrics_file), RLGPU_PROMPT_CHECK_FILE=str(prompt_file),
             RLGPU_REWARD_PROCS='4', OLMICRO_PROMPTS_DIR=str(PROMPTS))
  cmd = [sys.executable, '-m', 'verl.trainer.main_ppo'] + recipe.tiny_overrides(
      model_dir(), tokenizer_dir(), HERE, str(data), str(out), int(os.environ.get('SLURM_CPUS_PER_TASK', '12')),
      seed=int(os.environ.get('RLGPU_TINY_SEED', '1')), n_gpus=int(os.environ.get('RLGPU_TINY_GPUS', '1')))
  (out / 'tiny-cmd.json').write_text(json.dumps(cmd, indent=1))
  t0 = time.time()
  with open(out / 'tiny-verl.log', 'w') as log:
    rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False, timeout=5400).returncode
  steps = {}
  if metrics_file.exists():
    for line in metrics_file.read_text().splitlines():
      rec = json.loads(line)
      steps.setdefault(int(rec['step']), {}).update(rec['data'])
  pick = re.compile(r'(rollout_corr/(kl|k3_kl)|critic/score/mean|response_length/mean|reward_extra_info.*|.*prompt_ok.*|'
                    r'.*grader_failed.*|.*format_valid.*|.*acc.*)$')
  metrics = {s: {k: v for k, v in d.items() if pick.match(k)} for s, d in sorted(steps.items())}
  keys = sorted({k for d in steps.values() for k in d})
  checks = [json.loads(l) for l in prompt_file.read_text().splitlines()] if prompt_file.exists() else []
  sync, grad = {}, {}
  for s in range(1, recipe.TINY_STEPS + 1):
    d = steps.get(s, {})
    kl, k3, g = d.get('rollout_corr/kl'), d.get('rollout_corr/k3_kl'), d.get('actor/grad_norm')
    sync[s] = (kl is not None and k3 is not None and math.isfinite(kl) and math.isfinite(k3) and abs(kl) < 0.05
               and -1e-6 <= k3 < 0.05)
    grad[s] = g
  expected_items = recipe.TINY_STEPS * recipe.TINY_PROMPTS * recipe.TINY_SAMPLES
  # step 1 must update the weights (finite, positive gradient: needs some reward variation in the batch); then step
  # 2's rollout comes from the synced weights, and its mismatch against the actor stays small only if the sync worked
  gates = dict(exit_ok=rc == 0, all_steps=all(s in steps for s in sync), sync_all_steps=all(sync.values()),
               step1_updated=grad.get(1) is not None and math.isfinite(grad[1]) and grad[1] > 0,
               grads_finite=all(g is not None and math.isfinite(g) for g in grad.values()),
               all_items_checked=len(checks) == expected_items,
               prompts_ok=bool(checks) and all(c['ok'] == 1.0 for c in checks),
               no_grader_failures=bool(checks) and not any(c['grader_failed'] for c in checks))
  if not gates['step1_updated'] and grad.get(1) == 0:
    gates['note'] = ('step 1 had no reward variation (zero gradient), so the post-update sync is untested: resubmit '
                     'with another data seed: RLGPU_TINY_SEED=2 sbatch stage0.slurm on Della, '
                     'RLGPU_TINY_SEED=2 sbatch stage0-neuronic.slurm on Neuronic')
  tail = (out / 'tiny-verl.log').read_text(errors='replace').splitlines()[-30:] if rc else []
  ok = all(v for k, v in gates.items() if k != 'note')
  scores = [c['score'] for c in checks]
  return finish(out, 'tiny', ok, dict(
      gates=gates, exit_code=rc, seconds=round(time.time() - t0), grad_norm=grad, items_checked=len(checks),
      format_valid_items=sum(abs(x - 1.0) < 1e-9 or abs(x - 0.2) < 1e-9 for x in scores),
      correct_items=sum(abs(x - 1.0) < 1e-9 or abs(x - 0.8) < 1e-9 for x in scores),
      items_expected=expected_items,
      rows_in_data=pq.read_metadata(data).num_rows, metrics=metrics, keys=keys, log_tail=tail))


CHECKS = dict(env=check_env, template=check_template, reward=check_reward, vllm=check_vllm, hf=check_hf,
              compare=check_compare, tiny=check_tiny)


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('check', choices=sorted(CHECKS))
  ap.add_argument('--out', required=True, type=Path)
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  sys.exit(CHECKS[args.check](args.out))


if __name__ == '__main__':
  main()
