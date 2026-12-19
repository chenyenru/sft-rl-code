#!/usr/bin/env python3
"""Logit parity gate for Qwen3.5-0.8B with images (TRACK-V.md): the converted MaxText checkpoint with its vision tower
(convert_q35v.py) against Hugging Face transformers on the same image+text prompts, teacher-forced, every position.

Prompts (the model's own chat template, stage0 prompts.render, each followed by a fixed reply):
  chart-*       a bar chart drawn here (ChartQA style: title, axis labels, values), a ChartQA-style question, both modes
  charts-2img   two images in one prompt (the chart and a small table)
  paper-3pages  a PaperScorer-Vision prompt (the ICLR preamble, title + abstract, three page images)
  text-only     no image (the text path, for reference with track T's parity)
Every image goes through the eval protocol's rule first (stage0/images.py: pixel cap, fixed grid), as in training.

Checked before any logits: the HF processor (AutoProcessor of the snapshot) gives exactly our token ids (one
<|image_pad|> per image expanded to (h/2)(w/2)), our pixel values and grids, and HF's get_rope_index gives our M-RoPE
positions. HF runs fp32 on CPU; MaxText runs on one TPU chip in fp32 (matmul precision highest) and in the training
dtypes (bf16 activations and vision tower, fp32 weights). Per precision: max / mean |logit diff|, top-1 agreement, mean
and max KL(HF || MaxText) per position, on text positions (the input token is not <|image_pad|>; image-position numbers
are reported separately as info), overall and after the first image; fp32 uses an fp32 tied-embedding table, fp32_stock
MaxText's bf16 cast (info); plus the image ablation
(the logits after the image change when its pixels are zeroed; each image zeroed alone in both HF and MaxText, compared). Gate (fp32): top-1 >= 0.99 and mean KL <= 1e-3 overall
and after-image; on every prompt's reply tokens; with each image zeroed alone in both HF and MaxText (and each image
must move the logits). Writes OUT_JSON, prints one PARITY / PARITY_FAIL line.

  parity_q35v.py HF_DIR CKPT_ITEMS MAXTEXT_ROOT RUN_DIR OUT_JSON STAGE0_DIR
"""
import json
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q35v_data as D  # noqa: E402
import q35v_mt  # noqa: E402

MODEL = 'qwen3.5-0.8b'
GATE_TOP1, GATE_KL = 0.99, 1e-3
FP32 = dict(dtype='float32', weight_dtype='float32', dtype_mm='float32', matmul_precision='highest',
            float32_logits='true', float32_qk_product='true', activations_in_float32='true', logits_dot_in_fp32='true',
            attention='dot_product')
TRAIN = dict(dtype='bfloat16', weight_dtype='float32', dtype_mm='bfloat16', attention='dot_product')


def font(size):
  from PIL import ImageFont  # pylint: disable=import-outside-toplevel
  for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/dejavu/DejaVuSans.ttf'):
    if os.path.exists(f):
      return ImageFont.truetype(f, size)
  return ImageFont.load_default()


def bar_chart():
  from PIL import Image, ImageDraw  # pylint: disable=import-outside-toplevel
  im = Image.new('RGB', (900, 600), 'white')
  d = ImageDraw.Draw(im)
  d.text((250, 20), 'Quarterly revenue by region, 2024 ($M)', fill='black', font=font(22))
  vals = [('North', 42.5), ('South', 31.0), ('East', 55.2), ('West', 27.8), ('Central', 38.4)]
  d.line((80, 520, 860, 520), fill='black', width=2)
  d.line((80, 80, 80, 520), fill='black', width=2)
  for t in range(0, 61, 10):
    y = 520 - t * 7
    d.text((40, y - 8), str(t), fill='black', font=font(14))
  colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
  for i, ((name, v), c) in enumerate(zip(vals, colors)):
    x0 = 120 + i * 150
    d.rectangle((x0, 520 - v * 7, x0 + 90, 520), fill=c)
    d.text((x0 + 20, 528), name, fill='black', font=font(16))
    d.text((x0 + 22, 520 - v * 7 - 22), f'{v}', fill='black', font=font(16))
  return im


def table_image():
  from PIL import Image, ImageDraw  # pylint: disable=import-outside-toplevel
  im = Image.new('RGB', (420, 260), 'white')
  d = ImageDraw.Draw(im)
  rows = [('Region', 'Stores'), ('North', '12'), ('South', '9'), ('East', '17'), ('West', '7')]
  for r, (a, b) in enumerate(rows):
    d.text((30, 20 + r * 45), a, fill='black', font=font(20))
    d.text((260, 20 + r * 45), b, fill='black', font=font(20))
    d.line((20, 60 + r * 45, 400, 60 + r * 45), fill='gray')
  return im


LOREM = ('We study how small language models learn from supervised traces and from reinforcement learning with '
         'verifiable rewards, comparing both at equal numbers of problems across four domains. ')


def page(n):
  from PIL import Image, ImageDraw  # pylint: disable=import-outside-toplevel
  im = Image.new('RGB', (1700, 2200), 'white')
  d = ImageDraw.Draw(im)
  y = 150
  if n == 0:
    d.text((300, 120), 'Supervision or Reward? A Per-Domain Study', fill='black', font=font(48))
    y = 260
  for k in range(38):
    d.text((150, y + k * 48), (LOREM * 3)[(k * 37 + n * 11) % 200:][:95], fill='black', font=font(28))
  d.text((830, 2100), str(n + 1), fill='black', font=font(28))
  return im


def items(prompts):
  ct = prompts.image_question_content('chart', 'Which region had the highest revenue?')
  two = [{'type': 'image', 'ref': 'chart'}, {'type': 'image', 'ref': 'table'},
         prompts.text('How many stores does the region with the highest revenue have?\n' + prompts.BOXED_SUFFIX)]
  paper = prompts.ps_vision_content('Supervision or Reward? A Per-Domain Study\n\nAbstract: ' + LOREM +
                                    '\n<image>\n<image>\n<image>', ['p0', 'p1', 'p2'])
  return [
      ('chart-nonthinking', {'content': ct}, False, 'The East bar is the tallest at 55.2.\n\n\\boxed{East}'),
      ('chart-thinking', {'content': ct}, True, 'East is 55.2, the largest.\n</think>\n\n\\boxed{East}'),
      ('charts-2img', {'content': two}, False, 'East has the highest revenue and 17 stores. \\boxed{17}'),
      ('paper-3pages', {'system': 'You are an expert academic reviewer tasked with evaluating research papers.',
                        'content': paper}, False, '\\boxed{Accept}'),
      ('text-only', {'content': [prompts.text('What is 17 times 23? ' + prompts.BOXED_SUFFIX)]}, False,
       '17 x 23 = 391. \\boxed{391}'),
  ]


def compare(ref, got):
  import torch  # pylint: disable=import-outside-toplevel
  diff = np.abs(ref - got)
  p = torch.log_softmax(torch.from_numpy(ref), -1)
  q = torch.log_softmax(torch.from_numpy(got), -1)
  kl = (p.exp() * (p - q)).sum(-1).numpy()
  return dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()), top1=float((ref.argmax(-1) == got.argmax(-1)).mean()),
              mean_kl=float(kl.mean()), max_kl=float(kl.max()), positions=int(ref.shape[0]))


def pool(per, names):
  w = np.array([per[n]['positions'] for n in names], dtype=np.float64)
  return dict(max_abs=max(per[n]['max_abs'] for n in names),
              mean_abs=float(sum(per[n]['mean_abs'] * per[n]['positions'] for n in names) / w.sum()),
              top1=float(sum(per[n]['top1'] * per[n]['positions'] for n in names) / w.sum()),
              mean_kl=float(sum(per[n]['mean_kl'] * per[n]['positions'] for n in names) / w.sum()),
              max_kl=max(per[n]['max_kl'] for n in names), positions=int(w.sum()))


def fp32_tied_logits(on):
  """MaxText's tied-embedding logits round the embedding table to bf16 (layers/embeddings.attend_on_embedding,
  upstream). The gate's fp32 run uses an fp32 table (as the CPU tests do); 'fp32_stock' keeps MaxText's cast."""
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  from maxtext.layers import decoders, embeddings, nnx_decoders  # pylint: disable=import-outside-toplevel

  def attend_fp32(query, table, attend_dtype, config, out_sharding=None):
    del config, out_sharding
    return jnp.dot(query, jnp.asarray(table, jnp.float32).T, preferred_element_type=attend_dtype)

  fn = attend_fp32 if on else embeddings.attend_on_embedding
  decoders.attend_on_embedding = nnx_decoders.attend_on_embedding = fn


def mt_runner(maxtext_root, run_dir, ckpt, length, prec):
  import jax  # pylint: disable=import-outside-toplevel
  fp32_tied_logits(prec == 'fp32')
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  from maxtext.utils import maxtext_utils  # pylint: disable=import-outside-toplevel
  o = dict(model_name=MODEL, scan_layers='false', use_multimodal='true', use_mrope='true', per_device_batch_size=1,
           max_target_length=length, max_prefill_predict_length=min(128, length), skip_jax_distributed_system='true',
           enable_checkpointing='true', async_checkpointing='false', run_name=f'parity-{prec}',
           base_output_directory=str(run_dir), ici_fsdp_parallelism=1, load_parameters_path=ckpt,
           remat_policy_for_vit='none', **(TRAIN if prec == 'train' else FP32))
  config = pyconfig.initialize(['parity', f'{maxtext_root}/src/maxtext/configs/base.yml'] + [f'{k}={v}' for k, v in o.items()])
  devs = jax.local_devices()
  if len(devs) != 1 or devs[0].platform != 'tpu':
    raise RuntimeError(f'expected exactly one local TPU chip, got {devs}')
  mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
  fwd, state = q35v_mt.make_forward(config, mesh)

  def run(b):
    with jax.set_mesh(mesh):
      out = fwd(state, *(jnp.asarray(b[k]) for k in ('ids', 'pos', 'seg', 'pix', 'grid')))
    return np.asarray(out, dtype=np.float32)
  return run


def main():
  hf_dir, ckpt, maxtext_root, run_dir, out_json, stage0_dir = sys.argv[1:7]
  sys.path.insert(0, stage0_dir)
  import prompts  # pylint: disable=import-outside-toplevel
  import torch  # pylint: disable=import-outside-toplevel
  import transformers  # pylint: disable=import-outside-toplevel
  torch.set_num_threads(max(8, (os.cpu_count() or 8) // 2))
  rule = D.load_protocol_image_rule()
  imgs = {'chart': bar_chart(), 'table': table_image(), 'p0': page(0), 'p1': page(1), 'p2': page(2)}
  fitted = {}
  for k, im in imgs.items():
    import io  # pylint: disable=import-outside-toplevel
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    fitted[k] = D.fit_image(buf.getvalue(), rule)
  proc = transformers.AutoProcessor.from_pretrained(hf_dir)
  tok = proc.tokenizer
  seqs = []
  for name, item, think, reply in items(prompts):
    text = prompts.render(item, think) + reply + '<|im_end|>'
    ref_prompt = tok.apply_chat_template(prompts.messages(item), add_generation_prompt=True, tokenize=False,
                                         enable_thinking=think)
    if ref_prompt != prompts.render(item, think):
      raise RuntimeError(f'{name}: pinned template render differs from the tokenizer chat template')
    refs = prompts.image_refs(item)
    ims = [fitted[r] for r in refs]
    grids = [D.image_grid(*im.shape[:2]) for im in ims]
    ids = D.expand_image_pads(tok(text, add_special_tokens=False)['input_ids'], grids)
    from PIL import Image  # pylint: disable=import-outside-toplevel
    enc = proc(text=[text], images=[Image.fromarray(im) for im in ims] or None, return_tensors='pt')
    if enc['input_ids'][0].tolist() != ids:
      raise RuntimeError(f'{name}: HF processor token ids differ from ours ({len(enc["input_ids"][0])} vs {len(ids)})')
    if ims:
      if [tuple(g) for g in enc['image_grid_thw'].tolist()] != grids:
        raise RuntimeError(f'{name}: grids {enc["image_grid_thw"].tolist()} vs ours {grids}')
      ours = np.concatenate([D.hf_pixel_values(im) for im in ims])
      dpx = float(np.abs(enc['pixel_values'].float().numpy() - ours).max())
      if dpx > 1e-5:
        raise RuntimeError(f'{name}: HF pixel values differ from ours by {dpx}')
    p_ids = D.expand_image_pads(tok(prompts.render(item, think), add_special_tokens=False)['input_ids'], grids)
    if ids[:len(p_ids)] != p_ids:
      raise RuntimeError(f'{name}: the prompt/reply boundary merges when tokenized together')
    seqs.append(dict(name=name, ids=ids, ims=ims, grids=grids, enc=enc, prompt_len=len(p_ids)))
  length = -(-max(len(s['ids']) for s in seqs) // 256) * 256
  n_slots = max(1, max(len(s['ims']) for s in seqs))
  slot_p = -(-max([g[1] * g[2] for s in seqs for g in s['grids']] or [128]) // 128) * 128
  t0 = time.time()
  cls = getattr(transformers, 'Qwen3_5ForConditionalGeneration', None) or transformers.AutoModelForImageTextToText
  hf = cls.from_pretrained(hf_dir, dtype=torch.float32).eval()
  for s in seqs:
    t = torch.tensor([s['ids']])
    mm = (t == D.IMAGE_PAD_ID).int()
    with torch.no_grad():
      kw = {}
      if s['ims']:
        kw = dict(pixel_values=s['enc']['pixel_values'].float(), image_grid_thw=s['enc']['image_grid_thw'])
        pos, _ = hf.model.get_rope_index(t, mm, image_grid_thw=s['enc']['image_grid_thw'])
        if not np.array_equal(pos[:, 0].T.numpy(), D.mrope_positions(s['ids'], s['grids'])):
          raise RuntimeError(f"{s['name']}: HF M-RoPE positions differ from ours")
      s['ref'] = hf(input_ids=t, mm_token_type_ids=mm, use_cache=False, **kw).logits[0].float().numpy()
      # each image zeroed in turn (pixel 0 -> -1.0 after the processor's normalization), for the per-slot check
      s['abl_ref'] = []
      off = 0
      for g in s['grids']:
        n_p = g[0] * g[1] * g[2]
        pv = kw['pixel_values'].clone()
        pv[off:off + n_p] = -1.0
        off += n_p
        s['abl_ref'].append(hf(input_ids=t, mm_token_type_ids=mm, use_cache=False, pixel_values=pv,
                               image_grid_thw=kw['image_grid_thw']).logits[0].float().numpy())
    s['first_img'] = s['ids'].index(D.IMAGE_PAD_ID) if s['ims'] else None
    s['completion'] = s['prompt_len'] - 1   # the logit that predicts the first reply token
  del hf
  t_hf = time.time() - t0

  def batch_of(s, zero=None):
    b = dict(ids=np.zeros((1, length), np.int32), pos=np.zeros((1, length, 3), np.int32), seg=np.zeros((1, length), np.int32),
             pix=np.zeros((1, n_slots, slot_p, 3, 16, 16), np.uint8), grid=np.zeros((1, n_slots, 3), np.int32))
    n = len(s['ids'])
    b['ids'][0, :n] = s['ids']
    b['pos'][0, :n] = D.mrope_positions(s['ids'], s['grids'])
    b['seg'][0, :n] = 1
    for k, im in enumerate(s['ims']):
      p = D.patchify(im)
      if zero is None or (zero != 'all' and zero != k):
        b['pix'][0, k, :len(p)] = p
      b['grid'][0, k] = s['grids'][k]
    return b

  res = dict(model=MODEL, ckpt=ckpt, lengths={s['name']: len(s['ids']) for s in seqs}, compiled_length=length,
             slots=n_slots, slot_patches=slot_p, grids={s['name']: s['grids'] for s in seqs}, hf_seconds=round(t_hf),
             per_prompt={}, after_image={}, completion={}, slot_ablation={}, overall={}, ablation={})
  # Positions are gated where the input token is text: the logits at an <|image_pad|> position predict the next
  # placeholder (or <|vision_end|> for the last one), which no loss trains and no sampler reads. A mismatch inside an image's hidden states still reaches
  # every text token after it (after-image, reply and per-slot checks). Image-position numbers are reported as info.
  res['image_positions'] = {}
  for prec in ('fp32', 'fp32_stock', 'train'):
    run = mt_runner(maxtext_root, pathlib.Path(run_dir) / prec, ckpt, length, prec)
    per, aft, abl, comp, sabl, imgp = {}, {}, {}, {}, {}, {}
    for s in seqs:
      n = len(s['ids'])
      txt = np.asarray(s['ids']) != D.IMAGE_PAD_ID
      got = run(batch_of(s))[0, :n]
      per[s['name']] = compare(s['ref'][txt], got[txt])
      c = s['completion']
      comp[s['name']] = compare(s['ref'][c:n - 1], got[c:n - 1])
      if s['ims']:
        i = s['first_img']
        after = txt.copy()
        after[:i] = False
        aft[s['name']] = compare(s['ref'][after], got[after])
        imgp[s['name']] = dict(compare(s['ref'][~txt], got[~txt]),
                               hf_mean_abs_logit_image=float(np.abs(s['ref'][~txt]).mean()),
                               hf_mean_abs_logit_text=float(np.abs(s['ref'][txt]).mean()))
        z = run(batch_of(s, zero='all'))[0, :n]
        abl[s['name']] = float(np.abs(z[after] - got[after]).max())
        img_idx = np.nonzero(~txt)[0]
        ends = np.cumsum([g[0] * g[1] * g[2] // 4 for g in s['grids']])
        for k in range(len(s['ims'])):
          zk = run(batch_of(s, zero=k))[0, :n]
          after_k = txt.copy()
          after_k[:img_idx[ends[k] - 1] + 1] = False   # text queries after image k's last token only
          r = compare(s['abl_ref'][k][after_k], zk[after_k])
          r['change'] = float(np.abs(zk[after_k] - got[after_k]).max())   # this image alone moves the logits
          rc = compare(s['abl_ref'][k][c:n - 1], zk[c:n - 1])     # and on the reply tokens, per slot
          r['reply_top1'], r['reply_mean_kl'] = rc['top1'], rc['mean_kl']
          sabl[f"{s['name']}/slot{k}"] = r
    names = [s['name'] for s in seqs]
    res['per_prompt'][prec] = per
    res['image_positions'][prec] = imgp
    res['after_image'][prec] = aft
    res['ablation'][prec] = abl
    res['completion'][prec] = comp
    res['slot_ablation'][prec] = sabl
    res['overall'][prec + '_completion'] = pool(comp, list(comp))
    res['overall'][prec + '_slot_ablation'] = pool(sabl, list(sabl))
    res['overall'][prec] = pool(per, names)
    res['overall'][prec + '_after_image'] = pool(aft, list(aft))
  o, a = res['overall']['fp32'], res['overall']['fp32_after_image']
  cpl, sab = res['overall']['fp32_completion'], res['overall']['fp32_slot_ablation']
  checks = dict(
      overall=o['top1'] >= GATE_TOP1 and o['mean_kl'] <= GATE_KL,
      after_image=a['top1'] >= GATE_TOP1 and a['mean_kl'] <= GATE_KL,
      # the reply tokens of every prompt, not only pooled positions
      completion=cpl['top1'] >= GATE_TOP1 and all(v['mean_kl'] <= GATE_KL and v['max_kl'] <= 10 * GATE_KL
                                                for v in res['completion']['fp32'].values()),
      # each image zeroed alone: MaxText still matches HF (so every slot's tokens sit where HF's do), and it matters
      slot_ablation=sab['top1'] >= GATE_TOP1 and sab['mean_kl'] <= GATE_KL
      and min(v['change'] for v in res['slot_ablation']['fp32'].values()) > 1e-2
      and all(v['reply_top1'] >= GATE_TOP1 and v['reply_mean_kl'] <= GATE_KL
              for v in res['slot_ablation']['fp32'].values()),
      all_images=min(res['ablation']['fp32'].values()) > 1e-2)
  passed = bool(all(checks.values()))
  res['gate_checks'] = checks
  res['gate'] = dict(top1_min=GATE_TOP1, mean_kl_max=GATE_KL, ablation_min=1e-2, passed=passed)
  pathlib.Path(out_json).write_text(json.dumps(res, indent=1) + '\n')
  t, ta = res['overall']['train'], res['overall']['train_after_image']
  st = res['overall']['fp32_stock']
  ip = res['image_positions']['fp32_stock']
  info = (f"| info: fp32_stock(text) top1={st['top1']:.4f} mean_kl={st['mean_kl']:.3g}; image positions fp32 "
          f"top1={min(v['top1'] for v in res['image_positions']['fp32'].values()):.4f} stock "
          f"top1={min(v['top1'] for v in ip.values()):.4f} max_abs={max(v['max_abs'] for v in ip.values()):.3g} "
          f"hf|logit| image={max(v['hf_mean_abs_logit_image'] for v in ip.values()):.3g} "
          f"text={max(v['hf_mean_abs_logit_text'] for v in ip.values()):.3g}")
  line = (f"checks={','.join(k for k, v in checks.items() if not v) or 'all-pass'} "
          f"fp32 max_abs={o['max_abs']:.4g} top1={o['top1']:.4f} mean_kl={o['mean_kl']:.3g} after_image top1={a['top1']:.4f} "
          f"completion top1={cpl['top1']:.4f} mean_kl={cpl['mean_kl']:.3g} slot_ablation top1={sab['top1']:.4f} "
          f"mean_kl={sab['mean_kl']:.3g} min_change={min(v['change'] for v in res['slot_ablation']['fp32'].values()):.3g} "
          f"mean_kl={a['mean_kl']:.3g} | bf16 top1={t['top1']:.4f} mean_kl={t['mean_kl']:.3g} after_image "
          f"top1={ta['top1']:.4f} mean_kl={ta['mean_kl']:.3g} | ablation_min={min(res['ablation']['fp32'].values()):.3g} "
          f"| positions={o['positions']} prompts={len(seqs)} grids={sorted({tuple(g) for s in seqs for g in s['grids']})}")
  per_txt = ','.join(f"{k}:{v['top1']:.3f}/{v['mean_kl']:.2g}" for k, v in res['per_prompt']['fp32'].items())
  per_img = ','.join(f"{k}:{v['top1']:.3f}/{v['mean_kl']:.2g}" for k, v in res['image_positions']['fp32'].items())
  info += f" | fp32 text top1/kl {per_txt} | fp32 image-pos top1/kl {per_img}"
  print(('PARITY ' if passed else 'PARITY_FAIL ') + line + ' ' + info, flush=True)
  return 0 if passed else 1


if __name__ == '__main__':
  sys.exit(main())
