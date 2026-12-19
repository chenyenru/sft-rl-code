"""Does full SFT of Qwen3.5-0.8B fit on one GPU (an L4, 24 GB), and how fast is it?

For each sequence length, in its own process, this loads the model and takes a few full optimizer steps on one random
sequence. It prints one JSON line per length: peak memory, step time and tokens/s, or "oom". The settings follow the
repo's SFT recipe as far as one GPU allows:

- fp32 master weights and fp32 AdamW state, bf16 autocast for the forward and backward (the repo found bf16 weights
  round away small Adam updates);
- gradient checkpointing on every decoder layer;
- a chunked cross-entropy: the logits (vocabulary 248,320) are built 512 tokens at a time and recomputed in the
  backward, never for the whole sequence (about 10 GB in fp32 at 10K tokens);
- the loss on the response only: the first --prompt-tokens tokens are masked, as in SFT;
- micro-batch 1, with the gradients kept allocated between steps (zeroed, not freed). Steps 2 onward therefore start
  with full gradient buffers, as every micro-batch after the first does under gradient accumulation;
- gradient clipping at norm 1.0, whose norm is also the check that every update was finite.

The peak memory fields cover steps 2 onward (peak_scope "steps2+"): the steady state of a run with accumulation, without
step 1's kernel compilation and Triton autotuning buffers (the allocator's cache is emptied after step 1). Step 1's own
peak is reported apart (step1_peak_*). An OOM in step 1 is still an OOM, since a real run's first step compiles too.
peak_alloc_gib is tensor memory; peak_reserved_gib adds the allocator's cache and fragmentation (the allocator frees its
cache and retries before it raises an OOM); peak_device_gib_est adds the CUDA context and other memory outside PyTorch's
allocator as measured at the end of the run.

The default lengths bracket the design's 8,192-token response cap plus its 2,048-token prompt cap (10,240). The sweep
stops at the first length that does not run.

Each result also says which kernels ran:

- gdn_kernel and conv_kernel: "fla" / "causal_conv1d" when those packages' functions were called (counted by a wrapper),
  "torch" when a forward finished without calling them (transformers' PyTorch fallback), null when no forward finished;
- sdpa_ops: the PyTorch attention operations the first forward called (flash, efficient, cudnn or math), from the
  profiler. The math backend builds the full score matrix, about 3 GB at 10K tokens; --sdpa forces one backend.

Without flash-linear-attention, transformers runs the Gated DeltaNet layers in a slow PyTorch path that also needs far
more memory. On a GPU the script refuses to measure that path, and reports an out-of-memory error that happened before
any flash-linear-attention call as an error, not a fit limit, unless --allow-slow is given.

What it does not test: image batches (the vision tower gets no gradient from a text-only batch; an image batch adds its
gradient and AdamW state, about 1.2 GB, and image activations), packing, and loss on real text (random token ids give
the same compute).

Needs a CUDA GPU with bf16 and internet access to Hugging Face (or --model pointing at a local copy). To pick a GPU,
set CUDA_VISIBLE_DEVICES.

    pip install -U torch transformers accelerate flash-linear-attention
    pip install causal-conv1d          # optional; without it the short convolution uses PyTorch
    python l4_sft_fit.py               # sweep 4096,8192,10240,12288,16384
    python l4_sft_fit.py --seq-lens 10240 --steps 6

Output: progress on stderr; one "FIT_RESULT {json}" line per length on stdout, then one "FIT_SUMMARY {json}" line.
Exit status 0 when every length either ran or ran out of memory, 1 when any length failed for another reason.
--tiny runs a small random model on any device (no download), to check the script itself.
"""
import argparse
import contextlib
import functools
import importlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"   # the stage-0 protocol's pin (../stage0/protocol.json)
GIB = 1024 ** 3
# transformers' messages when a kernel package is missing: per function (5.20) or for the whole layer (earlier 5.x).
FALLBACK_MARKS = ("falling back to its reference PyTorch implementation", "fast path is not available")
SDPA_BACKENDS = {"flash": "FLASH_ATTENTION", "efficient": "EFFICIENT_ATTENTION", "cudnn": "CUDNN_ATTENTION",
                 "math": "MATH"}
SDPA_OPS = (("_flash_attention", "flash"), ("_efficient_attention", "efficient"), ("_cudnn_attention", "cudnn"),
            ("_attention_math", "math"))
# (package, its module transformers imports, function, result label)
KERNELS = {"gdn": ("fla", "fla.ops.gated_delta_rule", "chunk_gated_delta_rule", "fla"),
           "conv": ("causal_conv1d", "causal_conv1d", "causal_conv1d_fn", "causal_conv1d")}


def parse_args(argv=None):
  p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
  p.add_argument("--model", default=MODEL, help="HF repo id or local directory")
  p.add_argument("--revision", default=REVISION, help="HF revision (ignored for a local directory)")
  p.add_argument("--seq-lens", default="4096,8192,10240,12288,16384", help="comma-separated, run in ascending order")
  p.add_argument("--prompt-tokens", type=int, default=2048, help="leading tokens masked from the loss")
  p.add_argument("--batch", type=int, default=1, help="sequences per micro-batch")
  p.add_argument("--steps", type=int, default=4,
                 help="optimizer steps per length, at least 2; the first is timed apart (it compiles kernels)")
  p.add_argument("--ce-chunk", type=int, default=512, help="tokens per cross-entropy chunk")
  p.add_argument("--loss", choices=["chunked", "full"], default="chunked",
                 help="full builds the whole logits tensor, to show what the chunking saves")
  p.add_argument("--no-ckpt", action="store_true", help="turn gradient checkpointing off")
  p.add_argument("--attn", default="sdpa", help="attn_implementation, e.g. sdpa or flash_attention_2")
  p.add_argument("--sdpa", choices=["auto"] + list(SDPA_BACKENDS), default="auto",
                 help="force one SDPA backend for the whole step (needs --attn sdpa); a backend the GPU or the "
                      "model's 256-wide heads do not support fails with an error")
  p.add_argument("--keep-going", action="store_true", help="try longer lengths after a failure")
  p.add_argument("--allow-slow", action="store_true", help="measure even without flash-linear-attention")
  p.add_argument("--tiny", action="store_true", help="small random model, no download: checks the script only")
  p.add_argument("--device", choices=["cuda", "cpu"], default=None, help="default: cuda if available")
  p.add_argument("--one", type=int, default=None, help=argparse.SUPPRESS)   # internal: run one length in this process
  p.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)    # internal: print the environment
  a = p.parse_args(argv)
  if a.one is not None:
    a.seq_lens = [a.one]
  else:
    parts = [s.strip() for s in a.seq_lens.split(",")]
    if not all(re.fullmatch(r"[0-9]+", s) for s in parts):
      p.error(f"--seq-lens must be comma-separated positive integers, got {a.seq_lens!r}")
    a.seq_lens = sorted({int(s) for s in parts})
  if a.seq_lens[0] < 2:
    p.error("sequence lengths must be at least 2")
  if a.sdpa != "auto" and a.attn != "sdpa":
    p.error("--sdpa needs --attn sdpa")
  if a.steps < 2 or a.batch < 1 or a.ce_chunk < 1:
    p.error("--steps must be at least 2, --batch and --ce-chunk at least 1")
  # Targets are positions max(P-1, 0) .. L-2, so a length L keeps L-P of them (L-1 when P is 0).
  if a.prompt_tokens < 0 or a.prompt_tokens >= a.seq_lens[0]:
    p.error(f"--prompt-tokens must be below the shortest length ({a.seq_lens[0]})")
  return a


def log(msg):
  print(msg, file=sys.stderr, flush=True)


def import_status(module, attr):
  try:
    getattr(importlib.import_module(module), attr)
    root = importlib.import_module(module.split(".")[0])
    return True, getattr(root, "__version__", "unknown")
  except Exception as e:  # pylint: disable=broad-except
    return False, f"{type(e).__name__}: {e}"


def environment():
  import torch
  import transformers
  env = {"torch": torch.__version__, "transformers": transformers.__version__, "cuda": torch.version.cuda}
  for key, (pkg, module, attr, _) in KERNELS.items():
    ok, ver = import_status(module, attr)
    env[pkg] = ver if ok else None
    if key == "gdn" and not ok:
      env["fla_error"] = ver
  if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    env.update(gpu=props.name, capability=f"{props.major}.{props.minor}",
               total_gib=round(props.total_memory / GIB, 2), bf16=torch.cuda.is_bf16_supported())
  return env


def finite(x, nd=4):
  """x rounded, or None when it is NaN or infinite (strict JSON has neither)."""
  return round(x, nd) if isinstance(x, (int, float)) and math.isfinite(x) else None


# ----------------------------------------------------------------------------------------------------------- one length


def count_kernel_calls(counts):
  """Wrap each kernel function in every loaded module that holds it, before transformers imports it, and count calls.

  transformers looks the function up on the package root first, then along the module path, and keeps whatever object
  it finds; wrapping every holder means it finds the wrapper either way. Returns {key: importable}.
  """
  importable = {}
  for key, (pkg, module, attr, _) in KERNELS.items():
    counts[key] = 0
    try:
      original = getattr(importlib.import_module(module), attr)
      importlib.import_module(pkg)
    except Exception:  # pylint: disable=broad-except
      importable[key] = False
      continue
    importable[key] = True

    def make(fn, k):
      @functools.wraps(fn)   # keeps the signature, which transformers reads to filter keyword arguments
      def counted(*args, **kwargs):
        counts[k] += 1
        return fn(*args, **kwargs)
      return counted

    wrapper = make(original, key)
    for name, mod in list(sys.modules.items()):
      if (name == pkg or name.startswith(pkg + ".")) and getattr(mod, attr, None) is original:
        setattr(mod, attr, wrapper)
  return importable


def tiny_model(attn):
  from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
  text = dict(vocab_size=1024, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
              layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=4,
              num_key_value_heads=2, head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16,
              linear_num_key_heads=2, linear_num_value_heads=4, tie_word_embeddings=True)
  vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
  cfg = Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True, image_token_id=1000,
                      video_token_id=1001, vision_start_token_id=1002, vision_end_token_id=1003)
  return Qwen3_5ForConditionalGeneration._from_config(cfg, attn_implementation=attn)  # pylint: disable=protected-access


def load_model(a, torch):
  import transformers
  if a.tiny:
    model = tiny_model(a.attn)
  else:
    cls = getattr(transformers, "Qwen3_5ForConditionalGeneration", None) or transformers.AutoModelForImageTextToText
    kw = {} if os.path.isdir(a.model) else {"revision": a.revision}
    model = cls.from_pretrained(a.model, dtype=torch.float32, attn_implementation=a.attn, **kw)
  return model.float()   # fp32 master weights


def sdpa_context(name):
  if name == "auto":
    return contextlib.nullcontext()
  from torch.nn.attention import SDPBackend, sdpa_kernel
  return sdpa_kernel(getattr(SDPBackend, SDPA_BACKENDS[name]))


def chunked_ce_sum(hidden, weight, labels, chunk, torch):
  """Sum of token cross-entropies; each chunk's logits are recomputed in the backward instead of kept.

  Each chunk casts the fp32 head to bf16 itself, with autocast off. Under autocast all chunks would share one cached
  cast and their head gradients would be summed in bf16; this way each chunk's gradient becomes fp32 before the sum,
  at the cost of one extra cast (about 0.5 GB written) per chunk in the forward and again in the backward replay.
  """
  import torch.nn.functional as F
  from torch.utils.checkpoint import checkpoint

  def ce(h, w, y):
    with torch.autocast(device_type=h.device.type, enabled=False):
      logits = F.linear(h.to(torch.bfloat16), w.to(torch.bfloat16))
      return F.cross_entropy(logits.float(), y, reduction="sum")

  total = torch.zeros((), dtype=torch.float32, device=hidden.device)
  for s in range(0, hidden.shape[0], chunk):
    total = total + checkpoint(ce, hidden[s:s + chunk], weight, labels[s:s + chunk], use_reentrant=False)
  return total


def step_loss(model, ids, labels, start, n_loss, a, torch):
  """Mean loss over the response targets. Its locals (hidden states, logits) go out of scope on return."""
  with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16):
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    h = hidden[:, start:-1].reshape(-1, hidden.shape[-1])   # position i predicts token i+1
    y = labels[:, start:].reshape(-1)
    if a.loss == "full":
      loss = torch.nn.functional.cross_entropy(model.lm_head(h).float(), y, reduction="sum")
    else:
      loss = chunked_ce_sum(h, model.lm_head.weight, y, a.ce_chunk, torch)
  return loss / n_loss


def run_one(a, seq_len):
  """One length in this process. Returns the result dict."""
  import logging
  import torch
  import transformers

  res = {"seq_len": seq_len, "batch": a.batch, "prompt_tokens": a.prompt_tokens, "loss": a.loss,
         "ckpt": not a.no_ckpt, "ce_chunk": a.ce_chunk, "attn": a.attn, "sdpa": a.sdpa, "tiny": a.tiny,
         "status": "error"}
  device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
  cuda = device.type == "cuda"
  strict = cuda and not a.tiny and not a.allow_slow   # only the optimized GDN path counts as a measurement
  res["device"] = str(device)

  counts = {}
  importable = count_kernel_calls(counts)   # before the model's module is imported (in load_model)
  warnings = []

  class Catch(logging.Handler):
    def emit(self, record):
      msg = record.getMessage()
      if any(m in msg for m in FALLBACK_MARKS):
        warnings.append(msg.split("`")[1] if msg.count("`") >= 2 else msg[:200])

  transformers.utils.logging.set_verbosity_warning()   # whatever TRANSFORMERS_VERBOSITY says
  transformers.utils.logging.add_handler(Catch())

  def gib(x):
    return round(x / GIB, 3)

  step, forward_done = 0, False
  times, losses, gnorms = [], [], []
  pending = {}   # this step's loss and grad norm, still on the device; read after the step's closing sync
  if cuda:
    res["peak_scope"] = "step1"   # until step 1 finishes
  try:
    if strict and not importable["gdn"]:
      raise RuntimeError("flash-linear-attention is not importable; install it or pass --allow-slow")
    torch.manual_seed(0)
    model = load_model(a, torch).to(device)
    model.train()
    if not a.no_ckpt:
      model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    res["tied"] = model.lm_head.weight is model.get_input_embeddings().weight
    if not res["tied"]:
      raise RuntimeError("lm_head is not tied to the input embedding: the memory would not be the real model's")
    res["params"] = sum(p.numel() for p in model.parameters())
    vocab = model.lm_head.weight.shape[0]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-7, fused=cuda)
    if cuda:
      torch.cuda.synchronize()
      res["weights_gib"] = gib(torch.cuda.memory_allocated())
      torch.cuda.reset_peak_memory_stats()

    # Random ids below the special and vision tokens. Targets: the next token, from the last prompt position on.
    special = [getattr(model.config, k, None) for k in
               ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")]
    top = min([vocab, 240_000] + [t for t in special if isinstance(t, int)])
    ids = torch.randint(0, top, (a.batch, seq_len), device=device)
    labels = ids[:, 1:]
    start = max(a.prompt_tokens - 1, 0)
    n_loss = a.batch * (seq_len - 1 - start)
    res["loss_tokens"] = n_loss

    for step in range(1, a.steps + 1):
      if cuda:
        torch.cuda.synchronize()
      t0 = time.perf_counter()
      with sdpa_context(a.sdpa):   # forward and backward: the checkpoint replay calls attention again
        if step == 1:   # record which SDPA operations the first forward calls (CPU-side op names only)
          prof = None
          try:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
            prof.start()
          except Exception as pe:  # pylint: disable=broad-except
            prof = None
            res["profiler_error"] = f"{type(pe).__name__}: {str(pe)[:200]}"
          try:
            loss = step_loss(model, ids, labels, start, n_loss, a, torch)
          finally:
            if prof is not None:
              try:
                prof.stop()
                names = {e.name for e in prof.events()}
                res["sdpa_ops"] = sorted({label for key, label in SDPA_OPS if any(key in n for n in names)})
              except Exception as pe:  # pylint: disable=broad-except
                res["profiler_error"] = f"{type(pe).__name__}: {str(pe)[:200]}"
              del prof
          pending["loss"] = loss.detach()
          forward_done = True
          if strict and counts["gdn"] == 0:
            raise RuntimeError("Gated DeltaNet ran in transformers' PyTorch fallback, not flash-linear-attention; "
                               "pass --allow-slow to measure it anyway")
        else:
          loss = step_loss(model, ids, labels, start, n_loss, a, torch)
          pending["loss"] = loss.detach()
        loss.backward()
      if step == 1:
        res["params_with_grad"] = sum(p.numel() for p in model.parameters() if p.grad is not None)
      pending["gnorm"] = torch.nn.utils.clip_grad_norm_(params, 1.0)
      opt.step()
      opt.zero_grad(set_to_none=False)   # keep the buffers, as gradient accumulation does after its first micro-batch
      del loss
      if cuda:
        torch.cuda.synchronize()
      times.append(time.perf_counter() - t0)
      losses.append(float(pending.pop("loss")))
      gnorms.append(float(pending.pop("gnorm")))
      if step == 1 and cuda:
        res["state_gib"] = gib(torch.cuda.memory_allocated())   # weights, gradients and AdamW state
        res["step1_peak_alloc_gib"] = gib(torch.cuda.max_memory_allocated())
        res["step1_peak_reserved_gib"] = gib(torch.cuda.max_memory_reserved())
        # Drop the blocks step 1 cached (autotuning buffers among them) so the reservation peak is steps 2+'s own.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        res["peak_scope"] = "steps2+"
      log(f"  seq {seq_len}: step {step}/{a.steps} {times[-1]:.2f}s loss {losses[-1]:.3f} grad norm {gnorms[-1]:.3g}")

    res["status"] = "ok"
  except Exception as e:  # pylint: disable=broad-except
    oom = isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
    res["status"] = "oom" if oom else "error"
    res["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    res["failed_step"] = step
    for key, values in (("loss", losses), ("gnorm", gnorms)):   # the failed step's values, if it got that far
      if key in pending:
        try:
          values.append(float(pending.pop(key)))
        except Exception:  # pylint: disable=broad-except
          pass
    # The first decoder layer is a Gated DeltaNet layer, so a working fla path is called before anything large is
    # allocated. An OOM with no fla call may be the PyTorch fallback's, which is not this test's question.
    if oom and strict and counts["gdn"] == 0:
      res["status"] = "error"
      res["error"] = "out of memory before any flash-linear-attention call (PyTorch fallback?): " + res["error"]
  if not all(math.isfinite(x) for x in losses + gnorms):   # a bad loss or update is an error, whatever came after
    res["status"] = "error"
    res["error"] = "non-finite loss or gradient norm" + (f"; then {res['error']}" if res.get("error") else "")

  if times:
    res["first_step_s"] = round(times[0], 3)
    if len(times) > 1:
      res["step_s"] = round(statistics.median(times[1:]), 3)
      res["tokens_per_s"] = round(seq_len * a.batch / res["step_s"], 1)   # all tokens, prompt included
  if losses:
    res["loss_first"], res["loss_last"] = finite(losses[0]), finite(losses[-1])
  if gnorms:
    res["grad_norm_first"], res["grad_norm_last"] = finite(gnorms[0]), finite(gnorms[-1])

  if cuda:
    try:
      # The allocator's peaks leave out the CUDA context and anything outside PyTorch's allocator. The driver's view
      # (total - free) at the end includes them (and other processes on the GPU); adding the allocator's growth from
      # its current to its peak reservation estimates the device's peak use.
      free, total = torch.cuda.mem_get_info()
      reserved_now, peak_reserved = torch.cuda.memory_reserved(), torch.cuda.max_memory_reserved()
      res["peak_alloc_gib"] = gib(torch.cuda.max_memory_allocated())
      res["peak_reserved_gib"] = gib(peak_reserved)
      res["peak_device_gib_est"] = gib(total - free - reserved_now + peak_reserved)
      res["total_gib"] = gib(total)
      if res["status"] == "ok":   # after an OOM the failed allocation is not in the peaks
        res["headroom_gib_est"] = round(res["total_gib"] - res["peak_device_gib_est"], 3)
    except Exception as e:  # pylint: disable=broad-except
      res["telemetry_error"] = f"{type(e).__name__}: {str(e)[:200]}"

  for key, (_, _, _, label) in KERNELS.items():
    res[f"{key}_calls"] = counts.get(key, 0)
    res[f"{key}_kernel"] = label if counts.get(key) else ("torch" if forward_done else None)
  res["fallback_warnings"] = sorted(set(warnings))
  return res


# --------------------------------------------------------------------------------------------------------------- sweep


def child_argv(a, seq_len):
  argv = [sys.executable, os.path.abspath(__file__), f"--one={seq_len}", f"--model={a.model}",
          f"--revision={a.revision}", f"--prompt-tokens={a.prompt_tokens}", f"--batch={a.batch}",
          f"--steps={a.steps}", f"--ce-chunk={a.ce_chunk}", f"--loss={a.loss}", f"--attn={a.attn}",
          f"--sdpa={a.sdpa}"]
  for flag in ("no_ckpt", "allow_slow", "tiny"):
    if getattr(a, flag):
      argv.append("--" + flag.replace("_", "-"))
  if a.device:
    argv.append(f"--device={a.device}")
  return argv


def probe_environment():
  """environment(), run in a child so this process never holds a CUDA context while the children measure."""
  proc = subprocess.run([sys.executable, os.path.abspath(__file__), "--probe"], stdout=subprocess.PIPE, text=True,
                        check=True)
  return json.loads(proc.stdout.strip().splitlines()[-1])


def sweep(a):
  env = probe_environment()
  log("environment: " + json.dumps(env))
  dev = a.device or ("cuda" if "gpu" in env else "cpu")
  if dev == "cuda" and "gpu" not in env:
    sys.exit("no CUDA GPU visible")
  if dev == "cuda" and not env.get("bf16"):
    sys.exit(f"{env['gpu']} has no bf16 support; this test assumes bf16 autocast")
  if not a.tiny and dev == "cpu":
    sys.exit("no CUDA GPU visible; use --tiny to check the script on CPU")
  if not a.tiny and env["fla"] is None and not a.allow_slow:
    sys.exit("flash-linear-attention is not importable (" + str(env.get("fla_error")) + "); `pip install "
             "flash-linear-attention`, or pass --allow-slow to measure transformers' PyTorch fallback")

  child_env = dict(os.environ)
  child_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
  results = []
  for seq_len in a.seq_lens:
    log(f"seq {seq_len}: starting")
    proc = subprocess.run(child_argv(a, seq_len), stdout=subprocess.PIPE, text=True, env=child_env, check=False)
    res = None
    for line in proc.stdout.splitlines():
      if line.startswith("FIT_RESULT "):
        res = json.loads(line[len("FIT_RESULT "):])
      else:
        print(line, file=sys.stderr)
    if res is None:
      res = {"seq_len": seq_len, "status": "error", "error": f"child exited {proc.returncode} without a result"}
    print("FIT_RESULT " + json.dumps(res, allow_nan=False), flush=True)
    results.append(res)
    if res["status"] != "ok" and not a.keep_going:
      break

  ok = [r["seq_len"] for r in results if r["status"] == "ok"]
  errors = [r for r in results if r["status"] not in ("ok", "oom")]
  summary = {"gpu": env.get("gpu"), "total_gib": env.get("total_gib"), "max_seq_len_ok": max(ok) if ok else None,
             "first_failure": next(({"seq_len": r["seq_len"], "status": r["status"], "error": r.get("error")}
                                    for r in results if r["status"] != "ok"), None),
             "errors": len(errors), "tried": [r["seq_len"] for r in results], "env": env}
  log("\n  seq_len  status  peak_device_GiB_est  step_s  tokens/s  gdn    conv           sdpa")
  for r in results:
    log(f"  {r['seq_len']:>7}  {r['status']:<6}  {str(r.get('peak_device_gib_est', '-')):>19}  "
        f"{str(r.get('step_s', '-')):>6}  {str(r.get('tokens_per_s', '-')):>8}  {str(r.get('gdn_kernel', '-')):<5}  "
        f"{str(r.get('conv_kernel', '-')):<13}  {','.join(r.get('sdpa_ops') or ['-'])}")
  print("FIT_SUMMARY " + json.dumps(summary, allow_nan=False), flush=True)
  return 1 if errors else 0


def main(argv=None):
  a = parse_args(argv)
  if a.probe:
    print(json.dumps(environment()), flush=True)
    return 0
  if a.one is not None:
    res = run_one(a, a.one)
    print("FIT_RESULT " + json.dumps(res, allow_nan=False), flush=True)
    return 0
  return sweep(a)


if __name__ == "__main__":
  sys.exit(main())
