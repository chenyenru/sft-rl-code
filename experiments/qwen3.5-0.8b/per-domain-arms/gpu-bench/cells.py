# Source of stage0_bench_gpu.ipynb (build_notebook.py turns it into the notebook). "# %%" starts a code cell,
# "# %% [markdown]" a markdown cell (its lines lose their leading "# "), "# %% [blob]" the cell with the packed code.
# Code cells whose first line is "# setup", or with a line starting with "%" or "!", install things; test_notebook.py
# skips them.

# %% [markdown]
# # Qwen3.5-0.8B stage-0 benchmarks on a GPU
#
# This notebook evaluates `Qwen/Qwen3.5-0.8B` on the benchmark rows of stage 0 of the per-domain study, under the
# stage-0 protocol. It needs no files from the controller: the stage-0 code is packed into cell 5, and the data comes
# from Hugging Face at pinned revisions.
#
# | domain | benchmark | items |
# |---|---|---|
# | math | MATH-500 | 500 |
# | science | GPQA Diamond | 198 |
# | charts | ChartQA test, seeded pick | 500 of 2,500 |
# | ocr | olmOCR-Bench pages, stratified by category | 500 of 1,403 |
# | paperscorer_text, paperscorer_vision | ICLR test papers, 250 Accept and 250 Reject, the same papers in both | 500 each |
#
# Settings, from `protocol.json`:
#
# - both modes, thinking and non-thinking, with 4 samples per item;
# - the model card's sampling for each mode and input type, presence penalty included (vLLM on a GPU applies it itself);
# - up to 8,192 new tokens, or 4,096 for PaperScorer.
#
# The selection rules for these benchmark rows are the TPU run's. The gate (accuracy, cap, loop and readable-answer
# limits) is applied here to the benchmark rows, not to the 200-item dev subsets the design gates on. GPQA's chance
# rate (25%) sets its bar, and PaperScorer's (50%) sets its.
#
# **Needs:**
#
# - a GPU with bf16 (Ampere or newer) and internet access;
# - for `science`: an HF token with access to the gated `Idavidrein/gpqa`;
# - for `ocr`: poppler (`pdftoppm`, `pdfinfo`) and Chromium.
#
# **Run order:** cells top to bottom. Set `LIMIT = 8` first for a quick test. Generation resumes: rerun the generation
# cell after an interruption, or with `LIMIT = None`, and finished items are kept.

# %%
# If your NVIDIA driver is older than the CUDA build of the newest vLLM wheel, pick a vLLM release that publishes a
# wheel for your CUDA version (vLLM's GPU installation page); `nvidia-smi` shows the driver's CUDA version.
%pip install -q -U vllm "math-verify[antlr4_9_3]==0.9.0" sympy pyarrow jinja2 pillow rapidfuzz fuzzysearch tqdm beautifulsoup4 lxml playwright pyyaml huggingface_hub

# %%
# setup: Chromium for olmOCR's equation tests (ocr only). Restart the kernel after the installs.
# With root (e.g. Colab) add "--with-deps" to install Chromium's system libraries too, and get poppler (pdftoppm,
# pdfinfo) for the OCR pages with `!apt-get -qq install -y poppler-utils`; without root,
# `conda install -y -c conda-forge poppler`.
import subprocess
import sys
subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True)

# %%
import os
from pathlib import Path

WORK = Path.home() / "q35-bench"         # everything this notebook downloads and writes
DOMAINS = ["math", "science", "charts", "ocr", "paperscorer_text", "paperscorer_vision"]
MODES = ["thinking", "nonthinking"]
LIMIT = None                             # e.g. 8: only the first 8 items of each domain (quick test)
HF_TOKEN = os.environ.get("HF_TOKEN")    # science: GPQA Diamond is gated; accept its terms on huggingface.co first

# %% [blob]

# %%
import copy
import glob
import json
import shutil
from types import SimpleNamespace

M, D, I = WORK / "model", WORK / "data", WORK / "items"
GENS, OUT = WORK / "gens", WORK / "results"
for p in (D, I, GENS, OUT):
    p.mkdir(parents=True, exist_ok=True)

# The GPU run's protocol: the TPU one with presence_patch off. That flag is the TPU's stand-in for vLLM's presence
# penalty; vLLM on a GPU applies the penalty itself. The engine is built from it and every sample is signed with it.
PROTO_GPU = copy.deepcopy(PROTO)
PROTO_GPU["engine"]["presence_patch"] = False


def check_tools(domains):
    """Stop now, not hours later, if a domain's system tools are missing."""
    problems = []
    if "science" in domains and not HF_TOKEN:
        problems.append("science needs HF_TOKEN with access to Idavidrein/gpqa")
    if "ocr" in domains:
        problems += [f"ocr needs {t} (poppler)" for t in ("pdftoppm", "pdfinfo") if shutil.which(t) is None]
        try:   # olmOCR compares equations with BeautifulSoup(mathml, "xml"); without lxml it silently compares raw text
            from bs4 import BeautifulSoup
            BeautifulSoup("<math><mi>x</mi></math>", "xml")
        except Exception as e:  # noqa: BLE001
            problems.append(f"ocr needs lxml for BeautifulSoup's xml parser: {e!r}"[:300])
        from concurrent.futures import ThreadPoolExecutor

        def launch():   # olmOCR renders equations with Playwright in worker threads, as here
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                p.chromium.launch().close()
        try:
            ThreadPoolExecutor(1).submit(launch).result()
        except Exception as e:  # noqa: BLE001
            problems.append(f"ocr needs Chromium for Playwright: {e!r}"[:300])
    if problems:
        raise RuntimeError("; ".join(problems))
    print("tools ok for", domains)

# %%
# The pinned Qwen3.5-0.8B snapshot (about 2 GB). fetch.py records every file's sha256 and checks them on each load.
try:
    fetch.verify_model(M, PROTO)
    print("model ok:", M)
except (FileNotFoundError, SystemExit) as e:
    print("downloading the model:", e)
    shutil.rmtree(M, ignore_errors=True)
    fetch.model(SimpleNamespace(dir=str(M)))
    fetch.verify_model(M, PROTO)

# %%
# Benchmark items, built as stage 0 builds them (items.py, splits.py, fetch.py), from Hugging Face at pinned revisions.
import hashlib

from huggingface_hub import hf_hub_download, snapshot_download

# MATH-500 as the E4B eval pins it (eval/protocol.json), item ids as eval/build_benchmarks.py writes them
MATH500 = dict(repo="HuggingFaceH4/MATH-500", revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", file="test.jsonl",
               sha256="35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132")


def _download(spec, local_dir, token=False):
    return Path(hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"], repo_type="dataset",
                                token=token, local_dir=local_dir))


def build_math():
    p = _download(MATH500, D / "math500")
    if common.sha256_file(p) != MATH500["sha256"]:
        raise ValueError(f"{p} is not the pinned MATH-500 file")
    return [items_mod._item(PROTO, "math", "bench",
                            "math500-" + hashlib.sha256(r["unique_id"].encode()).hexdigest()[:12],
                            prompts.math_content(r["problem"]), dict(kind="math", answer=r["answer"], bench="math500"))
            for r in common.read_jsonl(p)]


def build_science():
    if not HF_TOKEN:
        raise RuntimeError("science needs HF_TOKEN with access to Idavidrein/gpqa (gated)")
    return items_mod.gpqa_items(PROTO, _download(PROTO["external"]["gpqa"], D / "gpqa", token=HF_TOKEN).read_bytes())


def build_charts():
    ext = PROTO["external"]["chartqa"]
    _download(ext, D / "chartqa")                     # images.Resolver reads DATA/chartqa/<file>
    return items_mod.chartqa_bench(PROTO, D / "chartqa" / ext["file"])   # checks the pinned sha256


def build_ocr():
    spec = PROTO["external"]["olmocr_bench"]
    snapshot_download(spec["repo"], revision=spec["revision"], repo_type="dataset", token=False,
                      local_dir=D / "olmocr-bench", allow_patterns=["bench_data/*.jsonl", "bench_data/pdfs/**"])
    files = sorted(glob.glob(str(D / "olmocr-bench" / "bench_data" / "*.jsonl")))
    pick = splits.olmocr_bench_subset(files, PROTO["sets"]["benchmarks"]["olmocr_bench"]["items"])
    return items_mod.ocr_items(PROTO, None, "bench", [p for _, p in pick], "olmocr-bench/bench_data",
                               {p: f for f, p in pick})


def build_paperscorer():
    """Both variants at once (items.build_paperscorer), on the 500 test papers only."""
    snapshot_download(fetch.PS_TEXT["repo"], revision=fetch.PS_TEXT["revision"], repo_type="dataset", token=False,
                      local_dir=D / "paperscorer-text", allow_patterns=["manifest.json", "iclr/*.parquet"])
    ids, rev = D / "paperscorer-vision" / "ids.json", D / "paperscorer-vision" / "ids.revision"
    if not (ids.exists() and rev.exists() and rev.read_text() == fetch.PS_VISION["revision"]):
        rev.unlink(missing_ok=True)                        # an interrupted refresh leaves no revision behind
        fetch.vision_ids(SimpleNamespace(data=str(D)))     # the paper_id column of every Vision shard
        rev.write_text(fetch.PS_VISION["revision"])
    splits.build_paperscorer(SimpleNamespace(text_dir=str(D / "paperscorer-text"), vision_ids=str(ids),
                                             out=str(WORK / "splits")))
    s = json.loads((WORK / "splits" / "paperscorer.json").read_text())
    test_only = WORK / "splits-bench"
    common.write_json(test_only / "paperscorer.json", dict(s, dev=[], subset=[], train=[]))
    fetch._ps_vision(str(D), str(test_only))   # page images of the test papers: only the row groups that hold them
    items_mod.build_paperscorer(SimpleNamespace(out=str(I), model_dir=str(M)), PROTO, test_only, D)


BUILDERS = dict(math=build_math, science=build_science, charts=build_charts, ocr=build_ocr)
check_tools(DOMAINS)


def build_items(domains):
    """Rebuilt on every run (the same data gives the same items; downloads already on disk are reused), so items
    never go stale against their data."""
    built = set()
    for d in domains:
        target = I / f"{d}.bench.jsonl"
        if d.startswith("paperscorer_"):
            if "paperscorer" not in built:
                build_paperscorer()
                built.add("paperscorer")
        else:
            items_mod._write(I, d, "bench", BUILDERS[d]())
        want = gate.expected_inventory(PROTO, [d])[(d, "bench")]
        have = len(common.read_jsonl(target))
        if have != want:
            target.unlink()
            raise ValueError(f"{d}: {have} benchmark items, the protocol says {want}; removed {target}")
        print(f"{d}: {have} items")
    if "paperscorer" in built:   # gate.check_inventory's rule: both variants are the same papers with the same labels
        t, v = ({it["id"]: it["grade"]["label"] for it in common.read_jsonl(I / f"{x}.bench.jsonl")}
                for x in ("paperscorer_text", "paperscorer_vision"))
        if t != v:
            raise ValueError("paperscorer: Text and Vision items are not the same papers with the same labels")


build_items(DOMAINS)

# %%
# Helpers for generation and the report. No engine needed: to score saved samples after a kernel restart, run cells
# 4, 5, 6 and this one, then the report cell.
def load_items(domain):
    rows = common.read_jsonl(I / f"{domain}.bench.jsonl")
    return rows[:LIMIT] if LIMIT else rows


def check_items(rows):
    """gen.main's checks: the caps are the protocol's and every item fits the engine configuration."""
    e = PROTO["engine"]
    for it in rows:
        if {k: it[k] for k in ("max_new_tokens", "max_prompt_tokens")} != items_mod._limits(PROTO, it["domain"]):
            raise ValueError(f"{it['item_id']}: caps differ from the protocol; delete {I} and rebuild the items")
        if (it["max_prompt_tokens"] + it["max_new_tokens"] > e["max_model_len"]
                or len(prompts.image_refs(it)) > e["max_images"]):
            raise ValueError(f"{it['item_id']}: exceeds the engine configuration")


def read_gens(path):
    """Sample lines; a line cut by an interruption is skipped (gen.run regenerates it on the next run)."""
    out = []
    with open(path, "rb") as f:
        for raw in f:
            try:
                out.append(json.loads(raw.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
    return out


def runtime_now():
    import vllm
    return dict(vllm=vllm.__version__, model=PROTO_GPU["model"]["revision"])   # the revision samples are signed with


def check_runtime():
    """GENS holds samples of one vLLM version and model revision (their signatures do not include the vLLM
    version), and the live engine must be the one built for them. Writes GENS/runtime.json on first use."""
    now, marker = runtime_now(), GENS / "runtime.json"
    if "ENGINE" in globals() and globals().get("ENGINE_RUNTIME") != now:
        raise RuntimeError("this kernel's engine was built for another model or vLLM version: restart the kernel")
    if marker.exists() and json.loads(marker.read_text()) != now:
        raise RuntimeError(f"{GENS} holds samples from {json.loads(marker.read_text())}, this kernel has {now}: "
                           f"move or delete {GENS}, or set another WORK")
    if not marker.exists() and any(GENS.glob("*/gen-*.jsonl")):
        print(f"WARNING: {GENS} has samples with no runtime record (an earlier copy of this notebook); they are "
              f"taken to come from {now}. If not, move or delete {GENS} before generating.")
    common.write_json(marker, now)

# %%
# The engine: the protocol's one configuration (gen.make_engine), built from PROTO_GPU. One engine per kernel;
# restart the kernel to free the GPU. GENS records the vLLM version and model revision of its samples, and a run with
# another refuses to add to them (the sample signatures do not include the vLLM version).
check_runtime()
if "ENGINE" not in globals():
    ENGINE = gen.make_engine(M, 1, PROTO_GPU)
    ENGINE_RUNTIME = runtime_now()
TOK = ENGINE.get_tokenizer()

# %%
def prompt_len(text, ims):
    """gen.main's count: the text's tokens, plus each image's tokens in place of its one <|image_pad|>."""
    base = len(TOK.encode(text, add_special_tokens=False))
    extra = sum(images.qwen_image_tokens(im.size[0], im.size[1], PROTO["image"]["processor"]) - 1 for im in ims)
    if ims and text.count("<|image_pad|>") != len(ims):
        raise ValueError("image placeholders and images differ")
    return base + extra


def generate(domains=DOMAINS, modes=MODES):
    """gen.run per domain: n samples per item and mode, written to GENS/<domain>/gen-<mode>-0of1.jsonl. Resumes."""
    check_runtime()
    resolver = images.Resolver(D, PROTO)
    for d in domains:
        rows = load_items(d)
        check_items(rows)
        print(f"{d}: {len(rows)} items x {len(modes)} modes x {PROTO['samples_per_item']} samples", flush=True)
        # gen.run holds a batch's images in memory: ~20 pages per PaperScorer-Vision paper, so smaller batches there
        gen.run(rows, modes, PROTO_GPU, ENGINE, resolver, GENS / d, "0of1", prompt_len,
                batch=32 if d == "paperscorer_vision" else 256)


generate()

# %%
def report(domains=DOMAINS, modes=MODES):
    """gate.py's scoring and summary, on the benchmark rows. A (domain, mode) is complete when it has exactly the
    samples 0..n-1 of each of its items at the current signature; otherwise it is listed as incomplete and left out.
    The gate is decided only for domains with both modes complete."""
    items_by_id = {it["item_id"]: it for d in domains for it in load_items(d)}
    ocr = [it for it in items_by_id.values() if it["grade"]["kind"] == "olmocr"]
    ocr_tests = ocrtests.load(D, ocr) if ocr else None
    ocr_groups = {pid: [g for g, _ in v] for pid, v in ocr_tests.items()} if ocr_tests else None
    resolver, sigs, n = images.Resolver(D, PROTO), {}, PROTO["samples_per_item"]
    groups = {}
    for d in domains:
        for m in modes:
            f = GENS / d / f"gen-{m}-0of1.jsonl"
            latest = {}                           # a repeated sample: the last line counts, as in gen.resume
            for g in read_gens(f) if f.exists() else []:
                it = items_by_id.get(g.get("item_id"))
                if it is None or it["domain"] != d or g.get("sample") not in range(n):
                    continue                      # beyond LIMIT, another domain's line, a bad sample index
                ck = (g["item_id"], m)            # the file's mode; the signature (it includes the mode) checks it
                if ck not in sigs:
                    sigs[ck] = gen.item_signature(it, m, PROTO_GPU, resolver)
                if g.get("sig") == sigs[ck]:      # otherwise made from another prompt, images or sampling: missing
                    latest[(g["item_id"], m, g["sample"])] = g
            for key, g in latest.items():
                it = items_by_id[g["item_id"]]
                if g["finish_reason"] != "prompt_too_long":
                    pt = g.get("prompt_tokens")
                    if isinstance(pt, bool) or not isinstance(pt, int) or pt <= 0:
                        raise ValueError(f"sample {key} has no engine prompt-token count")
                    if pt > it["max_prompt_tokens"]:
                        g = dict(g, finish_reason="prompt_too_long")   # the engine's count decides, as in gate.py
                s = score.score_sample(it, g, PROTO["modes"][m]["enable_thinking"], ocr_tests)
                groups.setdefault(f"{d}|bench|{m}", []).append(dict(
                    item_id=g["item_id"], domain=d, set="bench", mode=m, sample=g["sample"],
                    finish_reason=g["finish_reason"], completion_tokens=g["completion_tokens"],
                    loop_period=g["loop_period"], **s))
    complete, incomplete = {}, []
    for d in domains:
        ids = [i for i, it in items_by_id.items() if it["domain"] == d]
        for m in modes:
            want = {(i, m, k) for i in ids for k in range(n)}
            rows = groups.get(f"{d}|bench|{m}", [])
            have = {(r["item_id"], m, r["sample"]) for r in rows}
            if want and have == want:
                complete[f"{d}|bench|{m}"] = rows
            else:
                incomplete.append(f"{d} {m}: {len(have & want)}/{len(want)} samples")
    bench_proto = copy.deepcopy(PROTO)
    bench_proto["domains"]["science"]["chance"] = 0.25      # the science benchmark is GPQA Diamond: 4 options
    summary = {k: gate.summarize(v, items_by_id, ocr_groups) for k, v in sorted(complete.items())}
    both = {k.split("|")[0] for k in summary if all(f"{k.split('|')[0]}|bench|{m}" in summary
                                                    for m in ("thinking", "nonthinking"))}
    decisions = gate.decide({k.replace("|bench|", "|subset|"): v for k, v in summary.items()
                             if k.split("|")[0] in both}, bench_proto)
    md = gate.table(summary, decisions)
    if incomplete:
        md += "\nIncomplete, left out: " + "; ".join(incomplete) + "\n"
    common.write_jsonl(OUT / "scores.jsonl", [r for v in groups.values() for r in v])
    common.write_json(OUT / "summary.json", dict(protocol=PROTO["schema"], sets="bench", limit=LIMIT,
                                                 summary=summary, gate=decisions, incomplete=incomplete))
    (OUT / "summary.md").write_text(md)
    try:
        from IPython.display import Markdown, display
        display(Markdown(md))
    except ImportError:
        print(md)
    return summary, decisions


summary, decisions = report()

# %%
def show_failures(domain, mode="thinking", chars=600):
    """One sample of each failure kind for a domain and mode, with the end of its text."""
    scored = {(r["item_id"], r["sample"]): r for r in common.read_jsonl(OUT / "scores.jsonl")
              if r["domain"] == domain and r["mode"] == mode}
    f = GENS / domain / f"gen-{mode}-0of1.jsonl"
    samples = read_gens(f) if f.exists() else []
    kinds = {"hit the token cap": lambda r: r["finish_reason"] == "length",
             "ends in a loop": lambda r: r["loop_period"] is not None,
             "finished, no readable answer": lambda r: r["finish_reason"] == "stop" and not r["extracted"],
             "readable but wrong": lambda r: r["extracted"] and r["score"] == 0}
    for name, test in kinds.items():
        hit = next((g for g in samples if (g.get("item_id"), g.get("sample")) in scored
                    and test(scored[(g["item_id"], g["sample"])])), None)
        print(f"--- {name}: " + (f"{hit['item_id']} sample {hit['sample']}, {hit['completion_tokens']} tokens\n"
                                 f"...{hit['text'][-chars:]}" if hit else "none"))


show_failures("math")
