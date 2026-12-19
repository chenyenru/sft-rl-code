# Stage 0: subset eval and gate for Qwen3.5-0.8B (code only; nothing has run on a TPU)

The design is in `../DESIGN.md` (Stage 0). The protocol is `protocol.json`: the model pin, modes and sampling, sizes and
gate thresholds. Nothing here claims a TPU or launches anything. Running it needs the experiments resumed and the user's
ready mark on plan item `qwen35-08b-domain-subset-eval`.

## Files

| File | What |
|---|---|
| `protocol.json` | model `Qwen/Qwen3.5-0.8B` @ `2fc06364` and its file hashes, the 2 modes (thinking / non-thinking at the card's temperature, top_p and top_k per modality; tpu-inference applies no presence or repetition penalty and no min_p), n=4, caps, gate |
| `common.py` | seeded split rule (sha256 order over groups that never straddle dev and train), jsonl I/O |
| `splits.py` | dev 500 / train 2,000 / subset 200 per domain (OCR: train 1,800); PaperScorer by its own releases, balanced |
| `items.py` | eval items (prompt parts, image refs, grade) per domain and set; `local` on the controller, `host` on the TPU VM |
| `prompts.py` + `qwen35_chat_template.jinja` | the model's own chat template (pinned byte copy), both modes; matches `transformers.apply_chat_template` (checked locally for text and image prompts) |
| `fetch.py` | host downloads at pinned revisions: model, ChartQA, olmOCR-synthmix + olmOCR-Bench, PaperScorer Text/Vision rows, Vero chart images |
| `images.py` | resolves image refs on the host (Vero rows, ChartQA parquet, PDF pages via poppler at 1288 px, PaperScorer pages) |
| `gen.py` | vLLM offline generation per mode, n=4, resumable, loop detection per sample |
| `loops.py` | end-of-sample loop detector (a span of 50 or more tokens repeated 3 times; Z-function) |
| `score.py`, `ocrtests.py` | per-kind scoring: Math-Verify, SCP rules, letter, Vero chart, ChartQA relaxed, Accept/Reject, olmOCR unit tests |
| `gate.py` | scores, summary per domain/set/mode (accuracy ± SE, cap, loop, extractable, tokens, AUC, olmOCR-Bench headline), gate decision, `FINAL` line |
| `serving_check.py` | Platform item 1: does vLLM on the TPU host serve the model (text, image, both modes, sampling params)? |
| `third_party/` | byte copies with `SOURCE.json` hashes: olmOCR bench tests (Apache-2.0, `f7cfe4c2`), the SCP rule grader, the Vero chart grader, Vero's ChartQA rule |
| `test_stage0.py` | CPU tests (command in its docstring) |

## Order on the host (one us-east5 v6e-8)

1. Setup:
   - a vLLM-TPU runtime that serves Qwen3.5 (to be chosen by the serving check);
   - `poppler-utils`;
   - `pip install math-verify[antlr4_9_3]==0.9.0 sympy pyarrow jinja2 pillow 'tokenizers>=0.22,<1' rapidfuzz fuzzysearch tqdm beautifulsoup4 playwright pyyaml huggingface_hub`;
   - `python -m playwright install chromium` (needed by olmOCR's math tests).
2. `fetch.py model --dir MODEL`, then `serving_check.py --model-dir MODEL`. Stop here if it fails, and report.
3. `fetch.py base --data DATA` and `fetch.py vision-ids --data DATA`, then `splits.py ocr` and
   `splits.py paperscorer --vision-ids DATA/paperscorer-vision/ids.json` (only papers that both variants have). The controller's `splits.py local`
   output and `items.py local` output are staged to the host.
4. `fetch.py rows --data DATA --items ITEMS --splits SPLITS`, then `items.py host`.
5. `gen.py --items 'ITEMS/*.subset.jsonl' ...` (dev subsets, both modes), then `gen.py --items 'ITEMS/*.bench.jsonl'
   --modes thinking,nonthinking`.
6. `gate.py`. Report the `FINAL` line and `summary.md` (small) back to the controller. Write outputs to the
   us-east5 bucket from the host only.

## Not verified yet

- **TPU serving.** Whether vLLM-TPU serves Qwen3.5-0.8B from the HF snapshot, with images and with `presence_penalty`
  and `top_k`. `serving_check.py` answers this.
- **PaperScorer releases.** `manifest.json` is read as the release's own `reconstruction.py` reads it
  (`keys[key].release_name / release_split`). That the protocol's three key names are in it is checked only on the
  host; `splits._manifest_entry` stops if one is missing.
- **olmOCR file layout.** The olmOCR-synthmix and olmOCR-Bench folder layout (`bench_data/*.jsonl`, `bench_data/pdfs/`)
  as `fetch.py` and `images.py` assume it. MathTest needs Chromium, which is not tested here.
- **Launcher.** No launcher suite yet. The base-eval launcher (`vero-chart-spatial/base-eval/launcher`) is the
  intended way to claim and stage. Its suite for this eval is the next piece of work, once the serving check has chosen
  the runtime.
