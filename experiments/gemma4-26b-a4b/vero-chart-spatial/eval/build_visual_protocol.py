#!/usr/bin/env python3
"""Builds eval/visual_protocol.json, the one protocol of the Vero chart and spatial evals (the base eval and the chart
SFT checkpoint auto-eval both read it and record its sha256), from the files it names. Pure Python, no network.

    build_visual_protocol.py --write     (re)write visual_protocol.json from the current files
    build_visual_protocol.py --check     exit 1 and print the differences when the file is not what --write would write
    build_visual_protocol.py --shas      print the protocol's sha256 and the checkpoint auto-eval's cserve inputs digest
    build_visual_protocol.py --stage OUT_DIR [--runtime]
                                         copy the protocol and every file it names to OUT_DIR at their staged names
                                         (what a TPU VM needs; --runtime adds the bundle); refuses a stale protocol

What it names (every input that changes outputs or scores):
  files       staged name -> repo-relative source and sha256. The chart names and sources are the ones
              stage0-dev/driver.py stages for the auto-eval's cserve step today (stage_files with
              chart-sft/profiles/eval.json), so the two cannot drift apart unnoticed: the cserve step's own files
              (driver.PKEY_FILES['cserve']: chart/, host/serve_run.py, host/serve_score.py, vero/, rows/dev-rows.parquet,
              prompts/, build_sft_parquet.py) plus the snapshot pin; then this eval's own visual/ files
  runtime     the runtime bundle the auto-eval stages (bundle_from), by sha256: vLLM 0ba2aa35, tpu-inference
              0.0.0.post2 + patches/tpu_inference.py, tpu-parity's setup scripts, the MaxText/tunix tarballs
  prompt, image, decoding, engine   the settings chart-sft/ceval_run.py hard-codes (the test reads them back out of
              ceval_run.py), and the serve settings of chart-sft/profiles/eval.json
  layouts     the auto-eval's (v6e-64, one engine per worker) and the base eval's (v6e-8, two engines on chips 0-3 and
              4-7), with what differs and why it cannot change outputs
  benchmarks  per benchmark: Hugging Face repo, revision, files with sha256 (LFS object ids), split or subsets, item
              count, metric, scorer files, the Vero task it follows, whether its train split is in Vero-600k
  checkpoint_eval   cserve_inputs_sha256 = sha256 over the cserve step's own staged files (name=sha256, sorted) and
              its serve setting, from today's staging: what the auto-eval would run for ChartQA and the dev set
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parents[2]
VISUAL = EXP / 'base-eval' / 'visual'
OUT = HERE / 'visual_protocol.json'
EVAL_PROFILE = EXP / 'chart-sft' / 'profiles' / 'eval.json'
NATIVE = 'tpu_inference.models.jax.gemma4_mm.Gemma4ForConditionalGeneration'
VISUAL_CODE = ('vcommon.py', 'vtasks.py', 'vrun.py', 'vscore.py', 'vchart.py')

COMMON_ENV = {'TPU_PROCESS_BOUNDS': '1,1,1', 'TPU_CHIPS_PER_PROCESS_BOUNDS': '2,2,1', 'CLOUD_TPU_TASK_ID': '0',
              'ALLOW_MULTIPLE_LIBTPU_LOAD': '1'}
CHIP_GROUPS = {'0': {'TPU_VISIBLE_CHIPS': '0,1,2,3', 'TPU_PROCESS_PORT': '8476', 'TPU_PROCESS_ADDRESSES': '127.0.0.1:8476'},
               '1': {'TPU_VISIBLE_CHIPS': '4,5,6,7', 'TPU_PROCESS_PORT': '8477', 'TPU_PROCESS_ADDRESSES': '127.0.0.1:8477'},
               # one engine over all 8 chips of a v6e-8 (2x4): the whole host's chips in one process
               'all': {'TPU_VISIBLE_CHIPS': '0,1,2,3,4,5,6,7', 'TPU_CHIPS_PER_PROCESS_BOUNDS': '2,4,1', 'TPU_PROCESS_PORT': '8476',
                       'TPU_PROCESS_ADDRESSES': '127.0.0.1:8476'}}
# tensor_parallel_size of each base-eval chip group's engine; engine.tensor_parallel_size (4) is every other engine's
CHIP_GROUP_TP = {'0': 4, '1': 4, 'all': 8}
AUTO_EVAL_ENV = {'TPU_PROCESS_BOUNDS': '1,1,1', 'TPU_CHIPS_PER_PROCESS_BOUNDS': '2,2,1', 'TPU_VISIBLE_CHIPS': '0,1,2,3',
                 'TPU_PROCESS_PORT': '8476', 'TPU_PROCESS_ADDRESSES': '127.0.0.1:8476', 'CLOUD_TPU_TASK_ID': '0'}

VERO_COMMIT = '025ca3c800fc95224c86323c1f7fd33dceed3090'
V = 'visual/vero_eval/lmms_eval/tasks'


def vero_files(task, extra=()):
  return ['visual/vtasks.py', 'visual/vcommon.py', 'prompts/shared_format.py', f'{V}/{task}/utils.py',
          f'{V}/_task_utils/answer_extraction.py', *extra]


# Sizes and revisions: Hugging Face API (datasets/<repo>?blobs=true: sha, LFS sha256 and size per file) and the
# datasets-server size endpoint (rows per config and split), read 2026-12-06. Vero task: vero-eval/lmms_eval/tasks @
# 025ca3c (docs/EVALUATION.md lists the dataset and whether a judge is used). Train split in Vero-600k: docs/DATA.md.
BENCHMARKS = {
    'chartqa': dict(
        status='ready', path='chart', category='chart_ocr', vero_task='chartqa_reasoning', vero_dataset='lmms-lab/ChartQA',
        repo='lmms-lab-encoder/ChartQA', revision='9e63b7df1592a1c2158e735cc1725454aef0d6d9',
        repo_note='lmms-lab/ChartQA redirects to lmms-lab-encoder/ChartQA on the Hub; the file stage 0 and chart-sft pin',
        files=[dict(path='data/test-00000-of-00001.parquet', sha256='165263505f2998aba65d819b44be832edecd92d676fee2c030645f784cd55d06', bytes=72610993)],
        split='test', items=2500, selection='rows of type human_test or augmented_test, in row order (ceval_tasks.chartqa_indexes)',
        metric_name='relaxed_overall', metric='mean relaxed_correctness of the last \\boxed{} / <answer> (5% numeric tolerance, percent and ratio variants, else exact match ignoring case)',
        aggregate='mean', judge=False,
        scorer_files=['chart/ceval_tasks.py', 'host/serve_score.py', 'vero/lmms_eval/tasks/chartqa/utils.py',
                      'vero/lmms_eval/tasks/_task_utils/answer_extraction.py', 'prompts/shared_format.py'],
        official_reference='visual/vero_eval/lmms_eval/tasks/chartqa/utils.py (the official file; vero/ holds the copy the Qwen3.8 ChartQA run vendored: the same functions, without one unused import and some comments)',
        train_split_in_vero600k='yes (chartqa_difficulty)'),
    'chart_dev': dict(
        status='ready', path='chart', category='chart_ocr', vero_task=None,
        rows_file='rows/dev-rows.parquet', items=1000,
        images='the rows\' original Vero-600k images (zlab-princeton/Vero-600k @ a7ee5f0e), fetched from Hugging Face by chart/dev_images.py and checked against image_original_sha256',
        selection='data/select_chart_sft.py dev rows (1,000 held out of chart SFT, stratified by source), in sha256(id) order',
        metric_name='vero_reward_correct', metric='Vero RL accuracy reward of the boxed answer == 1.0 (numeric with the row tolerance, string_match, multiple_choice)',
        aggregate='mean', judge=False,
        scorer_files=['chart/dev_score.py', 'chart/vero_chart_reward.py', 'prompts/shared_format.py'],
        train_split_in_vero600k='these are Vero-600k rows, held out of our SFT'),
    'chartqa_pro': dict(
        status='ready', path='visual', category='chart_ocr', vero_task='chartqa_pro_reasoning', vero_dataset='ahmed-masry/ChartQAPro',
        repo='ahmed-masry/ChartQAPro', revision='e27c2874825874d6767d2bbc538ed4f0dc2c64c2',
        files=[dict(path='data/test-00000-of-00001.parquet', sha256='feb03a5579e49114b45350b75aed7f674e285f795a425c83e22f400095c91489', bytes=193053989)],
        split='test', items=1948, image_columns={'image': 'binary'}, max_images=1,
        metric_name='relaxed_overall', metric='chartqa_pro relaxed_correctness: per list slot, exact match for Fact Checking / Multi Choice / year answers, else 5% numeric tolerance or ANLS >= 0.5; the slot mean (partial credit in [0, 1])',
        aggregate='mean', judge=False,
        scorer_files=vero_files('chartqa_pro', [f'{V}/chartqa_pro/chartqa_pro_prompts/{n}.txt' for n in ('Conversational', 'Fact_Checking', 'Factoid', 'Hypothetical', 'Multi_Choice')]
                                + [f'{V}/chartqa_pro/chartqa_pro_prompts_alt/{n}.txt' for n in ('Conversational', 'Fact_Checking', 'Factoid', 'Hypothetical', 'Multi_Choice')]
                                + ['visual/vero_eval/lmms_eval/api/metrics.py']),
        question='chartqa_pro_doc_to_text_alt (the reasoning task\'s; chartqa_pro_prompts_alt templates)',
        train_split_in_vero600k='no'),
    'infovqa_val': dict(
        status='ready', path='visual', category='chart_ocr', vero_task='infovqa_val_reasoning', vero_dataset='lmms-lab/DocVQA (InfographicVQA)',
        repo='lmms-lab-encoder/DocVQA', revision='539088ef8a8ada01ac8e2e6d4e372586748a265e', config='InfographicVQA',
        repo_note='lmms-lab/DocVQA redirects to lmms-lab-encoder/DocVQA on the Hub',
        files=[dict(path=f'InfographicVQA/validation-0000{i}-of-00004.parquet', sha256=s, bytes=b) for i, (s, b) in enumerate([
            ('a71b63eca8d3cedc5bda7f7d2a4c959b041dca8766592675f6bd0ac49500775a', 63414360),
            ('12cbc18ad5a499deebca691fcdf9a852c3d3917e448b30dc604bfdfb4559e756', 72073153),
            ('0f4b8f8633105395d8acb5fd341311c614033f35d99cc25337e43c7fd905b3c1', 57944291),
            ('254fdbd3f69499aca70292167f61d89430fb485b3f6a2fce939ab84f02ae5776', 73025844)])],
        split='validation', items=2801, image_columns={'image': 'image'}, max_images=1,
        metric_name='anls', metric='infovqa_zs_process_results: max(ANLS of the raw output, ANLS of the extracted answer with a trailing % stripped and a format-only normalization override), threshold 0.5',
        aggregate='mean', judge=False,
        scorer_files=vero_files('infovqa', ['visual/vero_eval/lmms_eval/api/metrics.py']),
        train_split_in_vero600k='yes (infographic_vqa; its train split)'),
    'evochart': dict(
        status='ready', path='visual', category='chart_ocr', vero_task='evochart_reasoning', vero_dataset='gsarch/EvoChart-QA',
        repo='gsarch/EvoChart-QA', revision='7ad141b29ccd734df073e163f59bb7cad8f2ed29',
        files=[dict(path='data/train-00000-of-00001.parquet', sha256='0b3fbba498932f2f8a5fe2a46ea1543c23b77c7b3278e63726d4f6e28d93a41e', bytes=156637056)],
        split='train (the EvoChart-QA test questions; Vero\'s test_split is "train")', items=1250, image_columns={'image': 'image'}, max_images=1,
        metric_name='accuracy', metric='evochart_process_results: is_clear rows exact (case-insensitive) or the same number within 1e-6; other rows 5% relaxed tolerance',
        aggregate='mean', judge=False, scorer_files=vero_files('evochart'),
        train_split_in_vero600k='yes (evochart; EvoChart training data, not these test questions)'),
    'cv_bench': dict(
        status='ready', path='visual', category='spatial_action', vero_task='cv_bench_reasoning', vero_dataset='nyu-visionx/CV-Bench',
        repo='nyu-visionx/CV-Bench', revision='bc284db50d036958861cb60cdd7b77612052ce0d', config='default (test*.parquet: test_2d then test_3d)',
        files=[dict(path='test_2d.parquet', sha256='33196034ef4bf3265cae4a7ff5c4071b2ff1cc21123e8e285c6a91393897ecbc', bytes=184906137),
               dict(path='test_3d.parquet', sha256='ef91fe8b5392eb2a16e318ca68fa02449d45ba1e152afece12a0a526e9fbbc25', bytes=219902227)],
        split='test', items=2638, image_columns={'image': 'image'}, max_images=1,
        metric_name='accuracy', metric='cv_bench_process_results: option letter (math_verify string extraction, then lmms-eval\'s multiple-choice parser) == answer; cv_bench_aggregate_results: plain accuracy (not the paper\'s 2D/3D source average)',
        aggregate='mean', judge=False, scorer_files=vero_files('cv_bench'), train_split_in_vero600k='no'),
    'embspatial': dict(
        status='ready', path='visual', category='spatial_action', vero_task='embspatial_reasoning', vero_dataset='FlagEval/EmbSpatial-Bench',
        repo='FlagEval/EmbSpatial-Bench', revision='3c0e6b34b632de666a51091727c0128d07a54a6a',
        files=[dict(path='data/test-00000-of-00001.parquet', sha256='a439675722fca13073e75965b9045eb949c30712c131832e41e97000caf3f88a', bytes=408685444)],
        split='test', items=3640, image_columns={'image': 'image'}, max_images=1,
        metric_name='accuracy', metric='embspatial_process_results: option letter == "ABCD"[answer]',
        aggregate='mean', judge=False, scorer_files=vero_files('embspatial', [f'{V}/embspatial/_default_template_yaml']),
        train_split_in_vero600k='no'),
    'game_qa_lite': dict(
        status='ready', path='visual', category='spatial_action', vero_task='game_qa_lite_reasoning', vero_dataset='gsarch/Game-QA-Lite',
        repo='gsarch/Game-QA-Lite', revision='6c3a87fafa50c7abd275b0f84a3ff7e22479910a',
        files=[dict(path='data/train-00000-of-00001.parquet', sha256='5908b6495bc32f8356b4fea5fb1e6e502b8a9c49c9f4009b6f890330e2287864', bytes=92304314)],
        split='train (Vero\'s test_split is "train")', items=2633, image_columns={'image': 'image'}, max_images=1,
        metric_name='accuracy', metric='game_qa_process_results: option index / letter / number match, else the normalized text equal',
        aggregate='mean', judge=False, scorer_files=vero_files('game_qa'),
        train_split_in_vero600k='yes (game_QA; GameQA training data)'),
    'blink': dict(
        status='ready', path='visual', category='spatial_action', vero_task='blink_reasoning', vero_dataset='BLINK-Benchmark/BLINK',
        repo='BLINK-Benchmark/BLINK', revision='a3666eb249237ba3d5eca8db21176cc47967e040', multi_image=True,
        files=[dict(path=f'{c}/val-00000-of-00001.parquet', sha256=s, bytes=b, config=c) for c, s, b in [
            ('Art_Style', '9400707b7d0e54809146f0f6e9eec058803bef7f50b58b7d21c75b95b90e37d4', 146389711),
            ('Counting', '7404d7b8e3c4a97a9ab5015739ad3b76a505bbe073286c8c3412f60f4d2b13e5', 4694898),
            ('Forensic_Detection', '48499d694cfffe81fa1eac3dcb1a84804d30cee8ffb501d7ff7020d8c20dd00c', 19573243),
            ('Functional_Correspondence', 'fa3b85a94002be63939088627224d53bca84b20efcebb2cfa95fd246004514c1', 25636347),
            ('IQ_Test', '5753ee46f95354f5d3207ff51df6cb0a70a3ffd63114e80718ab465a3997ca61', 3785491),
            ('Jigsaw', 'cf6ae1c48389667e0c245e56c48479f86e9f0bc1f5d33f0559da5fc2f37b671f', 3710771),
            ('Multi-view_Reasoning', 'f4e81718f844747bce372bcf046ffe207f82a1ea8b7ce308655c11f536114e19', 9736586),
            ('Object_Localization', 'cce5f661cc5c6ddde12d37c2a70e4f7dc4f18e613a5e647d6f5ae35c05799532', 6196076),
            ('Relative_Depth', '4cd1d5840a2f9e3ad86b310865bd44a29555344b0c6b67b36f9ab1c1029a4d1a', 4604789),
            ('Relative_Reflectance', 'f6d6a7605b50f7283b09b4a2f98f7552bacd6a256ad61e6ecafa12e49b38e3ca', 18539198),
            ('Semantic_Correspondence', '83b9882aca27f740e32d8973c2454e8b78203d3958d189cb5a5fe00a34b88e05', 46793618),
            ('Spatial_Relation', '7ce3f778ac870af32151eb8a71512c203314404bd0d903f3bff6c80ff89322c2', 7207871),
            ('Visual_Correspondence', 'c7c54374f3016df3781d306890c8921ed04ef5b8abd3fa404c6560b2f503d827', 59759962),
            ('Visual_Similarity', '15857cd004055977c2486e39523a913762e9e6551603bc57b5bc097a70d19aa0', 44061241)]],
        split='val (14 subsets)', items=1901, image_columns={'image_1': 'image', 'image_2': 'image', 'image_3': 'image', 'image_4': 'image'},
        max_images=4,
        metric_name='macro_accuracy', metric='blink_process_results: option letter == answer; the blink_reasoning group averages its 14 subtasks unweighted (aggregate_metric_list, weight_by_size false)',
        aggregate='macro_by_group', judge=False, scorer_files=vero_files('blink', [f'{V}/blink/_default_template_yaml']),
        train_split_in_vero600k='no'),
    'erqa': dict(
        status='ready', path='visual', category='spatial_action', vero_task='erqa_reasoning', vero_dataset='FlagEval/ERQA',
        repo='FlagEval/ERQA', revision='6bf393250b0981c3f6dd77eb58b6d6879038633f', multi_image=True,
        files=[dict(path='data/test-00000-of-00001.parquet', sha256='bf322be4c62c4d1a7b01f89921407133d3392f3f087a87e3298739298261649d', bytes=77790243)],
        split='test', items=400, image_columns={'images': 'image_list'}, max_images=16,
        metric_name='accuracy', metric='erqa_process_results: option letter (A-D when the question lists options, else the first standalone capital letter) == answer',
        question='erqa_doc_to_text_removepost (the "answer directly with only the letter" sentence removed, options on their own lines)',
        aggregate='mean', judge=False, scorer_files=vero_files('erqa', [f'{V}/erqa/_default_template_yaml']),
        train_split_in_vero600k='no'),
    'charxiv': dict(
        status='left', reason='needs an LLM judge (Vero: Qwen3-32B, thinking off, extracts and grades in one call); DESIGN.md decision 3 is open',
        category='chart_ocr', vero_task='charxiv_reasoning (group of charxiv_val_reasoning_reasoning)', repo='princeton-nlp/CharXiv',
        revision='f441eb632fc62f6f777830a0f47619e6e86459b0', split='validation (reasoning questions)', items=1000, judge=True,
        train_split_in_vero600k='no'),
    'chartmuseum': dict(
        status='left', reason='needs an LLM judge (Vero: grades the answer against the reference); DESIGN.md decision 3 is open',
        category='chart_ocr', vero_task='chartmuseum_reasoning', repo='gsarch/ChartMuseum', revision='b12b9bb1885703fd1b21e65ea8805035c65ee761',
        split='test', items=1000, judge=True, train_split_in_vero600k='no'),
}


def sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


def rel(p):
  return Path(p).resolve().relative_to(REPO).as_posix()


def driver_module():
  if str(EXP / 'stage0-dev') not in sys.path:
    sys.path.insert(0, str(EXP / 'stage0-dev'))
  import driver  # pylint: disable=import-outside-toplevel,import-error
  return driver


def auto_eval_staging():
  """(eval profile, {staged name: source path} of what stage0-dev/driver.py stages for the auto-eval today, the bundle
  dir) -- the profile's stage paths resolved as driver.check_profile resolves them."""
  drv = driver_module()
  prof = drv.load_profile(EVAL_PROFILE)
  stage = {n: (Path(s) if Path(s).is_absolute() else drv.EXP_DIR / s).resolve() for n, s in (prof.get('stage') or {}).items()}
  bundle = (drv.EXP_DIR / prof['bundle_from']).resolve()
  files = drv.stage_files(None, bundle=bundle, profile={'stage': stage})
  return prof, dict(files), bundle


COMPAT = EXP / 'stage0-dev' / 'host' / 'serve_gemma4_compat.py'
RL_VIEW_CONFIG = EXP / 'rl' / 'hf-config-24548b62.json'


def compat_module():
  """stage0-dev/host/serve_gemma4_compat.py (pure Python at import), as staged at host/serve_gemma4_compat.py."""
  import importlib.util  # pylint: disable=import-outside-toplevel
  spec = importlib.util.spec_from_file_location('serve_gemma4_compat_bvp', COMPAT)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def model_view_record(pin):
  """The engine's model view and config fix (host/serve_gemma4_compat.py): its rule and expected values. SystemExit when
  its base hashes are not the snapshot pin's config.json and the RL runtime's view config (rl/hf-config-24548b62.json)."""
  c = compat_module()
  if c.BASE_CONFIG_SHA256 != pin['files']['config.json']:
    raise SystemExit(f"serve_gemma4_compat.BASE_CONFIG_SHA256 is not the snapshot pin's config.json {pin['files']['config.json']}")
  if sha256(RL_VIEW_CONFIG) != c.BASE_VIEW_CONFIG_SHA256:
    raise SystemExit(f'{rel(RL_VIEW_CONFIG)} is not serve_gemma4_compat.BASE_VIEW_CONFIG_SHA256')
  return dict(
      code='host/serve_gemma4_compat.py (prepare), called by chart/ceval_run.py, host/serve_run.py and visual/vrun.py before the engine',
      why=('transformers 5.15.1 keeps Gemma 4\'s per-layer sizes only in per_layer_config: config.head_dim raises '
           '(vLLM reads it) and global_head_dim / num_global_key_value_heads are gone (tpu-inference sizes the '
           'full-attention KV caches from them and would fall back to 256 against 512-wide K/V)'),
      view='<the engine\'s --out>/model-view: a symlink to every entry of the model dir but config.json and hidden entries, '
           'and config.json by the rule; the engine is built on the view (LLM(model=view))',
      rule=c.RULE, flag=c.FLAG,
      base_config_sha256=c.BASE_CONFIG_SHA256, base_view_config_sha256=c.BASE_VIEW_CONFIG_SHA256,
      base_view_reference=rel(RL_VIEW_CONFIG),
      config_fix='Gemma4TextConfig.__init__ wrapped: global_head_dim and num_global_key_value_heads, when unset, from the '
                 'first full-attention layer\'s per-layer config (rl/entry.py restore_gemma4_global_attributes)',
      text=c.GEMMA4_26B_TEXT, layout={k: dict(head_dim=v[0], kv_heads=v[1]) for k, v in c.LAYOUT.items()}, transformers=c.TRANSFORMERS,
      checks=['transformers == transformers; the engine built in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0, no Ray backend)',
              'the model dir\'s config, generation config, processor and tokenizer files == the snapshot pin\'s (base snapshot '
              'and exports alike), so the view config is base_view_config_sha256 for every served model',
              'AutoConfig on the view: the text config\'s sizes == text (head_dim readable), attention_k_eq_v true, every '
              'layer\'s own head dim and KV heads == layout for its kind',
              'every layer\'s K projection (safetensors headers: the index and the shards hold the same tensors, each in '
              'the shard the index names, none twice, no consolidated*.safetensors) == [its kind\'s KV heads x head dim, '
              'hidden_size]; V absent on full-attention (K = V) layers, the same shape as K on sliding ones',
              'any failure: SERVE_FAIL / VRUN_FAIL model_class, exit 4, before the engine is built',
              'after the engine is built: its own text config (llm.llm_engine.vllm_config.model_config.hf_text_config) '
              'passes the same config checks (engine_check); unreachable or different: exit 4 before any request'],
      recorded='meta.json model_view (view, source and view config sha256, the sizes, layers, the K rows, engine_text)')


def common_sh_settings(path):
  """The serving inputs cserve.sh takes from host/common.sh: the ChartQA test file pin (S0_CHARTQA_*) and the engine's
  chip split (S0_SPLIT_ENV). SystemExit when one cannot be read."""
  text = Path(path).read_text()
  pin, overridable = {}, []
  for key, var in (('repo', 'REPO'), ('revision', 'REV'), ('path', 'FILE'), ('sha256', 'SHA')):
    name = f'S0_CHARTQA_{var}'
    targets = re.findall(rf'(?<![A-Za-z0-9_]){name}(\[[^\]]*\])?\s*\+?=', text)   # every assignment, append or indexed write
    assigned = re.findall(rf'^{name}=(.*)$', text, re.M)
    m = re.fullmatch(rf'(\$\{{{name}:-)?([A-Za-z0-9._/-]+)(\}})?(\s+#[^\n]*)?', assigned[0].strip()) if len(assigned) == 1 else None
    indexed = re.findall(rf'(?<![A-Za-z0-9_{{]){name}\[', text)   # NAME[...] outside a ${...} read: an indexed write
    if len(targets) != 1 or indexed or not m or bool(m.group(1)) != bool(m.group(3)):
      raise SystemExit(f'{path}: {name} must be assigned exactly once, at the start of a line, as a plain value: {assigned}')
    pin[key] = m.group(2)
    if m.group(1):
      overridable.append(name)
  targets = re.findall(r'(?<![A-Za-z0-9_])S0_SPLIT_ENV(\[[^\]]*\])?\s*\+?=', text)
  arrays = re.findall(r'^S0_SPLIT_ENV=\(([^)]*)\)', text, re.M | re.S)
  words = arrays[0].split() if len(arrays) == 1 else []
  if (len(targets) != 1 or len(arrays) != 1 or re.findall(r'(?<![A-Za-z0-9_{])S0_SPLIT_ENV\[', text) or re.search(r'[#$`"\'\\{}*?\[\]]', arrays[0])
      or not all(re.fullmatch(r'[A-Z_][A-Z0-9_]*=[^=\s]*', w) for w in words) or len({w.split('=')[0] for w in words}) != len(words)):
    raise SystemExit(f'{path}: S0_SPLIT_ENV must be assigned exactly once, as distinct plain KEY=VALUE words')
  return dict(chartqa=pin, split_env=dict(w.split('=', 1) for w in words), env_overridable=overridable)


def cserve_inputs(staged_shas, serve, common):
  """(own names, digest): what decides how the auto-eval's cserve step asks and scores ChartQA and the dev set,
  hashed: the step's own staged files (driver.PKEY_FILES['cserve']) as name=sha256, sorted; its serve setting; the
  serving inputs it takes from host/common.sh (the ChartQA file pin, the chip split: common_sh_settings); the runtime
  bundle (vLLM, tpu-inference and its patch, the setup scripts, the tarballs) and the setup step (host/setup.sh) as
  name=sha256. A repacked bundle with the same contents changes it too (the check is by file, conservatively). The driver's own
  12-hex cserve key also covers the rest of the shared files and the checkpoint's pexport key."""
  drv = driver_module()
  own = [f'{n}={s}' for n, s in sorted(staged_shas.items()) if n.startswith(drv.PKEY_FILES['cserve'])]
  runtime = [f'{n}={s}' for n, s in sorted(staged_shas.items()) if n.startswith('bundle/') or n in SERVING_SETUP]
  text = '\n'.join(['cserve-inputs-v3', *own, 'serve=' + json.dumps(serve, sort_keys=True),
                    'common=' + json.dumps(common, sort_keys=True), *runtime])
  return [x.split('=', 1)[0] for x in own], hashlib.sha256(text.encode()).hexdigest()


SERVING_SETUP = ('host/setup.sh',)   # the setup step that builds the runtime the engines run in (and adds its packages)


def build():
  drv = driver_module()
  prof, staged, bundle = auto_eval_staging()
  staged_shas = {n: sha256(p) for n, p in staged.items()}
  common = common_sh_settings(staged['host/common.sh'])
  cq = BENCHMARKS['chartqa']
  if common['chartqa'] != dict(repo=cq['repo'], revision=cq['revision'], path=cq['files'][0]['path'], sha256=cq['files'][0]['sha256']):
    raise SystemExit(f"host/common.sh pins ChartQA as {common['chartqa']}, not the protocol's chartqa entry")
  if common['split_env'] != AUTO_EVAL_ENV:
    raise SystemExit(f"host/common.sh S0_SPLIT_ENV is {common['split_env']}, not AUTO_EVAL_ENV")
  own, digest = cserve_inputs(staged_shas, prof.get('serve') or {}, common)
  files = {}
  for n in own + ['snapshot.json'] + list(SERVING_SETUP):   # host/setup.sh: an input of the cserve digest (chart-sft's check recomputes it)
    files[n] = dict(source=rel(staged[n]), sha256=staged_shas[n])
  for name in VISUAL_CODE:
    files[f'visual/{name}'] = dict(source=rel(VISUAL / name), sha256=sha256(VISUAL / name))
  for p in sorted((VISUAL / 'vero_eval').rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc':
      files[f"visual/{p.relative_to(VISUAL).as_posix()}"] = dict(source=rel(p), sha256=sha256(p))
  runtime = {f'bundle/{n}': dict(source=rel(bundle / n), sha256=sha256(bundle / n)) for n in drv.BUNDLE_FILES}
  pin = json.loads((EXP / 'stage0-dev' / 'snapshot-24548b62.json').read_text())
  serve = prof['serve']
  benchmarks = json.loads(json.dumps(BENCHMARKS))
  for name, b in benchmarks.items():
    for f in b.get('scorer_files', []):
      if f not in files:
        raise SystemExit(f'{name}: scorer file {f} is not a protocol file')
  protocol = {
      'schema': 'vero-visual-protocol-v1',
      'name': 'gemma4-26b-a4b-vero-chart-spatial-visual-v1',
      'note': ('One protocol for the Vero chart and spatial evals of DESIGN.md (stage 1 base eval, stage 2a chart SFT '
               'auto-eval, later headline evals): the shared prompt and format, the RL runtime\'s vLLM engine with images '
               'pre-resized to 960x672, and each benchmark\'s official Vero *_reasoning score on the boxed answer. The base '
               'model is asked and scored exactly as the checkpoints are (no base-specific prompt, no native chat '
               'template); its format-valid and truncation rates are reported instead. Built by eval/build_visual_protocol.py; '
               'eval/test_visual_protocol.py fails when a named file or setting no longer matches.'),
      'decided': [
          'user 2026-12-05 (DESIGN.md): the shared prompt format, 672x960 images first, 16,384 new tokens',
          'user 2026-12-07 (relayed): "make sure the system prompt and evaluatoin setting are consistent to how we evaluate the checkpoints"',
          'DESIGN.md "Our protocol (proposed)": shared system prompt, <think>\\n prefill, stop on <eos>, temperature 0.6, top-p 0.95, 16,384 new tokens, one sample; official rule on the \\boxed{} answer as Vero\'s *_reasoning tasks',
          'DESIGN.md decision 3 (open): judge-free benchmarks first; CharXiv and ChartMuseum wait for a judge',
          'user 2026-12-13 ~07:37Z (relayed by the coordinator session; harness/JOURNAL.md): "yes, recommended for the other '
          'four", which accepted the recommendation "visual protocol c046ece4 + JAX_PLATFORMS=tpu,cpu, TP4 on the us-east5-a '
          'v5p-16, for the base visual eval and the chart auto-evals": engine env JAX_PLATFORMS tpu -> tpu,cpu '
          '(chart-sft/cserve.sh the same), nothing else changed. tpu-inference 0.0.0.post2 converts weights under '
          'cpu_mesh_context(), which calls jax.devices("cpu"); with tpu alone a us-east5-a v5p-16 smoke failed at weight '
          'loading. TPU, listed first, stays JAX\'s default backend',
          'user 2026-12-13 ~09:01Z (relayed by the coordinator session; harness/JOURNAL.md): "TRY LOWERING THE ENGINE '
          'MEMORY SHARE FROM 0.85 TO 0.70": gpu_memory_utilization 0.85 -> 0.70 for every layout (chart-sft/profiles/eval.json '
          'serve.hbm, ceval_tasks.SERVE_DEFAULTS, the cserve.sh and ceval_run.py defaults), nothing else changed. With 0.85 '
          'the stage 0 serve engine (TP4 on one v6e-64 worker, 4 x 31.25 GB) failed RESOURCE_EXHAUSTED E0101 '
          'RuntimeProgramAllocationFailure at start-up. A memory setting, not a decoding setting',
          'user 2026-12-13 ~09:40Z in the Vero session (multiple choice, "Batched tokens 16384->4096 (Recommended)", after the '
          'stage 0 serve engine still failed RESOURCE_EXHAUSTED E0101 RuntimeProgramAllocationFailure at 0.70 on one v6e-64 '
          'worker): max_num_batched_tokens 16384 -> 4096 for every layout (stage0/stage0-dev host/serve_run.py, '
          'chart-sft/ceval_run.py, the protocol engine), gpu_memory_utilization stays 0.70, nothing else changed. Chunked '
          'prefill is on for this model (16384 was already below max_model_len 19456), so a prompt longer than 4,096 tokens '
          '(e.g. an ERQA item with 16 images, about 5,200) is prefilled over several steps; each image is still encoded '
          'whole. A memory setting, not a decoding setting',
          'user 2026-12-13 in the TP8 base-eval session (multiple choice, "Approve TP8 change (Recommended)", after every TP4 '
          'engine of this model on 4 v6e chips failed RESOURCE_EXHAUSTED E0101 at start-up): a base-eval chip group "all", '
          'one TP8 engine over all 8 chips of a v6e-8 (layouts.base_eval chip_groups.all, chip_group_tp.all = 8), for the '
          'base visual eval only; chart-sft/ceval_run.py takes --tp (default 4, which cserve.sh keeps), so the checkpoint '
          'auto-eval stays TP4. Sampling, prompt, gpu_memory_utilization 0.70 and max_num_batched_tokens 4096 unchanged. '
          'Only where the engine is split differs: per-chip weights halve, the sampled distribution is the same'],
      'vero': dict(repo='https://github.com/zlab-princeton/vero', commit=VERO_COMMIT, paper='arXiv 2604.04917',
                   files_record='visual/vero_eval/SOURCE.json'),
      'model': dict(base=dict(repo=pin['repo'], revision=pin['revision'], pin_file='snapshot.json'),
                    check_files={k: pin['files'][k] for k in ('config.json', 'generation_config.json', 'processor_config.json',
                                                               'tokenizer.json', 'tokenizer_config.json')},
                    dir='the base: its Hugging Face snapshot directory (all pinned files); a checkpoint: its export directory '
                        '(the snapshot\'s config, processor and tokenizer files + the exported weights)'),
      'prompt': dict(
          code='prompts/shared_format.py', template='prompts/chat_template.jinja', system_prompt='prompts/shared_system_prompt.txt',
          not_used='data/prompts/vero_system_prompt.txt is not staged and not read: shared_format.SYSTEM is shared_system_prompt.txt',
          call="shared_format.prompt_ids([{'type': 'image'}] * n_images + [{'type': 'text', 'text': question}], tokenizers.Tokenizer.from_file(<model dir>/tokenizer.json))",
          rendered='<bos>{shared system prompt}\\n\\nUser: {<|image|> per image}{question, trimmed}\\n\\nAssistant: <think>\\n',
          prefill='<think>\\n', images='before the question text', suffix=None, bos_id=2, eos_id=1,
          question=('chart: the ChartQA row\'s question / the dev row\'s prompt_text without Vero\'s suffix (dev_images.question); '
                    'other benchmarks: the Vero *_reasoning task\'s doc_to_text with pre_prompt "" and post_prompt ""'),
          sent_as="{'prompt_token_ids': ids, 'multi_modal_data': {'image': image (one) or [images] (several)}}"),
      'image': dict(size_wh=[960, 672], convert='RGB', resample='BICUBIC', library='PIL', exif_transpose=False,
                    soft_tokens=280, image_token_id=258880, begin_id=255999, end_id=258882,
                    code='chart/ceval_run.py resized (= host/serve_run.py resized); visual/vtasks.py visuals after the task\'s doc_to_visual',
                    check='every request\'s prompt ids as the engine reports them == serve_score.expand(ids sent): each <|image|> -> begin + 280 soft tokens + end'),
      'decoding': dict(n=1, temperature=0.6, top_p=0.95, top_k=None, max_tokens=16384, stop_token_ids=[1], stop=None,
                       skip_special_tokens=False, logprobs=None, engine_seed=1, per_request_seed=None,
                       ended_with_eos='the last generated token id is 1 (serve_score.ended_with_eos)',
                       budget='prompt + max_tokens is capped at max_model_len by the engine; vrun.py passes min(16384, max_model_len - prompt) and records it'),
      'engine': dict(vllm='git+https://github.com/vllm-project/vllm@0ba2aa35a81dcc3246b26291368b53fa2389c7d7',
                     tpu_inference='0.0.0.post2 (bundle tarball) + patches/tpu_inference.py --gdn-beta-scale',
                     packages={'tpu-inference': '0.0.0.post2'},
                     vllm_commit='0ba2aa35a81dcc3246b26291368b53fa2389c7d7',
                     patch_markers={'tpu_inference/runner/kv_cache_manager.py': 'def _global_cache_allocation_barrier(stage: str)',
                                    'tpu_inference/kernels/sparse_core/ragged_gather_reduce_v2.py':
                                        'Large expert-parallel meshes can expose more SparseCore row partitions'},
                     model_class=NATIVE, tensor_parallel_size=4, max_model_len=19456, max_num_batched_tokens=4096,
                     max_num_seqs=serve['max_num_seqs'], gpu_memory_utilization=serve['hbm'], seed=1, enable_prefix_caching=False,
                     generation_config='vllm', limit_mm_per_prompt={'image': 1, 'video': 0}, disable_chunked_mm_input=True,
                     trust_remote_code=False, sharding=dict(expert_parallelism=1, enable_dp_attention=False),
                     model_view=model_view_record(pin),
                     env={'JAX_PLATFORMS': 'tpu,cpu', 'VLLM_ENABLE_V1_MULTIPROCESSING': '0', 'HF_HUB_OFFLINE': '1',
                          'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'},
                     checks=['tpu-inference registry class == model_class', 'the engine runner\'s model class == model_class, multimodal',
                             'prompt ids == MaxText expansion on every request', 'image evidence on 3 items per engine (another image moves the greedy top-20 distribution)'],
                     multi_image='BLINK and ERQA only: limit_mm_per_prompt image = the benchmark\'s max_images, an engine of its own'),
      'scoring': dict(text=('non-chart benchmarks (vrun.py / vscore.py): the official rule reads the generation decoded without '
                            'special tokens (text_plain, vLLM\'s default decode, what Vero\'s lmms-eval scores); chart path '
                            '(chart-sft, unchanged): the text with special tokens kept and its closing "<eos>" taken off. '
                            'format_valid and no_box always read the text with special tokens kept'),
                      format_valid='shared_format.parse(text).valid and ended_with_eos', no_box='shared_format.extract_answer(text) is None',
                      truncated='finish_reason == "length"', se='population SD of item scores / sqrt(n) (binomial for 0/1); BLINK: sqrt(sum se_g^2) / G',
                      mcq_random_guess='the Vero multiple-choice parsers draw a random option when they find none; the draw is seeded by sha256(benchmark:index) and counted (guessed)',
                      deps='math-verify[antlr4_9_3]==0.9.0 (as chart-sft/cserve.sh installs it), pyyaml, Pillow, pyarrow',
                      packages={'math-verify': '0.9.0'}),
      'layouts': {
          'checkpoint_auto_eval': dict(
              accelerator='v6e-64 (us-central1-b)', engines='16 (one TP4 engine per worker, its 4 chips)', step='chart/cserve.sh',
              serve=serve, env=AUTO_EVAL_ENV, sharding='ceval_tasks.tasks: ChartQA question k / dev question j -> engine k mod 16 / j mod 16',
              model_dir='the pexport step\'s export directory'),
          'base_eval': dict(
              accelerator='v6e-8 (europe-west4-a, us-east5-b)', engines='2 per VM (chips 0-3 and 4-7), or 1 (chip group all), N over all VMs of the run',
              common_env=COMMON_ENV, chip_groups=CHIP_GROUPS, chip_group_tp=CHIP_GROUP_TP,
              sharding='chart: ceval_tasks.tasks with N engines (k mod N); other benchmarks: item index mod N (vrun.py --shard K/N)',
              model_dir='the base\'s Hugging Face snapshot directory',
              differences=[
                  'two TP4 engines per v6e-8 instead of one per v6e-64 worker: the chip-group environment above (TPU_VISIBLE_CHIPS 0-3 or 4-7, '
                  'its own process port, ALLOW_MULTIPLE_LIBTPU_LOAD=1); the engine itself (TP4, same settings) is unchanged',
                  'chip group "all" (us-east5-b v6e-8 site): one TP8 engine over the VM\'s 8 chips instead of two TP4 engines '
                  '(chip_group_tp; chart: ceval_run.py --tp 8); every other engine setting is the same',
                  'N engines instead of 16 in the same k mod N split: which engine asks a question, not what is asked',
                  'generations gathered on a VM instead of through the bucket; the dev images built on each VM by the same '
                  'dev_images.py from Hugging Face (sha256-checked against the dev rows) instead of once per region',
                  'VLLM_XLA_CACHE_PATH per engine directory (compile cache only)',
                  'non-chart benchmarks (vrun.py): generate calls of 256 requests instead of one per kind (scheduling only), '
                  'per-request max_tokens = min(16384, max_model_len - prompt) (the engine stops there anyway); BLINK and ERQA '
                  'engines take max_images images per prompt',
                  'no setting differs: max_num_seqs, gpu_memory_utilization, max_model_len, max_num_batched_tokens, seed, '
                  'prefix caching, decoding, prompt, image resize and scorers are the auto-eval\'s',
                  'neither layout gives a per-request seed (JAX), so samples are not reproducible run to run in either; a '
                  'layout change moves individual samples, not their distribution']),
      },
      'smoke': dict(n_each=32, what='the 64 ChartQA test questions of stage 0\'s serve step (serve_score.select: 32 human_test + '
                                     '32 augmented_test by sha256 of the row index) through vchart.py on one engine (chip group 0)'),
      'files': files,
      'runtime_files': runtime,
      'benchmarks': benchmarks,
      'checkpoint_eval': dict(
          step='cserve (stage0-dev/driver.py with chart-sft/profiles/eval.json)', profile=rel(EVAL_PROFILE),
          cserve_own_files=own, serve=serve, common_sh=common, cserve_inputs_sha256=digest,
          how='sha256 of the lines "cserve-inputs-v3", name=sha256 of each cserve-own staged file (sorted), "serve=" + the '
              'profile\'s serve setting as sorted JSON, "common=" + the ChartQA pin and chip split read from host/common.sh '
              'as sorted JSON, then name=sha256 of each bundle/ file and host/setup.sh (sorted) (build_visual_protocol.cserve_inputs)',
          not_recorded_yet='chart-sft\'s cserve step does not yet record this protocol\'s sha256 or this digest in its EVAL.json'),
  }
  return protocol


def render(protocol):
  return json.dumps(protocol, indent=1, sort_keys=True, ensure_ascii=False) + '\n'


def stage(protocol_text, out, runtime=False):
  """Copies every protocol file to OUT/<staged name> (sha256 checked against the protocol) and the protocol to
  OUT/protocol/visual_protocol.json: the file set a TPU VM needs (runtime=True adds bundle/*). OUT must not exist."""
  import shutil  # pylint: disable=import-outside-toplevel
  protocol = json.loads(protocol_text)
  out = Path(out)
  out.mkdir(parents=True)
  entries = dict(protocol['files'], **(protocol['runtime_files'] if runtime else {}))
  for name, f in sorted(entries.items()):
    src = REPO / f['source']
    if sha256(src) != f['sha256']:
      raise SystemExit(f'{name}: {src} is not the file the protocol names (sha256); rebuild the protocol')
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out / name)
  (out / 'protocol').mkdir()
  (out / 'protocol' / 'visual_protocol.json').write_text(protocol_text)
  return len(entries)


def main(argv=None):
  ap = argparse.ArgumentParser()
  g = ap.add_mutually_exclusive_group(required=True)
  g.add_argument('--write', action='store_true')
  g.add_argument('--check', action='store_true')
  g.add_argument('--shas', action='store_true')
  g.add_argument('--stage', metavar='OUT_DIR', help='copy the protocol and every file it names to OUT_DIR (new)')
  ap.add_argument('--runtime', action='store_true', help='with --stage: also the runtime bundle (bundle/*)')
  a = ap.parse_args(argv)
  text = render(build())
  if a.stage:
    current = OUT.read_text()
    if current != text:
      print('visual_protocol.json is not current: run --write (and review) first')
      return 1
    n = stage(current, a.stage, a.runtime)
    print(f'STAGED files={n} protocol_sha256={hashlib.sha256(current.encode()).hexdigest()} out={a.stage}')
    return 0
  if a.write:
    OUT.write_text(text)
  current = OUT.read_text() if OUT.is_file() else ''
  if a.check and current != text:
    import difflib  # pylint: disable=import-outside-toplevel
    sys.stdout.writelines(list(difflib.unified_diff(current.splitlines(True), text.splitlines(True), 'visual_protocol.json', 'rebuilt'))[:80])
    return 1
  proto = json.loads(current or text)
  print(f"protocol_sha256={hashlib.sha256((current or text).encode()).hexdigest()} "
        f"cserve_inputs_sha256={proto['checkpoint_eval']['cserve_inputs_sha256']} files={len(proto['files'])}")
  return 0


if __name__ == '__main__':
  sys.exit(main())
