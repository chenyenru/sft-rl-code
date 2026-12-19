"""Scoring of one completion per grade kind, for the Qwen3.5-0.8B stage-0 eval.

Answer part: in thinking mode the prompt ends with "<think>\\n", so a finished answer follows the completion's last
"</think>"; a completion without "</think>" never left its reasoning and has no answer. In non-thinking mode the prompt
already closes an empty think block, so the whole completion is the answer (after a stray "</think>" if one appears).

score_sample(item, sample, enable_thinking) -> dict(score in [0, 1], extracted bool, pred str|None, detail):
  math            Math-Verify (math-verify 0.9.0) of the last \\boxed{} against the gold answer
  scp             verify_rules.judge (the SCP-116K rule grader, third_party/scp) on the answer part
  letter          the last \\boxed{} names exactly one option letter, equal to the gold letter
  vero            Vero's chart grader (third_party/vero_chart/vero_chart_reward.acc_reward) with the row's
                  reward_type and tolerance
  chartqa         lmms-eval's ChartQA rule as vero-chart-spatial/stage0/host/serve_score.py runs it
                  (third_party/vero_chartqa: chartqa_process_results, relaxed_overall; answer_parsing stubbed)
  accept_reject   the last \\boxed{} is Accept or Reject (case-insensitive), equal to the label
  olmocr          olmOCR-Bench unit tests (olmocr @ f7cfe4c2, olmocr/bench/tests.py) on the natural text after the YAML
                  front matter (olmocr/train/front_matter.py); score = fraction of the page's tests that pass
A sample is `extracted` when it finished (stop, not length) and the kind could read an answer from it.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCIENCE_DIR = HERE / 'third_party' / 'scp'           # byte copies; see each folder's SOURCE.json
CHART_DIR = HERE / 'third_party' / 'vero_chart'
VERO_EVAL_DIR = HERE / 'third_party' / 'vero_chartqa'


def answer_part(completion, enable_thinking):
  if '</think>' in completion:
    return completion.rsplit('</think>', 1)[1].strip()
  return None if enable_thinking else completion.strip()


_BOX = re.compile(r'\\boxed\s*\{')


def _boxes(s):
  """[(content or None if unclosed)] for every \\boxed{ (spaces before the brace allowed), in order."""
  out = []
  for m in _BOX.finditer(s):
    k, depth = m.end(), 1
    while k < len(s) and depth:
      depth += {'{': 1, '}': -1}.get(s[k], 0)
      k += 1
    out.append(None if depth else s[m.end():k - 1])
  return out


def boxed_contents(s):
  """Contents of every closed \\boxed{...} in s, with balanced braces."""
  return [b for b in _boxes(s) if b is not None]


def last_boxed(s):
  """The last \\boxed{} answer, or None when there is none, it is empty, or the last \\boxed{ is never closed (the
  model started a new answer and did not finish it)."""
  b = _boxes(s or '')
  if not b or b[-1] is None:
    return None
  return b[-1].strip() or None


_TEXT_WRAP = re.compile(r'\\(?:text|textbf|mathrm|mathbf)\{([^{}]*)\}')


def option_letter(s, k):
  if s is None:
    return None
  t = _TEXT_WRAP.sub(r'\1', s).strip().strip('$').strip()
  m = re.fullmatch(r'\(?([A-Za-z])\)?\.?', t)
  if m and m.group(1).upper() in [chr(ord('A') + i) for i in range(k)]:
    return m.group(1).upper()
  return None


def _math(item, ans):
  from math_verify import parse, verify  # pylint: disable=import-outside-toplevel
  pred = last_boxed(ans)
  if pred is None:
    return 0.0, False, None, None
  gold = parse('\\boxed{' + item['grade']['answer'] + '}')
  parsed = parse('\\boxed{' + pred + '}')
  ok = bool(gold) and bool(parsed) and verify(gold, parsed)
  # Math-Verify falls back to the raw string when it cannot parse; such an answer is readable only if it matched
  # (e.g. a percentage gold that also parses to a string)
  readable = ok or any(not isinstance(x, str) for x in parsed)
  return float(ok), readable, pred, None


def _scp(item, ans):
  if str(SCIENCE_DIR) not in sys.path:
    sys.path.insert(0, str(SCIENCE_DIR))
  import verify_rules  # pylint: disable=import-outside-toplevel
  g = item['grade']
  out = verify_rules.judge(dict(key=g['key'], shard=g.get('shard'), row=g.get('row'), gold=g['gold'], r1_response=ans))
  extracted = out.get('status') not in ('no_box', 'unclosed_box', 'empty_box', 'error')
  return float(out.get('status') == 'match'), extracted, out.get('pred'), out.get('status')


def _letter(item, ans):
  g = item['grade']
  pred = option_letter(last_boxed(ans), g['options'])
  return float(pred == g['answer']), pred is not None, pred, None


def _vero(item, ans):
  if str(CHART_DIR) not in sys.path:
    sys.path.insert(0, str(CHART_DIR))
  import vero_chart_reward  # pylint: disable=import-outside-toplevel
  g = item['grade']
  pred = last_boxed(ans)
  extra = dict(reward_type=g['reward_type'], tolerance=g.get('tolerance'))
  final = '\\boxed{' + pred + '}'   # the grader sees the final answer only, as the gate's extraction does
  return float(vero_chart_reward.acc_reward(final, g['ground_truth'], extra_info=extra)), True, pred, None


def _chartqa(item, ans):
  utils = _chartqa_utils()
  g = item['grade']
  pred = last_boxed(ans)
  r = utils.chartqa_process_results(dict(type=g['type'], answer=g['answer']), ['\\boxed{' + pred + '}'])
  return float(r['relaxed_overall']), True, pred, None


def _chartqa_utils():
  """chartqa/utils.py imports answer_parsing (the CoT path, never used by chartqa_process_results); a stub that raises
  on use stands in for it, as vero-chart-spatial/stage0/host/serve_score.vero() does."""
  import types  # pylint: disable=import-outside-toplevel
  if str(VERO_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(VERO_EVAL_DIR))
  name = 'lmms_eval.tasks._task_utils.answer_parsing'
  if name not in sys.modules:
    stub = types.ModuleType(name)

    def not_used(*_a, **_k):
      raise RuntimeError('extract_answer_from_response is the CoT path; chartqa_process_results does not use it')
    stub.extract_answer_from_response = not_used
    sys.modules[name] = stub
  from lmms_eval.tasks.chartqa import utils  # pylint: disable=import-outside-toplevel,import-error
  return utils


def _accept_reject(item, ans):
  pred = last_boxed(ans)
  p = pred.strip().lower() if pred else None
  label = {'accept': 'Accept', 'reject': 'Reject'}.get(p)
  return float(label == item['grade']['label']), label is not None, label, None


def front_matter_text(md):
  """olmOCR's FrontMatterParser._extract_front_matter_and_text (olmocr @ f7cfe4c2, olmocr/train/front_matter.py): the
  text after a leading '---\\n ... \\n---' block whose YAML parses; otherwise (no block, or YAML that fails to parse)
  the whole completion, stripped. Returns (has_front_matter, text)."""
  md = md.replace('\r\n', '\n')
  # a block opened by '---' on the first line and closed by '---' on its own line; it may be empty ('---\n---'),
  # which olmocr's find('\n---', 4) misses but which is still front matter with no page text after it
  m = re.match(r'---\n(?:---(?:\n|\Z)|(.*?)\n---(?:\n|\Z))', md, re.S)   # the empty block is tried first
  if m:
    import yaml  # pylint: disable=import-outside-toplevel
    try:
      yaml.safe_load(m.group(1) or '')
      return True, md[m.end():].strip()
    except (yaml.YAMLError, ValueError):   # e.g. an impossible date: keep the whole completion
      pass
  return False, md.strip()


def _olmocr(item, ans, tests):
  has_fm, body = front_matter_text(ans)
  if not body.strip():   # no transcription: no credit (absence tests would otherwise pass on an empty page)
    return 0.0, False, None, dict(front_matter=has_fm, passed=0, total=len(tests), results=[False] * len(tests))
  results = []
  for t in tests:
    try:
      ok, _ = t.run(body)
    except Exception as e:  # an infrastructure error (e.g. no Chromium for MathTest), not a model failure: stop
      raise RuntimeError(f'olmocr test {t.id} ({t.type}) raised {e!r}') from e
    results.append(bool(ok))
  return (sum(results) / len(tests), bool(body.strip()), None,
          dict(front_matter=has_fm, passed=sum(results), total=len(tests), results=results))


def ocr_key(grade):
  """A page's tests are those of its own dataset and file: the same pdf name can exist in synthmix and the bench."""
  return f"{grade['tests_root']}|{grade['tests_file']}|{grade['page_id']}"


KINDS = dict(math=_math, scp=_scp, letter=_letter, vero=_vero, chartqa=_chartqa, accept_reject=_accept_reject)


def score_sample(item, sample, enable_thinking, ocr_tests=None):
  """Every kind but olmocr needs a finished sample whose answer part ends in a closed, non-empty \\boxed{} (the prompts
  ask for one); otherwise the score is 0 and nothing is extracted. olmocr follows olmOCR-Bench, which tests whatever
  Markdown the model produced: its tests run on the answer part (empty if a thinking-mode sample never closed its
  reasoning) whether or not the sample hit the cap; `extracted` still needs a finished, non-empty transcription."""
  finished = sample['finish_reason'] == 'stop'
  ans = answer_part(sample['text'], enable_thinking)
  kind = item['grade']['kind']
  if kind == 'olmocr':
    key = ocr_key(item['grade'])
    tests = [t for _, t in (ocr_tests or {}).get(key, [])]
    if not tests:
      raise ValueError(f'olmocr: no tests loaded for {key}')
    if sample['finish_reason'] == 'prompt_too_long' or ans is None:   # no prompt, or reasoning never closed: no page
      return dict(score=0.0, extracted=False, pred=None, detail=dict(results=[False] * len(tests)))
    s, e, p, d = _olmocr(item, ans, tests)
    return dict(score=s, extracted=bool(e and finished), pred=p, detail=d)
  if ans is None or not finished:
    return dict(score=0.0, extracted=False, pred=None, detail='unfinished' if not finished else 'no_answer')
  ans = _BOX.sub(lambda m: '\\boxed{', ans)   # '\\boxed {' -> '\\boxed{' for the graders' own parsers
  if last_boxed(ans) is None:
    return dict(score=0.0, extracted=False, pred=None, detail='no_final_box')
  s, e, p, d = KINDS[kind](item, ans)
  return dict(score=s, extracted=bool(e), pred=p, detail=d)
