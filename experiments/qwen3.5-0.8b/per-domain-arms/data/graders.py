"""Graders / RL rewards of the Qwen3.5-0.8B per-domain arms, one entry point for every domain (build track D).

    import sys; sys.path.insert(0, 'experiments/qwen3.5-0.8b/per-domain-arms/data')
    import graders
    out = graders.grade(row['grade'], completion, enable_thinking, finish_reason='stop', sql_db_root=DBS)
    out = dict(reward, correct, format_ok, pred, detail)

`row['grade']` is the schema's grade column (JSON string or dict). `completion` is the generated text after the
rendered prompt (prompt_think or prompt_nothink), without the EOS token. The answer part is what follows the last
"</think>" (thinking mode: no "</think>" means no answer; non-thinking mode: the whole completion), as stage 0 reads it
(stage0/score.answer_part).

  kind            correct (in [0, 1])                                      format_ok
  math            Math-Verify 0.9.0 of the last \\boxed{} vs the gold      finished, and the answer part's last
                  (stage0/score._math)                                     \\boxed{ is closed and non-empty (text
                                                                           after it is allowed, as in stage 0)
  vero            Vero's chart grader (stage0/third_party/vero_chart)      same
                  with the row's reward_type and tolerance
  chartqa         lmms-eval ChartQA relaxed accuracy (stage0/score)        same
  accept_reject   the last \\boxed{} is Accept / Reject = the label         same
  sql             the last ```sql block's result equals the gold query's   the block parses and executes on the
                  on the schema's SQLite DB: multiset of rows, in order    question's DB within the time limit
                  only if the gold has ORDER BY (sql_exec.compare)

reward = 0.8 * correct + 0.2 * format_ok for every kind (math, charts and PaperScorer as in the OLMicro RL recipe;
SQL as decided in TRAINING-PLAN.md: 0.8 x execution match + 0.2 x the prediction parses and executes). An unfinished
sample (finish_reason != 'stop') gets 0. Math-Verify uses signal-based timeouts: call grade() in a process's main
thread (e.g. a process pool worker).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE0 = HERE.parent / 'stage0'
for p in (str(STAGE0), str(HERE)):
  if p not in sys.path:
    sys.path.insert(0, p)
import score  # noqa: E402  (stage0)
import sql_exec  # noqa: E402

CORRECT_W, FORMAT_W = 0.8, 0.2
BOX_KINDS = ('math', 'vero', 'chartqa', 'accept_reject')


def grade(g, completion, enable_thinking, finish_reason='stop', sql_db_root=None, sql_timeout_s=sql_exec.TIMEOUT_S):
  if isinstance(g, str):
    g = json.loads(g)
  kind = g['kind']
  finished = finish_reason == 'stop'
  ans = score.answer_part(completion or '', enable_thinking)
  if kind == 'sql':
    if not finished or ans is None:
      return _out(0.0, False, None, 'unfinished' if not finished else 'no_answer')
    pred = sql_exec.extract_sql(ans)
    if pred is None:
      return _out(0.0, False, None, 'no_sql_block')
    root = sql_db_root or sql_exec.default_root()
    r = sql_exec.compare(Path(root) / f"{g['db']}.db", g['answer'], pred, timeout_s=sql_timeout_s)
    return _out(float(r['match']), r['executes'], pred, r['detail'])
  if kind not in BOX_KINDS:
    raise ValueError(f'unknown grade kind {kind!r}')
  item = dict(grade=g)
  s = score.score_sample(item, dict(text=completion or '', finish_reason=finish_reason), enable_thinking)
  boxed = finished and ans is not None and score.last_boxed(score._BOX.sub(lambda m: '\\boxed{', ans)) is not None  # pylint: disable=protected-access
  return _out(float(s['score']) if finished else 0.0, bool(boxed), s['pred'], s['detail'])


def _out(correct, format_ok, pred, detail):
  return dict(reward=CORRECT_W * correct + FORMAT_W * float(format_ok), correct=correct, format_ok=bool(format_ok),
              pred=pred, detail=detail)
