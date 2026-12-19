"""One completion graded by track D's graders.grade, for reward_q35.py's spawned CPU workers (an importable module, so a
worker can unpickle the function; reward_q35.py puts this folder and Q35_DATA_DIR on sys.path before the pool starts)."""
EOT = '<|im_end|>'


def init_worker():
  import os  # pylint: disable=import-outside-toplevel
  os.environ.update(JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')   # a grading worker never touches the TPU
  import graders  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import   (loads stage0 score, Math-Verify)


def grade_one(grade_json, text, thinking, db_root):
  """text: the completion as tunix decodes it (special tokens kept). Finished = it ends in <|im_end|>, the stop token;
  the text before it is graded with finish_reason 'stop', otherwise the whole text with 'length'."""
  import graders  # pylint: disable=import-outside-toplevel
  # finished only when the text ends in the stop token (vLLM stops on it; a literal "<|im_end|>" spelled out by ordinary
  # tokens in the middle does not count; Codex c20261218-120441)
  finished = text.endswith(EOT)
  completion = text[:-len(EOT)] if finished else text
  out = graders.grade(grade_json, completion, thinking, finish_reason='stop' if finished else 'length',
                      sql_db_root=db_root)
  return dict(reward=float(out['reward']), correct=float(out['correct']), format_ok=bool(out['format_ok']),
              finished=finished, detail=str(out.get('detail'))[:120])
