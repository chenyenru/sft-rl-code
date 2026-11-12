"""MaxText `process_data` (config `dataset_processor_path`) for the OpenR1-Math RL arm.

The prompt is the shared format's (data/prompts/shared_format.py): the same bytes as the SFT prompt, ending with the
"<think>\\n" prefill. The rendered text starts with "<bos>"; tunix's sampler prepends another and dedups them, so the
policy sees one. The gold answer goes to the reward as a JSON list, the encoding MaxText uses so grain batching keeps
it whole.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "data" / "prompts"))
import shared_format  # noqa: E402  pylint: disable=wrong-import-position


def process_data(dataset_name, model_tokenizer, template_config, tmvp_config, x):
  del dataset_name, model_tokenizer, template_config, tmvp_config
  problem = x["problem"].decode() if isinstance(x["problem"], bytes) else str(x["problem"])
  answer = x["answer"].decode() if isinstance(x["answer"], bytes) else str(x["answer"])
  return {
      "prompts": shared_format.render(problem),
      "question": problem,
      "answer": json.dumps([answer]),
  }
