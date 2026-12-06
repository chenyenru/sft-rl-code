"""MaxText `process_data` (config `dataset_processor_path`) for the OLMicro label-budget RL arms.

The prompt is the shared format's (data/prompts/shared_format.py) with OLMicro's tokens: no BOS, so the rendered text
starts with the system prompt and ends with the "<think>\\n" prefill (user 2026-12-03: "use the shared prompt
everywhere"). tunix prepends a BOS only when the tokenizer has one; OLMicro's has none. The gold answer goes to the
reward as a JSON list, the encoding MaxText uses so grain batching keeps it whole.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get('OLMICRO_PROMPTS_DIR') or str(Path(__file__).resolve().parents[4] / 'data' / 'prompts'))
import shared_format  # noqa: E402  pylint: disable=wrong-import-position


def process_data(dataset_name, model_tokenizer, template_config, tmvp_config, x):
  del dataset_name, model_tokenizer, template_config, tmvp_config
  problem = x['problem'].decode() if isinstance(x['problem'], bytes) else str(x['problem'])
  answer = x['answer'].decode() if isinstance(x['answer'], bytes) else str(x['answer'])
  return {'prompts': shared_format.render(problem, tokens=shared_format.OLMICRO), 'question': problem,
          'answer': json.dumps([answer])}
