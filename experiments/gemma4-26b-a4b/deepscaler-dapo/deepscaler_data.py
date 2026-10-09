"""MaxText `process_data` for DeepScaleR-Preview (dataset_processor_path).

Builds the same prompt as the Gemma 4 DeepScaleR eval: the problem plus the
DeepScaleR instruction, as one user turn in chat_template.jinja (thinking off,
no system message). The answer is passed to the reward as a JSON list of
acceptable answers, the format MaxText uses so grain batching keeps it whole.
"""
import json
from pathlib import Path

SUFFIX = " Let's think step by step and output the final answer within \\boxed{}."
CHAT_TEMPLATE = (Path(__file__).parent / "chat_template.jinja").read_text()


def process_data(dataset_name, model_tokenizer, template_config, tmvp_config, x):
  del dataset_name, template_config, tmvp_config
  problem = str(x["problem"])
  prompts = model_tokenizer.apply_chat_template(
      [{"role": "user", "content": problem + SUFFIX}],
      tokenize=False,
      add_generation_prompt=True,
      chat_template=CHAT_TEMPLATE,
  )
  return {
      "prompts": prompts,
      "question": problem,
      "answer": json.dumps([str(x["answer"])]),
      "index": int(x["index"]),
  }
