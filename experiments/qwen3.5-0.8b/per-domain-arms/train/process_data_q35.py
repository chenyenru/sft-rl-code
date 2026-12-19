"""MaxText `process_data` (config `dataset_processor_path`) for the Qwen3.5-0.8B per-domain RL arms (TRACK-T.md, "RL").

A row of track D's parquet (data/schema.py) -> the prompt string the sampler gets and the reward's inputs:
  prompts   prompt_think or prompt_nothink by Q35_MODE (thinking | nonthinking): Qwen3.5's own chat template, rendered
            by track D, ending in the generation prompt; tunix adds no BOS (Qwen has none)
  question  the same string (tunix logs it)
  answer    the row's `grade` JSON, which data/graders.py grades against (kind, gold, SQL db, ...)
"""
import os


def _text(v):
  return v.decode() if isinstance(v, bytes) else str(v)


def process_data(dataset_name, model_tokenizer, template_config, tmvp_config, x):
  del dataset_name, model_tokenizer, template_config, tmvp_config
  mode = os.environ['Q35_MODE']
  if mode not in ('thinking', 'nonthinking'):
    raise ValueError(f'Q35_MODE={mode!r}')
  prompt = _text(x['prompt_think'] if mode == 'thinking' else x['prompt_nothink'])
  return {'prompts': prompt, 'question': prompt, 'answer': _text(x['grade'])}
