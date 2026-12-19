"""MaxText `process_data` (config `dataset_processor_path`) for RL on Vero chart and spatial prompts.

One row of the RL pool (build_pool.py: id, question, image, ground_truth, reward_type, tolerance) becomes:
  prompts  the shared format's prompt with the image before the question, ending with the "<think>\\n" prefill:
           <bos>{system}\\n\\nUser: <|image|>{question}\\n\\nAssistant: <think>\\n   (the SFT prompt, byte for byte)
  images   the image as the model sees it, [672, 960, 3] uint8: RGB, resized by the SFT pipeline's own function
           (maxtext rl_images.to_uint8_pixels); the rollout encodes it once and the learner gets the features
  answer   a JSON object with the ground truth, the Vero reward type and the tolerance, for reward.py
tunix's sampler tokenizes `prompts` and MaxText expands the one <|image|> token to the model's 282 image tokens.
"""
import io
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get('VERO_PROMPTS_DIR') or str(Path(__file__).resolve().parents[4] / 'data' / 'prompts'))
import shared_format  # noqa: E402  pylint: disable=wrong-import-position

IMAGE_TOKEN = '<|image|>'


def _text(value):
  return value.decode() if isinstance(value, bytes) else str(value)


def _image(value):
  """The row's image as a PIL image: datasets decodes an Image column itself; a plain parquet gives its bytes."""
  from PIL import Image  # pylint: disable=import-outside-toplevel
  if isinstance(value, dict):
    if not value.get('bytes'):
      raise ValueError('the image column has no bytes (a path-only image cannot be read on a TPU host)')
    value = value['bytes']
  if isinstance(value, (bytes, bytearray)):
    value = Image.open(io.BytesIO(bytes(value)))
    value.load()
  return value


def prompt(question):
  """The RL prompt for one question with one image; refuses text that would add or fake special tokens."""
  question = question.strip()
  if not question or any(s in question for s in (IMAGE_TOKEN, shared_format.BOS, shared_format.EOS)):
    raise ValueError(f'empty question, or a special token in the question: {question[:80]!r}')
  return shared_format.render([{'type': 'image'}, {'type': 'text', 'text': question}])


def answer(row):
  tolerance = row.get('tolerance')
  return json.dumps({'ground_truth': _text(row['ground_truth']), 'reward_type': _text(row['reward_type']),
                     'tolerance': None if tolerance is None else _text(tolerance)})


def process_data(dataset_name, model_tokenizer, template_config, tmvp_config, x):
  del dataset_name, template_config
  from maxtext.multimodal import rl_images  # pylint: disable=import-outside-toplevel
  question = _text(x['question'])
  rendered = prompt(question)
  # The pool is the SFT set, built under the same prompt cap, so every prompt fits. MaxText silently filters a longer
  # prompt out of the training stream and the replacement pool; training on another cohort than SFT's must be an error.
  pieces = model_tokenizer.tokenize(rendered)
  length = rl_images.prompt_length_from_pieces(pieces, tmvp_config, getattr(model_tokenizer, 'bos_token', None))
  if pieces.count(IMAGE_TOKEN) != 1 or length > tmvp_config.max_prefill_predict_length:
    raise ValueError(f'prompt of {length} tokens with {pieces.count(IMAGE_TOKEN)} image(s); the cap is '
                     f'{tmvp_config.max_prefill_predict_length} with one image: {question[:80]!r}')
  return {'prompts': rendered, 'question': question, 'answer': answer(x),
          'images': rl_images.to_uint8_pixels(_image(x['image']), tmvp_config)}
