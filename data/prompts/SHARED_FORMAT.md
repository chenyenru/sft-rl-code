# Shared prompt and output format

Locked 2026-11-09. The same format is used for SFT and RL, and for every domain: math, science, code, and
Vero-600k's Chart/OCR and Spatial reasoning/action. It is also used at eval.

## System prompt

`data/prompts/shared_system_prompt.txt` (sha256 `247b49765e6f494effedba8f17655c392ace7398ec09b4c60297e81f41caf035`,
revised 2026-11-11; the 2026-11-09 version was `27d2bcea…`). This is Vero's RL prompt (`zlab-princeton/vero` @ `025ca3c`,
`vero-rl/examples/prompts/system_prompt_chatting.txt`, sha256 `3dc7c55d…`) with these changes:
- the five image lines now cover text-only and visual questions ("a question, which may include an image";
  "image regions, if there is an image", and so on);
- one added bullet: a program goes in exactly one ```` ```python ```` block instead of `\boxed{}`;
- 2026-11-11, so every domain's answer passes the format check: every answer ends with exactly one `\boxed{}`
  (Vero omitted it for open-ended questions; now the box holds the short conclusion), the intro line says so, a
  multiple-choice answer boxes only the option letter, a multi-part answer puts all parts in the one box separated
  by commas, and the format example no longer mentions answering without `\boxed`. The `<eos>` line was removed
  from the format example (it tokenizes to the real `<eos>`).
The same prompt is used whether or not the question has an image.

## Rendering

```
<bos>{system prompt}\n\nUser: [images]{question}\n\nAssistant: <think>\n
```

- Template: `data/prompts/chat_template.jinja`, one template for SFT, RL and eval. `[system, user]` renders the
  prompt, which always ends with the `<think>\n` prefill; `[system, user, assistant]` renders the prompt + target +
  `<eos>` (MaxText SFT trains on the difference). Images are `{"type": "image"}` parts in the user content and come
  before the text, as `<|image|>`.
- Code: `data/prompts/shared_format.py` renders prompts and SFT sequences, checks the format (`parse`) and grades math
  (`grade_math`, Math-Verify). selection.py, the RL `process_data`/reward
  (`experiments/gemma4-e4b/openr1-sftrl/rl/`), the data build (`experiments/gemma4-e4b/openr1-sftrl/build_data.py`) and evals use it, so they apply one rule. Tests:
  `data/prompts/test_shared_format.py`.
- Plain text, no Gemma chat-turn tokens (decided 2026-11-10). In the E4B base model `<|turn>` looks untrained
  (its embedding sits with the `<unused>` tokens), and the direct-RL arm starts from the base, as R1-Zero and
  OLMo 3 RL-Zero did with plain-text prompts. `<bos>` stays: Gemma needs it, and it looks trained. Tokenize the
  rendered text with `add_special_tokens=False` so there is no second `<bos>`.
- The user turn is the bare question. There is no per-domain suffix.
- `<think>\n` is a plain-text prefill, not Gemma's native thinking tokens.
- `<answer>` holds a short self-contained written answer that ends with exactly one `\boxed{}` (code: one
  ```` ```python ```` block instead), as the system prompt asks. Confirmed 2026-11-10.
- The response is `{reasoning}</think>\n<answer>\n…\n</answer><eos>`, with nothing between `</answer>` and
  `<eos>` (decided 2026-11-10, replacing the earlier `</answer>` stop string). SFT and RL sequences end on the
  same tokens, and the model ends its own response, as in Vero, so any standard tool stops it without a custom
  stop setting. `<eos>` is the token (id 1), appended as an id, never written as text.
- Generation stops only on `<eos>` (`stop_token_ids=[1]`, no stop strings), in RL rollouts and at eval for both
  arms. `<eos>` is trained in both arms: it is the last SFT target token, and in RL it is a sampled token like
  any other, with no loss mask.
- Risk for the direct-RL arm: the base model has to learn to write `<eos>` right after `</answer>`. Until it
  does, rollouts run to the token limit and score 0. The step-0 check measures how often the base model already
  ends `</answer><eos>`.

## SFT targets

Existing teacher traces (OpenR1-Math's R1 traces, OT3) were generated with the teacher's own prompt. They are
rewritten into this format:

```
{reasoning}</think>\n<answer>\n{text after </think>}\n</answer><eos>
```

- The trace's leading `<think>\n` moves into the masked prompt.
- A trace is dropped if it has more than one `</think>`, or if the text after `</think>` doesn't contain exactly
  one `\boxed{}` (or, for code, exactly one ```` ```python ```` block).

New QwQ-32B generations (`olmo3-sft-dataset-gold/SCIENCE_TRACES_PLAN.md`, `olmo3-sft-dataset-gold/CODE_TRACES_PLAN.md`) use this format directly, decided
2026-11-09:
- the same system prompt and bare question, rendered with QwQ's chat template, which ends with
  `<|im_start|>assistant\n<think>\n`;
- stop at `</answer>` or `<|im_end|>`.
Their output is already `…</think><answer>…</answer>`, so it only needs `<eos>` added and appending to the
rendered prompt. A trace that
fails the format check below is labelled `bad_format` and not used.

## Reward and grading

- The format is valid only with one non-empty reasoning block closed by `</think>`, then `<answer>…</answer>`,
  then `<eos>` with nothing (or only whitespace) in between. A response that ends any other way, including
  truncation at the token limit, is invalid. The answer must contain exactly one `\boxed{}` (or, for code, one ```` ```python ```` block).
- Reward = 0.8 × correct + 0.2 × format valid, scored independently (user, 2026-11-11): 1.0 correct in format,
  0.8 correct out of format (e.g. truncated), 0.2 wrong in format, 0 otherwise. Code: `shared_format.grade_math`.
  - format valid: the rule above.
  - correct: Math-Verify on the boxed answer inside `<answer>` when the format is valid; otherwise on the last
    `\boxed{}` after the last `</think>`, or in the whole completion if there is no `</think>` (DeepScaleR's rule).
- Only the inside of `<answer>` is graded. Domain-specific checks:
  - math: Math-Verify;
  - science: see `olmo3-sft-dataset-gold/SCIENCE_TRACES_PLAN.md` (multiple choice accepts the letter or the option text; numbers are
    compared with tolerance, and a missing unit isn't penalised);
  - code: run the python block against the tests (`olmo3-sft-dataset-gold/CODE_TRACES_PLAN.md`).
