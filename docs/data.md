# Data

We have the five following domains:
- Text
    - Math
    - Coding
    - Science
- Visual
    - Chart&OCR
    - Spatial&Actions


## Math

OpenMath-R1-220k.

Number of questions:

| Step |	Problems |
| --- | --- |
| All distinct problems |	191,051 |
| Word problems only (no multiple choice, proof or "other") |	133,314 |
| Default split only | 77,618 |
|With at least one complete trace that Math-Verify marks correct	| 59,225|


To fully reproduce, you may run the following:

```sh
DIR=/scratch/gpfs/ZHUANGL/rc1254/openr1_math_sft
uv run -q --no-project --with pyarrow --with huggingface_hub python -I -u /home/rc1254/repo/sft-rl-code/data/prompts/math/selection.py ${DIR}/openr1_math_default_word.parquet

DIR=/scratch/gpfs/ZHUANGL/rc1254/openr1_math_sft
cd /tmp && uv run -q --no-project --with pyarrow --with numpy --with jinja2 --with tokenizers --with huggingface_hub python -I /home/rc1254/repo/sft-rl-code/data/prompts/math/token_lengths.py ${DIR}/openr1_math_default_word.parquet /home/rc1254/repo/sft-rl-code/data/prompts

```

### Easier alternative: SYNTHETIC-1 cn_k12

DeepSeek-R1 traces from [PrimeIntellect/SYNTHETIC-1](https://huggingface.co/datasets/PrimeIntellect/SYNTHETIC-1)
(revision `f08fe8cc`) on NuminaMath's `cn_k12` source: human-written Chinese K-12 exam problems at
about MATH difficulty (median kept trace 5.3K chars), versus OpenR1 `default`'s competition problems.
Why this source and these filters: `experiments/synthetic1-math-survey/README.md`.

| Step | Problems |
| --- | --- |
| cn_k12 problems with R1 traces | 187,322 |
| Drop multi-part problems (label answers only one part) | −34,587 |
| Drop letter answers whose options are missing from the prompt | −1,864 |
| Drop problems without a usable answer | −224 |
| Passing problem filters | 150,647 |
| With at least one trace that is correct (SYNTHETIC-1 score 1, or `lenient_grade.py`) and passes the format rules | 115,250 |

Of the 115,250 selected traces, 15,258 were rescued by the lenient grader (math-verify had rejected
equivalent answers such as `x \geq 2` vs `[2, \infty)`). Most SYNTHETIC-1 responses open
`<think>Okay` with no newline; the selection inserts it, and drops the ~2% that start mid-word
(`<think>ice, ...`). A hand check of 200 cn_k12 labels found 72.5% agreeing with DeepSeek V4.1
Flash, 18% multi-part (now filtered), 6% conflicting and 3.5% broken. Output columns match
`selection.py` (`uuid` is SYNTHETIC-1's `problem_id`).

```sh
DIR=/path/to/synthetic1_math_sft
uv run -q --no-project --with pyarrow --with huggingface_hub --with jinja2 --with "math-verify[antlr4_13_2]" \
    python -I -u data/prompts/math/selection_synthetic1.py ${DIR}/synthetic1_cnk12.parquet
```

It streams the 111 shards (26 GB) one at a time and keeps only small per-shard files in
`${DIR}/synthetic1_work`, so it needs ~1 GB of disk and resumes if interrupted (about 1.5 h here).
`--sources` adds other human-written NuminaMath sources (`math`, `gsm8k`, `olympiads`, ...);
`--traces-per-problem` keeps more than one trace.

### Data Filtering

Filter base on the following attributes:

Ask a judge to check that there's:
- No repetitive reasoning

