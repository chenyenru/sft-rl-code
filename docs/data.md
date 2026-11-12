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

### Data Filtering

Filter base on the following attributes:

Ask a judge to check that there's:
- No repetitive reasoning

