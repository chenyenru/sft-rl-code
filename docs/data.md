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
```