# Codeforces held-out eval results (PROVISIONAL protocol)

Protocol `e4b-codeforces-holdout-v1-provisional`, sha256 `2d7ed07f1532…` (`protocol.json`), commit `9e3af44`.
100 held-out low-data-split problems, n=4 samples each (400 per checkpoint), math-eval decoding (SFT prompt, temp 0.6,
top_p 0.95, 16,384 new tokens), pass@1 on all official tests, sandboxed with bubblewrap 0.6.1 / Python 3.10.12.
The user has not confirmed this protocol yet (plan item `codeforces-eval`). Per-label JSON:
`experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-codeforces-eval/results/eval-<label>.json`;
outputs `gs://rebecca_east5/gemma4-e4b-openr1-codeforces-lowdata/eval/2d7ed07f1532/<label>`.

| Label | Checkpoint | Passed / samples | pass@1 ± SE | pass@4 | Format valid | Truncated | Status counts (pass / wrong / exec err / timeout / no program) |
|---|---|---|---|---|---|---|---|
| base | `afterpretraining/gemma4-e4b/base-maxtext-11b8250e/0/items` | 0 / 400 | 0.0% ± 0.0 | 0.0% | 2.75% (11/400) | 65.5% (262/400) | 0 / 30 / 31 / 0 / 339 |
| ep1 | `.../full-fp32w-openr1-codeforces-lowdata-sft/checkpoints/1488` (update 93) | 8 / 400 | 2.0% ± 1.1 | 5.0% | 57.0% (228/400) | 43.0% (172/400) | 8 / 141 / 80 / 0 / 171 |
| ep2 | `.../checkpoints/2976` (update 186) | 12 / 400 | 3.0% ± 1.3 | 7.0% | 54.8% (219/400) | 45.3% (181/400) | 12 / 127 / 80 / 0 / 181 |
| ep3 | `.../checkpoints/4464` (update 279) | 17 / 400 | 4.25% ± 1.7 | 8.0% | 53.5% (214/400) | 46.0% (184/400) | 17 / 124 / 73 / 0 / 186 |
| b64-ep1 | `.../full-fp32w-openr1-codeforces-lowdata-sft-b64/checkpoints/1496` (update 187) | 14 / 400 | 3.5% ± 1.3 | 9.0% | 41.0% (164/400) | 59.0% (236/400) | 14 / 91 / 61 / 0 / 234 |
| b64-ep2 | `.../checkpoints/2992` (update 374) | 7 / 400 | 1.75% ± 0.9 | 5.0% | 54.8% (219/400) | 44.8% (179/400) | 7 / 141 / 71 / 0 / 181 |
| b64-ep3 | `.../checkpoints/4488` (update 561) | 14 / 400 | 3.5% ± 1.3 | 8.0% | 68.5% (274/400) | 31.0% (124/400) | 14 / 160 / 102 / 0 / 124 |

Notes on base (2026-11-29, 15:20-15:49Z on us-east5-b v6e-8, 8 engines): mean completion 11,096 tokens. Invalid reasons:
262 no `<eos>` (truncated/stopped elsewhere), 62 no python block, 21 answer block misplaced, 40 with 0 or ≥2 `</think>`.
The base model mostly fails the SFT output format, so 0% says little about its coding ability; it is the floor for the
SFT comparison. SE is 0 because no sample passed (binomial SE undefined at the boundary; by the rule of three the 95%
upper bound is about 3% on problems solved (0/100)). Not verified: the base round-trip check against the HF snapshot.

Notes on the SFT checkpoints (2026-11-30, all 7 labels at commit `9e3af44`, protocol sha `2d7ed07f1532`, no mixed
commits; SE over the 100 problems). Problems solved at least once (of 100): ep1 5, ep2 7, ep3 8, b64-ep1 9, b64-ep2 5,
b64-ep3 8. Paired pass@1 differences over the same 100 problems: ep3 − base +4.25 ± 1.71, ep3 − ep1 +2.25 ± 1.29,
ep3 − b64-ep3 +0.75 ± 1.53, b64-ep1 − ep1 +1.5 ± 1.17. So SFT lifts pass@1 above the base floor (about 2.5 SE), the
batch-128 arm rises with epochs, and batch 64 vs batch 128 at epoch 3 is not distinguishable (within 1 SE). b64-ep3 has
the lowest truncation (31%) and highest format validity (68.5%), but its extra valid programs mostly fail tests (160 wrong
output, 102 execution errors). Scores near the floor (≤17 passes per label) make every comparison here weak; read them as
"SFT works a little; batch size undecided". Not verified: base round-trip check; the protocol is still provisional.
