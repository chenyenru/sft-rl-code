# Handoff: Gemma 4 E4B OpenR1-Math SFT (state as of 2026-11-26)

Written for an agent (Codex) taking over from a Claude Code session. Read this whole file before acting.

## What this experiment is

Supervised fine-tuning of `google/gemma-4-E4B` (base, revision `11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd`) on 25,909
OpenR1-Math traces with MaxText on TPU, then evaluation on math benchmarks. An RL arm comes later (same problem pool split).
Global batch 128 sequences, no packing, max length 17,408 tokens, 202 updates per epoch. fp32 master weights are the default
(`sft/recipe.json`), after bf16 weights were shown to round away small Adam updates.

## Where things are

| What | Path |
|---|---|
| Experiment code | `experiments/gemma4-e4b/openr1-sftrl/` (this folder) |
| Supervisor (local controller) | `supervisor.py`, systemd user unit `gemma4-e4b-openr1-sftrl.service` |
| Run folder (state, log, results, plots, analysis) | `runs/gemma4-e4b-openr1-sftrl-20261112/` (git-ignored) |
| Supervisor state / log / status | `runs/.../supervisor-state.json`, `supervisor.log`, `supervisor-status.json` |
| Runs, LR sweep, priorities | `sft/sweep.json` (`decided` holds the user's past decisions, quoted) |
| Recipe | `sft/recipe.json`; worker `sft/worker/run_sft.py` |
| Eval protocol / pipeline | `eval/protocol.json`, `eval/benchmarks.jsonl`, `eval/run_eval.sh`, `generate.py`, `grade.py`, `aggregate.py` |
| Eval results | `runs/.../results/eval-<label>.json` (old held-out results in `results/heldout-v1/`) |
| Figures | `runs/.../plots/` ; paper-style figures `plots/paper/fig*.pdf`, captions `plots/paper/captions.md` |
| Analyses | `runs/.../analysis/` (truncation, outcomes, data loops, tokenization checks, packing test, slice claim helpers) |

## How it runs

- The supervisor claims spot TPU slices in **us-east5** through Jobman, sets them up, trains the pending runs, and evaluates
  every checkpoint. It is fully automatic; it survives restarts (state in JSON) and reboots (systemd, enabled).
- TPU hosts **clone the pinned commit** `state['commit']` from GitHub (currently `c2eeacf`). The supervisor itself reads
  `supervisor.py`, `sft/*.json` and `eval/protocol.json` from **this working tree**. Code that hosts run must be committed and
  pushed, and the pin moved, before it takes effect.
- Training order = order of `state['runs']`; eval order = order of `state['evals']`, labels matching `sweep.json`
  `priority_evals` (`fp32w`) first. A run that has trained is **pinned to its first accelerator/layout** (resume data order).
- Checking status: `systemctl --user is-active gemma4-e4b-openr1-sftrl.service`, then `supervisor-status.json` (phase,
  progress, runs, evals) and the tail of `supervisor.log`.
- **Editing state:** stop the service, copy `supervisor-state.json` to `supervisor-state.json.bak-<date>-<why>`, edit, start.
  Never edit it while the service runs.

## Evaluation

Protocol `e4b-openr1-math-benchmarks-v1` (user 2026-11-21: "stop the held-out eval. i want the evaluations to be on AIME 2026
no tools. MATH-500. GSM8k-Platinum."): AIME 2026 (MathArena, 30 problems, n=16, avg@16), MATH-500 (n=4), GSM8K-Platinum
(1,209, n=1); the SFT prompt, temperature 0.6, top_p 0.95, 16,384 new tokens, no tools, Math-Verify grading, results per
benchmark. Base was evaluated in Europe from the HF snapshot (`CKPT=hf`, label status `EXTERNAL` then `DONE`).

Results (accuracy % ± standard error over problems, as of 2026-11-29; constant 3e-5 epoch 5 is still being evaluated):

| Checkpoint | AIME 2026 | AIME 2026 clean | MATH-500 | MATH-500 clean | GSM8K-Platinum |
|---|---|---|---|---|---|
| base | 0.2 ± 0.2 | 0.2 ± 0.2 | 10.5 ± 0.8 | 10.6 ± 0.8 | 19.0 ± 1.1 |
| fp32 1e-5, 1 epoch cosine | 0.4 ± 0.3 | 0.2 ± 0.2 | 26.4 ± 1.5 | 26.7 ± 1.5 | 54.9 ± 1.4 |
| fp32 3e-5, 1 epoch cosine | 0.0 ± 0.0 | 0.0 ± 0.0 | 30.8 ± 1.6 | 31.0 ± 1.6 | 67.7 ± 1.3 |
| fp32 constant 3e-5, epoch 1 | 0.0 ± 0.0 | 0.0 ± 0.0 | 25.1 ± 1.5 | 25.6 ± 1.5 | 59.0 ± 1.4 |
| fp32 constant 3e-5, epoch 2 | 0.4 ± 0.3 | 0.2 ± 0.2 | 31.1 ± 1.6 | 31.1 ± 1.6 | 64.6 ± 1.4 |
| fp32 constant 3e-5, epoch 3 | 1.0 ± 0.7 | 0.4 ± 0.4 | 39.4 ± 1.8 | 39.6 ± 1.8 | 74.8 ± 1.2 |
| fp32 constant 3e-5, epoch 4 | 0.6 ± 0.5 | 0.2 ± 0.2 | 44.4 ± 1.8 | 44.5 ± 1.8 | 77.3 ± 1.2 |
| fp32 constant 3e-5, epoch 6 | 1.5 ± 0.9 | 1.1 ± 0.9 | 43.1 ± 1.8 | 42.9 ± 1.8 | 75.4 ± 1.2 |
| fp32 cosine 6e-5, epoch 1 | 0.2 ± 0.2 | 0.2 ± 0.2 | 26.1 ± 1.5 | 26.4 ± 1.5 | 55.7 ± 1.4 |
| fp32 cosine 6e-5, epoch 2 | 1.2 ± 0.8 | 0.6 ± 0.5 | 38.1 ± 1.8 | 38.1 ± 1.8 | 74.4 ± 1.3 |
| fp32 cosine 6e-5, epoch 3 | 2.5 ± 1.5 | 1.3 ± 0.9 | 50.7 ± 1.8 | 50.9 ± 1.8 | 81.2 ± 1.1 |
| fp32 constant 3e-5 epoch 6 + 202-update cosine cooldown to 3e-6 | 4.6 ± 2.9 | 1.9 ± 1.1 | 54.6 ± 1.8 | 54.5 ± 1.8 | 82.0 ± 1.1 |
| 60K data, fp32 constant 3e-5, epoch 1 | 0.4 ± 0.4 | 0.4 ± 0.4 | 30.4 ± 1.6 | 30.6 ± 1.7 | 62.8 ± 1.4 |
| 60K data, fp32 constant 3e-5, epoch 2 (936 updates) | 1.7 ± 0.8 (8/480) | not scored | 44.9 ± 1.8 (897/2000) | not scored | 75.5 ± 1.2 (913/1209) |
| 60K data, fp32 constant 3e-5, epoch 3 (1,404 updates) | 1.3 ± 0.6 (6/480) | not scored | 50.4 ± 1.8 (1007/2000) | not scored | 79.2 ± 1.2 (957/1209) |
| gemma-4-E4B-it + 26K SFT (267 packed updates, LR 1e-5 cosine), `itsft-ep1` | 46.0 ± 6.9 | 44.2 ± 6.9 | 88.3 ± 1.2 | 88.5 ± 1.2 | 96.3 ± 0.5 |

60K epoch 3 row (2026-11-30): checkpoint `full-fp32w-sft60k-const-lr3e-5/checkpoints/5616` in the us-east5 bucket (metadata sha256 4fa9e26e...); protocol `e4b-openr1-math-benchmarks-v1` (062355133fcc @ c2eeacf), same as the rows above. Truncation at 16,384 tokens: AIME 55.2%, MATH-500 22.2%, GSM8K-P 2.2% (60K epoch 2: 72.5%, 31.7%, 8.6%). Mean completion tokens 13.2K, 7.3K, 2.3K. Format-valid samples: 44.2% on AIME, 77.2% on MATH-500, 97.2% on GSM8K-P. MATH-500 is 5.5 points above 60K epoch 2 (2.2 SE, unpaired) and 7.2 points above 26K constant 3e-5 epoch 6 (2.8 SE, unpaired); per-problem data are not local, so no paired test and no clean scores. The `5616` directory number is 4 x 1,404, the same factor as the epoch 2 row's 936 (`3744`); the factor of 4 is not verified.

IT SFT row (2026-11-30): starts from `google/gemma-4-E4B-it` @ ee0ef60, not the base, so it is not comparable to the
base-SFT rows as a recipe. Counts: AIME 2026 221/480 (clean 205/464; `aime26-01` 16/16), MATH-500 1767/2000 (clean
1732/1956), GSM8K-Platinum 1164/1209. Truncation at 16,384 tokens: AIME 36.5%, MATH-500 6.3%, GSM8K-P 0.8%; mean AIME
completion 11.0K tokens. Checkpoint `sft-it/itsft26k-fp32w-cos1e-5-packed/checkpoints/267` (metadata sha256 0d0fd2e5...).
For reference, the IT model itself in the AIME gap check at 16k, t 0.6 scored 49.0 ± 8.2% (235/480, mean 5.5K tokens;
its native chat template, not the SFT prompt, so not the same protocol). Unverified: an IT base score under this exact
protocol and prompt.

"Clean" leaves out the benchmark problems found in the SFT training data, so every row is scored on the same 29 AIME
2026 and 489 MATH-500 problems. The excluded problems are `aime26-01` (verbatim in the 26K set) and 11 MATH-500 problems
(8 in the 26K set, verbatim or reworded, and 3 more only in the 60K set). GSM8K-Platinum overlaps neither set, so it is
unchanged. Leaving them out barely moves MATH-500 (−0.2 to +0.4 points), but it about halves AIME 2026 for the best
checkpoints: `aime26-01` holds 6 of the 12 correct AIME samples of cosine 6e-5 epoch 3, and only 26K checkpoints trained
for 2 or more epochs ever solve it. The 26K build (`build_data.py`) had no benchmark filter, and the 60K build removed
only exact text matches. The list and the method are in `runs/gemma4-e4b-openr1-sftrl-20261112/analysis/contaminated_ids.json`.
The scores come from `analysis/rescore_decontam.py` and are saved in `analysis/decontam_scores.json`; the unfiltered
numbers reproduce `results/eval-<label>.json` exactly.

Main finding so far: failures are dominated by repetition loops that hit the 16k limit; more training reduces truncation and
raises accuracy. The training data and the `<eos>` labels were verified clean (local replay of MaxText tokenization on all
rows, and a real batch inspected on a TPU host).

## New-arm results (2026-11-30, recorded by the harness orchestrator)

Screen (protocol `e4b-math500-screen200-v1`, 503188f010d9: MATH-500, 200 problems x 2 samples; accuracy ± SE over problems;
paired differences over the same 200 problems):

| Checkpoint (update) | Screen correct/total | acc % ± SE | trunc |
|---|---|---|---|
| const 3e-5 ep6 (1212) | 159/400 | 39.8 ± 3.0 | 0.21 |
| cosine 6e-5 ep3 (606) | 181/400 | 45.2 ± 3.1 | 0.24 |
| const 3e-5 ep6 + 202-update cosine cooldown 3e-5 -> 3e-6 (1414) | 214/400 | 53.5 ± 3.1 | 0.21 |
| lencap cap10240, cosine 6e-5 ep2 (346) | 166/400 | 41.5 ± 3.0 | 0.25 |
| lencap random control, cosine 6e-5 ep2 (346) | 164/400 | 41.0 ± 3.0 | 0.30 |

Cooldown minus const ep6: +13.8 ± 2.7; cooldown minus cosine 6e-5 ep3: +8.2 ± 2.8. Cap minus control at ep2: +0.5 ± 2.5
(no accuracy difference; truncation 0.25 vs 0.30). Cooldown checkpoint: `sft-full/full-fp32w-const-lr3e-5-cooldown202-f10/
checkpoints/2828/model_params`, train loss 0.198.

Full protocol (`e4b-openr1-math-benchmarks-v1`, 062355133fcc @ c2eeacf), cooldown (update 1414, checkpoint above,
metadata sha d4620a89; done 2026-11-30 on v5p-32 rd80dc): AIME 2026 22/480, 4.6 ± 2.9 (trunc 0.66; pass@16 0.20);
MATH-500 1092/2000, 54.6 ± 1.8 (trunc 0.18); GSM8K-Platinum 991/1209, 82.0 ± 1.1 (trunc 0.01); 12 samples with several
boxes, 5 with none. Decontaminated (`rescore_decontam.py`, union set): AIME 2026 clean 9/464, 1.9 ± 1.1 (13 of the 22
correct samples are `aime26-01`, which is in the 26K training set); MATH-500 clean 54.5 ± 1.8. New best on every benchmark:
MATH-500 +3.9 ± 2.5 over cosine 6e-5 ep3 (50.7) and +11.5 ± 2.5 over const ep6 (43.1), GSM8K-P +0.8 ± 1.6 / +6.6 ± 1.6
(unpaired SEs; paired not computed). The AIME 2026 gain is mostly the contaminated problem.

Full protocol (`e4b-openr1-math-benchmarks-v1`, 062355133fcc @ c2eeacf), lencap cap10240 ep2 (update 346,
`sft-lencap/lencap-cap10240-lr6e-5-2ep/checkpoints/1384`): AIME 2026 5/480, 1.0 ± 0.9 (trunc 0.54); MATH-500 900/2000,
45.0 ± 1.8 (trunc 0.24); GSM8K-Platinum 944/1209, 78.1 ± 1.2 (trunc 0.03); 23 samples with several boxes. Not decontaminated
(rescore_decontam.py not run).

Same protocol, lencap random control ep2 (update 346, `sft-lencap/lencap-ctrl10240s0-lr6e-5-2ep/checkpoints/1384`): AIME
2026 12/480, 2.5 ± 1.7 (trunc 0.75); MATH-500 864/2000, 43.2 ± 1.8 (trunc 0.32); GSM8K-Platinum 955/1209, 79.0 ± 1.2
(trunc 0.05). Cap minus control (unpaired SEs; per-problem pairing not computed): AIME −1.5 ± 1.9, MATH-500 +1.8 ± 2.5,
GSM8K-P −0.9 ± 1.7. No accuracy difference at ep2 on any benchmark; the cap arm truncates less (MATH-500 0.24 vs 0.32,
AIME 0.54 vs 0.75, mean MATH-500 completion 8,191 vs 8,740 tokens). Not decontaminated.

Same protocol, lencap cap10240 ep1 (update 173, `sft-lencap/lencap-cap10240-lr6e-5-2ep/checkpoints/692`): AIME 2026 0/480,
0.0 ± 0.0 (trunc 0.54); MATH-500 491/2000, 24.6 ± 1.4 (trunc 0.25, pass@4 46.4); GSM8K-Platinum 716/1209, 59.2 ± 1.4
(trunc 0.08); 85 samples with several boxes. Epoch 1 to epoch 2 of the cap arm: MATH-500 +20.4, GSM8K-P +18.9 (the LR is
still high at ep1 of a 2-epoch cosine). Not decontaminated.

Same protocol, lencap random control ep1 (update 173, `sft-lencap/lencap-ctrl10240s0-lr6e-5-2ep/checkpoints/692`): AIME
2026 2/480, 0.4 ± 0.3 (trunc 0.68); MATH-500 514/2000, 25.7 ± 1.5 (trunc 0.35); GSM8K-Platinum 724/1209, 59.9 ± 1.4
(trunc 0.14). Cap minus control at ep1 (unpaired SEs): AIME −0.4 ± 0.3, MATH-500 −1.1 ± 2.1, GSM8K-P −0.7 ± 2.0. As at ep2,
no accuracy difference; the cap arm truncates less (MATH-500 0.25 vs 0.35, GSM8K-P 0.08 vs 0.14). All four lencap evals are
done (2026-11-30); the lencap supervisor exited normally. Not decontaminated; per-problem pairing not computed.

Hard-math dev set (`e4b-hardmath-dev-v1`, ead5488e10ee, n = 4), lencap random control ep2 (update 346,
`sft-lencap/lencap-ctrl10240s0-lr6e-5-2ep/checkpoints/1384/model_params`): MATH-L5-dev 304/1600, 19.0 ± 1.6 (trunc 0.45);
AIME-hist-dev 2/620, 0.3 ± 0.2 (trunc 0.74); 12 samples with several boxes. Cap minus control, paired over the same
problems: MATH-L5-dev +0.8 ± 1.2 (317 vs 304), AIME-hist-dev +0.3 ± 0.3 (4 vs 2). No accuracy difference on the dev set
either; the cap arm truncates less (L5 0.34 vs 0.45).

RL stage-0 rollout census (`census-sft`, protocol dd3e1064341171c5, 512 decontaminated RL-pool integer problems x 8,
t 1.0, top_p 1.0, 16,384 tokens), start checkpoint cosine 6e-5 ep3 (`sft-full/full-fp32w-lr6e-5/checkpoints/2424/
model_params`, update 606): 1152/4096 correct, 28.1 ± 1.5 (SE over problems); 1479/4096 truncated (0.36), mean length
12,041, median 14,029. Per-problem correct-of-8: 213 problems 0/8 (41.6%), 264 mixed 1-7/8 (51.6%), 35 at 8/8 (6.8%).
Correct and finished within 8,192 tokens: 686; within 12,288: 929. So about half the pool gives a non-zero group advantage
for GRPO/DAPO at n = 8, and a 16k rollout cap truncates a third of samples.

IT census (`census-it`, protocol 5cf5056ca15d, same 512 problems x 8, same sampling, native chat template with thinking,
stop ids 1 and 106), `google/gemma-4-E4B-it` @ ee0ef60: 3265/4096 correct, 79.7 ± 1.3; 5/4096 truncated (0.001), mean length
3,656, median 3,100, p95 8,236; 149 extraction failures; 3 unclosed thinking blocks. Per-problem correct-of-8: 23 at 0/8
(4.5%), 233 mixed (45.5%), 256 at 8/8 (50.0%). IT minus SFT start checkpoint, paired over the 512 problems: +51.6 ± 1.6
points. Bucket crosstab (SFT -> IT): 0/8 -> mixed 133, 0/8 -> 8/8 67, mixed -> 8/8 159, mixed -> mixed 95, 8/8 -> 8/8 30,
0/8 -> 0/8 13, mixed -> 0/8 10, 8/8 -> mixed 5. The IT model solves this pool far more often and 3x shorter, so as an RL start
it would have about the same share of mixed problems (45% vs 52%) but half the pool already saturated at 8/8. The two
censuses use different prompts (SFT prompt vs IT chat template), so the gap mixes model and prompt.
Unverified: the per-quartile breakdown (needs the problem-to-quartile map); decontamination of the pool against IT training
data is unknown.

## Current state (2026-11-26 ~19:00 UTC)

| Run | Progress | Note |
|---|---|---|
| `full-fp32w-const-lr3e-5` (6 epochs, constant LR) | 637 / 1212 | pinned to v5p-64; waits for one |
| `full-fp32w-lr6e-5` (3 epochs, cosine) | 560 / 606 | epoch-2 eval running/retrying |
| `full-fp32w-lr3e-5` (3 epochs, cosine) | 160 / 606 | pinned to v6e-32 |

Pending evals: `full-fp32w-lr6e-5-ep2`, then epochs as they finish, then the bf16 sweep/full checkpoints. us-east5 spot
capacity is very poor (slices often live under 40 minutes); evals and training restart many times. This machine must stay on
for the supervisor to work (it has been off overnight before).

## Uncommitted work in the tree (do not lose, do not commit blindly)

- **OMEGA-500 added to the eval** (protocol, `benchmarks.jsonl`, `build_benchmarks.py`, `generate.py`, `aggregate.py`,
  `run_eval.sh`), made ~2026-11-24 by another session, not yet committed. The running supervisor started before it, so it still
  uses the 3-benchmark protocol. **Risk:** if the supervisor restarts, it loads the 4-benchmark protocol from the tree while
  hosts clone `c2eeacf` (3 benchmarks), so results go to a new output prefix without OMEGA. Before any restart, either finish
  and commit it and move `state['commit']`, or set it aside. Confirm with the user which.
- **`<eos>` batch check** (`sft/worker/batch_checks.py`, its test, a hook in `run_sft.py`): the user said "Not yet" to
  committing it.
- Run-folder move into `runs/` (`supervisor.py` RUN_DIR, `controller/register.py`, the service file, `.gitignore`).

## Rules the user has set (follow them)

- Commit and push only when the user asks; say what is being committed.
- **No cross-region bucket transfers** (the bucket is `gs://rebecca_east5`, us-east5). Side jobs elsewhere copy small files
  over SSH and download models from Hugging Face instead.
- Do not take TPU slices reserved/assigned to other **ACTIVE** experiments in Jobman without the user naming the specific
  slice; nodes change names when recreated, so each one needs its own OK. (User 2026-11-28: the Vero distillation
  `qwen38-27b-vero-sft-traces-20261024` is PAUSED and its 20 slots were released to the E4B 60K SFT and the Codeforces SFT;
  registry backup `~/.local/state/jobman/control-board.yaml.bak-20261128-pause-vero`.)
- Only ACTIVE experiments own slots (user 2026-11-28): an assignment left by a COMPLETED, ABANDONED or PAUSED experiment is
  stale and the slot is free. Never answer "no TPU available" because of one; release them with
  `python3 harness/hx.py tpus --release-stale` and report availability as READY + idle, not ownership.
- Training reads and writes the bucket of the region it runs in (user 2026-11-28; us-east5 is `gs://rebecca_east5`); it
  moves region only by resuming from a checkpoint already in that region. Evals are exempt from the bucket requirement.
- Claim side-job slices through Jobman (`runs/.../analysis/claim_slot.py`) so the supervisor leaves them alone; release after.
- Figures follow the lab's figure guide (`zlab-princeton-internal/figure-guide`): Arial/Helvetica, text near caption size, no
  bold, black text/axes, round ticks, vector PDF cropped, detailed captions (`plots/paper_figs.py`, `plots/plot_benchmarks.py`).
- Report results with standard errors and say what is not verified.

## Useful commands

```bash
systemctl --user status gemma4-e4b-openr1-sftrl.service --no-pager | head -5
python3 -c "import json;s=json.load(open('runs/gemma4-e4b-openr1-sftrl-20261112/supervisor-status.json'));print(s['phase'],s['progress']);[print(k,r['status'],r.get('step')) for k,r in s['runs'].items() if r['status']!='DONE']"
tail -30 runs/gemma4-e4b-openr1-sftrl-20261112/supervisor.log
python3 runs/gemma4-e4b-openr1-sftrl-20261112/plots/plot_benchmarks.py     # refresh the benchmark figure
cd sft && python3 -I -m pytest -q tests                                     # recipe/eval tests
```
