# Design: math-free instruction warmup of Gemma 4 E4B base (draft, 2026-11-30)

Goal: one fixed warmup checkpoint, trained from `google/gemma-4-E4B` base, that every arm of the SFT-vs-RL allocation
study starts from. It teaches what both arms need before they can be compared (follow the shared prompt, reason,
answer in the shared format, stop) and nothing from the domains the study measures.

Status: stage 1 built (`warmup/`), not launched. Plan item `warmup-sft`. Revised once after a Codex critique
(see "Review").

User 2026-11-30: "does it make more sense if we do really large scale instruction tuning first as warmup? and then
use that as the model to allocate between sft and rl", and, on using E4B-it instead: "we want to answer the
fundamental question of sft vs rl allocation problem. therefore we can't use e4b-it". E4B-it already carries an
unknown amount of Google's own SFT and RL, math RL included, so a split measured from it is a split on top of that.

## Why a warmup, and why not E4B-it

- **Base scores can't be read as math ability.** Under the shared prompt, base E4B scores AIME 2026 0.2%, MATH-500
  10.5% and GSM8K-Platinum 19.0%. Only 16.8% of its answers are format-valid, and 48.9% run to the 16,384-token
  limit. These are averages over all answers: they don't say which answers failed because of the format, or how much
  math the base can do under another prompt (gate 4 measures that).
- **So the RL-only end of the split is missing.** `rl/RL-ARM-DESIGN.md` deferred R0 (RL from base) because of those
  scores, and `data/prompts/SHARED_FORMAT.md` names the risk: until the base learns `</answer><eos>`, rollouts run to
  the limit and score 0.
- **From raw base, both arms first spend compute learning the format.** Part of what the split would then measure is
  which arm learns the format faster. A shared warmup takes most of that out.
- **E4B-it is out, and so is anything derived from it.** No Gemma instruction-tuned model is used as a teacher, a
  rewriter, a classifier or a filter anywhere in the warmup.
- **A strong start changes the answer.** From E4B-it, the 26K SFT lowered MATH-L5-dev by 6.1 ± 1.4 points
  (84.8 → 78.8). The warmup's strength is itself a variable, so it is kept modest, and the result is reported as
  conditional on this warmup (see "After this item" for the sensitivity runs).

## What the warmup must and must not do

| Must | Must not |
|---|---|
| Follow `data/prompts/shared_system_prompt.txt` and the bare user question, rendered by `chat_template.jinja` exactly as SFT, RL and eval render them | Teach math, code or science problem solving. All three are SFT-vs-RL domains here (math: OpenR1; code: Codeforces; science: SCP-116K) |
| Write `{reasoning}</think>\n<answer>\n…\boxed{…}\n</answer><eos>`, with the box ending the answer, and stop | Teach long chain-of-thought habits. Responses are capped (see "Size"), so long reasoning stays something the arms buy |
| Be one fixed parameter artifact. Every arm, including RL-only, starts from it with fresh optimizer and scheduler state | Count against the split. The study's budget is the math post-training compute after the warmup; the warmup's tokens and chip-hours are reported next to it |

The format rules are `SHARED_FORMAT.md`'s. Every answer ends with exactly one `\boxed{}`, and for an open-ended request
the box holds the short conclusion. The warmup's targets follow that too, because it is the rule the arms are graded
by.

## What the warmup still biases, and toward which arm

A shared start controls the initial weights, not what each arm can gain from them. These choices can't be made
neutral, so each one is fixed in advance and reported.

| Choice | Likely favours | Why | What is reported or controlled |
|---|---|---|---|
| Teaching the box and `<eos>` | RL | A binary reward is reachable only once the model boxes and stops. SFT gets those tokens on every labelled example anyway | Format rates before and after (gate 3) |
| Teacher style (Qwen3.8-27B, not the R1 family) | RL, or neither: the style differs from the R1 math traces SFT trains on | A matching style would shorten SFT's style shift; Qwen3.8's doesn't match R1's, so SFT still pays for the shift. The same model wrote the Vero visual traces, so a later visual study would inherit a matching style | One fixed teacher, chosen by the user before the pilot (not by style or by pilot results); reasoning and answer lengths reported |
| The shared system prompt's reasoning instructions (explore, backtrack, cross-check) | Either arm | Loss on completions only, but the targets still show those behaviours | Reasoning and answer lengths reported separately |
| The 2,048-token response cap | RL on easy problems; SFT on hard ones | Short reasoning speeds up RL rollouts and helps easy problems, but may close reasoning too early on hard ones. Long-trace SFT trains directly against that habit | Gate 3 by difficulty stratum; RL-side sensitivity run |
| Ending the schedule decayed | Neither, if both arms start from the same parameters with fresh optimizer state | Inheriting Adam moments or a step count would favour whichever arm inherited them | Parameters only are handed on |

## Data

### Prompts

General single-turn requests: writing, rewriting, summarizing, advice, general knowledge, reading comprehension,
commonsense questions, classification and extraction. Sources to survey in stage 1, at pinned revisions, with their
licences checked: open instruction mixes with source tags, for example the Tulu 3 SFT mixture and SmolTalk, keeping
only their general subsets.

- **No selection by correctness.** Short-answer prompts may come with gold labels, but teacher answers are not kept
  or dropped by matching them. That would be supervision on verified successes before the split. Their share is
  capped at 20% and reported.
- Multi-turn rows keep a self-contained first request and its own first response, or are dropped (the shared format
  is single-turn). Safety and refusal rows are not needed.
- Verifiable instruction-following constraints (IFEval or IFBench style) are left out, in case instruction following
  joins the study as a domain (it is one in the domain-mix plan).

### Keeping it free of math, code and science

- **Rule.** Drop a row if the prompt, any passage in it, the reasoning, the answer text or the box asks for or carries
  out **STEM problem solving**: a calculation, derivation, proof, program, or a choice among answers to a STEM
  question. A general explanation that only mentions a STEM topic ("why is the sky blue") is **STEM content**, not
  problem solving. It is allowed, but counted and capped at 5%.
- **Filters, in order:**
  1. By source: drop subsets tagged math, code, science or tool use.
  2. By row: a keyword and LaTeX heuristic, plus an independent zero-shot classifier (an open model that is not the
     teacher), labelling the prompt and the full target.
  3. By response: drop any target with LaTeX math outside the final box, a code block, or a worked calculation.
- **Audit.**
  - Read the kept rows by source and task type, with a reviewer who is not the teacher.
  - Read a separate sample near the filter's boundary, and 100 dropped rows to check the filter isn't dropping
    whole kinds of general request.
  - Run a planted control: paraphrased math, code and science rows mixed into the input must be caught.
  - Pass: **0 of 300** random kept rows judged STEM problem solving (95% upper bound about 1%), or at most 2 of 900.
  - Report kept and dropped counts by source, task type and reason.

### Targets: route A (decided)

User 2026-11-30: "ok keep qwen3.8 generation, 40k". Route A: Qwen3.8-27B writes every target, and 40K rows are kept.
Route B is not used, and stage 1 no longer surveys it. The table below records the options as they were weighed.

| Route | How | For | Against |
|---|---|---|---|
| **A. Generate (recommended)** | An open, non-Gemma teacher (Qwen3.8-27B) answers each prompt under the shared system prompt, on idle us-east5 TPUs, the way `SHARED_FORMAT.md` already specifies teacher traces | Exact compliance, including the box on open-ended answers; length set by a token cap; the same rule the arms are graded by | Generation is most of the cost |
| B. Reuse existing traces | Existing DeepSeek-R1 traces on general prompts, rewritten into the shared format, plus a short pass by a small open model that writes the `\boxed{}` conclusion | Cheaper, to be priced in stage 1 | The answers were written without our system prompt, the box is added afterwards, and R1's general reasoning runs long |

Route A, step by step:

1. Render the shared system prompt and bare question in the teacher's own chat template, ending in the teacher's
   assistant turn plus the `<think>\n` prefill.
2. Stop at `</answer>` or the teacher's end-of-turn token. Restore `</answer>` only when the stop string fired; drop
   rows that stopped any other way, or that hit the cap.
3. Strip teacher-native tokens. The target is the text after the prefill, and the template appends Gemma's `<eos>`
   (id 1) as an id.
4. Keep the row only if the final Gemma sequence passes `shared_format.parse` **and** the box ends the answer
   (`parse` accepts a box anywhere inside `<answer>`), with exactly one real `<eos>`.

**Teacher, fixed before the pilot: Qwen3.8-27B**, the Vero distillation's teacher, at the same revision
(`Qwen/Qwen3.8-27B` @ `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`). User 2026-11-30, replacing the three candidates
planned earlier (DeepSeek-R1-0528-Qwen3-8B, Qwen3-30B-A3B, QwQ-32B): "these are too old. i want to use qwen3.8 that
we used for vero distillation". With one teacher, the pilot doesn't choose a teacher. It measures Qwen3.8's accepted
rows per chip-hour (accepted = passes the format checks and the domain filter), which sets gate 1's projection and
the stage-2 cost. Its direction of bias goes into the report.

How Qwen3.8 is run, fixed before the pilot (`warmup/README.md`):

- **Weights.** Copied on the TPU host from the Vero run's us-east5 bucket copy and checked against that run's
  per-file sha256, never downloaded from Hugging Face (each download of the 55.6 GB snapshot bills egress).
- **Engine.** The Vero run's v5p/v6e layout: vllm-torchtpu 0.29.0, one engine per host, tensor parallel over its 4 chips
  (64 concurrent sequences on v5p, 32 on v6e, as Vero ran them). A v6e pilot measures cost in v6e chip-hours.
- **Template.** Qwen3.8's own chat template, thinking on, `reasoning_effort="low"`. The template's default is xhigh,
  which would run long against the 2,048-token cap. The effort line the template adds to the system turn is
  teacher-side only: it never enters the Gemma prompt. The generation prompt ends in `<think>\n`, as in the Vero
  run, whose targets are `<think>\n` + completion.
- **Sampling.** The model card's thinking mode, as Vero used it: t 1.0, top_p 0.95, top_k 20.
- **Checks.** Route A's steps apply unchanged. Before generating, the host also checks the rendered prompt: the shared
  system prompt verbatim, one reasoning opening at the end, and the requested effort. It stops if any check fails.

### Decontamination

`eval/devset/overlap.py` (word 4/8-gram coverage plus answer match), run on prompts, passages and targets, in both
directions, against:

- the math test benchmarks (AIME 2026, MATH-500, GSM8K-Platinum, OMEGA-500), both hard-math dev panels, the RL
  split, the held-out problems, and the 26K and 60K SFT sets;
- the code and science evaluation sets those experiments use, including the Codeforces held-out problems;
- IFEval and IFBench.

`overlap.py` can miss translations, heavy rewrites, and a problem quoted inside a long passage. The domain filter is
the main guard; the overlap check audits it. The report says which matches were detectable and how each flag was
settled.

### Provenance recorded

Recorded with the checkpoint, so anyone can check what the arms inherited:

- dataset revisions and upstream lineage;
- teacher and classifier revisions;
- the system prompt, template and tokenizer hashes;
- the filtered data's hash and its shuffle seed;
- the exported checkpoint's hash.

### Where it's built

- All Hugging Face downloads, teacher generation and building run on us-east5 TPU VMs.
- They write to `gs://rebecca_east5/gemma4-e4b-openr1-sftrl/warmup/` and return one summary line.
- The controller makes no Hugging Face or Cloud Storage calls.
- Hand-read samples are printed on the VM, a few hundred KB in all; no data file is copied back.
- The stage-1 survey follows the `bigsft/` layout: `run_survey.sh` plus a Python survey, staged to worker 0 and
  started detached.

## Size: why not "really large"

- The warmup isn't meant to teach math, and past the point where the format is learned, more rows mostly make it
  more reliable. General reasoning in the targets may still carry some skill over to math. Gate 4 measures that
  rather than assuming it away, and every extra source is another chance for math to get past the filter.
- Generation, not training, sets the cost: about 40K training rows cost 75–170 chip-hours to generate but about 8 to
  train (see the cost table).
- **Plan:**
  - 40K rows, responses capped at 2,048 tokens; cap hits are dropped.
  - Data order is shuffled once at build time with a fixed seed, stratified by source, so every prefix matches the
    mix.
  - The schedule is warmup-stable-decay (next section), with decayed branches at 50% and 100% of the data.
  - Selection rule, fixed now: hand on the decayed 50% checkpoint if its gate-3 format-valid rate is within 2 points
    of the decayed 100% one; otherwise the 100% one.
  - If the 100% one is still clearly better than 50% and below the gate, generate more rows, continue the constant
    phase from the 100% full state, and branch a new decay.
- A bigger or long-reasoning second warmup could be added later as a factor of the study. It is not part of this
  item.

## Training recipe

Start from `sft/recipe-60k-packed.json` and change only the data and the schedule:

- Packed, 32 rows of 17,408 tokens per update, fp32 weights, the same Adam settings, us-east5 v5p-32.
- Warmup-stable-decay, as in `DESIGN-BIG-PACKED-SFT.md`:
  - constant 3e-5 after 3% warmup;
  - full train state saved at 50% and 100% of the data;
  - a decay branch from each, cosine 3e-5 → 3e-6 over 10% of the updates so far (`controller/cooldown.py`).
  - Comparing two decayed checkpoints avoids reading a mid-schedule checkpoint against a decayed one.
- Prompt tokens are masked, as in every SFT run here. The rendered prompt shell is 627 Gemma tokens with an empty
  question; 615 of them are the system prompt.
- Update counts come from the build's actual packed-row count, rounded to whole updates, and are written down before
  launch.

## Gates

All census runs use the RL census protocol (`controller/census/`): the RL-pool problems (512, R1-length quartiles,
decontaminated) × 8 samples, t 1.0, top_p 1.0, no top-k, stop on `<eos>` (id 1), 16k tokens. Results are reported by
quartile with intervals over problems, and at 8,192 and 12,288 tokens as well as 16k.

| Gate | Check | Pass |
|---|---|---|
| 1. Survey and pilot | Usable prompts after the filter and decontamination. Pilot on 500 prompts with Qwen3.8-27B | ≥ 60K usable prompts (the survey's `gate1_eligible`, a prompt-side count); projected rows ≥ 40K, each prompt getting one response: P·a_P + min(S·a_S, P·a_P / 4), with P and S the survey's `gate1_plain` and `gate1_short_only` and a_P, a_S the pilot's per-assigned acceptance of plain and short prompts (`acceptance_by_stratum`; the short cap applies to accepted rows, and stem_content rows count as none, so it is a lower bound); projected generation ≤ 150 chip-hours for a feasible 40K mix (min(40K, P·a_P) plain rows, the rest short), each stratum charged the larger of its attempt and token share of Qwen3.8's measured generation time; `pilot.py score` prints `gate1=pass/fail` |
| 2. Audit | Domain audit, overlap check, planted control | 0 of 300 (or ≤ 2 of 900) STEM problem solving; planted rows caught; no test, dev, RL or SFT-pool overlap left |
| 3. Format | Census of the warmup, and of **base** under the same census | Warmup ≥ 80% format-valid and ≤ 10% truncated overall, and no quartile below 70% format-valid |
| 4. Math change from base | **On the hard-math dev panel MATH-L5-dev (not a test set):** 4-shot (fixed exemplars from MATH train, not dev), greedy, 1,024 tokens. Final answer taken from the last `\boxed{}` or "The answer is", graded by `shared_format.grade_math` (gold first). Base vs warmup, paired over problems | Report the paired change with a 95% interval, including losses, by MATH level. Stop and re-audit the data if the whole interval lies above +3 points (about the smallest recipe effect this dev set has resolved, paired SE 1.2–1.4). Otherwise go on: a gain inside the interval is reported, not hidden |
| 5. RL signal | The same census, scored under the **rev 2 RL reward** (`<eos>` + valid parse + correct), not the census's correct-and-finished count. Rescore the 26K SFT start's census the same way for comparison | ≥ 10% of problems mixed (1–7 of 8 rewarded). Report the 0/8, mixed and 8/8 counts by quartile, and useful groups per chip-hour |

Gate 4 uses a few-shot, base-style prompt so the comparison doesn't depend on the chat format the warmup teaches. It
can't prove there was no leak: a flat average can hide offsetting gains and losses. The audit is the leak check; gate
4 is a measurement with a stop rule. Gate 5's 10% is a floor for whether RL is possible at all, not a throughput
target.

## Stages and cost

Cost basis:

- **Generation:** the RL censuses ran at 0.62–0.69 chip-hours per million generated tokens for E4B on a v5p-32,
  setup included (49M tokens in 2.1 h, and 15M in 35 min). For Qwen3.8-27B, the Vero run planned at about 1.6
  chip-hours per million tokens (3.5B tokens ≈ 175 v6e-32 hours). That run used images and 16K-token answers, and the
  rate was a planning figure, not a measurement. The pilot measures the rate for this job.
- **Training:** packed training costs about 74 chip-hours per billion token slots (the packed 60K epoch: ~313M slots
  in 23 chip-hours).

| Stage | What | Chip-hours | Gate |
|---|---|---|---|
| 1 | Survey (route-A prompt sources, domain labels, licences, overlap) and the Qwen3.8 pilot, 500 prompts on one engine (4 chips). The slice is held while the survey runs (about 1.5–4 h; only 2 hosts are used): a v5p-16 (8 chips) ~12–35, a v6e-16 (16 chips) ~25–70, a 32-chip slice twice that (up to ~145) | ~12–70 (~145 on a 32-chip slice) | 1 |
| 2 | Generate about 52K responses to keep 40K (route A), build, audit. At ~1.6 chip-hours per million tokens: 75 assumes ~900 tokens per attempt, 170 has every attempt near the cap. 40K kept needs about 77% acceptance | ~75–170 | 2 |
| 3 | Train, with two decay branches | ~8 | — |
| 4 | Census of base (~30: half its answers run to the limit) and of the two decayed checkpoints (8–32 each, depending on answer length), the 4-shot check (~3), and rescoring the 26K SFT census (~1, on a VM) | ~50–100 | 3, 4, 5 |
| **Total** | | **≈ 145–350** for route A (up to ~425 if stage 1 lands on a 32-chip slice) | |

The budget has about 1,420 of 3,000 chip-hours left. Gate 1 stops route A if the pilot projects more than 150
chip-hours of generation, or if the usable prompts can't yield 40K rows; the fallback is fewer rows (route B was
ruled out by the user).

## After this item (not part of it)

If gates 3–5 pass, the allocation study moves onto the warmup: warmup, then X% of the math budget on SFT, then the rest
on RL. Rules to fix before the first allocation run:

- **One problem pool and one rollout policy for every X.** That means one decontaminated RL pool, and one fixed rule
  for the cap and the group size. Otherwise the curve also measures different problems. If the pipelines are allowed
  to adapt them, say so and call it a comparison of pipelines.
- **Pre-registered points.** The X values (including 0 and 100), the selection budget and the seeds are written down
  before the first allocation run.
- **Budget accounting.**
  - SFT is charged for every pass, including cooldown.
  - RL is charged for every generated group, including rejected and resampled ones.
  - The R1 traces already exist; whether their generation is charged is stated.
  - The warmup's cost is shown next to the curve, not inside it.
- **Sensitivity runs:**
  - **SFT side:** warmup → 26K packed SFT and base → the same packed SFT, with one explicit schedule written for
    both, compared on the hard-math dev set. The existing 26K cooldown recipe can't be reused: it resumes an
    unpacked run's epoch-6 optimizer state.
  - **RL side:** a short RL run from raw base and from the warmup with the same settings, so the warmup's effect on
    the RL end is measured too. Where RL from raw base can't start, a minimal format-only warmup (same prompts,
    concise targets) takes its place.

The current SFT-from-base results stay as the no-warmup reference. `rl-arm` and the SFT items would be revised for the
new start in their own plan items.

## Open questions for the user

1. Targets: answered. Route A, Qwen3.8-27B generation, 40K rows (user 2026-11-30: "ok keep qwen3.8 generation, 40k").
2. Teacher: answered. Qwen3.8-27B, as in the Vero distillation (user 2026-11-30).
3. Leave out math, code and science (recommended), and verifiable instruction-following constraints too?
4. Responses capped at 2,048 tokens so the warmup doesn't teach long reasoning, or allow longer?
5. Start stage 1 now? It's the survey and the pilot, about 15–25 chip-hours.

## Not verified

- That a math-free warmup gets math prompts to ≥ 80% format-valid. The pilot shows only that the targets comply, not
  that the trained model carries the format over to math.
- Qwen3.8's text-only behaviour under our system prompt. The Vero run served it on v5p with this runtime and layout,
  but with images and the template's default effort. Its chat template wasn't read locally (it would mean a Hugging
  Face call from the controller), so the host checks the rendered prompt before generating. Not checked: whether the
  template accepts `reasoning_effort="low"` without an image, and how often low effort still runs to the cap.
- How much the stage-1 domain heuristics (`warmup/domain.py`) miss. They catch symbolic and spelled-out arithmetic,
  LaTeX, code and science vocabulary, but not every ordinary-language derivation or algorithm (a worked word problem
  in prose, a binary search described in words), and a single science word ("explain gravity") doesn't count as STEM
  content. So the pilot's acceptance, and its projected cost, may be a little high. The stage-2 classifier and the
  hand audit are the guard.
- Stage-1 launcher limits, accepted rather than engineered away: the Jobman claim ends only when the controller
  releases it (two observations, `warmup/README.md`), not by itself; cleanup stops the launcher's process group, so
  a descendant that started its own session would escape it (the README check counts leftover teacher processes
  before release); whether vLLM-torchtpu starts any such process is not verified.
- That the us-east5 bucket copy of Qwen3.8 is still in place. The Vero notes say to delete it when that run ends, and
  the run is PAUSED, not ended. If it is missing, the pilot host writes FAIL; it does not fall back to Hugging Face.
- The RL reward as built: `SHARED_FORMAT.md` and `rl/reward.py` still give 0.8 correct + 0.2 format, and rev 2's
  binary reward isn't built yet. Gate 5 uses rev 2's definition, which needs a per-rollout format bit in the census
  output (the census currently records only correct and finished per rollout).
- Dataset names, revisions and licences above are from memory, to be confirmed in stage 1.
- Code and science format checks (including the single Python block for code) are not part of the gates. Add them if
  the warmup is used for those experiments.

## Review

Codex critique, 2026-11-30 (read-only; output kept in the session scratchpad, `codex-warmup.out`). Every finding was
checked against the files cited, and all were adopted:

| Finding | Change |
|---|---|
| P1: the result holds only for this warmup; one SFT-side comparison isn't enough | Budget defined as post-warmup math compute; base census made part of gate 3; RL-side sensitivity run added |
| P1: gate 4 can't detect a leak, and it spent two test benchmarks on a gate | Moved to MATH-L5-dev; reworded as a measurement with a stop rule; the audit is the leak check; "can't teach math at any size" dropped |
| P1: gate 5 counted correct-and-finished, not rev 2's reward (checked: `controller/census/aggregate.py` counts `correct and finished`) | Gate 5 scores the rev 2 reward and rescores the 26K SFT census the same way |
| P1: freeze the downstream comparison; the cooldown recipe resumes an unpacked run's state | Rules added under "After this item"; the SFT-side check gets its own packed schedule |
| P2: the direction of each bias | New bias table; teacher picked by a fixed rule, not style |
| P2: a mid-cosine checkpoint isn't comparable; inherited optimizer state | WSD with decay branches; parameters only handed on; fixed selection rule; shuffle at build |
| P2: gate 3 too coarse | Per-quartile floor, intervals, and 8K/12K caps |
| P2: gate 4 extraction, grader and power | Fixed exemplars and extraction, shared grader, paired interval, explicit margin |
| P2: the audit needs an independent rubric; 1 of 300 doesn't show < 1% | STEM problem-solving rule, independent classifier, planted paraphrases, 0 of 300 |
| P2: gold-label selection is reward-selected supervision | Dropped; short-answer share capped at 20% |
| P2: overlap check narrower than claimed; provenance | Both directions, targets and SFT pool included, limits stated; provenance list |
| P2: teacher stops, `<eos>`, single-turn; `parse` accepts a box anywhere (checked: `shared_format.py`) | Route A steps written out; "box ends the answer" checked separately |
| Cost: pilot, generation range, prompt tokens (627 measured), census lengths | Pilot cut to 500 per teacher; ranges and assumptions stated; total now 135–275 |
