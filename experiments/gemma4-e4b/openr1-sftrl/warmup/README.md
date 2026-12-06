# Math-free warmup: data work

Design: [../DESIGN-WARMUP.md](../DESIGN-WARMUP.md). Plan items: `warmup-stage1` (this stage), `warmup-sft` (stages 2–4).

## Stage 1: source survey and teacher pilot (gate 1)

One teacher, Qwen3.8-27B, the model of the Vero distillation (user 2026-11-30: "these are too old. i want to use
qwen3.8 that we used for vero distillation"). It replaces the three planned teachers. Two hosts of a us-east5 v5p
(zone a) or v6e (zone b) slice are used: worker 0 runs the survey and worker 1 the pilot (user 2026-11-30: "try v6e
slices too instead of waiting for v5p"). On a 32-chip slice the other workers stay idle (the survey, not generation,
sets how long the slice is held), so a v5p-16 or v6e-16 does the same job. Everything that
touches Hugging Face runs on the TPU VM; the controller only stages files and reads one line back per host.

| Worker | Job | Output (`gs://rebecca_east5/gemma4-e4b-openr1-sftrl/warmup/stage1/<RUN>/`) |
|---|---|---|
| 0 | `survey_sources.py`: route-A prompt pools (Tulu 3 SFT mixture, SmolTalk) through the domain filters (`domain.py`), the math overlap check and the 2,048-token prompt cut; then uploads 500 pilot prompts (short replies at most 20%, stem_content at most 5%) or a shortfall note. Route B is not surveyed (the user chose route A, 2026-11-30) | `pilot-prompts.jsonl`, `survey.json`, `kept-prompts.parquet`, `samples.txt` |
| 1 | `pilot.py`, Qwen3.8-27B | `pilot-qwen38/` |

The teacher (`teacher_qwen38.json`): `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, 31
files, 55.6 GB, copied on the host from the Vero run's us-east5 bucket copy (`models/Qwen3.8-27B-1d4bf0f2ff60/` in
`rebecca_east5`), in us-east5 never from Hugging Face (europe-west4 downloads it from Hugging Face at that revision, below), and checked against the Vero manifest's per-file sha256. If the copy is
missing or differs, the host writes FAIL; it does not fall back to Hugging Face.

The pilot answers 500 prompts with one vLLM engine over the host's 4 chips (tensor parallel 4), in the runtime and
layout the Vero run used on v5p and v6e (vllm-torchtpu 0.29.0; hbm 0.85, prefix caching; 64 sequences on v5p, 32 on
v6e with one retry at 16 on RESOURCE_EXHAUSTED, Vero's v6e setting). A v6e pilot measures cost in v6e chip-hours: the
PILOT line and report name the type, and stage 2's estimate holds for that type. Prompt: the shared
system prompt and the bare request in Qwen3.8's own chat template, thinking on, `reasoning_effort="low"` (the template
default is xhigh; low keeps answers inside the 2,048-token cap, and the template's effort line is teacher-side only),
plus the `<think>\n` prefill. Before generating, the engine checks the rendered prompt (the shared system prompt
verbatim, one reasoning opening at the end, the requested effort) and saves it as `template-sample-0.txt`. Sampling:
the model card's thinking mode as Vero used it, t 1.0 / top_p 0.95 / top_k 20 / min_p 0; 2,048 tokens; stop at
`</answer>` or Qwen3.8's end tokens. `pilot.py score` applies the acceptance rules listed in its docstring and reports
accepted rows per chip-hour (4 chips per engine) and the projected generation cost of 40K rows, which is gate 1's test
(at most 150 chip-hours).

Launch from the controller (in `experiments/gemma4-e4b/openr1-sftrl/`):

```bash
A=runs/gemma4-e4b-openr1-sftrl-20261112/analysis
S=/tmp/warmup-stage1; mkdir -p $S
RUN=$(date -u +%Y%m%dT%H%M%SZ)   # names this attempt: its claim, its outputs here and on the hosts
python3 bigsft/build_refs.py $S/refs.json.gz   # local work first, so the claim isn't held while it runs
# v5p-16 or v6e-16 first (only workers 0-1 are used; a v5p-32/v6e-32 holds twice the chips for the same work).
# v6e is in us-east5-b, v5p in us-east5-a: take the zone from the claim. Each worker gets the type as its 3rd argument
# (max_num_seqs 64 on v5p, 32 on v6e as in the Vero run); gate 1's chip-hours are that type's.
python3 $A/claim_slot.py claim us-east5 warmup-$RUN v5p-16,v6e-16,v5p-32,v6e-32   # prints the claim (one claim
                                                             # file per RUN, so a second claim can't overwrite a token)
read TPU ZONE ACC < <(python3 -c "import json,sys;c=json.load(open(sys.argv[1]));print(c['tpu'],c['zone'],c['accelerator'])" \
  $A/claim-warmup-$RUN.json)
# every staging step is bounded; if any fails or times out, release the claim (the two releases below) and stop
timeout -k 30 600 gcloud compute tpus tpu-vm ssh $TPU --zone=$ZONE --worker=all --command='mkdir -p ~/warmup/prompts'
timeout -k 30 600 gcloud compute tpus tpu-vm scp --zone=$ZONE --worker=all warmup/{run_stage1.sh,survey_sources.py,pilot.py,domain.py} \
  warmup/teacher_qwen38.json eval/devset/overlap.py $S/refs.json.gz $TPU:~/warmup/
timeout -k 30 600 gcloud compute tpus tpu-vm scp --zone=$ZONE --worker=all \
  ../../../data/prompts/{shared_format.py,shared_system_prompt.txt,chat_template.jinja} $TPU:~/warmup/prompts/
start() { timeout -k 30 300 gcloud compute tpus tpu-vm ssh $TPU --zone=$ZONE --worker=$1 \
  --command="setsid nohup bash ~/warmup/run_stage1.sh $2 >/dev/null 2>&1 < /dev/null &"; }
start 0 "survey $RUN"
start 1 "pilot $RUN $ACC"
# a re-pilot on new teacher-side settings reuses an earlier survey (new RUN for its outputs, worker 1 only):
#   timeout -k 30 300 gcloud compute tpus tpu-vm ssh $TPU --zone=$ZONE --worker=1 --command="WARMUP_PROMPTS_RUN=${OLD_RUN:?} \
#     setsid nohup bash ~/warmup/run_stage1.sh pilot $RUN $ACC >/dev/null 2>&1 < /dev/null &"
#   then run the check below for worker 1 only (for w in 1)
# check (one line back per worker; only this attempt's markers count):
for w in 0 1; do timeout -k 30 300 gcloud compute tpus tpu-vm ssh $TPU --zone=$ZONE --worker=$w --command="cd ~/warmup; \
  if [ -e DONE-$RUN ]; then cat DONE-$RUN; elif [ -e FAIL-$RUN ]; then cat FAIL-$RUN; \
  else echo \"running: \$(tail -c 160 *-$RUN.err 2>/dev/null | tail -1)\"; fi; \
  echo \" leftover: \$(pgrep -u \$(id -un) -fc '[p]ilot.py|[s]urvey_sources.py|[v]llm|[E]ngineCore' || true)\""; done
# release only once both workers print this RUN's DONE or FAIL contents and "leftover: 0" (a worker whose start failed prints
# "running" with no .err line: start it again, or release and say so). Jobman frees a claim only after two absence
# observations at least 30 s apart (and 10 min after the claim), so release twice; the second must print LOST:
python3 $A/claim_slot.py release warmup-$RUN
sleep 40
python3 $A/claim_slot.py release warmup-$RUN     # "state": "LOST"; if it isn't, run it again
# If this controller session is interrupted, the claim stays open until someone runs the two releases above: the
# hosts' own deadlines stop the work (4.5 h at most), not the claim.
```

### europe-west4 v6e (user 2026-11-30: "try europe-west4 v6e slices too")

A europe-west4 v6e-16 or v6e-32 (zone a) runs the same two workers with `WARMUP_REGION=europe-west4` in each start
command. Nothing crosses between the regions' buckets. Outputs go to `rebecca_europe_west4` under the same path, and
the teacher is downloaded from Hugging Face on the host at the pinned revision (read only, only the manifest's 31 files,
then the same sha256 check). The us-east5 survey's prompts can't be read there, so a Europe attempt runs its own survey
on worker 0 (no `WARMUP_PROMPTS_RUN`, or one naming a Europe RUN). The controller stages the code, the shared prompt
files and the trimmed `refs.json.gz` (1.3 MB, below) over SSH. Each host checks that its metadata zone is in `WARMUP_REGION`
before touching a bucket, and writes FAIL otherwise. Claim with `claim_slot.py claim europe-west4 warmup-$RUN
v6e-16,v6e-32`, and start each worker with
`--command="WARMUP_REGION=europe-west4 setsid nohup bash ~/warmup/run_stage1.sh ..."` (a fresh run: worker 0
`survey $RUN`, worker 1 `pilot $RUN $ACC`; a re-pilot on an earlier Europe survey: worker 1 only, with both
`WARMUP_REGION=europe-west4 WARMUP_PROMPTS_RUN=<Europe RUN>` inside the command). The teacher download passes no
Hugging Face token. The claim is filed under the sweep's Jobman experiment, whose registry entry lists only us-east5,
For the claim's lifetime, `claim_slot.py` adds the slot to that experiment's `assigned_resource_ids` in the Jobman
registry, as it does in us-east5, and the release removes it again. Both steps are best-effort, and the entry's region
list is not changed. Meanwhile the board flags the assignment as incompatible.

Europe gets a trimmed refs file, without `rl_rows` and `heldout_rows` (the survey reads only the hashed keys of those
sets). It keeps the public benchmark problems and answers (`tests`, `dev`) for the overlap matcher, plus the hashed
`s60k`, `s26k`, `rl` and `heldout` keys. Stage it in place of `refs.json.gz`, under the same name:

```bash
python3 -I -c "import gzip,json,sys;r=json.load(gzip.open(sys.argv[1],'rt'));[r.pop(k) for k in ('rl_rows','heldout_rows')];json.dump(r,gzip.open(sys.argv[2],'wt'))" \
  $S/refs.json.gz $S/eu/refs.json.gz   # mkdir -p $S/eu first; scp $S/eu/refs.json.gz instead of $S/refs.json.gz
```

If the survey can't reach 500 pilot prompts it uploads `pilot-prompts.shortfall` instead, and the pilot host stops
with FAIL at once. The survey's DONE line starts `SURVEY status=complete` or `status=partial` (a route-A file failed,
or the pilot cohort is short). Reading gate 1: the SURVEY line's `gate1_eligible` ≥ 60K, and `gate1=pass` on the PILOT line. `pilot.py score`
computes that from the survey's `pilot-pool.json` (clean pool: P plain, S short-only prompts) and the pilot's
per-stratum acceptance a_P, a_S (`gate1()`): projected rows P·a_P + min(S·a_S, P·a_P / 4) ≥ 40K (short replies at most
20% of accepted rows; stem_content rows not counted; an unsampled stratum counts as rate 0), and generation cost of a
feasible 40K mix (min(40K, P·a_P) plain, the rest short) ≤ 150 chip-hours, each stratum charged the larger of its
attempt share and its token share of generation time. Both are point estimates from 500 prompts.

Deadlines (from each host's start): pilot prompts within 2.5 h (a re-pilot fetches them up front, 5 tries, before the teacher, so the earlier survey, in the same region, must already show a DONE line with `pilot=500/500`), 75 min for the engine, 20 min to score, 3 h for the
survey, and one absolute limit per host covering setup through cleanup (survey 3.5 h, pilot 4.5 h; failure cleanup
can add up to ~7 min: 90 s for processes to stop, then deleting the snapshot). The pilot host
reports DONE only if the engine finished and the prompt file holds exactly 500 unique prompts, each answered once, by
the right engine, with the same text. `DONE-<RUN>` and `FAIL-<RUN>` are written after every child has exited and the
teacher snapshot is deleted (its revision is in `pilot-qwen38/teacher.json`; the snapshot path is per attempt), so the
slice can be released as soon as both hosts show one. Start with `setsid` as above: on failure or expiry the scripts
stop every child, by pid and by process group.

## Stage 2: distillation of the 40K rows

User 2026-12-01: "Proceed to stage 2". The re-pilot (RUN `20261201T092247Z`, v6e-32) accepted 136/500 and projected
168 generation chip-hours for 40K rows; gate 1's cost test (150) failed. Then "use the several idle slices", "Yes, add
them" (v6e-64, v5p-64), and "make it support multiple slices".

`stage2.py` uses the pilot's teacher, engine, prompt, sampling and acceptance rules. Each host runs it through
`WARMUP_PROMPTS_RUN=<survey> WARMUP_LAUNCH=<HHMMSS> run_stage1.sh distill RUN ACC`, with ACC any v5p-8..512 or
v6e-16..256, one engine per host. Its prompts are the stage-1 survey's `kept-prompts.parquet`, less the 500 pilot
prompts and the stem_content rows. The rows go into 500-prompt chunks, which interleave the plain and short strata.
The run stops at 32,000 plain and 8,000 short accepted rows: short replies are at most 20%, the design's mix cap, and
stem_content rows aren't generated.

Any number of hosts, on any number of slices, share one chunk ledger, and can join or leave at any time. The bucket
prefix `gs://rebecca_east5/gemma4-e4b-openr1-sftrl/warmup/stage2/<RUN>/` holds:
- `plan.json`, created once. It fixes the chunk list, the generation and acceptance settings, and the sha256 of the
  code, the shared prompt files and both tokenizers. A host with any other settings,
  code or prompt files is refused, and needs a new RUN.
- `leases/<c>-<n>.json`, created create-only by the host that takes chunk c. A lease is live for 45 minutes from its
  creation by the bucket's clock. A preempted host's chunk is taken over (lease n+1) once its lease expires.
- per chunk and attempt, `raw/<c>-<attempt>.jsonl.gz` and `accepted/<c>-<attempt>.jsonl`.
- `counts/<c>.json`, created create-only as the done marker after the payloads. It carries the plan's digest and names
  its accepted file, and stage 3 reads only the files the records name.
- `logs/<host>-<launch>/`.

A host takes the next chunk that isn't done or under a live lease. It skips a stratum once the done rows plus what
the live leases will probably add (that stratum's acceptance so far) reach the target. While the rest is covered by
chunks in flight, it waits and re-checks every 30 s (`work/waiting` exists), taking over any chunk whose lease
expires. It exits once the run holds both targets (its DONE line says `run_complete=yes`), or when no chunk is left
to take and none is in flight (the pool is used up; `run_complete=no`). Overshoot is at most the chunks in flight
when the last one was needed, and stage 3 trims it in chunk order.

The first RUN, `20261201T111057Z`, used fixed chunk ownership (worker W of N). Its three slices were preempted, or
stopped, before any chunk finished, so the ledger runner starts a new RUN and imports nothing.

### The fleet loop (`stage2_fleet.py`, on the controller)

The fleet loop holds the slices. It claims free us-east5 slices
(`--types`, largest first, unowned only, through `claim_slot.py`). It does that while the run is short and the slices'
chip-hours are under `--claim-until`, which defaults to 60% of `--budget` (250), so the held slices can finish.
Chip-hours are hosts × 4 chips × time held, counted from each claim. Each slice is staged and all its hosts are
started.

Every 10 minutes the loop reads one line per host and acts on it:
- A gone or PREEMPTED slice is released.
- A new slice is checked idle (no process holding a TPU device), then staged and started.
- Hosts that never started are started again by worker number; the host lock turns a second start of a live worker
  into a no-op, and a finished host is never started again.
- A slice whose hosts have all finished, with nothing left running, is released. A host marked running with no
  process left counts as finished 15 minutes after the start.
- A slice is released only on evidence that its workers are gone: every host answers and is finished, or the TPU is
  gone. If hosts stop answering for 60 minutes, the slice is flagged (`ALERT` in the log) and kept for the operator.
- Once the chip-hours, plus what the live slices would add before the next tick, reach `--budget`, the fleet stops for
  good. Nothing is started again, running hosts get TERM every tick, and each slice is released once its hosts finish.

A release stays pending, and is retried every tick, until Jobman reports LOST or CLOSED. Claim names come from a
persisted counter and are never reused. The state file belongs to one `--run` and `--launch`.

The loop claims nothing while any host waits on chunks in flight, since more hosts wouldn't help then. It also stops
claiming once a host reports the pool used up. With no slice live, as when every slice was preempted, it may claim up
to 85% of the budget so the run can resume. It exits 0 when the run is complete and every slice is released, 3 if
the run stopped short, and 4 when only flagged slices are left, or when a claim was in flight at a crash and has no
receipt; the 4 cases need the operator. It makes no Cloud Storage calls.

```bash
A=runs/gemma4-e4b-openr1-sftrl-20261112/analysis
RUN=$(date -u +%Y%m%dT%H%M%SZ); TRY=$(date -u +%H%M%S)
nohup python3 warmup/stage2_fleet.py --run $RUN --survey 20261201T050305Z --launch $TRY \
  [--spent <chip-h used before>] \
  --state $A/stage2-fleet-$RUN.json >> $A/stage2-fleet-$RUN.log 2>&1 &
```

Per host, the engine is set up once: the teacher copy and check, then about 7 minutes of engine start. At the re-pilot's
rates, a 500-prompt chunk takes about 5 minutes on a v6e host.

Tests (no network, no TPU): `uv run -q --no-project --python 3.12 --with pytest --with "tokenizers>=0.22" --with
jinja2 --with pyarrow python -m pytest -q warmup/test_warmup.py`. The system python3's tokenizers can't load the
Gemma 4 tokenizer, so the token-check tests skip there.
