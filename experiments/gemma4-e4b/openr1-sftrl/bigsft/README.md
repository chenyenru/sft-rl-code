# Bigger packed SFT: data work

Design: [../DESIGN-BIG-PACKED-SFT.md](../DESIGN-BIG-PACKED-SFT.md). This folder holds the stage-1 source survey.

## Stage 1: source survey

- `build_refs.py` (controller, local files only) writes `refs.json.gz`:
  - the test benchmarks and both hard-math dev panels (texts and answers);
  - the normalized-text keys of the 60K set, the RL split and the held-out problems;
  - the 60K set's chars per Gemma token.
- `survey_sources.py` (TPU VM) goes through OpenR1-Math-220k, SYNTHETIC-1 (its human-written sources, through
  `data/prompts/math/selection_synthetic1.py`) and OpenMathReasoning `cot`, all at pinned revisions. For each problem
  with a usable R1 trace, it records whether the problem is test- or dev-contaminated (`eval/devset/overlap.py`),
  already in the 60K set, RL or held-out, a duplicate of an earlier source, or new. Rewordings of 60K/RL problems are
  only caught in stage 2.
- `run_survey.sh` (TPU VM, worker 0) runs the survey and copies `survey.json`, `problems-*.parquet` and the logs to
  `gs://rebecca_east5/gemma4-e4b-openr1-sftrl/big-sft/survey/`. It leaves one line in `~/bigsft/SURVEY_DONE`, or
  `SURVEY_FAIL` on error.

Launch from the controller (in `experiments/gemma4-e4b/openr1-sftrl/`):

```bash
A=runs/gemma4-e4b-openr1-sftrl-20261112/analysis
python3 $A/claim_slot.py claim us-east5 bigsft-survey v6e-8,v5p-8      # claim through Jobman
python3 bigsft/build_refs.py /tmp/refs.json.gz
# stage to worker 0 (controller -> VM, a few MB), then start detached:
gcloud compute tpus tpu-vm ssh $TPU --zone=$ZONE --worker=0 --command='mkdir -p ~/bigsft'
gcloud compute tpus tpu-vm scp --zone=$ZONE --worker=0 --recurse bigsft/{run_survey.sh,survey_sources.py} \
  eval/devset/overlap.py /tmp/refs.json.gz $TPU:~/bigsft/
gcloud compute tpus tpu-vm scp --zone=$ZONE --worker=0 --recurse ../../../data/prompts $TPU:~/bigsft/
gcloud compute tpus tpu-vm ssh $TPU --zone=$ZONE --worker=0 --command='setsid nohup bash ~/bigsft/run_survey.sh >/dev/null 2>&1 < /dev/null &'
# check (one line back):
gcloud compute tpus tpu-vm ssh $TPU --zone=$ZONE --worker=0 --command='cd ~/bigsft; if [ -e SURVEY_DONE ]; then cat SURVEY_DONE; elif [ -e SURVEY_FAIL ]; then cat SURVEY_FAIL; else tail -1 survey.err; fi'
# release only once the check prints SURVEY_DONE or SURVEY_FAIL contents (not a progress line):
python3 $A/claim_slot.py release bigsft-survey
```
Start it with `setsid` as above: the TERM trap stops the job by killing its process group.
