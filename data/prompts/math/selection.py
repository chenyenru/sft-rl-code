import argparse, hashlib, json, random, sys
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
import collections
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shared_format as fmt  # noqa: E402  the format check the SFT build and the RL reward also apply

HUGGINGFACE_ID = "open-r1/OpenR1-Math-220k"
REVISION = "e4e141ec"

# Selected traces = # problems x traces_per_problem (fewer for problems with fewer passing traces).
# build_data.py then splits the problems between the SFT and RL arms.
CONFIG = dict(
    split="default",
    question_types=["math-word-problem"], # drops MCQ, proof and other
    correct_by="math_verify",
    traces_per_problem=1,  # passing traces sampled per problem (seeded); --traces-per-problem
    seed=0,
)
LIGHT_COLUMNS = ["problem", "answer", "question_type", "source", "uuid",
                 "is_reasoning_complete", "correctness_math_verify"]


class DataSelector:
    def __init__(self, new_data_path, config=CONFIG):
        self.new_data_path = new_data_path
        self.config = config
        self.fs = HfFileSystem()
        root = f"datasets/{HUGGINGFACE_ID}@{REVISION}/all"
        self.shards = sorted(self.fs.glob(f"{root}/{config['split']}-*.parquet"))
        self._counts = None

    def _read(self, columns):
        for shard in self.shards:
            yield from pq.read_table(self.fs.open(shard, "rb"), columns=columns).to_pylist()

    """
    A trace passes if it is complete and Math-Verify marks it correct (labels only; text not needed).
    """
    def _labelOk(self, row, i):
        comp = row["is_reasoning_complete"] or []
        mv = row["correctness_math_verify"] or []
        return i < len(comp) and comp[i] and i < len(mv) and mv[i]

    """
    The locked format rules: starts with "<think>\n", then the target built from it must pass shared_format.parse
    (exactly one </think>, non-empty reasoning, exactly one closed \\boxed{} after </think>). Returns (reason, target)
    with target None when the trace fails.
    """
    def _formatOk(self, generation):
        if not generation.startswith("<think>\n"):
            return "no leading <think>", None
        n = generation.count("</think>")
        if n != 1:
            return ("no </think>" if n == 0 else "several </think>"), None
        reasoning, after = generation[len("<think>\n"):].split("</think>")
        if not reasoning.strip():
            return "empty reasoning", None
        target = f"{reasoning}</think>\n<answer>\n{after.strip()}\n</answer>"
        parsed = fmt.parse(target + fmt.EOS)
        if not parsed.valid:
            return parsed.reason.replace(" in the answer", " after </think>"), None
        return "ok", target


    """
    Problems are distinct problem texts in the chosen split and question types; traces from duplicate rows
    are pooled.
    """
    def _problems(self, columns):
        problems = {}
        for row in self._read(columns):
            if row["question_type"] in self.config["question_types"]:
                problems.setdefault(row["problem"], []).append(row)
        return problems

    """
    Returns (dict):
    {
        "total problems": int,                  # distinct problems in the split and question types
        "total traces": int,
        "problems with correct traces": int, 
        "problems with correct, formatted traces": int,  # same, also passing the format rules (the final pool)
    }
    """
    def stats(self):
        if self._counts is None:
            self.convertTraceToFormat()
        return dict(self._counts)

    """
    Preview the selected data.
    """
    def preview(self, n=5, seed=0, chars=300):
        t = pq.read_table(self.new_data_path).to_pylist()
        for r in random.Random(seed).sample(t, min(n, len(t))):
            print(f"[{r['source']}] uuid={r['uuid']}  answer={r['answer']}")
            print("Q:", r["problem"][:chars].replace("\n", " "))
            print("A:", r["target"].split("<answer>")[-1][:chars].replace("\n", " "), "\n")

    """
    Converts traces to the shared format and writes the selection.
    The target format is:
    "{reasoning}</think>\\n<answer>\\n{text after </think>}\\n</answer>".
    
    Note that <eos> (id 1) is appended as a token at tokenization
    The prompt is rendered from `problem` by data/prompts/shared_format.py (chat_template.jinja).
    """
    def convertTraceToFormat(self):
        problems = self._problems(LIGHT_COLUMNS + ["generations"])
        counts = {"total problems": len(problems), "total traces": 0,
                  "problems with correct traces": 0, "problems with correct, formatted traces": 0,
                  "correct traces by format result": {}, "dropped problems by reason": {}}
        out = []
        trace_reasons, problem_reasons = collections.Counter(), collections.Counter()
        source_all, source_kept = collections.Counter(), collections.Counter()
        for problem in sorted(problems):
            source_all[problems[problem][0]["source"]] += 1
            passing, reasons = [], []
            for row in problems[problem]:
                gens = row["generations"] or []
                counts["total traces"] += len(gens)
                for i, g in enumerate(gens):
                    if not self._labelOk(row, i):
                        continue
                    any_correct = True
                    reason, target = self._formatOk(g)
                    reasons.append(reason)
                    if target:
                        passing.append((row, i, target))
            
            trace_reasons.update(reasons)
            counts["problems with correct traces"] += bool(reasons)
            if not passing:
                if reasons:
                    # doesn't pass format rool, but is correct
                    problem_reasons[" + ".join(sorted(set(reasons)))] += 1
                continue
            counts["problems with correct, formatted traces"] += 1
            source_kept[problems[problem][0]["source"]] += 1
            key = hashlib.sha256(f"{self.config['seed']}:{problem}".encode()).hexdigest()
            for row, i, target in random.Random(key).sample(
                    passing, min(self.config["traces_per_problem"], len(passing))):
                out.append(dict(uuid=row["uuid"], problem=problem, answer=row["answer"], source=row["source"],
                                trace_index=i, target=target))

        
        counts["correct traces by format result"] = dict(trace_reasons.most_common())
        counts["dropped problems by reason"] = dict(problem_reasons.most_common())
        counts["source distribution (all)"] = dict(source_all.most_common())
        counts["source distribution (kept)"] = dict(source_kept.most_common())

        self._counts = counts
        pq.write_table(pa.Table.from_pylist(out), self.new_data_path)
        manifest = dict(dataset=HUGGINGFACE_ID, revision=REVISION, shards=[s.split("/")[-1] for s in self.shards],
                        config=self.config, counts=counts, rows=len(out))
        json.dump(manifest, open(self.new_data_path + ".manifest.json", "w"), indent=1)
        return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Select OpenR1-Math traces in the shared format.")
    ap.add_argument("out", help="output parquet (a .manifest.json is written next to it)")
    ap.add_argument("--traces-per-problem", type=int, default=CONFIG["traces_per_problem"],
                    help="correct, formatted traces sampled per problem (default %(default)s)")
    ap.add_argument("--seed", type=int, default=CONFIG["seed"])
    a = ap.parse_args()
    config = dict(CONFIG, traces_per_problem=a.traces_per_problem, seed=a.seed)
    print(json.dumps(DataSelector(a.out, config).stats(), indent=1))