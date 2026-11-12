"""Build the SFT and RL data for the OpenR1-Math SFT-vs-RL comparison: one filtered problem pool, split between arms.

Usage: python -I build_data.py <selection.parquet> <prompts_dir> <out_dir> [--heldout 500] [--rl-fraction 0.5] [--seed 0]

The selection (data/prompts/math/selection.py) holds traces_per_problem traces per problem; every problem in it has at
least one correct, formatted trace. Problems are keyed by their text (the selection pools duplicate rows, so traces of
one problem can carry different uuids). Here:
0. Held-out set, first. --heldout problems are drawn from all unique problems of the selection, stratified by `source`
   (largest-remainder proportional allocation; within a source, the first problems in sha256("heldout:{seed}:{problem}")
   order). They are removed before anything else, so neither arm ever sees them.
1. Trace filters. A trace is dropped if it fails shared_format.parse, if its response (target + <eos>) is over
   MAX_RESPONSE tokens or the whole SFT sequence is over MAX_TOTAL (so MaxText never truncates a row and every row
   ends with </answer><eos>), or if the target starts with a newline (see `merge`).
2. Problem pool. A non-held-out problem stays if at least one of its traces survives.
3. Split, exact. The pool is put in a seeded random order (sorted by sha256("{seed}:{problem}")); the first
   floor(rl_fraction * n) problems go to RL, the next floor((1 - rl_fraction) * n) to SFT. At 0.5 both arms get
   exactly the same number of problems (an odd pool leaves one problem unused, counted in stats). A smaller
   rl_fraction gives a subset of the RL problems. The arms never share a problem.
Prompts come from data/prompts/shared_format.py, the same bytes in both arms. Writes:
  sft/train.jsonl     MaxText SFT rows, `messages` = [system, user, assistant]: every surviving trace of every SFT
                      problem, in the seeded random problem order (MaxText shuffling is off, so every run sees the same
                      order and a resumed run skips exactly the rows it consumed)
  rl/train.parquet    MaxText RL rows (hf_train_files), one per RL problem: problem_id, uuid, problem, answer, source
  heldout/problems.parquet  the held-out problems: problem_id, uuid, problem, answer, source (for evaluation)
  heldout/sft_eval.jsonl    held-out SFT rows (first trace that passes the trace filters, one per problem), for held-out loss
  sft/problems.txt, rl/problems.txt, heldout/problems.txt   problem_ids (sha256 of the problem text, 16 hex)
  stats.json          counts, token-length percentiles, sha256 of every input and output
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

MODEL, MODEL_REVISION = "google/gemma-4-E4B", "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"
MAX_RESPONSE = 16384   # the SFT target budget, and the RL arm's rollout budget
MAX_TOTAL = 17408      # MaxText max_target_length: prompt (max 2,790 tokens; p99 869) + response

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("selection", type=Path)
ap.add_argument("prompts", type=Path, help="data/prompts (shared_format.py)")
ap.add_argument("out", type=Path)
ap.add_argument("--heldout", type=int, default=500, help="held-out problems, stratified by source (default %(default)s)")
ap.add_argument("--rl-fraction", type=float, default=0.5, help="fraction of problems for the RL arm (default %(default)s)")
ap.add_argument("--seed", type=int, default=0, help="held-out and split seed (default %(default)s)")
a = ap.parse_args()
assert 0.0 <= a.rl_fraction <= 1.0, a.rl_fraction
sel, out = a.selection, a.out
for d in (out / "sft", out / "rl", out / "heldout"):
    d.mkdir(parents=True, exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
sys.path.insert(0, str(a.prompts))
import shared_format as fmt  # noqa: E402

tok = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=MODEL_REVISION))
rows = pq.read_table(sel, columns=["uuid", "problem", "answer", "target", "source"]).to_pylist()
prompt_txt = [fmt.render(r["problem"]) for r in rows]
full_txt = [fmt.render(r["problem"], r["target"]) for r in rows]
assert all(f == p + r["target"] + fmt.EOS for f, p, r in zip(full_txt, prompt_txt, rows))

# selection.py already filters with shared_format.parse; check again, as the RL reward applies it to rollouts.
invalid = [(r["uuid"], p.reason) for r in rows if not (p := fmt.parse(r["target"] + fmt.EOS)).valid]
assert not invalid, f"{len(invalid)} targets fail shared_format.parse (rerun selection.py), e.g. {invalid[:3]}"

enc = lambda xs: [e.ids for e in tok.encode_batch(xs, add_special_tokens=False)]
P, F = enc(prompt_txt), enc(full_txt)
C = enc([r["target"] + fmt.EOS for r in rows])  # MaxText re-tokenizes the completion on its own
# A target that starts with "\n" merges with the prompt's final "\n" into one "\n\n" token, so the full sequence no
# longer splits into prompt + separately tokenized completion (as MaxText computes it). Such rows are dropped.
merge = np.array([f[:len(p)] != p or f[len(p):] != c for p, f, c in zip(P, F, C)])
# The only special tokens allowed are the leading <bos> and the final <eos>. A literal "<bos>"/"<eos>" in the system
# prompt or a problem would tokenize to the real special token in the middle of the sequence.
bad = [i for i, f in enumerate(F) if f[0] != fmt.BOS_ID or f.count(fmt.BOS_ID) != 1 or f[-1] != fmt.EOS_ID or f.count(fmt.EOS_ID) != 1]
assert not bad, (f"{len(bad)} rows with a stray <bos>/<eos> token, e.g. row {bad[0]}; "
                 f"system prompt special tokens: {[t for t in enc([fmt.SYSTEM])[0] if t in (fmt.BOS_ID, fmt.EOS_ID)]}")

plen = np.array([len(p) for p in P]); rlen = np.array([len(c) for c in C]); tlen = plen + rlen
keep = (rlen <= MAX_RESPONSE) & (tlen <= MAX_TOTAL) & ~merge

# Held-out set, stratified by source over all unique problems (each has >= 1 correct trace), before filters and split.
problem_id = lambda text: hashlib.sha256(text.encode()).hexdigest()[:16]
source_of = {}
for r in rows:
    source_of.setdefault(r["problem"], r["source"])
by_source = {}
for q, src in source_of.items():
    by_source.setdefault(src, []).append(q)
n_all = len(source_of)
assert 0 <= a.heldout <= n_all, (a.heldout, n_all)
exact = {src: a.heldout * len(qs) / n_all for src, qs in by_source.items()}
quota = {src: int(x) for src, x in exact.items()}
for src in sorted(exact, key=lambda s: (-(exact[s] - quota[s]), s))[:a.heldout - sum(quota.values())]:
    quota[src] += 1
heldout = set()
for src, qs in by_source.items():
    heldout |= set(sorted(qs, key=lambda q: hashlib.sha256(f"heldout:{a.seed}:{q}".encode()).hexdigest())[:quota[src]])
assert len(heldout) == a.heldout

# Problem pool (non-held-out problems with a surviving trace) and split.
pool = list(dict.fromkeys(r["problem"] for r, k in zip(rows, keep) if k and r["problem"] not in heldout))   # selection order, unique
order = sorted(pool, key=lambda q: hashlib.sha256(f"{a.seed}:{q}".encode()).hexdigest())
n_rl, n_sft = int(a.rl_fraction * len(pool)), int((1 - a.rl_fraction) * len(pool))
if a.rl_fraction == 0.5:
    assert n_rl == n_sft, (n_rl, n_sft)
rl_set, sft_set = set(order[:n_rl]), set(order[n_rl:n_rl + n_sft])
unused = len(pool) - n_rl - n_sft
problems_in = n_all

rank = {q: i for i, q in enumerate(order)}   # seeded random order; traces of one problem stay together
sft_rows = sorted((r for r, k in zip(rows, keep) if k and r["problem"] in sft_set), key=lambda r: rank[r["problem"]])
rl_rows, seen = [], set()
for r, k in zip(rows, keep):   # one row per RL problem: its first surviving trace's metadata
    if k and r["problem"] in rl_set and r["problem"] not in seen:
        seen.add(r["problem"])
        rl_rows.append(dict(problem_id=problem_id(r["problem"]), uuid=r["uuid"], problem=r["problem"],
                            answer=r["answer"], source=r["source"]))
assert len(rl_rows) == len(rl_set) and not ({r["problem"] for r in sft_rows} & rl_set)

held_rows, held_eval, seen = [], [], set()
for r, k in zip(rows, keep):
    if r["problem"] in heldout and r["problem"] not in seen:
        seen.add(r["problem"])
        held_rows.append(dict(problem_id=problem_id(r["problem"]), uuid=r["uuid"], problem=r["problem"], answer=r["answer"],
                              source=r["source"]))
held_rows.sort(key=lambda r: r["problem_id"])
seen = set()
for r, k in zip(rows, keep):
    if k and r["problem"] in heldout and r["problem"] not in seen:
        seen.add(r["problem"])
        held_eval.append(r)
held_eval.sort(key=lambda r: problem_id(r["problem"]))
assert not heldout & (sft_set | rl_set)
with open(out / "sft" / "train.jsonl", "w") as f:
    for r in sft_rows:
        f.write(json.dumps({"messages": fmt.messages(r["problem"], r["target"])}, ensure_ascii=False) + "\n")
RL_SCHEMA = pa.schema([(c, pa.string()) for c in ("problem_id", "uuid", "problem", "answer", "source")])
pq.write_table(pa.Table.from_pylist(rl_rows, schema=RL_SCHEMA), out / "rl" / "train.parquet")  # columns even if empty
(out / "sft" / "problems.txt").write_text("".join(problem_id(q) + "\n" for q in order if q in sft_set))
(out / "rl" / "problems.txt").write_text("".join(r["problem_id"] + "\n" for r in rl_rows))
pq.write_table(pa.Table.from_pylist(held_rows, schema=RL_SCHEMA), out / "heldout" / "problems.parquet")
(out / "heldout" / "problems.txt").write_text("".join(r["problem_id"] + "\n" for r in held_rows))
with open(out / "heldout" / "sft_eval.jsonl", "w") as f:
    for r in held_eval:
        f.write(json.dumps({"messages": fmt.messages(r["problem"], r["target"])}, ensure_ascii=False) + "\n")

in_sft = keep & np.array([r["problem"] in sft_set for r in rows])
pct = lambda x: {f"p{q}": int(np.percentile(x, q)) for q in (50, 90, 95, 99)} | {"max": int(x.max()), "mean": round(float(x.mean()), 1)} if len(x) else {}
traces_per_sft_problem = np.bincount(np.unique([r["problem"] for r in sft_rows], return_inverse=True)[1]) if sft_rows else np.array([])
stats = dict(
    model=MODEL, model_revision=MODEL_REVISION, max_response=MAX_RESPONSE, max_total=MAX_TOTAL,
    heldout_requested=a.heldout, rl_fraction=a.rl_fraction, split_seed=a.seed,
    traces_in=len(rows), traces_kept=int(keep.sum()), dropped_boundary_merge=int(merge.sum()),
    dropped_response_over=int((~merge & (rlen > MAX_RESPONSE)).sum()),
    dropped_total_over=int((~merge & (rlen <= MAX_RESPONSE) & (tlen > MAX_TOTAL)).sum()),
    problems_in=problems_in,
    heldout=dict(problems=len(held_rows), sft_eval_rows=len(held_eval),
                 by_source={src: dict(all=len(by_source[src]), heldout=quota[src]) for src in sorted(by_source)}),
    problems_kept=len(pool), problems_dropped=problems_in - len(heldout) - len(pool),
    problems_unused_by_split=unused,
    sft=dict(problems=len(sft_set), rows=len(sft_rows),
             traces_per_problem={str(k): int(v) for k, v in zip(*np.unique(traces_per_sft_problem, return_counts=True))},
             tokens=dict(prompt=pct(plen[in_sft]), response=pct(rlen[in_sft]), total=pct(tlen[in_sft]),
                         prompt_total=int(plen[in_sft].sum()), response_total=int(rlen[in_sft].sum()))),
    rl=dict(problems=len(rl_rows)),
    sha256={"selection": sha(sel), "selection_manifest": sha(str(sel) + ".manifest.json"),
            "shared_system_prompt": sha(fmt.SYSTEM_PROMPT_PATH), "chat_template": sha(fmt.CHAT_TEMPLATE_PATH),
            "shared_format_py": sha(fmt.__file__), "build_data_py": sha(__file__),
            "sft_train_jsonl": sha(out / "sft" / "train.jsonl"), "sft_problems": sha(out / "sft" / "problems.txt"),
            "rl_train_parquet": sha(out / "rl" / "train.parquet"), "rl_problems": sha(out / "rl" / "problems.txt"),
            "heldout_problems_parquet": sha(out / "heldout" / "problems.parquet"),
            "heldout_sft_eval_jsonl": sha(out / "heldout" / "sft_eval.jsonl"), "heldout_problems": sha(out / "heldout" / "problems.txt")},
)
(out / "stats.json").write_text(json.dumps(stats, indent=1))
print(json.dumps({k: v for k, v in stats.items() if k != "sha256"}, indent=1))
