"""Token-length distribution of selected SFT traces, with the E4B tokenizer and the shared prompt.
Usage: python -I token_lengths.py <selection.parquet> <prompts_dir>
"""
import sys, json, statistics
import numpy as np, pyarrow.parquet as pq
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

sel, prompts = sys.argv[1], sys.argv[2]
tok = Tokenizer.from_file(hf_hub_download("google/gemma-4-E4B", "tokenizer.json"))
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
tpl = env.from_string(open(f"{prompts}/shared_chat_template.jinja").read())
system = open(f"{prompts}/shared_system_prompt.txt").read()

rows = pq.read_table(sel, columns=["problem", "target", "source"]).to_pylist()
prompts_txt = [tpl.render(messages=[{"role": "system", "content": system}, {"role": "user", "content": r["problem"]}],
                          bos_token="<bos>", add_generation_prompt=True) for r in rows]
P = np.array([len(e.ids) for e in tok.encode_batch(prompts_txt, add_special_tokens=False)])
T = np.array([len(e.ids) for e in tok.encode_batch([r["target"] for r in rows], add_special_tokens=False)]) + 1  # +1 = <eos>
S = P + T

pct = lambda a: {f"p{q}": int(np.percentile(a, q)) for q in (50, 90, 95, 99)} | {"max": int(a.max()), "mean": int(a.mean())}
print(json.dumps({"traces": len(rows), "prompt": pct(P), "target+eos": pct(T), "total": pct(S),
                  "total tokens (M)": round(S.sum() / 1e6, 1),
                  "over limit": {L: int((S > L).sum()) for L in (8192, 12288, 16384, 17408, 20480)}}, indent=1))
