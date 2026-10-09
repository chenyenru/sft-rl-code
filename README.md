# sft-rl-code

SFT and RL experiments on Cloud TPU, built on forks of MaxText and tunix.

## Layout

```
third_party/maxtext/   chenyenru/maxtext, branch sft-rl/main (upstream AI-Hypercomputer/maxtext)
third_party/tunix/     chenyenru/tunix,   branch sft-rl/main (upstream google/tunix)
patches/               fixes for pinned dependencies that are not forked (tpu-inference)
experiments/<model>/<experiment>/
                       recipe (config.yaml), data preparation, README with protocol and results
```

Each fork has two branches:

- **`sft-rl/pinned`** is exactly the upstream commit the experiments were validated on:

  | Fork | Pinned commit | Date |
  |---|---|---|
  | MaxText | `cc79eb8b` | 2026-09-01 |
  | tunix | `c4ec573d` | 2026-08-05 |

- **`sft-rl/main`** is our changes, one commit per fix, on top of `sft-rl/pinned`.

Library fixes go into the forks as commits. Experiment-specific code and recipes live here.

## Setup

```bash
git clone git@github.com:chenyenru/sft-rl-code.git
cd sft-rl-code
git submodule update --init third_party/maxtext third_party/tunix
```

## Pinned runtime

These are the versions the Gemma 4 26B-A4B GRPO runs used:

| Component | Version |
|---|---|
| Python | 3.12.14 |
| jax | 0.11.0 |
| flax | 0.12.8 |
| vLLM | `0ba2aa35a81dcc3246b26291368b53fa2389c7d7` |
| tpu-inference | `0.0.0.post2` sdist, sha256 `20bda8fa…`, patched with `patches/tpu_inference.py` |
| wandb | 0.28.0 |

## Experiments

| Experiment | Status |
|---|---|
| [`gemma4-26b-a4b/deepscaler-dapo`](experiments/gemma4-26b-a4b/deepscaler-dapo/) | Recipe agreed; implementation in progress |
