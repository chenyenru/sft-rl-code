"""GRPO math of the Gemma 4 base-start GSM8K run (tunix c4ec573d as configured by MaxText cc79eb8).

What that run optimized (pg_clipfrac was 0 and no old-policy log-probs were stored at every step):
  * advantages: tunix `compute_advantages` ("grpo"): (r - group mean) / (group std, ddof=1, + 1e-6)
  * old-policy log-probs absent -> tunix uses stop_gradient(current), so the ratio is exactly 1 and
    the epsilon clip never binds; the policy term is -A per token with gradient -A * dlogp
  * log-probs of policy and reference use logits / rollout temperature (0.9)
  * KL: beta 0.05 x tunix kl_loss_mode "kl" (GRPOConfig default; MaxText does not set it): logp - ref_logp
  * aggregation "sequence-mean-token-mean": each sequence's token mean, summed, divided by the
    number of sequences in the global batch (tunix WeightedMetric over all microbatches)
"""
import jax
import jax.numpy as jnp
import numpy as np


def advantages(rewards, num_generations):
  r = np.asarray(rewards, dtype=np.float64).reshape(-1, num_generations)
  a = (r - r.mean(axis=-1, keepdims=True)) / (r.std(axis=-1, ddof=1, keepdims=True) + 1e-6)
  return a.reshape(-1).astype(np.float32)


def token_logps(logits, targets, temperature):
  z = logits.astype(jnp.float32)
  if temperature not in (0.0, 1.0):
    z = z / temperature
  return jnp.take_along_axis(jax.nn.log_softmax(z, axis=-1), targets[..., None], axis=-1)[..., 0]


def loss_terms(logps, ref_logps, advantage, mask, epsilon=0.2, beta=0.05):
  """Per-row sums of the policy and KL terms divided by each row's completion length.

  Returns (row_policy, row_kl), each [rows]; the global loss is
  sum(row_policy + beta * row_kl) / total_sequences (sequence-mean-token-mean).
  """
  mask = mask.astype(jnp.float32)
  old = jax.lax.stop_gradient(logps)
  ratio = jnp.exp(jnp.clip(logps - old, -20.0, 20.0))
  adv = advantage[:, None]
  per_token = jnp.maximum(-adv * ratio, -adv * jnp.clip(ratio, 1 - epsilon, 1 + epsilon))
  kl = logps - ref_logps
  count = jnp.clip(mask.sum(axis=-1), min=1.0)
  return (per_token * mask).sum(axis=-1) / count, (kl * mask).sum(axis=-1) / count


def loss(logps, ref_logps, advantage, mask, total_sequences, epsilon=0.2, beta=0.05):
  policy, kl = loss_terms(logps, ref_logps, advantage, mask, epsilon, beta)
  return jnp.sum(policy + beta * kl) / total_sequences
