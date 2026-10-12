"""Budget instrumentation hooks for MaxText SFT (tunix PeftTrainer underneath).

Observation only. Token counts are taken from the host-side batch passed to
``_prepare_inputs`` (before sharding), using MaxText's own definitions:
  real tokens   = inputs_segmentation != 0
  output tokens = targets_segmentation != 0  (loss-bearing; == SFTTrainingHooks.get_total_weights)
  input tokens  = real - output              (prompt / chat-template positions)
  padded tokens = inputs.size                (no packing: every row is max_target_length)
They are attributed to the optimizer step when the jitted train step consumes the
batch. Step boundaries come from the trainer's ``_train_steps`` counter, so the
checkpoint save that follows a step is charged to that step. JAX dispatch is
asynchronous, so the 'train' phase is dispatch time plus whatever blocking the step
does; per-step wall time and the checkpoint phase are exact.
"""

from __future__ import annotations

import functools

import numpy as np

from budget_metrics import StepBudget, safe, train_flops


def _get(example, key):
    if isinstance(example, dict):
        return example.get(key)
    return getattr(example, key, None)


def _nonzero(x) -> int:
    """Count non-zero entries without moving the array to the host.

    MaxText hands the trainer global, multi-host sharded jax.Arrays (DataLoader.load_next_batch
    device_puts the batch), so np.asarray would fail; count_nonzero yields a replicated scalar.
    """
    if isinstance(x, np.ndarray):
        return int(np.count_nonzero(x))
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    with jax.transfer_guard("allow"):
        return int(jnp.count_nonzero(x))


def batch_tokens(example) -> dict | None:
    inputs = _get(example, "inputs")
    if inputs is None:
        inputs = _get(example, "input_tokens")
    if inputs is None:
        return None
    padded = int(np.prod(inputs.shape))
    seg = _get(example, "inputs_segmentation")
    tseg = _get(example, "targets_segmentation")
    real = _nonzero(seg) if seg is not None else padded
    if tseg is not None:
        output = _nonzero(tseg)
    else:
        mask = _get(example, "completion_mask")
        output = _nonzero(mask) if mask is not None else real
    return {"real": real, "output": output, "input": real - output, "padded": padded,
            "sequences": int(inputs.shape[0])}


def install(trainer_cls, budget: StepBudget, *, checkpoint_manager_cls=None, microbatches_per_update: int = 1):
    """microbatches_per_update > 1 when the trainer counts microbatches as steps and accumulation happens
    inside the optimizer (optax.MultiSteps): a budget record closes every that many trainer steps."""
    n = budget.n_active
    pending = {}
    seen = {"step": None}

    def close_steps(self):
        step = int(self._train_steps)
        if seen["step"] is None:
            seen["step"] = step
        elif step > seen["step"] and step % microbatches_per_update == 0:
            seen["step"] = step
            budget.end_step(step // microbatches_per_update)

    prepare = trainer_cls._prepare_inputs

    @functools.wraps(prepare)
    def prepare_counted(self, example, *args, **kwargs):
        try:
            counts = batch_tokens(example)
        except Exception as error:  # observation must never stop training
            print(f"BUDGET_METRICS_COUNT_ERROR {type(error).__name__}: {error}", flush=True)
            counts = None
        if counts:
            pending["batch"] = counts
        return prepare(self, example, *args, **kwargs)

    trainer_cls._prepare_inputs = prepare_counted

    def record_batch(counts):
        budget.add_tokens(input=counts["input"], output=counts["output"],
                          train_real=counts["real"], train_padded=counts["padded"])
        budget.add_flops(train_useful=train_flops(n, counts["real"]),
                         train_padded=train_flops(n, counts["padded"]))
        budget.count(sequences=counts["sequences"], microbatches=1)

    jit_steps = trainer_cls.jit_train_and_eval_step

    @functools.wraps(jit_steps)
    def jit_measured(self, *args, **kwargs):
        train_step, eval_step = jit_steps(self, *args, **kwargs)

        @functools.wraps(train_step)
        def step_measured(*a, **k):
            safe(close_steps, self)  # previous optimizer step (incl. its checkpoint save) ends here
            counts = pending.pop("batch", None)
            with budget.phase("train"):
                result = train_step(*a, **k)
            if counts:
                safe(record_batch, counts)
            return result

        for attr in ("func",):  # keep attributes peft_trainer inspects (cache size)
            if hasattr(train_step, attr):
                setattr(step_measured, attr, getattr(train_step, attr))
        return step_measured, eval_step

    trainer_cls.jit_train_and_eval_step = jit_measured

    train = trainer_cls.train

    @functools.wraps(train)
    def train_measured(self, *args, **kwargs):
        try:
            return train(self, *args, **kwargs)
        finally:
            safe(close_steps, self)

    trainer_cls.train = train_measured

    if checkpoint_manager_cls is None:
        from tunix.sft import checkpoint_manager  # noqa: PLC0415
        checkpoint_manager_cls = checkpoint_manager.CheckpointManager
    save = checkpoint_manager_cls.save

    @functools.wraps(save)
    def save_measured(self, *args, **kwargs):
        with budget.phase("checkpoint"):
            return save(self, *args, **kwargs)

    checkpoint_manager_cls.save = save_measured
    return budget
