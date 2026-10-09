"""Gemma GRPO rollout durability and any-turn answer accuracy.

Rollouts: worker 0 buffers every scored rollout, tags it with the optimizer step
it trained, and every UPLOAD_EVERY optimizer steps writes one JSONL object to the
run's own output bucket, which must be in the TPU's region. One object write per
window, no listings. A failed upload stays buffered and is retried at the next
window; training never waits on or fails because of an upload.

Accuracy: a completion earns the answer-accuracy reward if any of its
<answer>...</answer> blocks, in any turn, is correct. Each block is scored by the
unchanged built-in scorer and the best score is kept. Format rewards are untouched.
"""
import atexit
import json
import re
import threading
import time

UPLOAD_EVERY = 5
BUCKET_REGION = {'rebecca_east5': 'us-east5', 'rebecca_europe_west4': 'europe-west4', 'rebecca_central1': 'us-central1'}


def encode(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)


def answer_blocks(completion, start, end):
    return re.findall(re.escape(start) + '(.+?)' + re.escape(end), completion, flags=re.MULTILINE | re.DOTALL)


def any_turn(check_numbers):
    def check_any_turn(prompts, completions, answer, tmvp_config, **kargs):
        start, end = tmvp_config.solution_start_token, tmvp_config.solution_end_token
        n = len(completions)
        owner, candidates = [], []
        for i, completion in enumerate(completions):
            blocks = answer_blocks(completion, start, end)
            # No block: score the completion itself, exactly as before.
            for text in ([start + b + end for b in blocks] or [completion]):
                owner.append(i)
                candidates.append(text)
        expand = lambda v: [v[i] for i in owner] if isinstance(v, (list, tuple)) and len(v) == n else v
        scores = check_numbers(expand(prompts), candidates, expand(answer), tmvp_config,
                               **{k: expand(v) for k, v in kargs.items()})
        best = [None] * n
        for i, score in zip(owner, scores, strict=True):
            best[i] = score if best[i] is None else max(best[i], score)
        return best
    check_any_turn.__name__ = check_numbers.__name__
    check_any_turn.any_turn = True
    return check_any_turn


def install_any_turn_accuracy(utils_rl):
    if not getattr(utils_rl.check_numbers, 'any_turn', False):
        utils_rl.check_numbers = any_turn(utils_rl.check_numbers)


def output_directory(argv):
    values = [a.split('=', 1)[1] for a in argv if a.startswith('base_output_directory=')]
    if len(values) != 1:
        raise RuntimeError('Expected exactly one base_output_directory argument')
    return values[0].rstrip('/')


class RolloutUploader:
    def __init__(self, output_uri, run_id, zone, total_steps, client=None, every=UPLOAD_EVERY):
        if not output_uri.startswith('gs://'):
            raise RuntimeError('Rollout destination must be GCS: ' + output_uri)
        self.bucket_name, _, self.prefix = output_uri[5:].partition('/')
        region = zone.rsplit('-', 1)[0]
        if BUCKET_REGION.get(self.bucket_name) != region:
            raise RuntimeError('Refusing cross-region rollout upload: %s from %s' % (self.bucket_name, zone))
        self.run_id, self.total_steps, self.every = run_id, total_steps, every
        self.client = client
        self.untagged, self.ready = [], []
        self.lock = threading.Lock()

    def add(self, rows):
        with self.lock:
            self.untagged.extend(rows)

    def after_update(self, step):
        with self.lock:
            for row in self.untagged:
                row['optimizer_step'] = step
            self.ready.extend(self.untagged)
            self.untagged = []
        # The first step is uploaded at once so a new protocol can be checked early.
        first = not getattr(self, '_flushed_first', False)
        if first or step % self.every == 0 or step >= self.total_steps:
            self._flushed_first = True
            self.flush()

    def object_name(self, rows):
        steps = [r['optimizer_step'] for r in rows]
        return '%s/rollouts/%s/steps-%04d-%04d.jsonl' % (self.prefix, self.run_id[:12], min(steps), max(steps))

    def flush(self):
        with self.lock:
            rows, self.ready = self.ready, []
        if not rows:
            return None
        name = self.object_name(rows)
        try:
            if self.client is None:
                from google.cloud import storage
                self.client = storage.Client(project='vision-mix')
            body = ''.join(json.dumps(r, default=encode) + '\n' for r in rows)
            # if_generation_match=0: never overwrite, so a retry can't clobber an earlier window.
            self.client.bucket(self.bucket_name).blob(name).upload_from_string(
                body, content_type='application/x-ndjson', if_generation_match=0, timeout=120)
            print('GRPO_ROLLOUTS_UPLOADED ' + json.dumps(dict(uri='gs://%s/%s' % (self.bucket_name, name), rows=len(rows))), flush=True)
            return name
        except Exception as exc:
            with self.lock:
                self.ready = rows + self.ready
            print('GRPO_ROLLOUTS_UPLOAD_DEFERRED ' + json.dumps(dict(object=name, rows=len(rows), error=str(exc)[:500])), flush=True)
            return None


def rows_for(prompts, completions, answers, values, step_hint=None):
    now = time.time()
    return [dict(prompt=p, completion=c, answer=a, reward=v, scored_at=now, learner_step=step_hint)
            for p, c, a, v in zip(prompts, completions, answers, values, strict=True)]


def install_uploader(output_uri, run_id, zone, total_steps):
    try:
        uploader = RolloutUploader(output_uri, run_id, zone, total_steps)
    except RuntimeError as exc:
        # Uploads are diagnostics: a bad destination disables them, never training.
        print('GRPO_ROLLOUTS_UPLOAD_DISABLED ' + json.dumps(dict(error=str(exc))), flush=True)
        return None
    atexit.register(uploader.flush)
    return uploader
