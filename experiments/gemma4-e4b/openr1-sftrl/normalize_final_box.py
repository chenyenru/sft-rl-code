"""Prepare a separate 60K release with the boxed result at the end of each answer."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

import pyarrow as pa
import pyarrow.parquet as pq

from build_balanced_sft import MODEL_REVISION, box_bounds, ends_with_box, fmt, fit_candidates, Tokenizer

TERMINAL_PUNCTUATION = re.compile(r'(?:\s|[.,;:!?$]|\\[)\]])*\Z')


def final_box(target):
    parsed = fmt.parse(target + fmt.EOS)
    if not parsed.valid:
        raise ValueError(parsed.reason)
    start, end = box_bounds(parsed.answer, parsed.result)
    if ends_with_box(parsed):
        return target
    reasoning = target.split(fmt.THINK_END, 1)[0]
    suffix = parsed.answer[end:]
    if TERMINAL_PUNCTUATION.fullmatch(suffix):
        suffix = suffix.translate(str.maketrans('', '', '.,;:!?'))
        answer = parsed.answer[:end] + suffix
        return f'{reasoning}{fmt.THINK_END}\n{fmt.ANSWER_OPEN}{answer}{fmt.ANSWER_CLOSE}'
    # Leave the value in its original sentence so units and prose remain attached.
    # Append the exact original box as the final result.
    prose = (parsed.answer[:start] + parsed.result + parsed.answer[end:]).strip()
    box = parsed.answer[start:end]
    return f'{reasoning}{fmt.THINK_END}\n{fmt.ANSWER_OPEN}\n{prose}\n\n{box}\n{fmt.ANSWER_CLOSE}'


def validate(source, target):
    original = fmt.parse(source + fmt.EOS)
    revised = fmt.parse(target + fmt.EOS)
    assert original.valid and revised.valid and original.result == revised.result
    assert source.split(fmt.THINK_END, 1)[0] == target.split(fmt.THINK_END, 1)[0]
    assert ends_with_box(revised)


def run(source, out, tokenizer_path):
    old = pq.ParquetFile(source / 'selection.parquet')
    summary = json.loads((source / 'summary.json').read_text())
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    with tokenizer_path.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == summary['tokenizer_sha256']
    out.mkdir()
    (out / 'sft').mkdir()
    shutil.copyfile(source / 'sft/problems.txt', out / 'sft/problems.txt')
    rows = changed = 0
    digest = hashlib.sha256()
    with (source / 'sft/train.jsonl').open('rb') as original, (out / 'sft/train.jsonl').open('wb') as train, \
         pq.ParquetWriter(out / 'selection.parquet', old.schema_arrow) as writer:
        for batch in old.iter_batches(batch_size=128):
            records = batch.to_pylist()
            rewrites = []
            originals = []
            for idx, row in enumerate(records):
                line = next(original)
                data = json.loads(line)
                assert data == {'messages': fmt.messages(row['problem'], row['target'])}
                revised = final_box(row['target'])
                validate(row['target'], revised)
                originals.append(line)
                if revised != row['target']:
                    rewrites.append((idx, '', row | {'target': revised}))
            verified = {i: row for i, _, row in fit_candidates(tokenizer, rewrites)}
            if len(verified) != len(rewrites):
                raise ValueError(f'Rewritten rows failed Gemma limits: {[rows+i+1 for i, _, _ in rewrites if i not in verified]}')
            for idx, line in enumerate(originals):
                if idx in verified:
                    records[idx] = row = verified[idx]
                    line = (json.dumps({'messages': fmt.messages(row['problem'], row['target'])}, ensure_ascii=False) + '\n').encode()
                digest.update(line)
                train.write(line)
            rows += len(records)
            changed += len(verified)
            writer.write_table(pa.Table.from_pylist(records, schema=old.schema_arrow))
        assert not original.read(1)
    ids = (out / 'sft/problems.txt').read_text().splitlines()
    assert rows == len(ids) == len(set(ids)) == summary['selected']['total'] == 60_000
    summary['final_box_normalization'] = {
        'updated_rows': changed, 'rows': rows, 'train_jsonl_sha256': digest.hexdigest(),
        'rule': 'Exactly one nonempty box followed only by whitespace or closing math delimiters',
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['final_box_normalization']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--tokenizer', type=Path, default=Path.home() / f'e4b-openr1/runtime/tokenizer-{MODEL_REVISION}/tokenizer.json')
    args = parser.parse_args()
    run(args.source, args.out, args.tokenizer)
