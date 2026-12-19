#!/usr/bin/env python3
"""Synthetic image SFT data for the vision smokes (TRACK-V.md), in track D's parquet columns (data/schema.py) as far as
sft_data_q35v.py reads them. No bucket I/O: images are written under IMAGES_DIR at the paths their gs:// names map to.

  charts  ROWS rows, one bar chart each (varied sizes, so several protocol grids), a ChartQA-style question, the
          answer as the target (both modes)
  paper   ROWS rows, PAGES page images each (letter pages, ~1,000 tokens each after the protocol fit), the
          PaperScorer-Vision prompt, \\boxed{Accept} / \\boxed{Reject} as the target

  smoke_data_q35v.py KIND ROWS OUT_PARQUET IMAGES_DIR STAGE0_DIR [--pages 22]
"""
import argparse
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parity_q35v as P  # noqa: E402  (the drawing helpers)

REL = 'qwen35-08b-per-domain/smoke-v'


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('kind', choices=('charts', 'paper'))
  ap.add_argument('rows', type=int)
  ap.add_argument('out')
  ap.add_argument('images_dir')
  ap.add_argument('stage0_dir')
  ap.add_argument('--pages', type=int, default=22)
  a = ap.parse_args()
  sys.path.insert(0, a.stage0_dir)
  import prompts  # pylint: disable=import-outside-toplevel
  import pyarrow as pa  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from PIL import Image, ImageDraw  # pylint: disable=import-outside-toplevel
  rng = random.Random(0)
  out_dir = Path(a.images_dir) / REL / a.kind
  out_dir.mkdir(parents=True, exist_ok=True)
  rows = []
  pages = [P.page(k % 3) for k in range(3)]
  for i in range(a.rows):
    rid = f'{a.kind}-{i:04d}'
    if a.kind == 'charts':
      w, h = rng.choice([(900, 600), (640, 480), (1200, 700), (500, 500), (1600, 900), (400, 800)])
      im = Image.new('RGB', (w, h), 'white')
      d = ImageDraw.Draw(im)
      names = ['North', 'South', 'East', 'West', 'Central']
      vals = [rng.randint(5, 60) for _ in names]
      for k, (n, v) in enumerate(zip(names, vals)):
        x0 = int(w * (0.1 + 0.17 * k))
        d.rectangle((x0, int(h * 0.9 - v * h / 80), x0 + int(w * 0.1), int(h * 0.9)), fill=(40 * k, 120, 200 - 30 * k))
        d.text((x0, int(h * 0.92)), n, fill='black', font=P.font(max(10, h // 40)))
        d.text((x0, int(h * 0.9 - v * h / 80) - h // 30), str(v), fill='black', font=P.font(max(10, h // 40)))
      files = [out_dir / f'{rid}.png']
      im.save(files[0])
      ans = names[vals.index(max(vals))]
      item = {'content': prompts.image_question_content('img', 'Which region has the largest value?')}
      final = f'The {ans} bar is the tallest at {max(vals)}.\n\n\\boxed{{{ans}}}'
    else:
      files = []
      for k in range(a.pages):
        f = out_dir / f'{rid}-{k:02d}.png'
        pages[k % 3].save(f)
        files.append(f)
      body = 'Supervision or Reward? A Per-Domain Study\n\nAbstract: ' + P.LOREM + ''.join('\n<image>' for _ in files)
      item = {'system': 'You are an expert academic reviewer tasked with evaluating research papers.',
              'content': prompts.ps_vision_content(body, [str(k) for k in range(len(files))])}
      final = '\\boxed{Accept}' if i % 2 == 0 else '\\boxed{Reject}'
    rows.append(dict(
        id=rid, order=i, images=[f'gs://rebecca_east5/{REL}/{a.kind}/{f.name}' for f in files],
        prompt_think=prompts.render(item, True), prompt_nothink=prompts.render(item, False),
        sft_target_think='\n</think>\n\n' + final + '<|im_end|>', sft_target_nothink=final + '<|im_end|>',
        sft_target_nothink_trace=final + '<|im_end|>'))   # no trace in synthetic rows: equal to final (schema v2 rule)
  pq.write_table(pa.Table.from_pylist(rows), a.out)
  print(f'SMOKE_DATA kind={a.kind} rows={len(rows)} images={sum(len(r["images"]) for r in rows)}', flush=True)


if __name__ == '__main__':
  main()
