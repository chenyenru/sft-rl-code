"""Validate every layout file: PYTHONPATH=src python3 -m sftrl.hw.report [-v] [--legacy] [name ...]

Reads src/sftrl/hw/layouts/*.json, or today's tables with --legacy.

Prints one line per layout (worst finding first) and exits 1 if any layout has an error. -v prints every finding.
"""
import argparse
import sys

from . import legacy, store, validate

ORDER = {'error': 0, 'warn': 1, 'info': 2}


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument('tables', nargs='*', help='layout file names, or legacy table names with --legacy (default: all)')
  ap.add_argument('-v', '--verbose', action='store_true')
  ap.add_argument('--legacy', action='store_true', help="read today's tables instead of the JSON files")
  args = ap.parse_args(argv)
  known = list(legacy.TABLES) if args.legacy else store.names()
  unknown = [t for t in args.tables if t not in known]
  if unknown:
    ap.error(f'unknown name(s) {unknown}; choose from {known}')
  args.tables = args.tables or known
  errors = 0
  for table in args.tables:
    if args.legacy:
      layouts, model, recipe, _, _ = legacy.TABLES[table]()
    else:
      layouts, model, recipe = store.load(table)
    print(f'== {table} ({model.name}, {recipe})')
    for lay in layouts:
      found = sorted(validate.check(lay, model, recipe), key=lambda f: ORDER[f.level])
      worst = found[0].level if found else 'info'
      errors += worst == 'error'
      flagged = [f for f in found if args.verbose or f.level != 'info']
      ran = f'  ran: {len(lay.verified)}' if lay.verified else ''
      print(f'  {"OK" if worst == "info" else worst.upper():5s} {lay.accelerator:8s} {lay.name}{ran}')
      for f in flagged:
        print(f'          {f.level}: {f.code}: {f.message}')
  return 1 if errors else 0


if __name__ == '__main__':
  sys.exit(main())
