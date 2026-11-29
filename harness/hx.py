#!/usr/bin/env python3
"""Entry point for the sft-rl research harness: `python3 harness/hx.py --help`."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hxlib.cli import main  # pylint: disable=wrong-import-position

if __name__ == '__main__':
  sys.exit(main())
