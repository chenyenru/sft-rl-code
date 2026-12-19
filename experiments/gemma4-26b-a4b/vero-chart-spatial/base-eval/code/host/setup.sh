#!/usr/bin/env bash
# Host setup of the 26B base code suite: the shared text-suite setup (science/host/setup.sh, staged in this suite's bundle) with
# SUITE=code, which reads code/host-config.json: the shared eval venv and model, a grading venv for grade_code.py, and the
# sandbox (bubblewrap installed when missing, its helpers and the fixtures DB checked, grade_code.py --selftest must pass, or
# SETUP_FAILED and no ready marker). Env: SRC HOST_BASE RUNTIME_KEY.
set -Eeuo pipefail
exec env SUITE=code bash "${SRC:?}/science/host/setup.sh"
