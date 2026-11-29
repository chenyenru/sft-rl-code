#!/usr/bin/env bash
# Link the harness units into systemd --user and start the watcher timer. Re-run after editing the unit files.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/.config/systemd/user
mkdir -p -m 700 ~/.config/sftrl-harness && chmod 700 ~/.config/sftrl-harness   # will hold the CLI token
for u in sftrl-harness-watch.service sftrl-harness-watch.timer sftrl-harness-orchestrator.service; do
  ln -sf "$here/systemd/$u" ~/.config/systemd/user/$u
done
systemctl --user daemon-reload
systemctl --user enable --now sftrl-harness-watch.timer
systemctl --user list-timers sftrl-harness-watch.timer --no-pager
