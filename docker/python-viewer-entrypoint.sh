#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${DISPLAY:-}" ]]; then
  display_id="${DISPLAY##*:}"
  display_id="${display_id%%.*}"

  if [[ "${DISPLAY}" != localhost:* && -S "/tmp/.X11-unix/X${display_id}" ]]; then
    export DISPLAY=":${display_id}.0"
  fi
fi

exec "$@"
