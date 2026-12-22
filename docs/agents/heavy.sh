#!/bin/bash
# Run one heavy job at a time on this machine, across all agents.
# Usage: bash docs/agents/heavy.sh python code/lora_lab.py
LOCK=/tmp/ama-heavy.lock
until mkdir "$LOCK" 2>/dev/null; do
  pid=$(cat "$LOCK/pid" 2>/dev/null)
  if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
    rm -rf "$LOCK"            # the job that held the lock is dead
  else
    echo "waiting for another heavy job (pid ${pid:-starting})" >&2
    sleep 10
  fi
done
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT
"$@"
