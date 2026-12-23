#!/bin/bash
# Run one heavy job at a time on this machine, across all agents, first come, first served.
# Usage: bash docs/agents/heavy.sh python code/lora_lab.py
LOCK=/tmp/ama-heavy.lock
QUEUE=/tmp/ama-heavy.queue

# Take a ticket named <time>.<pid>. The oldest ticket with a live process goes next.
mkdir -p "$QUEUE"
ticket="$QUEUE/$(perl -MTime::HiRes=time -e 'printf "%.6f", time').$$"
touch "$ticket"
trap 'rm -f "$ticket"' EXIT

my_turn() {
  for t in "$QUEUE"/*; do
    [ "$t" = "$ticket" ] && return 0
    kill -0 "${t##*.}" 2>/dev/null && return 1
    rm -f "$t"                # the job that took this ticket is dead
  done
}

until my_turn && mkdir "$LOCK" 2>/dev/null; do
  pid=$(cat "$LOCK/pid" 2>/dev/null)
  if my_turn && [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
    rm -rf "$LOCK"            # the job that held the lock is dead
  else
    echo "waiting for another heavy job (pid ${pid:-starting})" >&2
    sleep 10
  fi
done
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT
rm -f "$ticket"
"$@"
