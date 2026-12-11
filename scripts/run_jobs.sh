#!/usr/bin/env bash
# Run the commands of a job file (one shell command per line), at most PARALLEL at once,
# appending one line per job to STATUS:
#   HH:MM start :: <command>
#   HH:MM exit <code> wall <seconds>s :: <command>
# and a final "HH:MM all done (<failed> failed)".
#
# The exit code is captured on its own, right after the job: reading $? inside a string
# that also contains $(date ...) gives the status of `date`, which logged failed jobs as
# "exit 0" (the bug this script replaces). A job whose output says ``status=failed``
# (reprel.logging.runlog) is counted as failed even if its exit code is 0.
#
# Usage: scripts/run_jobs.sh JOBFILE STATUS [PARALLEL=1] [JOBLOG=/dev/null]
#   PARALLEL: a number, or a file holding one (read before every start, so the limit can be
#   changed while the queue runs; 0 holds new starts). JOBLOG receives every job's output.
set -u
jobs_file=$1
status=$2
parallel=${3:-1}
joblog=${4:-/dev/null}

limit() {
  if [ -f "$parallel" ]; then cat "$parallel"; else echo "$parallel"; fi
}

one() {
  local cmd=$1 t0 rc out
  t0=$(date +%s)
  echo "$(date +%H:%M) start :: $cmd" >> "$status"
  out=$(mktemp)
  bash -c "$cmd" > "$out" 2>&1
  rc=$?
  cat "$out" >> "$joblog"
  if [ "$rc" -eq 0 ] && grep -q "status=failed" "$out"; then
    rc=99
  fi
  rm -f -- "$out"
  echo "$(date +%H:%M) exit $rc wall $(( $(date +%s) - t0 ))s :: $cmd" >> "$status"
  return "$rc"
}

while IFS= read -r cmd; do
  [ -z "$cmd" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$(limit)" ]; do sleep 2; done
  one "$cmd" &
done < "$jobs_file"
wait
failed=$(grep -cE "^[0-9:]+ exit [1-9][0-9]* wall " "$status")
echo "$(date +%H:%M) all done ($failed failed)" >> "$status"
[ "$failed" -eq 0 ]
