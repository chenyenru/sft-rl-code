#!/bin/sh
# bubblewrap that leaves a record when the sandbox itself fails (grade_code.py puts it in front of verify_code_targets.ISOLATION).
# bwrap writes the sandboxed command's exit code to --json-status-fd; when it exits without one, the command never ran
# (bwrap could not set up the sandbox), and one line goes to $JUDGE_SANDBOX_LOG, so grade_code.py records a grader error
# instead of the program's execution_error. Exit status, stdin and stdout pass through unchanged. A wrapper killed by the
# judge's timeout writes nothing (bwrap --die-with-parent ends the sandbox): that stays the program's timeout.
# Every sandbox also ends within 20 s whatever happens to its caller: setpriv ties timeout to this shell, timeout caps bwrap, and
# bwrap --die-with-parent ends the sandbox with timeout (the judge's own limit is 4 s per case, so this never decides a verdict).
log=${JUDGE_SANDBOX_LOG:?}
status=$log.status.$$
setpriv --pdeathsig KILL timeout -k 2 20 bwrap --json-status-fd 3 "$@" 3>"$status"
rc=$?
grep -q '"exit-code"' "$status" 2>/dev/null || echo "bwrap exited $rc without the command's exit code" >> "$log"
rm -f "$status"
exit $rc
