#!/usr/bin/env bash
# Bob regression suite: the 32 benchmark tasks against Sculta, 20 handmade
# degenerate scenes (bench/cases), then a block of seeded fuzz cases
# (bench/fuzz.py). Exits nonzero on any failure.
# Known-failing minimized repros in bench/regress/ are reported (XFAIL/XPASS)
# but do not affect the exit status unless STRICT_REGRESS=1.
#
#   bench/tests.sh                 # tasks + seeds 0:300
#   FUZZ_SEEDS=1000:1600 bench/tests.sh
#   SKIP_BUILD=1 bench/tests.sh
set -u -o pipefail
cd "$(dirname "$0")/.."
export SCULTA="${SCULTA:-/home/user/ext/sculta/target/release/sculta}"
export BOB="${BOB:-$PWD/bazel-bin/bob}"
export FUZZ_TIMEOUT="${FUZZ_TIMEOUT:-5}"
SEEDS="${FUZZ_SEEDS:-0:300}"
JOBS="${FUZZ_JOBS:-2}"
status=0

if [ -z "${SKIP_BUILD:-}" ]; then
    bazel build //:bob 2>&1 | tail -1 || exit 1
fi

echo "== tasks (bench/tasks vs Sculta)"
out=$(REPS=1 python3 bench/compare.py)
echo "$out" | grep -E '^(FAIL|.*BOB FAILED)' || true
summary=$(echo "$out" | grep -E '^[0-9]+/[0-9]+ match' || true)
echo "$summary"
if [ -z "$summary" ]; then
    echo "no summary line from bench/compare.py"
    status=1
else
    read -r got total <<<"$(echo "$summary" | sed -E 's#^([0-9]+)/([0-9]+).*#\1 \2#')"
    if [ "${got:-}" != "${total:-x}" ]; then status=1; fi
fi

echo "== handmade degenerate cases (bench/cases)"
if ! python3 bench/fuzz.py check --expect pass bench/cases/*.pipe; then status=1; fi

echo "== MCP server (tools/mcp)"
if ! python3 tools/mcp/test_mcp.py | grep -v '^ok '; then status=1; fi

echo "== fuzz seeds $SEEDS"
if ! python3 bench/fuzz.py run --seeds "$SEEDS" --jobs "$JOBS"; then status=1; fi

if ls bench/regress/*.pipe >/dev/null 2>&1; then
    echo "== known-bug repros (bench/regress, expected to fail)"
    python3 bench/fuzz.py check bench/regress/*.pipe | sed 's/^FAIL /XFAIL /'
    if [ "${PIPESTATUS[0]}" != 0 ] && [ -n "${STRICT_REGRESS:-}" ]; then status=1; fi
fi

echo "== result: $([ $status = 0 ] && echo PASS || echo FAIL)"
exit $status
