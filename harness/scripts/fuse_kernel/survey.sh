#!/bin/bash
# survey.sh: steps 1-5 of the fuse-kernel procedure over what serve_trace.sh captured, per concurrency, in one go.
#
#   survey.sh --runs DIR --census JSONL --tree CHECKOUT --out DIR [--catalogue JSON] [--top 15]
#   (without --catalogue it drafts one with `fuse_kernel catalogue`: kinds only, no floors)
#
# --runs: a serve_trace.sh output (server.log, cmd.txt, c<C>_plain.json, prof/c<C>/*.trace.json.gz). Per concurrency:
#   pace (is the trace a picture of serving), served --tree (who answered, by which file), segments and gaps priced
#   against the served step: median ITL of the plain pass on SGLang (an ITL is a step there), TPOT x the acceptance
#   length on vLLM; the rows a call sees are the requests x the verify's tokens a request (the recipe's
#   --speculative-num-draft-tokens, else 1). Writes OUT/c<C>/{pace,served,segments,gaps}.txt and OUT/summary.md,
#   the top sites of every concurrency side by side. Run from the checkout's root (or with --tree), on the CPU.
set -uo pipefail
RUNS=; CENSUS=; TREE=; OUT=; CATALOGUE=; TOP=15
while [ $# -gt 0 ]; do
  case $1 in
    --runs) RUNS=$2;; --census) CENSUS=$2;; --tree) TREE=$2;; --out) OUT=$2;; --catalogue) CATALOGUE=$2;;
    --top) TOP=$2;; *) echo "unknown argument $1" >&2; exit 2;;
  esac
  shift 2
done
[ -d "$RUNS" ] && [ -f "$CENSUS" ] && [ -d "$TREE" ] && [ -n "$OUT" ] || {
  sed -n '2,11p' "$0"
  exit 2
}
HERE=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
export PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$OUT"
cmd=$(head -1 "$RUNS/cmd.txt")
# the rows a request's verify reads: SGLang's draft tokens, or a DSpark block and the token it extends
tokens=$(echo "$cmd" | grep -oE -- "--speculative-num-draft-tokens [0-9]+" | awk '{print $2}')
block=$(echo "$cmd" | grep -oE -- "--speculative-dspark-block-size [0-9]+" | awk '{print $2}')
[ -z "$tokens" ] && [ -n "$block" ] && tokens=$((block + 1))
# vLLM: --speculative-config {"num_speculative_tokens": N, ...}: N drafts and the token they extend
spec=$(echo "$cmd" | grep -oE '"num_speculative_tokens": *[0-9]+' | grep -oE '[0-9]+$')
[ -z "$tokens" ] && [ -n "$spec" ] && tokens=$((spec + 1))
framework=$(echo "$cmd" | grep -q vllm && echo vllm || echo sglang)
if [ -z "$CATALOGUE" ]; then # gaps needs one: draft it from the first trace (kinds inferred, no floors yet)
  first=$(ls "$RUNS"/prof/c*/*.trace.json.gz 2> /dev/null | head -1)
  CATALOGUE=$OUT/catalogue.draft.json
  python3 -m fuse_kernel catalogue "$first" --census "$CENSUS" --out "$CATALOGUE" > /dev/null 2>&1 \
    || { echo "no catalogue given and none could be drafted from $first" >&2; exit 1; }
  echo "drafted $CATALOGUE: fill its floors_todo into floors and run again for floors"
fi
cat_args=(--catalogue "$CATALOGUE")
{
  echo "# Survey of $RUNS"
  echo
  echo "framework $framework; verify tokens a request: ${tokens:-1}; census $CENSUS; catalogue ${CATALOGUE:-none}"
} > "$OUT/summary.md"
STEP_PY=$(cat << 'PY'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except OSError:
    sys.exit(0)
if sys.argv[2] == "sglang" or r.get("median_itl_ms"):
    # an ITL is a step on SGLang, and on vLLM with one token a chunk (DeepSeek-V4.1 at c1: 5.42 ms = TPOT 1.34 x
    # acceptance 4.06); TPOT x acceptance overstated vLLM's c32 step by 1.6x (the second wave's prefill is in TPOT)
    print(r.get("median_itl_ms", ""))
else:  # vLLM: TPOT times the acceptance length, a step, step 1 rule
    accept = r.get("spec_decode_acceptance_length") or r.get("acceptance_length")
    if not accept:  # infx.bench_serving does not report it: the server's SpecDecoding metrics lines do
        import re
        found = re.findall(r"Mean acceptance length: ([0-9.]+)", open(sys.argv[3], errors="replace").read())
        accept = float(found[-1]) if found else 1
    print(r.get("median_tpot_ms", 0) * accept)
PY
)
for dir in "$RUNS"/prof/c*/; do
  c=$(basename "$dir" | tr -dc 0-9)
  trace=$(ls "$dir"*.trace.json.gz 2> /dev/null | head -1)
  [ -n "$trace" ] || continue
  o=$OUT/c$c
  mkdir -p "$o"
  step_ms=$(python3 -c "$STEP_PY" "$RUNS/c${c}_plain.json" "$framework" "$RUNS/server.log")
  rows=$((c * ${tokens:-1}))
  python3 -m fuse_kernel pace "$dir"*.trace.json.gz > "$o/pace.txt" 2>&1 # every rank: who arrives last
  python3 -m fuse_kernel served "$RUNS/server.log" --tree "$TREE" > "$o/served.txt" 2>&1
  python3 -m fuse_kernel segments "$trace" --census "$CENSUS" "${cat_args[@]}" --served "$RUNS/server.log" \
    --bs "$c-$c" > "$o/segments.txt" 2>&1
  python3 -m fuse_kernel gaps "$trace" --census "$CENSUS" "${cat_args[@]}" --served "$RUNS/server.log" \
    --tree "$TREE" --bs "$c-$c" --rows "$rows" ${step_ms:+--step-ms "$step_ms"} --top "$TOP" --raw \
    > "$o/gaps.txt" 2>&1
  {
    echo
    echo "## $c requests (rows a call: $rows; served step ${step_ms:-not measured: the trace step} ms)"
    echo
    echo '```'
    head -3 "$o/pace.txt"
    sed -n '1,'"$((TOP + 8))"'p' "$o/gaps.txt"
    echo '```'
  } >> "$OUT/summary.md"
  echo "c$c: $o"
done
echo "summary: $OUT/summary.md"
