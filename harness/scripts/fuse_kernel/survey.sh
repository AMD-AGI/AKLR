#!/bin/bash
# survey.sh: steps 1, 3 and 4 of the fuse-kernel procedure (step 2's census is its input; step 5 reads code) over
# what serve_trace.sh captured, per concurrency, in one go.
#
#   survey.sh --runs DIR[,DIR...] [--census JSONL] --tree CHECKOUT --out DIR [--catalogue JSON] [--top 15]
#             [--book CHECKOUT] [--shepherd PERCENT] [--opcheck JSONL[,JSONL...]]   (passed on to gaps; --book
#             defaults to --tree, an AKLR checkout with the optimization book)
#             [--framework-src DIR]   (the framework's package for the model, from its image: its gated fused paths
#             the recipe does not enter and their refusals, `fuse_kernel upstream`, in OUT/upstream.txt)
#             [--model DIR [--hits FILE | --routes DIR] [--attention-mb MB] [--claimed JSON]]   (passed on to
#             price: the checkpoint, the experts serving reads (--routes: a serve_trace --routes capture, its steady
#             state's counts through `fuse_kernel routes --steady --hits`), the KV a request reads a step, the kernel
#             families others have taken; the ranks from the command)
#   (without --catalogue it drafts one with `fuse_kernel catalogue`: kinds only, no floors; without --census, a trace
#   priced off the GPUs, who runs a site reads `no census` and segments is skipped)
#
# --runs: a serve_trace.sh output (server.log, cmd.txt, c<C>_plain.json, prof/c<C>/*.trace.json.gz), or several,
#   (another capture's layout is read too: traces/c<C>/ or traces/<run>_c<C>/[w<window>/] (its first window) for
#   prof/c<C>/, server_cmd.json's "command" for cmd.txt;
#   results/c<C>/result.json for c<C>_plain.json; with no plain pass a level's shares are of the trace's step, as its section says)
#   comma-separated (plain passes in one, traces in another, a concurrency captured again in a later one): a
#   concurrency's trace is the last run's whose window did not stall under the profiler (a stalled one only where
#   none is clean, its stalled steps left out), priced against that run's plain pass (else the first directory's) and
#   read with its server.log; every other run's trace of it is priced too, and gives each row of the table across the
#   concurrencies its range over the captures (a row whose range reaches a neighbour's is marked: its rank is not
#   settled). Per concurrency:
#   pace (is the trace a picture of serving), served --tree (who answered, by which file), segments and gaps priced
#   against the served step: the plain pass's median ITL over the steps a streamed chunk spans, max(1, the recipe's
#   --stream-interval / acceptance) (SGLang's chunk is a step; Kimi-K3's vLLM recipe streams 10 tokens), TPOT x the
#   acceptance length where the result has no ITL (SKILL.md, step 1); the rows a call sees are the requests x the verify's tokens a request (the recipe's
#   --speculative-num-draft-tokens, else 1). Writes OUT/c<C>/{pace,served,segments,gaps}.txt and OUT/summary.md,
#   the top sites of every concurrency side by side, under one table of them all (OUT/across.txt: a kernel family
#   under one owner by its mean adjusted gap over the concurrencies, the floorless sites by their share off other
#   streams after it); a concurrency with a plain pass and no trace is named on its third line. With --model,
#   OUT/price.txt (and OUT/c<C>/price.json, OUT/floors.json): every concurrency's step against the bytes the model
#   must move, line by line, the room each line has, and which lines to open; first in the summary. Run from the
#   checkout's root (or with --tree), on the CPU.
set -uo pipefail
RUNS=; CENSUS=; TREE=; OUT=; CATALOGUE=; TOP=15; BOOK=; SHEPHERD=; OPCHECK=; MODEL=; HITS=; ATTENTION_MB=; ROUTES=
CLAIMED=; FRAMEWORK_SRC=
while [ $# -gt 0 ]; do
  case $1 in
    --runs) RUNS=$2;; --census) CENSUS=$2;; --tree) TREE=$2;; --out) OUT=$2;; --catalogue) CATALOGUE=$2;;
    --top) TOP=$2;; --book) BOOK=$2;; --shepherd) SHEPHERD=$2;; --opcheck) OPCHECK=$2;;
    --model) MODEL=$2;; --hits) HITS=$2;; --attention-mb) ATTENTION_MB=$2;; --routes) ROUTES=$2;;
    --claimed) CLAIMED=$2;; --framework-src) FRAMEWORK_SRC=$2;;
    -h | --help) sed -n '2,37p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
  shift 2
done
IFS=, read -ra DIRS <<< "$RUNS"
{ [ ${#DIRS[@]} -gt 0 ] && { [ -z "$CENSUS" ] || [ -f "$CENSUS" ]; } && [ -d "$TREE" ] && [ -n "$OUT" ]; } || {
  sed -n '2,37p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}
for d in "${DIRS[@]}"; do [ -d "$d" ] || { echo "no directory $d" >&2; exit 2; }; done
prof() { # a run's directory of traces per concurrency: serve_trace's prof/, or traces/ of another capture
  if [ -d "$1/prof" ] || [ ! -d "$1/traces" ]; then echo "$1/prof"; else echo "$1/traces"; fi
}
level_dir() { # run $1's directory of concurrency $2's traces: prof/c<C>/, traces/c<C>/, or traces/<run>_c<C>/[w<K>/]
  local p d
  p=$(prof "$1")
  for d in "$p/c$2/" "$p"/*_c"$2"/ "$p"/*_c"$2"/w*/; do
    ls "$d"*.trace.json.gz > /dev/null 2>&1 && { echo "$d"; return 0; }
  done
}
levels() { # the concurrencies run $1 traced
  local p t d
  p=$(prof "$1")
  for t in "$p"/c*/*.trace.json.gz "$p"/*_c*/*.trace.json.gz "$p"/*_c*/w*/*.trace.json.gz; do
    [ -e "$t" ] || continue
    d=$(dirname "$t")
    [[ $(basename "$d") == w[0-9]* ]] && d=$(dirname "$d")
    basename "$d" | sed -nE 's/^(.*_)?c([0-9]+)$/\2/p'
  done | sort -nu
}
census_args=()
if [ -n "$CENSUS" ]; then census_args=(--census "$CENSUS"); fi
first_with() { # the first directory's copy of a file (or of its results/, another capture's)
  for d in "${DIRS[@]}"; do for f in "$d/$1" "$d/results/$1"; do [ -e "$f" ] && { echo "$f"; return 0; }; done; done
  echo "${DIRS[0]}/$1"
}
HERE=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
export PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$OUT"
cmd=$(head -1 "$(first_with cmd.txt)" 2> /dev/null)
if [ -z "$cmd" ] && [ -f "$(first_with server_cmd.json)" ]; then # another capture's command, as JSON
  cmd=$(python3 -c 'import json, shlex, sys; print(shlex.join(json.load(open(sys.argv[1]))["command"]))' \
    "$(first_with server_cmd.json)")
fi
# the rows a request's verify reads: SGLang's draft tokens, or a DSpark block and the token it extends
tokens=$(echo "$cmd" | grep -oE -- "--speculative-num-draft-tokens [0-9]+" | awk '{print $2}')
block=$(echo "$cmd" | grep -oE -- "--speculative-dspark-block-size [0-9]+" | awk '{print $2}')
[ -z "$tokens" ] && [ -n "$block" ] && tokens=$((block + 1))
# vLLM: --speculative-config {"num_speculative_tokens": N, ...}: N drafts and the token they extend
spec=$(echo "$cmd" | grep -oE '"num_speculative_tokens": *[0-9]+' | grep -oE '[0-9]+$')
[ -z "$tokens" ] && [ -n "$spec" ] && tokens=$((spec + 1))
framework=$(echo "$cmd" | grep -q vllm && echo vllm || echo sglang)
# the tokens a streamed chunk holds: an ITL is a chunk, not a step (Kimi-K3's vLLM recipe streams every 10 tokens)
interval=$(echo "$cmd" | grep -oE -- "--stream-interval [0-9]+" | awk '{print $2}')
if [ -z "$CATALOGUE" ]; then # gaps needs one: draft it from one trace a concurrency (the most rows decide a kind)
  mapfile -t firsts < <(for d in "${DIRS[@]}"; do for c in $(levels "$d"); do
    find "$(level_dir "$d" "$c")" -maxdepth 1 -name '*.trace.json.gz' 2> /dev/null | sort | head -1; done; done)
  CATALOGUE=$OUT/catalogue.draft.json
  python3 -m fuse_kernel catalogue "${firsts[@]}" "${census_args[@]}" --out "$CATALOGUE" > /dev/null 2>&1 \
    || { echo "no catalogue given and none could be drafted from ${firsts[*]}" >&2; exit 1; }
  echo "drafted $CATALOGUE: fill its floors_todo into floors and run again for floors"
fi
cat_args=(--catalogue "$CATALOGUE")
# the optimization book ships with AKLR: its roofline floors the GEMM sites an AKLR gemm schema serves and the
# catalogue does not (Kimi-K3 SGLang's floorless gemm sites, 3.5% of the step without it, 1.5% with it)
[ -z "$BOOK" ] && { [ -f "$TREE/harness/scripts/kernel_book/roofline.py" ] \
  || [ -f "$TREE/harness/skills/kernel-optimization-book/analysis/roofline.py" ]; } && BOOK=$TREE
gap_args=(${BOOK:+--book "$BOOK"} ${SHEPHERD:+--shepherd "$SHEPHERD"})
if [ -n "$OPCHECK" ]; then IFS=, read -ra opcheck_files <<< "$OPCHECK"; gap_args+=(--opcheck "${opcheck_files[@]}"); fi
{
  echo "# Survey of ${DIRS[*]}"
  echo
  echo "framework $framework; verify tokens a request: ${tokens:-1}; census ${CENSUS:-none (who runs a site reads no census)}; catalogue ${CATALOGUE:-none}${BOOK:+; book $BOOK}"
} > "$OUT/summary.md"
# the image's own fused paths the recipe never enters are in no trace: list them before any kernel is priced
if [ -n "$FRAMEWORK_SRC" ]; then
  python3 -m fuse_kernel upstream --src "$FRAMEWORK_SRC" --served-command "$cmd" > "$OUT/upstream.txt" 2>&1
  {
    echo
    echo "the framework's gated paths for this model ($FRAMEWORK_SRC): $(sed -n 2p "$OUT/upstream.txt"); $(sed -n 3p "$OUT/upstream.txt")"
    echo "  read OUT/upstream.txt before pricing: a path the recipe is refused for reasons its kernel does not read is carried in first (SKILL.md, step 3)"
  } >> "$OUT/summary.md"
fi
STEP_PY=$(cat << 'PY'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except OSError:
    sys.exit(0)
import re
def acceptance():
    accept = r.get("spec_decode_acceptance_length") or r.get("acceptance_length")
    if accept:
        return float(accept)
    log = open(sys.argv[3], errors="replace").read()
    # infx.bench_serving does not report it: vLLM's SpecDecoding metrics lines do, SGLang's decode lines
    found = re.findall(r"Mean acceptance length: ([0-9.]+)", log)
    if found:
        return float(found[-1])
    found = [float(a) for a in re.findall(r"accept len: ([0-9.]+)", log)]
    return sum(found) / len(found) if found else 1.0
interval = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else 1
if sys.argv[2] == "sglang" or r.get("median_itl_ms"):
    # an ITL is a chunk: a step when a chunk is one token (SGLang's default; DeepSeek-V4.1 on vLLM at c1: 5.42 ms =
    # TPOT 1.34 x acceptance 4.06); TPOT x acceptance overstated vLLM's c32 step by 1.6x (the second wave's prefill
    # is in TPOT). A chunk of `interval` tokens spans interval / acceptance steps: Kimi-K3's vLLM recipe streams every
    # 10 tokens, and its median ITL of 75.6 ms at acceptance 3.36 is a step of 25.4
    itl = r.get("median_itl_ms")
    if itl and interval > 1:
        itl = itl / max(1.0, interval / acceptance())
    print(itl if itl else "")
else:  # vLLM: TPOT times the acceptance length, a step, step 1 rule
    print(r.get("median_tpot_ms", 0) * acceptance())
PY
)
concs=$(for d in "${DIRS[@]}"; do levels "$d"; done | sort -nu)
# a concurrency with a plain pass and no trace (Kimi-K3 SGLang's c48 in one capture) is in no table: say so
plain=$(for d in "${DIRS[@]}"; do for p in "$d"/c*_plain.json "$d"/results/c*/result.json; do [ -e "$p" ] && echo "$p"; done; done \
  | sed -nE 's#.*/c([0-9]+)(_plain\.json|/result\.json)$#\1#p' | sort -nu)
untraced=$(for c in $plain; do grep -qx "$c" <<< "$concs" || printf 'c%s ' "$c"; done)
if [ -n "$untraced" ]; then
  sed -i "3s/\$/; a plain pass and no trace, in no table: ${untraced% }/" "$OUT/summary.md"
  echo "left out (a plain pass and no trace): ${untraced% }"
fi
price_levels=() served_args=()
for c in $concs; do
  rows=$((c * ${tokens:-1}))
  # serve_trace's window takes decode steps of at least 90% of the wave's requests (SGLang held a wave of 48 at 46)
  lo=$(((c * 9 + 9) / 10))
  o=$OUT/c$c
  mkdir -p "$o"
  # every run's trace of c, gaps on each: the last whose window did not stall is the level's (a later run captured
  # it again), a stalled one only where none is clean; the others give each row of the summary its range
  k=0 pick='' last='' stalled=''
  rm -f "$o"/gaps.[0-9]*.txt "$o"/gaps.[0-9]*.jsonl
  for d in "${DIRS[@]}"; do
    here=$(level_dir "$d" "$c")
    t=${here:+$(find "$here" -maxdepth 1 -name '*.trace.json.gz' | sort | head -1)}
    [ -n "$t" ] || continue
    # the plain pass of the run that captured it, else the first run's (plain passes in one, traces in another)
    pass=$d/c${c}_plain.json
    [ -e "$pass" ] || pass=$d/results/c$c/result.json
    [ -e "$pass" ] || pass=$(first_with "c${c}_plain.json")
    [ -e "$pass" ] || pass=$(first_with "c${c}/result.json")
    sm=$(python3 -c "$STEP_PY" "$pass" "$framework" "$d/server.log" "${interval:-1}")
    python3 -m fuse_kernel gaps "$t" "${census_args[@]}" "${cat_args[@]}" --served "$d/server.log" \
      --tree "$TREE" --bs "$lo-$c" --rows "$rows" ${sm:+--step-ms "$sm"} --top "$TOP" --raw "${gap_args[@]}" \
      --also-json "$o/gaps.$k.jsonl" > "$o/gaps.$k.txt" 2>&1
    eval "cap_$k=(\"\$here\" \"\$d\" \"\$t\" \"\$sm\" \"\$pass\")"
    if grep -q "steps of this window stalled" "$o/gaps.$k.txt"; then stalled+=" $d"; else pick=$k; fi
    last=$k
    k=$((k + 1))
  done
  [ -n "$last" ] || continue
  pick=${pick:-$last}
  declare -n chosen="cap_$pick"
  dir=${chosen[0]} run=${chosen[1]} trace=${chosen[2]} step_ms=${chosen[3]} result=${chosen[4]}
  unset -n chosen
  log=$run/server.log # the run that served the trace
  cp "$o/gaps.$pick.txt" "$o/gaps.txt" && cp "$o/gaps.$pick.jsonl" "$o/gaps.jsonl"
  echo "$pick" > "$o/primary"
  if [ "$k" -eq 1 ]; then rm -f "$o/gaps.0.txt" "$o/gaps.0.jsonl" "$o/primary"; fi
  python3 -m fuse_kernel pace "$dir"*.trace.json.gz --bs "$lo-$c" ${step_ms:+--step-ms "$step_ms"} > "$o/pace.txt" 2>&1 # every rank: who arrives last
  python3 -m fuse_kernel served "$log" --tree "$TREE" > "$o/served.txt" 2>&1
  if [ -n "$CENSUS" ]; then
    python3 -m fuse_kernel segments "$trace" --census "$CENSUS" "${cat_args[@]}" --served "$log" \
      --bs "$lo-$c" > "$o/segments.txt" 2>&1
  else
    echo "no --census: segments needs one to name whose kernel is whose" > "$o/segments.txt"
  fi
  {
    echo
    echo "## $c requests (rows a call: $rows; steps of $lo-$c requests; trace from $dir; served step ${step_ms:-not measured: the trace step} ms)"
    if [ -n "$stalled" ]; then
      how='its captures there are left out of this level, kept for the ranges only'
      grep -q "steps of this window stalled" "$o/gaps.txt" && how='no clean capture: ranked from a stalled one, its stalled steps left out'
      echo "(!) the window stalled under the profiler in:$stalled; $how"
    fi
    echo
    echo '```'
    head -3 "$o/pace.txt"
    cat "$o/gaps.txt"  # whole: --top bounds it, and the shepherd block at its end is what to hand on
    echo '```'
  } >> "$OUT/summary.md"
  price_levels+=("$c:$rows:$step_ms:$trace")
  # the share of the pass's wall its decode steps take: the bounds at the wall too
  [ -n "$step_ms" ] && [ -e "$result" ] && served_args+=("$c:$result:$log")
  echo "c$c: $o"
done
# the concurrencies together, first in the summary: what to take first where the daily score is all of them
mapfile -t conc_list <<< "$concs"
python3 - "$OUT" "$CATALOGUE" "${conc_list[@]}" << 'PY' > "$OUT/across.txt" 2>&1
import json, re, sys
from pathlib import Path
from fuse_kernel import gaps
out = Path(sys.argv[1])
def read(f):
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()]

found = {}
for c in sys.argv[3:]:
    f = out / f"c{c}" / "gaps.jsonl"
    if f.is_file() and f.stat().st_size:
        found[int(c)] = read(f)
# other captures of a level (another run's trace of it): capture k of every level that has one, the level's own
# rows where it has none, so that only the captured levels move a row's range
others = []
for k in range(max((len(list((out / f"c{c}").glob("gaps.[0-9]*.jsonl"))) for c in found), default=0)):
    other, moved = {}, False
    for c, rows in found.items():
        f, primary = out / f"c{c}" / f"gaps.{k}.jsonl", out / f"c{c}" / "primary"
        mine = primary.is_file() and primary.read_text().strip() == str(k)
        if f.is_file() and f.stat().st_size and not mine:
            other[c], moved = read(f), True
        else:
            other[c] = rows
    if moved:
        others.append(other)
if len(found) > 1:
    print(gaps.across(found, others=others))
    # a floor no concurrency's site matches: keyed by neighbours or a name this build does not launch (Kimi-K3
    # SGLang's o_proj floor under _gemm_a16_w16_kernel, which this build names gemm); each level says it alone
    floors = json.loads(Path(sys.argv[2]).read_text()).get("floors", {}) if Path(sys.argv[2]).is_file() else {}
    raws = {g["site"]: g.get("raw", "") for rows in found.values() for g in rows}
    idle = gaps.unmatched_floors(set(raws), floors, raws)
    families = {g["site"].split(">")[1] for rows in found.values() for g in rows}

    def launched(pattern):
        part = pattern.split(">")[1] if ">" in pattern else pattern
        return bool(part) and not pattern.startswith("raw:") and any(re.search(part, f) for f in families)

    # as gaps says a level: a family launched between other kernels wants its neighbours widened; one no level
    # launches is another row count's kernel or another build's (a stacked tree's fused kernels replace some)
    elsewhere = [f for f in idle if launched(f)]
    absent = [f for f in idle if f not in elsewhere]
    for group, what in (
        (elsewhere, "their family launched here between other kernels (widen their neighbours if the shape is the same)"),
        (absent, "for kernels no concurrency's counted steps launch (another row count's, another build's, or the draft's or a prefill's)"),
    ):
        if group:
            print(
                f"{len(group)} of the catalogue's {len(floors)} floors match no site at any concurrency, {what}: "
                + "; ".join(group[:12]) + ("; ..." if len(group) > 12 else "")
            )
PY
if [ -s "$OUT/across.txt" ]; then
  { head -3 "$OUT/summary.md"; echo; echo '```'; cat "$OUT/across.txt"; echo '```'; tail -n +4 "$OUT/summary.md"; } > "$OUT/summary.md.new" \
    && mv "$OUT/summary.md.new" "$OUT/summary.md"
fi
# price goes first: where the room is, line by line, before the sites
# the ranks the weights are split over: vLLM's and SGLang's tensor-parallel flags
tp=$(echo "$cmd" | grep -oE -- "(--tensor-parallel-size|--tp-size|--tp|-tp)[ =][0-9]+" | grep -oE '[0-9]+$' | head -1)
if [ -n "$ROUTES" ] && [ -z "$HITS" ]; then # the served experts, the run's start left out
  python3 -m fuse_kernel routes "$ROUTES" --steady --hits "$OUT/hits.json" > "$OUT/routes.txt" 2>&1 \
    && HITS=$OUT/hits.json || echo "routes found no call in $ROUTES: $OUT/routes.txt" >&2
fi
if [ -n "$MODEL" ] && [ ${#price_levels[@]} -gt 0 ]; then
  python3 -m fuse_kernel price --level "${price_levels[@]}" ${served_args[0]:+--served "${served_args[@]}"} \
    --model "$MODEL" --tp "${tp:-1}" "${cat_args[@]}" \
    ${HITS:+--hits "$HITS"} ${ATTENTION_MB:+--attention-mb "$ATTENTION_MB"} ${CLAIMED:+--claimed "$CLAIMED"} \
    --out "$OUT" > /dev/null 2> "$OUT/price.err" \
    || echo "price failed: $OUT/price.err" >&2
fi
if [ -s "$OUT/price.txt" ]; then
  { head -3 "$OUT/summary.md"; echo; echo '```'; cat "$OUT/price.txt"; echo '```'; tail -n +4 "$OUT/summary.md"; } > "$OUT/summary.md.new" \
    && mv "$OUT/summary.md.new" "$OUT/summary.md"
fi
echo "summary: $OUT/summary.md"
