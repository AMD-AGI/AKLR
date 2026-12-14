#!/bin/bash
# pair.sh: a change's on/off pair as the daily e2e scores it, and its accuracy, in one command. Run it inside the
# framework's container through `gpu_task.sh run` (one lock for every arm: the arms share the node, the cards, the
# levels and their order; two arms on two card pairs at once read 2-5% apart with nothing changed):
#
#   pair.sh --recipe JSON --model DIR --client DIR --out DIR --on "SETTING ..." [--off "SETTING ..."]
#           [--conc 8,48] [--control LEVELS] [--repeat 1|2] [--accuracy C] [--niah FILE] [--real auto|always|never]
#           [--cards LIST] [--acc-cards "LIST LIST"] [--hub DIR[,DIR...]] [--arms ARM[,ARM...]]
#           [--al-runs N] [--al-prompts FILE] [--al-min-spread F] [--prime auto|0|1]
#
# A SETTING is aklr=0|1 (AKLR off or on), recipe=FILE (another recipe: a change of the command) or NAME=VALUE (an
# environment variable the arm's server gets). --off defaults to the recipe as it is.
# 1. Timing: off then on (off, on, off, on with --repeat 2: the drift between the two offs is the noise), each its own
#    server through serve_trace.sh, every --conc level in the same order, the daily count of requests, no profiler,
#    on --cards (default: the cards the lock gave) with the node otherwise quiet. --prime (auto: when --conc is one
#    level): an untimed wave at each level before its timed pass (serve_trace.sh --prime), so that a kernel only that
#    level's shapes reach compiles outside the timed window (a level rerun alone met its JIT inside it, 12-15).
#    --control: levels the change should
#    not move (a monokernel's rows for an ordinary-path change): their move is the pair's drift, and a gain under it
#    is no finding.
# 2. Real acceptance (--real always, the default): both arms again with their drafts verified, the same levels and
#    cards: a gain is judged on these, as a synthetic acceptance moves the prefills (it lands a wave's together: +11.7%
#    synthetic, +2% verified, one change). --real auto runs them only where the gain sits in the prefills (the on
#    arm's throughput over 2 points above its decode rate, 1/ITL, or its TTFT 5 points); --real never where they ran
#    already (an arm's .done kept on another node).
# 3. Accuracy (--accuracy C), last: both arms with the speculative config's synthetic acceptance removed (it accepts
#    drafts nobody verifies: its scores are not the model's), accuracy.sh between: GSM8K in full at C requests at
#    once, the acceptance length on real prompts (accuracy.sh's al phases: --al-prompts FILE, else GSM8K's questions,
#    a fixed seed a request, --al-runs runs an arm, 2 by default: an arm's two runs are its spread, which a difference
#    between the arms has to pass, every run on one side, to count, and at least --al-min-spread, 0.015: the two runs
#    are phases of one server, and a server started again moves it 1-2% on MiniMax-M3.1; the gate fails only an on
#    arm lower so), and NIAH
#    (--niah: make_niah.py's set). Untimed: with --acc-cards (one card list an arm) the two run at once.
# Out: DIR/{off,on}[2]/ (serve_trace's), DIR/real_{off,on}/, DIR/acc_{off,on}/, DIR/STATUS, DIR/command.txt and
# DIR/report.md (pair_report.py): each level both ways with the deltas, the drift, the accuracy with its interval, what
# does not count, and the command that reran it. An arm that ended well leaves DIR/<arm>.done: the same command again
# (another node, a preempted job) runs only the arms that have none. Put DIR on shared storage for that.
# A timed pair whose server stalled while timed (pair_report.py --stalled: requests running and nothing generated, a
# worker hung or building a kernel a new batch size needed) runs again once, both arms in their order: rerunning the
# stalled arm alone would time it on warm caches, last, against the other timed beside a cold one. The stalled arms
# stay as DIR/<arm>.stalled.
# --arms (off, on, off2, on2, real_off, real_on, acc_off, acc_on): only these, the others neither run nor waited for:
# a pair whose arms need two AITERs (a recipe without "aiter" on the image's, one with "stack" on stack.json's), one
# box each, runs as one command an arm, the same --out, in the pair's order (off in the image's box, on in stack's,
# then the verified ones: --real always), --recipe and every recipe=FILE where each box sees them (a box mounts its own
# work directory and the weights: a recipe in another box's tree is no file there, and pair.sh stops at its usage).
# An arm that stalled there is said, not rerun: its pair runs again, both arms in their boxes and order.
set -uo pipefail
RECIPE=; MODEL=; CLIENT=; OUT=; ON=; OFF=; CONCS=8,48; CONTROL=; REPEAT=1; ACC=; NIAH=; REAL=always; HUB=; CARDS=; ACC_CARDS=
ARMS=; AL_RUNS=2; AL_PROMPTS=; AL_MIN_SPREAD=0.015; PRIME=auto
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
ARGS=("$@")
usage() { awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; }
while [ $# -gt 0 ]; do
  case $1 in
    -h | --help) usage; exit 0;;
    --recipe) RECIPE=$2;; --model) MODEL=$2;; --client) CLIENT=$2;; --out) OUT=$2;; --on) ON=$2;; --off) OFF=$2;;
    --conc) CONCS=$2;; --control) CONTROL=$2;; --repeat) REPEAT=$2;; --accuracy) ACC=$2;; --niah) NIAH=$2;;
    --real) REAL=$2;; --hub) HUB=$2;; --cards) CARDS=$2;; --acc-cards) ACC_CARDS=$2;; --arms) ARMS=$2;;
    --al-runs) AL_RUNS=$2;; --al-prompts) AL_PROMPTS=$2;; --al-min-spread) AL_MIN_SPREAD=$2;; --prime) PRIME=$2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
  shift 2
done
{ [ -f "$RECIPE" ] && [ -d "$MODEL" ] && [ -d "$CLIENT" ] && [ -n "$OUT" ] && [ -n "$ON" ] \
  && [[ $REPEAT =~ ^[12]$ && $REAL =~ ^(auto|always|never)$ && $AL_RUNS =~ ^[0-9]$ && $AL_MIN_SPREAD =~ ^[0-9]*\.?[0-9]+$ ]] \
  && [[ $PRIME =~ ^(auto|0|1)$ ]]; } || { usage; exit 2; }
[ "$PRIME" = auto ] && { [[ $CONCS == *,* ]] && PRIME=0 || PRIME=1; }
mkdir -p "$OUT"
printf '%q ' "$0" "${ARGS[@]}" > "$OUT/command.txt"
st() { echo "$(TZ=Asia/Shanghai date '+%m-%d %H:%M:%S') $*" | tee -a "$OUT/STATUS"; }
settings() { # settings "SETTING ...": serve_trace's arguments for an arm
  local s
  for s in $1; do
    case $s in
      aklr=*) printf '%s\n' --aklr "${s#aklr=}" ;;
      recipe=*) printf '%s\n' --recipe "${s#recipe=}" ;;
      *=*) printf '%s\n' --env "$s" ;;
      *) echo "pair.sh: a setting is aklr=0|1, recipe=FILE or NAME=VALUE, not $s" >&2; return 1 ;;
    esac
  done
}
settings "$ON" > /dev/null && settings "$OFF" > /dev/null || exit 2
wanted() { [ -z "$ARMS" ] || [[ ",$ARMS," == *",$1,"* ]]; } # wanted <arm>: --arms names it, or names none
arm() { # arm <name> "<settings>" <cards, empty for the lock's> [serve_trace arguments...]
  local name=$1 s=$2 cards=$3 t0 rc
  local -a own
  shift 3
  wanted "$name" || return 0
  mapfile -t own < <(settings "$s")
  if [ -e "$OUT/$name.done" ]; then st "$name: done before, kept"; return 0; fi
  rm -rf "${OUT:?}/$name"
  t0=$(date +%s)
  st "$name: ${s:-the recipe as it is} $*"
  env ${cards:+HIP_VISIBLE_DEVICES=$cards} bash "$HERE/serve_trace.sh" --recipe "$RECIPE" --model "$MODEL" \
    --client "$CLIENT" --out "$OUT/$name" ${HUB:+--hub "$HUB"} "$@" "${own[@]}" > "$OUT/$name.log" 2>&1
  rc=$?
  # a timing arm counts with every level's numbers; an accuracy arm with its evals' rc 0
  if [ $rc = 0 ] && ! grep -aqE '^between: rc=[1-9]' "$OUT/$name.log"; then touch "$OUT/$name.done"; fi
  st "$name: rc=$rc after $(($(date +%s) - t0)) s; $(grep -aE '^(ready after|between:)' "$OUT/$name.log" | tr '\n' ' ')"
  return $rc
}
timed_pair() { # timed_pair <off arm> <on arm> [serve_trace arguments...]: both, in order; a stall reruns both once
  local off=$1 on=$2 try stalled a
  shift 2
  if ! { wanted "$off" && wanted "$on"; }; then # one arm here, the other in its own box: a stall is said, not rerun
    arm "$off" "$OFF" "$CARDS" "$@"
    arm "$on" "$ON" "$CARDS" "$@"
    stalled=$(python3 "$HERE/pair_report.py" "$OUT" --stalled | grep -xE "$off|$on" | tr '\n' ' ')
    [ -z "$stalled" ] || st "$off, $on: ${stalled}stalled while timed: run the pair again, both arms in their boxes and order"
    return 0
  fi
  for try in 1 2; do
    arm "$off" "$OFF" "$CARDS" "$@"
    arm "$on" "$ON" "$CARDS" "$@"
    stalled=$(python3 "$HERE/pair_report.py" "$OUT" --stalled | grep -xE "$off|$on" | tr '\n' ' ')
    [ -z "$stalled" ] && return 0
    if [ "$try" = 2 ]; then st "$off, $on: ${stalled}stalled while timed again: the report says so"; return 0; fi
    st "$off, $on: ${stalled}stalled while timed: both again, in order ($off.stalled and $on.stalled kept)"
    for a in "$off" "$on"; do
      rm -rf "${OUT:?}/$a.stalled" && mv "$OUT/$a" "$OUT/$a.stalled"
      mv -f "$OUT/$a.log" "$OUT/$a.stalled.log" 2> /dev/null
      rm -f "$OUT/$a.done"
    done
  done
}
timing=(--conc "$CONCS" --prompts daily --profile 0 --prime "$PRIME")
for r in $(seq "$REPEAT"); do
  sfx=$([ "$r" = 1 ] || echo "$r")
  timed_pair "off$sfx" "on$sfx" "${timing[@]}"
done
real=$REAL
if [ "$REAL" = auto ]; then
  real=$(python3 "$HERE/pair_report.py" "$OUT" --prefill-side ${CONTROL:+--control "$CONTROL"})
  st "real acceptance: $real"
fi
if [ "$real" = always ] || [ "$real" = yes ]; then
  timed_pair real_off real_on "${timing[@]}" --synthetic 0
fi
if [ -n "$ACC" ]; then
  # the server's context bounds the evals' max_tokens (InferenceX sizes them from the model's native context)
  len=$(python3 -c "import json, sys; c = json.load(open(sys.argv[1]))['launch']['command']; print(c[c.index('--max-model-len') + 1] if '--max-model-len' in c else '')" "$RECIPE")
  between="IX=$(printf %q "$CLIENT") CONC=$ACC NIAH=$(printf %q "$NIAH") W=$(printf %q "$OUT") EVAL_MAX_MODEL_LEN=$len"
  between+=" AL_RUNS=$AL_RUNS AL_PROMPTS=$(printf %q "$AL_PROMPTS") bash $(printf %q "$HERE/accuracy/accuracy.sh") \"\$FK_OUT\""
  IX=$CLIENT W=$OUT bash "$HERE/accuracy/accuracy.sh" --setup || st "the eval venv failed: $OUT/.setup/acc/STATUS"
  read -r off_cards on_cards <<< "$ACC_CARDS"
  if [ -n "${on_cards:-}" ]; then # untimed: the two at once, a card list each
    arm acc_off "$OFF" "$off_cards" --conc '' --profile 0 --synthetic 0 --between "$between" &
    arm acc_on "$ON" "$on_cards" --conc '' --profile 0 --synthetic 0 --between "$between"
    wait
  else
    arm acc_off "$OFF" "$CARDS" --conc '' --profile 0 --synthetic 0 --between "$between"
    arm acc_on "$ON" "$CARDS" --conc '' --profile 0 --synthetic 0 --between "$between"
  fi
fi
python3 "$HERE/pair_report.py" "$OUT" ${CONTROL:+--control "$CONTROL"} --al-min-spread "$AL_MIN_SPREAD" > "$OUT/report.md" 2>&1
st "PAIR_OVER: $OUT/report.md"
