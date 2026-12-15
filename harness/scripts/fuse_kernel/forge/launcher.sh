#!/bin/bash
# launcher.sh (adapted from the forge1209 template): one KernelForge forge-loop per operator tag, each on a GPU of
# its own, on a GPU node's host. Run it on the node (through the scheduler's exec on a job: `fuse_kernel fleet`
# calls it that way, `env <settings> bash launcher.sh <tag> <gpu> <regime> <verb> [options]`).
#
#   launcher.sh bridge                       the node's one Copilot bridge container (FORGE_LLM=copilot)
#   launcher.sh <tag> <gpu> <regime.json under FORGE_SHARED> start [--kernel DIR|TGZ | --kernel-from TAG] [--tree BRANCH]
#                                            [--search-hours H | --max-hours H | --end ISO_UTC] [--prepare-only]
#                                            [--checkpoint MIN:LINE[:N]]
#   launcher.sh <tag> <gpu> <regime> --resume [--tree BRANCH] [--search-hours H | --max-hours H | --end ISO_UTC]
#                                            [--checkpoint MIN:LINE[:N]]
#     --checkpoint: the run's checkpoint started with it (checkpoint.py, detached on the host, lines in
#     <tag>/checkpoint.log): at MIN minutes the best over the start under LINE stops it after its round, and N rounds in
#     a row without a KEEP stop it at any time; FORGE_CHECKPOINT_WEIGHTS=ROWS:W,... weights the cases by their row
#     count (each case's rows: m=, n_tokens=, n_rows=, batch= or n_requests=). A checkpoint script started by hand beside a run was not for 18 minutes
#   launcher.sh <tag> <gpu> <regime> stop [--now] [--reason TEXT]   (the reason goes to progress)
#   launcher.sh <tag> <gpu> <regime> status
#   launcher.sh <tag> <gpu> <regime> stress                          (driver.py --stress, after forge-finalize)
#   <a command printing the agent's env file> | launcher.sh <tag> <gpu> <regime> env
#                                            (the file piped into the running container's /dev/shm/<FORGE_ENV_NAME>)
#
# Settings come from the environment, or from FORGE_CONF (a file of FORGE_*=value lines; the environment wins).
# A verb that lacks one it needs names them all and exits 2 before it starts anything. Required:
#   FORGE_SHARED  a directory every node sees at the same path: the regimes are under it, a tag's run, logs and
#                 progress under FORGE_SHARED/<tag>/ (so --resume goes on from them on any later job and node)
#   FORGE_WORK    the node-local work root: a tag's AKLR clone, KernelForge and caches under FORGE_WORK/<tag>/
#   start, --resume and stress also: FORGE_IMG (the image, pinned by digest), FORGE_BUNDLE (a git bundle holding
#                 the tree), FORGE_GPULOCK (gpulock's command, e.g. 'python3 <path>/gpulock.py'), FORGE_OWNER (the
#                 lock's owner others see), FORGE_TREE or --tree (the bundle's branch the tag's clone checks out:
#                 give the same one to every start and --resume of a tag)
#   start and --resume also: FORGE_HYPERLOOM_TGZ (a .tgz holding Hyperloom/, KernelForge), FORGE_CLAUDE_BIN (the
#                 claude CLI binary the agents run), and the agents' backend, FORGE_LLM:
#     copilot (the default): FORGE_BRIDGE_DIR, the bridge's directory (node/bin/node in it), mounted read-only in
#                 the node's bridge container; the deployment's own tool sends the bridge its key, and a background
#                 step pipes the bridge's env into the forge container
#     gateway:    FORGE_MODEL; no bridge. The agent's env file (ANTHROPIC_BASE_URL, the gateway's address, and
#                 ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN) is piped into the container by the `env` verb, or, with
#                 FORGE_ENV_CMD (the deployment's command, on the node, printing that file), by start and --resume
#                 themselves. This script never reads, looks for or keeps a key: it passes the pipe on.
# Optional: FORGE_RECIPE (the daily recipe: FORGE_FW and FORGE_AITER from it, give it rather than them),
#   FORGE_NULL_PAIRS (the loop's pairs of the incumbent beside itself for the noise floor; KernelForge's 5),
#   FORGE_SESSION_SEC (the seconds an implementer session may run, 1200 by default) and FORGE_PROFILE_SEC (the analysis's,
#   900): KernelForge's own, 90 to 210 minutes and 7200 s, leave a loop of one to four hours no round; progress says how
#   many whole sessions the loop's hours hold, and that its analysis reads no counters under 2 hours (FORGE_PMC does),
#   FORGE_SERVED_ROUNDS (the readings each served set is timed with; by default a workload's rounds over its sets),
#   FORGE_MAX_LAUNCHES (the kernels a candidate's call may launch, prepare's --max-launches: a structural change a
#   brief asks for, one launch, made the task's correctness rather than advice),
#   FORGE_BASELINE_GATE (0: prepare's --no-baseline-gate, a candidate judged against the contract's reference alone;
#   by default it must also agree with the op's baseline, the framework's own code, within the contract's bounds),
#   FORGE_NONDETERMINISTIC (1: prepare's --allow-nondeterministic, no candidate held to the start's bits on the same
#   inputs; by default bits that differ where the start's held fail, by opcheck's stress verdict),
#   FORGE_SLICE_GATE (0: prepare's --no-slice-gate, each tensor's worst row said, not judged),
#   FORGE_SLICE_DRIFT_DB (prepare's --slice-drift-db: how many dB further under the whole tensor than the start's a
#   candidate's worst row may read under an SQNR bound; 3 by default, 0 off),
#   FORGE_PMC (start, the default: the starting kernel's hardware counters measured before the loop, a rocprofv3 pass a
#   case and counter group, pmc_round.py; keep: and every kept round's kernel; off: none): a PMC line in progress, the
#   report in <run>/pmc/<label>/ and as a note the next round reads),
#   FORGE_ROWS (forge_task prepare's --rows: the task held to these values of the regime's row axis, comma-separated;
#   a brief's step, see below),
#   FORGE_FAMILY (the family's other regimes, comma-separated .json files under FORGE_SHARED: one kernel scored on
#   every regime's shapes at once, where one regime's score tunes the kernel to its shape alone),
#   FORGE_AITER (stack | image: the AITER the loop runs on; stack, the default whatever the recipe says, installs
#   stack.json's with stack_aiter.sh; image, the image's own, only when asked), FORGE_SERVED_MAKER (forge_task prepare's --served-maker, `package.module:function` in the tree: the op's
#   own maker of serving's inputs, a set a rank for an op on several ranks, which the loop then scores on),
#   FORGE_SERVED_ROUTES (forge_task prepare's --served-routes: a route capture under FORGE_SHARED,
#   ids/e<experts>_k<top_k>/r<rows>/ as `serve_trace --routes` writes it, on which a routed op such as a MoE is
#   timed, each workload on FORGE_SERVED_SETS of its sets, 6 by default; FORGE_SERVED_HITS, a `fuse_kernel routes
#   --hits` JSON under FORGE_SHARED, draws routes for a workload no capture is near),
#   FORGE_BACKEND (flydsl | triton | gluon: the starting kernel's language, forge_task prepare's
# --kernel-backend; flydsl, the first choice: another needs FORGE_WHY_NOT_FLYDSL, the FlyDSL feature the kernel needs
# and FlyDSL lacks, which the brief carries), FORGE_FLYDSL_MIN (the FlyDSL a flydsl run needs at least; 0.5),
# FORGE_MFMA_MODE (gate | log: the mfma-hazard gate, container.sh 3c; gate, the default, keeps no candidate, and
# starts no loop on a start, that fails c-written off the known exceptions; log says and records every verdict and
# holds none),
# FORGE_START_MIN (0.98: a loop starts only on a start at that much of serving's time or better, case by case, read
# after prepare: container.sh 3d, start_vs_served.py) and FORGE_START_ALLOW (why a slower start may be searched),
# FORGE_MFMA_ALLOW (why a run under the gate mode may keep a candidate, or start, that fails: recorded with it),
# FORGE_FW (sglang | vllm: install_aklr.sh's framework; sglang), FORGE_MODEL (copilot:
#   copilot-claude-opus-5-5), FORGE_BOOKSNAP (a directory holding kernel-optimization-book/ and COMMIT, mounted at
#   /book in place of the tree's own book), FORGE_ENV_NAME (the env file's name in /dev/shm; copilot-env.sh or
#   llm-env.sh), FORGE_PREFIX (the forge containers' name prefix; forge_), FORGE_BRIDGE_NAME (forge_bridge),
#   FORGE_BRIDGE_PORT (18766), FORGE_BRIDGE_RUN (the bridge's run directory; /dev/shm/forge-bridge),
#   FORGE_GIT_NAME and FORGE_GIT_EMAIL (the clone's git identity; forge, forge@localhost).
#   FORGE_CPUSET (the host CPUs the forge and stress containers run on, docker's --cpuset-cpus, e.g. 200-231:
#   a node that times an arm beside the forge keeps the forge's compiles off the arm's CPUs; unset, any of them).
#
# start/--resume: detached `<gpulock> run --gpus <gpu> --owner <FORGE_OWNER> -- docker run <prefix><tag>` with
# HIP_VISIBLE_DEVICES=<gpu> (the container checks it sees exactly those GPUs' PCI buses: <gpu> is one card, or several
# comma-separated for an op on several ranks, whose loop then gets no --gpu and runs on all of them); container.sh installs AKLR,
# KernelForge and claude, waits for the agent's env in its /dev/shm (piped in, never on disk or a command line),
# checks claude through the backend, runs forge_task prepare once and the loop (forge_loop_resume.sh with
# --resume) in its own process group. The starting kernel is --kernel (a directory, or a .tgz holding one), by
# default <regime without .json>.kernel/. --search-hours H is the loop's search time, H hours, and the run's end it
# needs, now + H h + 50 min (prepare before the loop, about 30 min; finalize after it, 20), which the job's end must
# reach (it stops at once where it does not); judge a checkpoint after LOOP_ENDED, by the best. --end sets the end
# and the loop gets what is left of it less 20 min, which is not the search time: K3.1's forges given --end at their
# checkpoint searched 76 minutes, 3 rounds, for 3 hours asked. --max-hours by default runs to 20 min before the job's
# end (squeue -j $SLURM_JOB_ID -h -o %e, UTC).
# The container sees FORGE_SHARED, FORGE_WORK/<tag> and /book alone: the regime is a file under FORGE_SHARED and a
# starting kernel's directory is under one of the first two (a .tgz may be anywhere: it is unpacked on the host).
# FORGE_SHARED/<tag>/anchor (`start` or `baseline`, the default) is what the loop scores against; the tag's env.sh,
# before_loop.sh and after_prepare.sh there are its own hooks (container.sh). The book rule (book_rule_msg.txt) and
# the book's known corrections (book_errata.txt) go into the book before the loop starts (book_prep.py); every round
# is judged for the book (book_check.py), and two rounds in a row that break the rule stop the loop (a rule changed
# mid-run: stop, change it, --resume).
# Every round's accuracy is an ACCURACY line in progress (accuracy_round.py, from the driver's accuracy.jsonl).
# A brief whose steps go in order is run one step a task: the loop's planner reads the brief but picks its own
# directions, and a step left to it may never run (MiniMax-M3's glue: the step the brief put first came only in the
# second round, a qkv GEMM's search spent two of four rounds on widths the brief put last). The first step's tag runs
# with FORGE_ROWS=<its rows>, so its score reads no other width; at its checkpoint it stops and the next step's tag
# starts with FORGE_ROWS=<the next rows> (or none: every width) and --kernel-from <the first tag>, its starting kernel
# the first step's kept one.
# Touches only <prefix><tag>, the bridge container and FORGE_WORK/<tag>; never another GPU; never cancels a job.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if [ -n "${FORGE_CONF:-}" ]; then  # FORGE_*=value lines, read (not run); a setting the environment has wins
  [ -f "$FORGE_CONF" ] || { echo "FORGE_CONF=$FORGE_CONF is not a file" >&2; exit 2; }
  while IFS= read -r line || [ -n "$line" ]; do
    [[ $line =~ ^[[:space:]]*(FORGE_[A-Z0-9_]+)=(.*)$ ]] || continue
    k=${BASH_REMATCH[1]} v=${BASH_REMATCH[2]}
    if [[ $v =~ ^\"(.*)\"$ || $v =~ ^\'(.*)\'$ ]]; then v=${BASH_REMATCH[1]}; fi
    [ -n "${!k+set}" ] || export "$k=$v"
  done < "$FORGE_CONF"
fi

# FORGE_RECIPE, the daily recipe: its framework sets FORGE_FW, so the loop compiles and times on what serving runs (a
# FORGE_FW that disagrees with it stops here). The AITER is stack.json's whatever the recipe's "aiter" key says
# (FORGE_AITER=stack, the default; the image's own only with FORGE_AITER=image): the images' own AITER and stack.json's
# are one source (1bba3f6f: every .py / .csv / .json alike), the image's with its modules built
if [ -n "${FORGE_RECIPE:-}" ]; then
  rfw=$(python3 -c "import json, sys; c = ' '.join(json.load(open(sys.argv[1]))['launch']['command']); print('vllm' if 'vllm' in c else 'sglang')" "$FORGE_RECIPE") \
    || { echo "cannot read FORGE_RECIPE $FORGE_RECIPE" >&2; exit 2; }
  [ -z "${FORGE_FW:-}" ] || [ "$FORGE_FW" = "$rfw" ] || { echo "FORGE_FW=$FORGE_FW but the recipe serves $rfw ($FORGE_RECIPE)" >&2; exit 2; }
  export FORGE_FW=$rfw
fi
LLM=${FORGE_LLM:-copilot} FW=${FORGE_FW:-sglang}
[[ ${FORGE_MFMA_MODE:-gate} =~ ^(log|gate)$ ]] || { echo "FORGE_MFMA_MODE must be log or gate" >&2; exit 2; }
[[ ${FORGE_BACKEND:-flydsl} =~ ^(flydsl|triton|gluon)$ ]] || { echo "FORGE_BACKEND must be flydsl, triton or gluon" >&2; exit 2; }
[ "${FORGE_BACKEND:-flydsl}" = flydsl ] || [ -n "${FORGE_WHY_NOT_FLYDSL:-}" ] || {
  echo "FORGE_BACKEND=$FORGE_BACKEND: say why not FlyDSL in FORGE_WHY_NOT_FLYDSL (the FlyDSL feature the kernel needs and FlyDSL lacks)" >&2
  exit 2
}
[[ ${FORGE_AITER:-stack} =~ ^(stack|image)$ ]] || { echo "FORGE_AITER must be stack or image" >&2; exit 2; }
[[ $LLM =~ ^(copilot|gateway)$ ]] || { echo "FORGE_LLM must be copilot or gateway, not '$LLM'" >&2; exit 2; }
[[ $FW =~ ^(sglang|vllm)$ ]] || { echo "FORGE_FW must be sglang or vllm, not '$FW'" >&2; exit 2; }
if [ "$LLM" = copilot ]; then
  MODEL=${FORGE_MODEL:-copilot-claude-opus-5-5} ENV_NAME=${FORGE_ENV_NAME:-copilot-env.sh}
else
  MODEL=${FORGE_MODEL:-} ENV_NAME=${FORGE_ENV_NAME:-llm-env.sh}
fi
[[ $ENV_NAME =~ ^[A-Za-z0-9._-]+$ ]] || { echo "FORGE_ENV_NAME is a file name in /dev/shm, not '$ENV_NAME'" >&2; exit 2; }
PREFIX=${FORGE_PREFIX:-forge_} CB=${FORGE_BRIDGE_NAME:-forge_bridge}
PORT=${FORGE_BRIDGE_PORT:-18766} BRUN=${FORGE_BRIDGE_RUN:-/dev/shm/forge-bridge}
IMG=${FORGE_IMG:-} BUNDLE=${FORGE_BUNDLE:-}
read -ra GL <<< "${FORGE_GPULOCK:-}"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "${P:-/dev/null}"; }
die() { say "FAILED: $*"; exit 1; }
usage() { awk 'NR > 1 { if (!/^#/) exit; print }' "$0"; exit 2; }
need() {  # the settings a verb cannot go without, all named at once, before anything starts
  local v miss=()
  for v; do [ -n "${!v:-}" ] || miss+=("$v"); done
  [ ${#miss[@]} = 0 ] && return
  echo "launcher.sh: set ${miss[*]} (the header of $0 says what each is; FORGE_TREE can be --tree)" >&2
  exit 2
}
pinned() {  # the image by digest, the bundle a file
  [[ $IMG == *@sha256:* ]] || { echo "FORGE_IMG must be pinned by digest (image@sha256:...)" >&2; exit 2; }
  [ -z "$BUNDLE" ] || [ -f "$BUNDLE" ] || { echo "FORGE_BUNDLE=$BUNDLE is not a file" >&2; exit 2; }
}
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2> /dev/null)" = true ]; }

bridge() {
  if running "$CB"; then say "bridge container $CB up (reused)"; return; fi
  ss -ltn 2> /dev/null | grep -q "127.0.0.1:$PORT " && die "port $PORT is taken on $(hostname) by something other than $CB"
  docker rm -f "$CB" > /dev/null 2>&1
  # Non-Copilot models are sent nowhere: the bridge's default upstream is replaced by a closed port.
  docker run -d --name "$CB" --network host --cpus 2 -v "$FORGE_BRIDGE_DIR:/bridge:ro" \
    -e COPILOT_BRIDGE_PORT="$PORT" -e COPILOT_BRIDGE_RUN="$BRUN" -e COPILOT_BRIDGE_MODEL="$MODEL" \
    -e COPILOT_BRIDGE_DEFAULT_UPSTREAM=https://127.0.0.1:9/ \
    --entrypoint bash "$IMG" -c 'trap "exit 0" TERM; while :; do sleep 3600 & wait $!; done' > /dev/null \
    || die "docker run $CB"
  docker exec "$CB" sh -c 'command -v openssl curl setsid > /dev/null && [ -x /bridge/node/bin/node ]' \
    || die "$CB lacks openssl/curl/setsid or /bridge/node"
  say "BRIDGE_CONTAINER_UP $CB on $(hostname). Next: send the bridge its key with the deployment's own tool"
}
bridge_serving() { docker exec "$CB" sh -c "curl -sf -m 3 http://127.0.0.1:$PORT/health > /dev/null && [ -s $BRUN/env.sh ]" 2> /dev/null; }

if [ "${1:-}" = bridge ]; then
  [ "$LLM" = copilot ] || { echo "FORGE_LLM=gateway runs no bridge: pipe the agent's env with the env verb" >&2; exit 2; }
  need FORGE_IMG FORGE_BRIDGE_DIR
  pinned
  bridge
  exit
fi
[ $# -ge 4 ] || usage
TAG=$1 GPU=$2 REGIME=$3 ACT=$4
shift 4
# <gpu>: one card, or several comma-separated for an op that runs on several ranks (its forge times every rank)
[[ $TAG =~ ^[a-z0-9_]+$ && $GPU =~ ^[0-7](,[0-7])*$ ]] || { echo "bad tag '$TAG' or gpu '$GPU'" >&2; exit 2; }
need FORGE_SHARED FORGE_WORK
N=${FORGE_SHARED%/}
[[ $REGIME == "$N"/*.json && -f $REGIME ]] \
  || { echo "the regime $REGIME is not a .json file under FORGE_SHARED ($N), which the container sees" >&2; exit 2; }
# FORGE_FAMILY: the family's other regimes (comma-separated, each a .json under FORGE_SHARED), one contract at other
# shapes: the loop scores one kernel on every regime's workloads at once (forge_task prepare's --schema-file, again)
for r in ${FORGE_FAMILY:+${FORGE_FAMILY//,/ }}; do
  [[ $r == "$N"/*.json && -f $r ]] \
    || { echo "the family's regime $r is not a .json file under FORGE_SHARED ($N), which the container sees" >&2; exit 2; }
done
# FORGE_SERVED_ROUTES and FORGE_SERVED_HITS: serving's routes, which the container reads, so under FORGE_SHARED
[ -z "${FORGE_SERVED_ROUTES:-}" ] || [[ ${FORGE_SERVED_ROUTES%/} == "$N"/* && -d ${FORGE_SERVED_ROUTES%/}/ids ]] \
  || { echo "FORGE_SERVED_ROUTES $FORGE_SERVED_ROUTES is not a route capture (with ids/) under FORGE_SHARED ($N)" >&2; exit 2; }
[ -z "${FORGE_SERVED_HITS:-}" ] || [[ $FORGE_SERVED_HITS == "$N"/*.json && -f $FORGE_SERVED_HITS ]] \
  || { echo "FORGE_SERVED_HITS $FORGE_SERVED_HITS is not a .json file under FORGE_SHARED ($N)" >&2; exit 2; }
[[ ${FORGE_SERVED_SETS:-6} =~ ^[1-9][0-9]*$ ]] || { echo "FORGE_SERVED_SETS must be a positive integer" >&2; exit 2; }
KDIR=${REGIME%.json}.kernel TREE=${FORGE_TREE:-} KFROM=''
C=$PREFIX$TAG T=$N/$TAG B=${FORGE_WORK%/}/$TAG
RUN=$T/run P=$T/progress
END='' MAXH='' NOW='' PREP='' REASON='' SEARCH='' CKPT=''
while [ $# -gt 0 ]; do
  case $1 in
    --search-hours) SEARCH=$2; shift 2 ;;
    --end) END=$2; shift 2 ;;
    --kernel) KDIR=$2; shift 2 ;;
    --kernel-from) KFROM=$2; shift 2 ;;
    --tree) TREE=$2; shift 2 ;;
    --max-hours) MAXH=$2; shift 2 ;;
    --now) NOW=1; shift ;;
    --prepare-only) PREP=1; shift ;;
    --reason) REASON=$2; shift 2 ;;
    --checkpoint) CKPT=$2; shift 2 ;;
    *) echo "unknown $1" >&2; exit 2 ;;
  esac
done
if [ -n "$KFROM" ]; then  # a brief's next step from the step before's kept kernel: that tag's workspace
  KFROM=$N/$KFROM/run/workspace
  [ -f "$KFROM/kernel.py" ] || { echo "--kernel-from: no kept kernel (kernel.py) in $KFROM" >&2; exit 2; }
fi
if [ -n "$SEARCH" ]; then  # search H hours: the loop's --max-hours H, and the end that covers it and its two ends
  [ -z "$END$MAXH" ] || { echo "--search-hours sets --max-hours and the end: give it alone" >&2; exit 2; }
  # shellcheck disable=SC2015  # the message and exit where either test fails
  [[ $SEARCH =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v h="$SEARCH" 'BEGIN { exit !(h >= 1) }' \
    || { echo "--search-hours $SEARCH: the hours the loop searches, 1 or more" >&2; exit 2; }
  MAXH=$SEARCH
  END=$(date -u -d "+$(awk -v h="$SEARCH" 'BEGIN { printf "%d", h * 60 + 50 }') minutes" +%Y-%m-%dT%H:%M:%S)
  job=$([ -n "${SLURM_JOB_ID:-}" ] && squeue -j "$SLURM_JOB_ID" -h -o %e 2> /dev/null)
  if [[ $job =~ ^20[0-9-]+T[0-9:]+ ]] && [[ $job < $END ]]; then
    echo "the job ends at $job UTC, before the search's end $END (${SEARCH} h + 50 min): fewer --search-hours or a longer job" >&2
    exit 2
  fi
  echo "search ${SEARCH} h: the loop's --max-hours $SEARCH, the run done by $END UTC (${SEARCH} h + 50 min); judge the checkpoint after LOOP_ENDED, by the best" >&2
fi
# the container's own rule (container.sh step 4), read before anything starts: the loop's hours are the end less 20
# minutes, and under 1.0 the container stops at once (mm_oproj3, 12-15: its prepare passed, the loop was refused, the
# card idle meanwhile)
# an --end with no zone is UTC; one with Z or an offset (+08:00) is what it says
end_with_zone() { [[ $1 =~ (Z|[+-][0-9]{2}:?[0-9]{2})$ ]] && echo "$1" || echo "${1}Z"; }
loop_hours() {
  local h
  h=$(awk -v s="$(($(date -u -d "$(end_with_zone "$1")" +%s) - $(date -u +%s)))" 'BEGIN { printf "%.1f", int((s / 3600 - 1 / 3) * 10) / 10 }')
  awk -v h="$h" 'BEGIN { exit !(h >= 1.0) }' && return 0
  echo "only $h h of loop before $1 (the end less 20 minutes; the loop needs 1.0): a later --end, or --max-hours" \
    "1.0 (the loop then ends about $(date -u -d '+80 minutes' +%H:%M) UTC, past this end; 30 minutes of it the" \
    "finalize's)" >&2
  return 1
}
if [ -n "$END" ] && [ -z "$MAXH$PREP" ] && [[ $ACT == start || $ACT == --resume ]]; then
  loop_hours "$END" || exit 2
fi
if [[ $ACT == start || $ACT == --resume ]]; then  # the time boxes, whole seconds: a word or a 0 would reach the loop's flag
  for v in FORGE_SESSION_SEC FORGE_PROFILE_SEC; do
    [[ ${!v:-60} =~ ^[0-9]+$ ]] && [ "${!v:-60}" -ge 60 ] || { echo "$v=${!v}: whole seconds, 60 or more" >&2; exit 2; }
  done
  [[ ${FORGE_START_MIN:-0.98} =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "FORGE_START_MIN=$FORGE_START_MIN: a number (0.98)" >&2; exit 2; }
  case ${FORGE_PMC:-start} in start | keep | off) ;; *) echo "FORGE_PMC=$FORGE_PMC: start, keep or off" >&2; exit 2 ;; esac
fi
if [ -n "$CKPT" ]; then
  [[ $CKPT =~ ^[0-9]+(\.[0-9]+)?:[0-9]+(\.[0-9]+)?(:[0-9]+)?$ ]] || { echo "--checkpoint MIN:LINE[:N], not $CKPT" >&2; exit 2; }
  [ -z "$PREP" ] || { echo "--checkpoint with --prepare-only: a prepare-only runs no loop to check" >&2; exit 2; }
fi
FORGE_TREE=$TREE AGENT=()  # what the agents' backend needs (--prepare-only runs no agent)
if [ -z "$PREP" ]; then
  if [ "$LLM" = copilot ]; then AGENT=(FORGE_BRIDGE_DIR); else AGENT=(FORGE_MODEL); fi
fi
case $ACT in
  start | --resume)
    need FORGE_IMG FORGE_BUNDLE FORGE_GPULOCK FORGE_OWNER FORGE_TREE FORGE_HYPERLOOM_TGZ FORGE_CLAUDE_BIN "${AGENT[@]}"
    pinned
    # a new run names the recipe its op is delivered under: the AITER and FlyDSL the loop compiles and times on
    # follow it, and none is taken by default (a resume keeps what its start was given)
    ;;
  stress) need FORGE_IMG FORGE_BUNDLE FORGE_GPULOCK FORGE_OWNER FORGE_TREE; pinned ;;
  stop | status | env | _pipe_env) ;;
  *) usage ;;
esac
mkdir -p "$T/logs" "$B"

# The agent's env goes into the forge container's /dev/shm through a pipe: never on disk, a command line or a log.
bridge_env() { docker exec "$CB" cat "$BRUN/env.sh"; }
cmd_env() { bash -c "$FORGE_ENV_CMD" 2> /dev/null; }
put_env() {  # $1 prints the env; written to /dev/shm/<name>.new in the container, renamed into place only whole
  local shm=/dev/shm/$ENV_NAME
  local -a rc
  "$1" | docker exec -i "$C" sh -c "umask 077; cat > $shm.new"
  rc=("${PIPESTATUS[@]}")
  if [ "${rc[0]}" = 0 ] && [ "${rc[1]}" = 0 ] && docker exec "$C" sh -c "[ -s $shm.new ] && mv $shm.new $shm"; then
    return 0
  fi
  docker exec "$C" rm -f "$shm.new" 2> /dev/null
  return 1
}

pipe_env() {  # after start/--resume, in the background: the bridge's env (copilot) or FORGE_ENV_CMD's (gateway)
  local i src=cmd_env
  [ "$LLM" = copilot ] && src=bridge_env
  for i in $(seq 1 360); do
    if running "$C" && { [ "$LLM" = gateway ] || bridge_serving; }; then
      if put_env "$src"; then say "ENV_PIPED into $C"; return 0; fi
      if [ "$LLM" = gateway ]; then
        say "FORGE_ENV_CMD gave no env: pipe it by hand (<command> | bash $0 $TAG $GPU $REGIME env)"
        return 1
      fi
    fi
    [ "$i" = 2 ] && say "waiting for $C$([ "$LLM" = copilot ] && echo " and the bridge's key (the deployment's own tool)")"
    sleep 10
  done
  say "no agent env after 60 min"
}

env_in() {  # the env verb: stdin, the agent's env file, into the running container
  [ -t 0 ] && { echo "pipe the agent's env file in: <command printing it> | bash $0 $TAG $GPU $REGIME env" >&2; exit 2; }
  local i
  for i in $(seq 1 360); do
    running "$C" && break
    [ "$i" = 1 ] && say "env: waiting for $C"
    sleep 10
  done
  running "$C" || die "env: $C did not start within 60 min"
  put_env cat || die "env: no env piped into $C (an empty or failed input)"
  say "ENV_PIPED into $C (env verb)"
}

hazard_src() {  # the mfma-hazard scan the keep gate runs: beside this script in a template folder, one up in the skill
  if [ -f "$HERE/mfma_hazard.py" ]; then echo "$HERE/mfma_hazard.py"; else echo "$HERE/../mfma_hazard.py"; fi
}

ranks_devices_ok() {  # <tree>: its forge_task driver gives validate a device a rank, as an op on several cards needs
  # (the skill's: --devices 0-<ranks - 1>); main's gives --devices 0 whatever the ranks, and prepare then stops at
  # "cannot supply N resources" (an 8-rank forge, 12-14). Says why on stderr where it does not
  python3 - "$1/harness/scripts/forge_task/assets/aklr_forge_driver.py" << 'PY'
import sys
from pathlib import Path

driver = Path(sys.argv[1])
if not driver.is_file():
    sys.exit(f"the tree has no {driver.name} under harness/scripts/forge_task/assets")
text = driver.read_text()
at = text.find('"--devices"')
if at < 0:
    sys.exit(f"its {driver.name} gives validate no --devices")
given = text[at + len('"--devices"') :].split(",", 2)[1].strip()
if "ranks" not in given:
    sys.exit(f"its {driver.name} gives validate --devices {given} whatever the op's ranks")
PY
}

clone() {  # this tag's own AKLR clone, at a fixed path the driver names, from the bundle
  local A=$B/aklr op
  local -a G=(git -c 'safe.directory=*')
  if [ ! -d "$A/.git" ]; then
    { "${G[@]}" init -q "$A" && "${G[@]}" -C "$A" fetch -q "$BUNDLE" "refs/heads/$TREE:refs/heads/$TREE" \
      && "${G[@]}" -C "$A" checkout -q "$TREE"; } || { rm -rf "$A"; die "AKLR clone of $TREE from the bundle"; }
    "${G[@]}" -C "$A" config user.name "${FORGE_GIT_NAME:-forge}"
    "${G[@]}" -C "$A" config user.email "${FORGE_GIT_EMAIL:-forge@localhost}"
  fi
  [ "$("${G[@]}" -C "$A" branch --show-current)" = "$TREE" ] \
    || die "$A holds $("${G[@]}" -C "$A" branch --show-current), not $TREE (move it away)"
  case $REGIME in  # a regime laid out as the tree: its op folder is there
    */aklr/plugins/*)
      op=aklr/plugins/${REGIME##*/aklr/plugins/} op=${op%%/impls/*}
      [ -d "$A/$op" ] || die "$TREE has no op folder for $REGIME" ;;
  esac
}

start() {
  local mode=$1 book bus booksrc='' bookat="the tree's"
  local -a bookmount=()
  running "$C" && die "$C is already running"
  if [ "$mode" = start ]; then
    if [ -n "$KFROM" ]; then  # the workspace less the task's own driver, which prepare refuses in a starting kernel
      { rm -rf "$B/start" && mkdir -p "$B/start" && cp "$KFROM"/*.py "$B/start/" && rm -f "$B/start/driver.py"; } \
        || die "starting kernel from $KFROM"
      KDIR=$B/start
    fi
    case $KDIR in
      *.tgz)
        { rm -rf "$B/start" && mkdir -p "$B/start" && tar xzf "$KDIR" -C "$B/start"; } || die "starting kernel $KDIR"
        KDIR=$(find "$B/start" -name kernel.py -printf '%h\n' | head -1) ;;
    esac
    [ -f "$KDIR/kernel.py" ] || die "no starting kernel (kernel.py) in '$KDIR'"
    [[ $KDIR == "$N"/* || $KDIR == "$B"/* ]] || die "the starting kernel $KDIR is outside $N and $B: the container cannot see it"
  fi
  [ "$mode" = resume ] && [ ! -x "$RUN/forge_loop_resume.sh" ] && die "--resume, but no prepared run at $RUN"
  [ "$mode" = start ] && [ -e "$RUN/forge_loop.sh" ] && die "$RUN is already prepared: use --resume (or move it away)"
  clone
  if [[ $GPU == *,* ]]; then  # an op on several ranks: validate needs a device a rank
    why=$(ranks_devices_ok "$B/aklr" 2>&1) \
      || die "GPUs $GPU (an op on several ranks), but the tree $TREE: $why; prepare would stop at 'cannot supply N resources': give --tree a branch whose forge_task gives validate a device a rank (the skill's)"
  fi
  mkdir -p "$B/forge" || die "$B/forge"
  [ -d "$B/forge/Hyperloom" ] || tar xzf "$FORGE_HYPERLOOM_TGZ" -C "$B/forge" || die "Hyperloom from $FORGE_HYPERLOOM_TGZ"
  [ -d "$B/forge/Hyperloom" ] || die "$FORGE_HYPERLOOM_TGZ holds no Hyperloom/"
  { cp "$FORGE_CLAUDE_BIN" "$B/forge/claude" && chmod +x "$B/forge/claude" \
    && cp "$HERE/container.sh" "$HERE/book_check.py" "$HERE/book_prep.py" "$HERE/book_rule_msg.txt" \
      "$HERE/book_errata.txt" "$HERE/accuracy_round.py" "$HERE/pmc_round.py" "$HERE/start_vs_served.py" "$HERE/stack_aiter.sh" "$HERE/mfma_gate.py" "$(hazard_src)" "$(dirname "$(hazard_src)")/mfma_hazard_exceptions.json" "$B/"; } \
    || die "claude, container.sh, the book's files, accuracy_round.py, pmc_round.py, start_vs_served.py, stack_aiter.sh, mfma_gate.py, mfma_hazard.py and its exceptions into $B"
  if [ -z "$MAXH$PREP" ]; then
    [ -n "$END" ] || END=$(squeue -j "${SLURM_JOB_ID:?no SLURM_JOB_ID: give --end or --max-hours}" -h -o %e 2> /dev/null)
    [[ $END =~ ^20[0-9-]+T[0-9:]+ ]] || die "no job end time (got '$END'): give --end or --max-hours"
    loop_hours "$END" || exit 2
  fi
  if [ -z "$PREP" ] && [ "$LLM" = copilot ]; then bridge; fi  # --prepare-only runs no agent
  if [ -n "${FORGE_BOOKSNAP:-}" ]; then  # the book at a fixed commit, in place of the tree's own
    book=$(readlink -f "$FORGE_BOOKSNAP")
    [ -f "$book/kernel-optimization-book/SKILL.md" ] || die "no book copy at $FORGE_BOOKSNAP"
    bookmount=(-v "$book:/book:ro") booksrc=/book bookat=$(cat "$book/COMMIT" 2> /dev/null || echo "$book")
  fi
  bus=  # each card's PCI bus, in --gpu's order: the container checks it sees exactly these
  for g in ${GPU//,/ }; do
    b=$(rocm-smi --showbus -d "$g" 2> /dev/null | grep -oiE '[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]' | head -1)
    bus=${bus:+$bus,}${b:-?}
  done
  say "START $mode $TAG on $(hostname) job ${SLURM_JOB_ID:-?}: GPU $GPU bus ${bus:-?}, $IMG ($FW stack), tree $TREE" \
    "from $BUNDLE, regime $REGIME, end ${END:-} max-hours ${MAXH:-auto}, agents ${MODEL:-none} ($LLM), book $bookat"
  setsid nohup "${GL[@]}" run --gpus "$GPU" --owner "$FORGE_OWNER" --purpose "forge-loop $TAG" --cleanup "docker rm -f $C" -- \
    docker run --name "$C" --network host --ipc private --shm-size 32g --cpus 24 ${FORGE_CPUSET:+--cpuset-cpus "$FORGE_CPUSET"} --memory 1900g \
      --device /dev/kfd --device /dev/dri --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
      -e HIP_VISIBLE_DEVICES="$GPU" -e FORGE_GPU="$GPU" -e EXPECT_BUS="${bus:-}" -e FORGE_MODE="$mode" -e TAG="$TAG" \
      -e END_UTC="${END:-}" -e MAX_HOURS="${MAXH:-}" -e PREPARE_ONLY="${PREP:-}" -e B="$B" -e T="$T" -e N="$N" \
      -e REGIME="$REGIME" -e FORGE_FAMILY="${FORGE_FAMILY:-}" -e KDIR="$KDIR" -e FORGE_FW="$FW" -e BOOKSRC="$booksrc" -e FORGE_LLM="$LLM" \
      -e FORGE_BACKEND="${FORGE_BACKEND:-flydsl}" -e FORGE_WHY_NOT_FLYDSL="${FORGE_WHY_NOT_FLYDSL:-}" \
      -e FORGE_FLYDSL_MIN="${FORGE_FLYDSL_MIN:-0.5}" -e FORGE_MFMA_MODE="${FORGE_MFMA_MODE:-gate}" -e FORGE_MFMA_ALLOW="${FORGE_MFMA_ALLOW:-}" \
      -e FORGE_START_MIN="${FORGE_START_MIN:-0.98}" -e FORGE_START_ALLOW="${FORGE_START_ALLOW:-}" \
      -e FORGE_SERVED_MAKER="${FORGE_SERVED_MAKER:-}" -e FORGE_ROWS="${FORGE_ROWS:-}" -e FORGE_PMC="${FORGE_PMC:-}" -e FORGE_NULL_PAIRS="${FORGE_NULL_PAIRS:-}" \
      -e FORGE_SESSION_SEC="${FORGE_SESSION_SEC:-}" -e FORGE_PROFILE_SEC="${FORGE_PROFILE_SEC:-}" \
      -e FORGE_SERVED_ROUTES="${FORGE_SERVED_ROUTES:-}" -e FORGE_SERVED_HITS="${FORGE_SERVED_HITS:-}" \
      -e FORGE_SERVED_SETS="${FORGE_SERVED_SETS:-}" \
      -e FORGE_SERVED_ROUNDS="${FORGE_SERVED_ROUNDS:-}" -e FORGE_MAX_LAUNCHES="${FORGE_MAX_LAUNCHES:-}" \
      -e FORGE_BASELINE_GATE="${FORGE_BASELINE_GATE:-}" -e FORGE_NONDETERMINISTIC="${FORGE_NONDETERMINISTIC:-}" \
      -e FORGE_SLICE_GATE="${FORGE_SLICE_GATE:-}" -e FORGE_SLICE_DRIFT_DB="${FORGE_SLICE_DRIFT_DB:-}" \
      -e FORGE_AITER="${FORGE_AITER:-stack}" \
      -e FORGE_MODEL="$MODEL" -e FORGE_ENV_NAME="$ENV_NAME" -e FORGE_BRIDGE_PORT="$PORT" \
      -v "$B:$B" -v "$N:$N" "${bookmount[@]}" -w "$B" --entrypoint bash "$IMG" "$B/container.sh" \
    > "$T/logs/container_$(date -u +%m%d_%H%M).log" 2>&1 < /dev/null &
  say "gpulock pid $!; GPU $GPU taken as soon as it is free (fillers give it up)"
  [ -n "$PREP" ] && return
  if [ -n "$CKPT" ]; then  # the checkpoint started with the run, on the host, the same settings' stop
    IFS=: read -r cmin cline cn <<< "$CKPT"
    setsid nohup python3 "$HERE/checkpoint.py" --dashboard "$RUN/workspace/forge_experiments/dashboard.json" \
      --progress "$P" --due-minutes "$cmin" --line "$cline" ${cn:+--no-keep "$cn"} \
      ${FORGE_CHECKPOINT_WEIGHTS:+--weights "$FORGE_CHECKPOINT_WEIGHTS"} --log "$T/checkpoint.log" \
      --stop "bash $0 $TAG $GPU $REGIME stop --reason" > /dev/null 2>&1 < /dev/null &
    say "CHECKPOINT pid $!: at $cmin min under ${cline}x stops it${cn:+, or $cn rounds in a row without a KEEP}${FORGE_CHECKPOINT_WEIGHTS:+, weights $FORGE_CHECKPOINT_WEIGHTS} ($T/checkpoint.log)"
  fi
  if [ "$LLM" = copilot ] || [ -n "${FORGE_ENV_CMD:-}" ]; then
    setsid nohup bash "$0" "$TAG" "$GPU" "$REGIME" _pipe_env > /dev/null 2>&1 < /dev/null &
  else
    say "the agent's env: pipe it into $C (<the deployment's command printing it> | bash $0 $TAG $GPU $REGIME env)"
  fi
}

stop() {
  [ -n "$REASON" ] && say "STOP_REASON $TAG: $REASON"
  if [ -n "$NOW" ]; then
    docker exec "$C" chmod -R a+rX "$RUN/workspace/forge_experiments" "$RUN/aklr_validate" 2> /dev/null
    if docker exec "$C" sh -c "touch $RUN/workspace/.stop; [ -s $RUN/forge_loop.pid ] && kill -- -\$(cat $RUN/forge_loop.pid)"; then
      say "STOP --now $TAG: killed the loop's process group"
    else
      say "STOP --now $TAG: no loop to kill"
    fi
    for _ in $(seq 1 12); do running "$C" || break; sleep 5; done
    docker rm -f "$C" > /dev/null 2>&1
    say "$C removed; GPU $GPU released"
  else
    # .stop an empty directory (a .stop file made while one of KernelForge's read-only sessions is open is deleted as
    # it ends), and the round in progress the last that may run: container.sh's stop_guard ends a later round at its
    # start. No round started yet: .stop alone, which the first round's look finds
    local last
    last=$(docker exec "$C" grep -h '"type": "iteration_started"' "$RUN/workspace/forge_experiments/events.jsonl" 2> /dev/null \
      | grep -o '"iter": [0-9]*' | grep -o '[0-9]*$' | sort -n | tail -1)
    docker exec "$C" sh -c "[ -e $RUN/workspace/.stop ] || mkdir $RUN/workspace/.stop" || { say "STOP $TAG: no loop to stop"; return; }
    if [ -n "$last" ]; then
      docker exec "$C" sh -c "[ -s $RUN/stop_after ] || { echo '$last the operator stop' > $RUN/stop_after.new && mv -f $RUN/stop_after.new $RUN/stop_after; }"
    fi
    say "STOP $TAG after the current round${last:+ ($last)} (.stop)"
  fi
}

stress_run() {
  # driver.py --stress on the run's workspace as the session left it (after forge-finalize), on this tag's GPU, in a
  # container of its own with the loop's stack. ROCPROFILER_REGISTER_ENABLED=0 on that one command: where torch
  # registers a rocprofiler tool as it loads (torch 2.13, vLLM 0.34's image), the tool intercepts every HIP queue and
  # drops the CU masks and priorities the stress streams are made with, so a 16-CU stream runs on every CU. The loop
  # keeps the tool (its analysis agent's rocprofv3). A log with a queue-intercept line is INVALID, whatever it says.
  running "$C" && die "$C is running: stop the loop first"
  [ -f "$RUN/workspace/driver.py" ] || die "no prepared run at $RUN"
  clone
  local L
  L=$T/logs/stress_$(date -u +%m%d_%H%M).log
  say "STRESS $TAG on GPU $GPU, $IMG: $L (launcher.sh ... status gives its verdict)"
  setsid nohup "${GL[@]}" run --gpus "$GPU" --owner "$FORGE_OWNER" --purpose "forge stress $TAG" --cleanup "docker rm -f ${C}_stress" -- \
    docker run --rm --name "${C}_stress" --network host --ipc private --shm-size 32g --cpus 24 ${FORGE_CPUSET:+--cpuset-cpus "$FORGE_CPUSET"} \
      --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined \
      -e HIP_VISIBLE_DEVICES="$GPU" -e PIP_BREAK_SYSTEM_PACKAGES=1 -e PIP_DISABLE_PIP_VERSION_CHECK=1 \
      -e FLYDSL_RUNTIME_CACHE_DIR="$B/flydsl_cache" -v "$B:$B" -v "$N:$N" -w "$B" --entrypoint bash "$IMG" -c "
        git config --global --add safe.directory '*'
        [ -f '$T/env.sh' ] && . '$T/env.sh'
        { { [ '${FORGE_AITER:-stack}' != stack ] || { export AITER_JIT_DIR='$B/cache/aiter-jit' && bash '$B/stack_aiter.sh' '$B/aklr' '$B/cache'; }; } \
          && (cd '$B/aklr' && bash scripts/install_aklr.sh '$B/cache' $FW image) && (cd '$B/aklr' \
            && SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+forge python3 -m pip install -q --no-deps --no-build-isolation -e .); } \
          > '$T/logs/install_stress.log' 2>&1 || { echo STRESS_INSTALL_FAILED; exit 1; }
        cd '$RUN/workspace' && ROCPROFILER_REGISTER_ENABLED=0 timeout 30m python3 driver.py --stress
        echo rc=\$?" \
    > "$L" 2>&1 < /dev/null &
}

stress_verdict() {  # the newest stress log's verdict
  local L
  # shellcheck disable=SC2012  # the logs' names are ours: stress_<MMDD_HHMM>.log
  L=$(ls -t "$T"/logs/stress_*.log 2> /dev/null | head -1)
  [ -n "$L" ] || { echo "no stress run"; return; }
  if grep -q 'queue-intercept' "$L"; then echo "INVALID: queue-intercept in $L (the CU masks did not hold)"
  elif grep -q '^stress: PASS' "$L"; then echo "PASS ($L)"
  elif grep -qE '^stress: FAIL|^STRESS_INSTALL_FAILED' "$L"; then
    echo "FAIL: $(grep -E '^stress: |^STRESS_' "$L" | tail -3 | tr '\n' ' ') ($L)"
  elif grep -q '^rc=' "$L"; then echo "no verdict, $(grep '^rc=' "$L") ($L)"
  else echo "running ($L)"; fi
}

status() {
  tail -n 10 "$P" 2> /dev/null
  echo "--- loop log"; tail -n 6 "$T/logs/forge_loop.log" 2> /dev/null
  echo "--- container"; docker ps --format '{{.Names}} {{.Status}}' | grep -E "^($C|$CB) "
  echo "--- gpulock"
  if [ ${#GL[@]} -gt 0 ]; then "${GL[@]}" status 2> /dev/null | grep -E "^gpu(${GPU//,/|}):"; else echo "(FORGE_GPULOCK not set)"; fi
  if [ "$LLM" = copilot ]; then
    echo "--- bridge"
    if curl -sf -m 3 "http://127.0.0.1:$PORT/health" > /dev/null; then echo "up on $PORT"; else echo down; fi
  else
    echo "--- agent env"
    if docker exec "$C" test -s "/dev/shm/$ENV_NAME" 2> /dev/null; then echo "piped into $C"; else echo "not in $C"; fi
  fi
  echo "--- stress"; stress_verdict
}

case $ACT in
  start) start start ;;
  --resume) start resume ;;
  stop) stop ;;
  status) status ;;
  stress) stress_run ;;
  env) env_in ;;
  _pipe_env) pipe_env ;;
esac
