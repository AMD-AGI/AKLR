#!/bin/bash
# container.sh (adapted from the forge1209 template): the forge container <prefix><tag>'s main process
# (launcher.sh). Installs AKLR (editable, no dependencies: the image's packages stay) on the stack's AITER,
# KernelForge (Hyperloom) and the claude CLI; waits for the agent's env in /dev/shm (piped in by launcher.sh, never
# on disk or a command line); checks claude through the backend (FORGE_LLM: copilot, the node's bridge on
# 127.0.0.1; gateway, an LLM gateway); runs forge_task prepare once (a starting kernel AKLR does not pass ends the
# container with PREPARE_FAILED, no retry); then forge_loop.sh (FORGE_MODE=start) or forge_loop_resume.sh
# (FORGE_MODE=resume) in a process group of its own, and waits for it. The run directory is on shared storage
# ($T/run), so a later job resumes it; the container, and gpulock's hold on the GPU, end with the loop.
# Sourced, it only defines its functions (the tests check the backends' env with llm_env_check, the book per round
# with book_round, the accuracy per round with accuracy_pass, the loop's stop with stop_request and stop_guard).

url_host() {  # a URL's host[:port], without a user, path or query
  local h=${1#*://}
  h=${h%%[/?#]*}
  printf '%s' "${h##*@}"
}

llm_env_check() {  # <copilot|gateway> <bridge port>: the agent's env once its file is sourced; says what is wrong
  # (never a key's value) and returns 1. copilot: the node's bridge at http://127.0.0.1:<port>, no gateway key or
  # header; gateway: a gateway's http(s) address that is not this host, and its key.
  local url=${ANTHROPIC_BASE_URL:-} host
  case $1 in
    copilot)
      [ "$url" = "http://127.0.0.1:$2" ] || { echo "ANTHROPIC_BASE_URL is '$url', not the bridge's http://127.0.0.1:$2"; return 1; }
      [ -z "${ANTHROPIC_API_KEY:-}${ANTHROPIC_CUSTOM_HEADERS:-}" ] || { echo "a gateway key or header is set"; return 1; } ;;
    gateway)
      [[ $url =~ ^https?://[^/?#]+ ]] || { echo "ANTHROPIC_BASE_URL is not an http(s) address of a gateway"; return 1; }
      host=$(url_host "$url")
      case $host in \[*) host=${host%%]*}] ;; *) host=${host%%:*} ;; esac
      case ${host,,} in
        127.* | localhost | localhost.* | 0.0.0.0 | "[::1]" | "[::]" | "")
          echo "ANTHROPIC_BASE_URL is this host ($host): a gateway is not"; return 1 ;;
      esac
      [ -n "${ANTHROPIC_API_KEY:-}${ANTHROPIC_AUTH_TOKEN:-}" ] || { echo "no ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN"; return 1; } ;;
    *) echo "FORGE_LLM is '$1', not copilot or gateway"; return 1 ;;
  esac
}

redact() {  # $1 with the key's value, should an answer quote it, taken out
  local s=$1 k
  for k in "${ANTHROPIC_API_KEY:-}" "${ANTHROPIC_AUTH_TOKEN:-}"; do
    if [ ${#k} -ge 8 ]; then s=${s//"$k"/<key>}; fi
  done
  printf '%s' "$s"
}

# BOOK_BREACHES: the rounds in a row that broke the book rule (book_rule_msg.txt, at the top of the book's SKILL.md);
# BOOK_UNCOPIED: the rounds in a row skipped for want of a copied implementer session
BOOK_BREACHES=0 BOOK_UNCOPIED=0

book_round() {  # <a line of book_check.py>: the round's BOOK_READ, BOOK_MISSED, BOOK_UNNAMED or BOOK_SKIP line in
  # progress. MISSED (the plan named pages, the implementer opened none) and UNNAMED (it named none, none opened) break
  # the rule, and the second such round in a row stops the loop after it (.stop) for a person to look: a rule the
  # loop only records goes unread, as MiniMax-M3.1's MoE forge's rounds 2 and 3 did, the plan's pages named and none
  # opened. A round with no implementer session to judge (SKIP: none ran, the round measured a candidate an earlier
  # lane queued; or none was copied out) neither counts nor resets. A copy that failed is the node's trouble, not
  # the agents': it stops nothing, and the second such round in a row is a BOOK_WARN for the person watching
  local verdict=$1
  [[ $verdict == SKIP* && $verdict == *"no implementer session copied"* ]] && BOOK_UNCOPIED=$((BOOK_UNCOPIED + 1))
  [[ $verdict == SKIP* ]] || BOOK_UNCOPIED=0
  case $verdict in
    READ*) BOOK_BREACHES=0; st "BOOK_READ ${verdict#READ }" ;;
    MISSED*) BOOK_BREACHES=$((BOOK_BREACHES + 1)); st "BOOK_MISSED ${verdict#MISSED } (breach $BOOK_BREACHES in a row)" ;;
    UNNAMED*) BOOK_BREACHES=$((BOOK_BREACHES + 1)); st "BOOK_UNNAMED ${verdict#UNNAMED } (breach $BOOK_BREACHES in a row)" ;;
    SKIP*) st "BOOK_SKIP ${verdict#SKIP }" ;;
    *) return 0 ;;
  esac
  if [ "$BOOK_UNCOPIED" -ge 2 ]; then
    st "BOOK_WARN: $BOOK_UNCOPIED rounds in a row with no implementer session copied out of /root/.claude/projects: the book goes unjudged"
  fi
  if [ "$BOOK_BREACHES" -ge 2 ]; then
    st "BOOK_STOP: two rounds in a row broke the book rule; the loop stops after this round (.stop) for a person to look"
    # (stop_request: the round judged is the last that runs; an earlier request stands)
    local n
    [[ $verdict =~ ^[A-Z]+\ iter\ ([0-9]+): ]] && n=${BASH_REMATCH[1]} \
      || n=$(rounds_started "$RUN/workspace/forge_experiments/events.jsonl")
    stop_request "$n" "the book gate after round $n"
  fi
}

# The loop's stop. KernelForge's forge-loop looks for <workspace>/.stop once a round, at the top of its iteration loop,
# and ends there (force_stop). A .stop FILE made while one of its read-only agent sessions is open (a round's lesson
# summarizer, which starts as the round's result lands, when the book gate fires; orchestration resumes) is deleted as
# that session ends: its workspace guard counts every new file in the workspace, git-ignored ones too, as a protected
# file the session changed, and restores the workspace without it ("[lesson] no summary (WorkspaceSafetyError: the
# read-only session changed the workspace ...)"); the next round's look finds nothing (k31v_kda_pre 12-13: the gate's
# .stop at 15:50:54, the lesson's restore by 15:51:03, two more rounds). So the stop is an empty DIRECTORY, which no
# guard inventories (they list files), and a request, $RUN/stop_after (the last round that may run, and why), to
# which stop_guard holds the loop where the request came after KernelForge had looked.
STOP_POLL=${STOP_POLL:-5} STOP_GRACE=${STOP_GRACE:-120}

rounds_started() {  # <events.jsonl>: the last round the loop has started (0: none yet)
  local n
  n=$(grep -h '"type": "iteration_started"' "$1" 2> /dev/null | grep -o '"iter": [0-9]*' | grep -o '[0-9]*$' | sort -n | tail -1)
  printf '%s\n' "${n:-0}"
}

stop_request() {  # <the last round that may run> <why>: .stop made, and the request kept unless one is already there
  [ -e "$RUN/workspace/.stop" ] || mkdir -p "$RUN/workspace/.stop"
  [ -s "$RUN/stop_after" ] && return 0
  printf '%s %s\n' "$1" "$2" > "$RUN/stop_after.new" && mv -f "$RUN/stop_after.new" "$RUN/stop_after"
}

stop_guard() {  # <the loop's pid, also its process group>: every STOP_POLL s until the loop ends. Once a stop is
  # requested, .stop is put back if it went, and a round past the last one allowed (it started before .stop was there,
  # or found none) ends the loop's process group at its start: TERM, which KernelForge holds off while it publishes a
  # best commit, KILL after STOP_GRACE s. Rounds that ended keep their results: run_state.json is written whole
  # (a rename), events.jsonl a line at a time, so a resume goes on from the last round that ended.
  local pid=$1 last why started i
  while kill -0 "$pid" 2> /dev/null; do
    if [ -s "$RUN/stop_after" ] && read -r last why < "$RUN/stop_after" && [[ $last =~ ^[0-9]+$ ]]; then
      if [ ! -e "$RUN/workspace/.stop" ] && mkdir -p "$RUN/workspace/.stop"; then
        st "STOP_RESTORED .stop, gone from the workspace ($why)"
      fi
      started=$(rounds_started "$RUN/workspace/forge_experiments/events.jsonl")
      if [ "$started" -gt "$last" ]; then
        st "STOP_GUARD round $started started past the last one allowed, $last ($why): its process group ends"
        kill -TERM -- "-$pid" 2> /dev/null
        for ((i = 0; i < STOP_GRACE; i += STOP_POLL)); do
          kill -0 "$pid" 2> /dev/null || return 0
          sleep "$STOP_POLL"
        done
        kill -KILL -- "-$pid" 2> /dev/null
        st "STOP_GUARD the loop outlived TERM by ${STOP_GRACE}s: KILL"
        return 0
      fi
    fi
    sleep "$STOP_POLL"
  done
}

accuracy_pass() {  # each round ended since the last pass: its ACCURACY line in progress (accuracy_round.py, which
  # keeps what it read in $RUN/accuracy_rounds.json; its first call only sets that)
  local line
  while IFS= read -r line; do
    [ -n "$line" ] && st "$line"
  done < <(python3 "$B/accuracy_round.py" "$RUN" 2> /dev/null)
}

pmc_pass() {  # <label>: the hardware counters of the workspace's kernel on every case (pmc_round.py: a rocprofv3 pass a
  # case and counter group, the device's lock taken a pass), a PMC line in progress, and the report as a note in the
  # loop's inbox (a round reads its inbox when it starts: the next one reads the counters of the kernel before it).
  # FORGE_PMC: start (the default: the starting kernel, before the loop), keep (and every kept round's kernel), off
  [ "${FORGE_PMC:-start}" = off ] && return 0
  local line report=$RUN/pmc/$1/report.md inbox=$RUN/workspace/forge_experiments/inbox note
  while IFS= read -r line; do
    [ -n "$line" ] && st "$line"
  done < <(timeout 3600 python3 "$B/pmc_round.py" "$RUN" "$1" 2> /dev/null)
  [ -f "$report" ] || return 0
  note="$(date +%s%N)-$$-$(printf '%06x' "$((RANDOM * RANDOM % 16777216))").md"  # KernelForge's inbox names
  mkdir -p "$inbox" && {
    printf '## Operator note: hardware counters measured on the kernel (%s)\n\n' "$1"
    head -c 6000 "$report"
    printf '\nRead where the kernel waits (its L2 hit rate, its read requests, the waves it keeps in flight, the share of'
    printf ' its wave time spent waiting) before choosing a direction, and say in the plan which counter a change is for.'
    printf ' Scoring, cases and their weights are unchanged.\n'
  } > "$inbox/.note.tmp" && mv "$inbox/.note.tmp" "$inbox/$note"  # atomic: a round never reads half a note
}

pmc_start() {  # before the loop: the starting kernel's counters, label start; a resume runs this again on the kernel the loop
  # had kept by then: a label of its own, the starting kernel's report stays
  if [ -f "$RUN/pmc/start/summary.json" ]; then pmc_pass "resume-$(date -u +%H%M%S)"; else pmc_pass start; fi
}

pmc_keeps() {  # the rounds ended since the last call: with FORGE_PMC=keep, the last kept one's kernel profiled (the
  # rounds that ended together share it), in the background beside the loop; $RUN/pmc_seen holds the rounds read
  [ "${FORGE_PMC:-start}" = keep ] || return 0
  local events=$RUN/workspace/forge_experiments/events.jsonl seen n kept
  [ -f "$events" ] || return 0
  seen=$(cat "$RUN/pmc_seen" 2> /dev/null)
  n=$(grep -c '"iteration_result"' "$events")
  if [ -z "$seen" ]; then echo "$n" > "$RUN/pmc_seen"; return 0; fi  # the loop's first call: what is there is no round's
  [ "$n" -gt "$seen" ] || return 0
  kept=$(python3 - "$events" "$seen" << 'PY'
import json, sys
last, seen = None, int(sys.argv[2])
results = []
for line in open(sys.argv[1]):
    try:
        e = json.loads(line)
    except ValueError:
        continue
    if e.get("type") == "iteration_result":
        results.append(e)
for e in results[seen:]:
    if e.get("decision") == "KEEP":
        last = e.get("iter")
print(last if last is not None else "")
PY
)
  echo "$n" > "$RUN/pmc_seen"
  [ -n "$kept" ] && [ "$kept" -gt 0 ] 2> /dev/null && pmc_pass "keep-$kept"
}

hazard_pass() {  # each kernel the mfma-hazard gate failed, warned at or skipped since the last pass (mfma_gate.py
  # report on $RUN/mfma_hazard.jsonl): an MFMA_HAZARD line in progress, its rules, mode and whether it was held; a
  # gate gone from the driver (a reset to a commit before it): a WARN line, once. Hints stay in the records
  local line
  [ -f "$RUN/mfma_gate/mfma_gate.py" ] || return 0
  while IFS= read -r line; do
    [ -n "$line" ] && st "$line"
  done < <(python3 "$RUN/mfma_gate/mfma_gate.py" report "$RUN" 2> /dev/null)
}

hook_commit() {  # <workspace> <hook>: the hook's change to the task committed as the task's own, as KernelForge refuses
  # to start on uncommitted tracked changes (a direction a hook added to program.md stopped a loop in 20 s); prints a
  # note where there was one
  [ -n "$(git -C "$1" status --porcelain 2> /dev/null)" ] || return 0
  git -C "$1" add -A && git -C "$1" -c user.name=forge_task -c user.email=forge_task@local commit -qm "$2" || return 1
  printf '(its workspace change committed) '
}

[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0
set -uo pipefail
RUN=$T/run A=$B/aklr P=$T/progress
# an op of several ranks is timed on a pool of rank processes that outlive each driver call (forge_task's driver):
# its ranks join their group and build their inputs once, not every round
export FORGE_RANKS_POOL=${FORGE_RANKS_POOL:-1}
# the kernel optimization book forge_task's forge_loop.sh points every agent at (--skill-dir) is the tree's; with
# FORGE_BOOKSNAP launcher.sh mounts another copy (a fixed commit's) read-only at /book, and it replaces the tree's
BOOKSRC=${BOOKSRC:-} BOOK=$A/harness/skills/kernel-optimization-book
LLM=${FORGE_LLM:-copilot} MODEL=${FORGE_MODEL:-} PORT=${FORGE_BRIDGE_PORT:-18766} ENVF=/dev/shm/${FORGE_ENV_NAME:-}
st() { echo "$(date -u +%FT%TZ) [ct $TAG] $*" | tee -a "$P"; }
die() { st "FAILED: $*"; exit 1; }
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export FLYDSL_RUNTIME_CACHE_DIR=$B/flydsl_cache PATH=/root/.local/bin:$PATH
git config --global --add safe.directory '*'
cd /tmp || exit 1
# the tag's own environment, if it has one (the baseline's framework switches)
# shellcheck source=/dev/null
[ -f "$T/env.sh" ] && . "$T/env.sh"

# 0. the cards: HIP_VISIBLE_DEVICES=<gpu> (one card, or several for an op on several ranks) shows exactly those
# devices, in that order, on those GPUs' PCI buses
[ "${HIP_VISIBLE_DEVICES:-}" = "$FORGE_GPU" ] || die "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-} is not $FORGE_GPU"
python3 - << 'PY' || die "the device check"
import os, torch
cards = os.environ["FORGE_GPU"].split(",")
wants = [w.lower() for w in os.environ.get("EXPECT_BUS", "").split(",")] if os.environ.get("EXPECT_BUS") else []
n = torch.cuda.device_count()
assert n == len(cards), f"{n} devices visible, {len(cards)} cards given"
for i, card in enumerate(cards):
    p = torch.cuda.get_device_properties(i)
    want = wants[i] if i < len(wants) else ""
    got = (f"{getattr(p, 'pci_domain_id', 0):04x}:{p.pci_bus_id:02x}:{getattr(p, 'pci_device_id', 0):02x}"
           if hasattr(p, "pci_bus_id") else "")
    assert not (want and want != "?" and got) or want.startswith(got), f"device {i} is on {got}, GPU {card} on {want}"
    print("device", i, p.name, p.gcnArchName, got, "expected", want or "?")
PY
st "0 DEVICE_OK GPU $FORGE_GPU"
if [ -n "$BOOKSRC" ]; then
  [ -f "$BOOKSRC/kernel-optimization-book/SKILL.md" ] || die "no book at $BOOKSRC"
  { rm -rf "$BOOK" && cp -a "$BOOKSRC/kernel-optimization-book" "$BOOK" && chmod -R u+w "$BOOK"; } \
    || die "the book copy into the tree at $BOOK"
  st "0b BOOK $(cat "$BOOKSRC/COMMIT" 2> /dev/null || echo ?) at $BOOK"
else
  [ -f "$BOOK/SKILL.md" ] || die "the tree has no book at $BOOK (give FORGE_BOOKSNAP)"
  st "0b BOOK the tree's own at $BOOK"
fi
# the book made ready before the loop starts (book_prep.py): the book rule (book_rule_msg.txt) at the top of its
# SKILL.md, which every agent carries through --skill-dir and KernelForge puts each session's prompt together from,
# the single implementer's included, and the book's known corrections (book_errata.txt) on the pages they correct. A
# forge-say message reached an implementer only while newer ones left it room in KernelForge's 4000 characters, and a
# SKILL.md changed mid-run reaches a lane's new session, not a prompt put together before. Run again on a resume, it
# adds nothing
what=$(python3 "$B/book_prep.py" "$BOOK" "$B/book_rule_msg.txt" "$B/book_errata.txt") \
  || die "the book rule and corrections into $BOOK: $what"
st "0c BOOK_RULE and corrections in the book: $what"

# 1. the AITER the loop runs on: stack.json's (FORGE_AITER=stack, the default), installed by stack_aiter.sh as main's
# install_aklr.sh installs it for stack (the image's amd-aiter uninstalled first, stack.json's commit from git on the
# image's Triton, then checked: Triton unchanged, the installed copy's git commit stack.json's, `import aiter` that
# copy; its modules built under the cache's aiter-jit), or the image's own (FORGE_AITER=image); then the tree's
# install_aklr.sh on it, AKLR, KernelForge, ruff, claude. Every package already in the image is held at its version.
[ "${FORGE_AITER:-stack}" = stack ] && export AITER_JIT_DIR=$B/cache/aiter-jit
if [ ! -f /root/.forge_installed ]; then
  if [ "${FORGE_AITER:-stack}" = stack ]; then
    bash "$B/stack_aiter.sh" "$A" "$B/cache" > "$T/logs/stack_aiter.log" 2>&1 \
      || die "INSTALL_FAILED: stack.json's AITER ($T/logs/stack_aiter.log: $(grep -a STACK_FAILED "$T/logs/stack_aiter.log" | tail -n 1 | cut -c1-240))"
    st "1a STACK_OK $(grep -a '^STACK ' "$T/logs/stack_aiter.log" | tail -n 1)"
  fi
  # the tree's install_aklr.sh on the AITER now installed (stack.json's, or the image's own): AKLR, its checks
  (cd "$A" && bash scripts/install_aklr.sh "$B/cache" "${FORGE_FW:-sglang}" image) > "$T/logs/install_stack.log" 2>&1 \
    || die "INSTALL_FAILED: install_aklr.sh ${FORGE_FW:-sglang} on the ${FORGE_AITER:-stack} AITER ($T/logs/install_stack.log: $(tail -n 1 "$T/logs/install_stack.log" | cut -c1-160))"
  [ "${FORGE_AITER:-stack}" = stack ] \
    || st "1a AITER_IMAGE the image's amd-aiter $(python3 -c 'from importlib.metadata import version; print(version("amd-aiter"))' 2> /dev/null) (FORGE_AITER=image)"
  python3 -m pip freeze 2> /dev/null | grep -E '^[A-Za-z0-9_.-]+==' > /tmp/image_pins.txt
  (cd "$A" && SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+forge python3 -m pip install -q --no-deps --no-build-isolation -e .) \
    > "$T/logs/pip_aklr.log" 2>&1 || die "pip install -e AKLR ($T/logs/pip_aklr.log)"
  python3 -m pip install -q --no-deps -e "$B/forge/Hyperloom" > "$T/logs/pip_hyperloom.log" 2>&1 || die "pip install -e Hyperloom"
  # KernelForge's [forge] extra without openai-codex (the OpenAI side, unused here)
  python3 -m pip install -q -c /tmp/image_pins.txt "claude-agent-sdk>=0.2.110" "openai>=1.50" "httpx>=0.27" click PyYAML \
    "anthropic>=0.40" markdownify cachetools "ruff==0.15.12" >> "$T/logs/pip_hyperloom.log" 2>&1 \
    || die "KernelForge's dependencies ($T/logs/pip_hyperloom.log)"
  mkdir -p /root/.local/bin && cp "$B/forge/claude" /root/.local/bin/claude && chmod +x /root/.local/bin/claude
  touch /root/.forge_installed
fi
python3 - << 'PY' > "$T/pkgs.txt" || die "imports"
import importlib.metadata as m, aklr, kernelforge.cli, claude_agent_sdk, flydsl
for p in ("torch", "flydsl", "amd-aiter", "vllm", "aklr", "hyperloom-inference_optimizer", "claude-agent-sdk", "ruff"):
    try:
        print(p, m.version(p))
    except Exception:
        print(p, "-")
PY
# a FlyDSL starting kernel needs the FlyDSL it was written for (FORGE_FLYDSL_MIN, 0.5 by default: a 0.4 image's
# returns inside a traced if fall through); a Triton or Gluon one needs none
if [ "${FORGE_BACKEND:-flydsl}" = flydsl ]; then
  python3 - "${FORGE_FLYDSL_MIN:-0.5}" << 'PY' || die "flydsl is older than ${FORGE_FLYDSL_MIN:-0.5}: $(grep flydsl "$T/pkgs.txt")"
import sys

import flydsl

def parts(v):
    return tuple(int(x) for x in v.split("+")[0].split(".")[:3] if x.isdigit())

sys.exit(0 if parts(flydsl.__version__) >= parts(sys.argv[1]) else 1)
PY
fi
# AKLR's AITER provider ops attach through aiter.plugin: on an AITER without it (an image's own, as a recipe with no
# "aiter" key serves) none of them is served, so a provider op forged there could not be delivered
plugin=$(python3 -c 'import importlib.util; print("yes" if importlib.util.find_spec("aiter.plugin") else "no")' 2> /dev/null || echo no)
case "$REGIME" in
  */plugins/aiter/*) [ "$plugin" = yes ] || die "AITER ${FORGE_AITER:-stack} has no aiter.plugin: AKLR's AITER provider ops do not attach on it, and this op is one (FORGE_RECIPE: the recipe it is delivered under)" ;;
esac
python3 -m kernelforge.cli forge-loop --help > /dev/null 2>&1 || die "kernelforge forge-loop --help"
st "1 INSTALL_OK $(tr '\n' ' ' < "$T/pkgs.txt")| AITER ${FORGE_AITER:-stack}, aiter.plugin $plugin | claude $(claude --version 2> /dev/null | head -1)"

# 2. the agent's env (piped in by launcher.sh), checked for its backend, then one claude -p through it; only the
# variables' names are recorded. A --prepare-only start runs no agent and skips it.
if [ "${PREPARE_ONLY:-}" != 1 ]; then
  [ -n "${FORGE_ENV_NAME:-}" ] || die "no FORGE_ENV_NAME (launcher.sh gives it)"
  for _ in $(seq 1 360); do [ -s "$ENVF" ] && break; sleep 10; done
  if [ ! -s "$ENVF" ]; then
    [ "$LLM" = copilot ] && die "no $ENVF after 60 min (the bridge's key: the deployment's own tool)"
    die "no $ENVF after 60 min (pipe it: <command printing the env> | launcher.sh $TAG $FORGE_GPU <regime> env)"
  fi
  unset ANTHROPIC_BASE_URL ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN ANTHROPIC_CUSTOM_HEADERS CLAUDE_CODE_OAUTH_TOKEN
  set -a
  # shellcheck source=/dev/null
  . "$ENVF"
  set +a
  why=$(llm_env_check "$LLM" "$PORT") || die "the agent's env ($ENVF, $LLM): $why"
  export ANTHROPIC_CUSTOM_MODEL_OPTION="$MODEL" ANTHROPIC_CUSTOM_MODEL_OPTION_NAME="$MODEL ($LLM)" \
    ANTHROPIC_CUSTOM_MODEL_OPTION_DESCRIPTION="the forge agents' model, through the $LLM backend" \
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 FORGE_AGENT_CLI=/root/.local/bin/claude
  compgen -e | grep -E '^(ANTHROPIC|CLAUDE)' | sort | tr '\n' ' ' > "$T/agent_env_names.txt"
  out=$(cd /tmp && timeout 240 claude -p "reply with exactly: CLAUDE_OK" --model "$MODEL" 2>&1 | tail -1)
  echo "$out" | grep -q CLAUDE_OK || die "claude through the $LLM backend answered: $(redact "$out" | cut -c1-200)"
  if [ "$LLM" = copilot ]; then
    st "2 BRIDGE_OK claude -p through 127.0.0.1:$PORT ($MODEL); env names: $(cat "$T/agent_env_names.txt")"
  else
    st "2 GATEWAY_OK claude -p through $(url_host "$ANTHROPIC_BASE_URL") ($MODEL); env names: $(cat "$T/agent_env_names.txt")"
  fi
fi

# 3. the task, once; a starting kernel AKLR does not pass stops here, recorded, without a retry
if [ ! -x "$RUN/forge_loop.sh" ]; then
  [ "$FORGE_MODE" = resume ] && die "resume without a prepared run"
  [ -e "$RUN" ] && mv "$RUN" "$RUN.failed_$(date -u +%m%d_%H%M%S)"
  rm -f "$T/PREPARE_FAILED"
  family=(); for r in ${FORGE_FAMILY:+${FORGE_FAMILY//,/ }}; do family+=(--schema-file "$r"); done
  gate=(); [ "${FORGE_BASELINE_GATE:-1}" = 0 ] && gate=(--no-baseline-gate)
  [ "${FORGE_NONDETERMINISTIC:-0}" = 1 ] && gate+=(--allow-nondeterministic)
  [ "${FORGE_SLICE_GATE:-1}" = 0 ] && gate+=(--no-slice-gate)
  [ -n "${FORGE_SLICE_DRIFT_DB:-}" ] && gate+=(--slice-drift-db "$FORGE_SLICE_DRIFT_DB")
  (cd "$A" && python3 harness/scripts/forge_task prepare --schema-file "$REGIME" "${family[@]}" --starting-kernel "$KDIR" --run-dir "$RUN" \
    --aklr-root "$A" --kernel-backend "${FORGE_BACKEND:-flydsl}" ${FORGE_WHY_NOT_FLYDSL:+--why-not-flydsl "$FORGE_WHY_NOT_FLYDSL"} --anchor "$(cat "$T/anchor" 2> /dev/null || echo baseline)" \
    ${FORGE_SERVED_MAKER:+--served-maker "$FORGE_SERVED_MAKER"} ${FORGE_MAX_LAUNCHES:+--max-launches "$FORGE_MAX_LAUNCHES"} \
    ${FORGE_ROWS:+--rows "$FORGE_ROWS"} \
    "${gate[@]}" \
    ${FORGE_SERVED_ROUTES:+--served-routes "$FORGE_SERVED_ROUTES"} ${FORGE_SERVED_HITS:+--served-hits "$FORGE_SERVED_HITS"} \
    ${FORGE_SERVED_SETS:+--served-sets "$FORGE_SERVED_SETS"}) \
    > "$T/logs/prepare.log" 2>&1
  rc=$?
  if [ "$rc" != 0 ]; then
    why=$(grep -E '^error:|aklr_findings:|AKLR does not pass|timed no baseline|Error' "$T/logs/prepare.log" | head -6 | tr '\n' ' ' | cut -c1-400)
    echo "rc=$rc ${why:-see $T/logs/prepare.log}" > "$T/PREPARE_FAILED"
    st "PREPARE_FAILED rc=$rc: ${why:-see $T/logs/prepare.log}; no loop started (fix the starting kernel, then start again)"
    exit 3
  fi
  # a task scored against its starting kernel (serving's inputs, --anchor start) has no baseline.json
  if [ -f "$RUN/baseline.json" ]; then anchor="baseline $(tr -d '\n ' < "$RUN/baseline.json" | cut -c1-240)"; else anchor="anchored at the starting kernel"; fi
  st "3 PREPARED $(grep '^task:' "$T/logs/prepare.log"); $anchor"
fi
# 3b. the tag's own change to the prepared task before its first loop ($T/before_loop.sh, given RUN, T and A), once
if [ -f "$T/before_loop.sh" ] && [ ! -e "$RUN/.before_loop_done" ]; then
  env RUN="$RUN" T="$T" A="$A" timeout 3600 bash "$T/before_loop.sh" > "$T/logs/before_loop.log" 2>&1 \
    || die "before_loop.sh rc=$? ($T/logs/before_loop.log): no loop started"
  committed=$(hook_commit "$RUN/workspace" before_loop.sh) || die "before_loop.sh changed the workspace and the change could not be committed"
  touch "$RUN/.before_loop_done"
  st "3b BEFORE_LOOP_OK $committed$(tail -n 2 "$T/logs/before_loop.log" | tr '\n' ' ' | cut -c1-500)"
fi

# 3c. the mfma-hazard gate (mfma_gate.py with mfma_hazard.py and its known exceptions, beside the run): every FlyDSL
# or Triton candidate the driver checks is read on the CPU for an MFMA whose registers something overwrites while it
# may still read them, its verdict said in the check's output and kept in the candidate's record: fail (c-written,
# LLVM's own rule: over 1,973 ISAs right on validate no false positive and one true one, which validate's 20 dB bound
# passed at 35-38 dB), known (every c-written on a listed exception), warn (scale-written, which Kimi-K3.1's
# layer_post disproved, and c-shifted-in), skip (not read, why said: an image with no HIP driver compiles no Triton
# schema), or pass. FORGE_MFMA_MODE: gate (the default) does not keep a candidate that fails, nor start a loop on a
# start that fails, unless FORGE_MFMA_ALLOW=<why>; log holds nothing. known, warn and skip never hold. Each kept
# candidate is marked in the records (MFMA_HAZARD KEPT). The last word on a kernel is still its bits against the
# reference, or the SQNR bound, on a card
MODE=${FORGE_MFMA_MODE:-gate}
[[ $MODE =~ ^(log|gate)$ ]] || die "MFMA_GATE_FAILED: FORGE_MFMA_MODE=$MODE (log or gate)"
{ mkdir -p "$RUN/mfma_gate" \
  && cp "$B/mfma_gate.py" "$B/mfma_hazard.py" "$B/mfma_hazard_exceptions.json" "$RUN/mfma_gate/" \
  && printf '%s\n' "$MODE" > "$RUN/mfma_gate/mode"; } \
  || die "MFMA_GATE_FAILED: mfma_gate.py, mfma_hazard.py, its exceptions and the mode beside the run"
if [ -n "${FORGE_MFMA_ALLOW:-}" ]; then
  printf '%s\n' "$FORGE_MFMA_ALLOW" > "$RUN/mfma_gate/allow" || die "MFMA_GATE_FAILED: $RUN/mfma_gate/allow"
  st "WARN MFMA_GATE_ALLOW: a c-written failure is recorded, not held, this run: $FORGE_MFMA_ALLOW"
else
  rm -f "$RUN/mfma_gate/allow"
fi
what=$(python3 "$RUN/mfma_gate/mfma_gate.py" install "$RUN/workspace/driver.py" 2>&1) || die "MFMA_GATE_FAILED: $what"
committed=$(hook_commit "$RUN/workspace" "the mfma-hazard gate") \
  || die "MFMA_GATE_FAILED: the gated driver could not be committed"
(cd "$RUN/workspace" && timeout 1800 python3 "$RUN/mfma_gate/mfma_gate.py" check "$RUN/workspace/driver.py") \
  > "$T/logs/mfma_gate.log" 2>&1
rc=$?
said=$(tail -n 1 "$T/logs/mfma_gate.log" | cut -c1-400)
# no "rc=" in a line that is no failure: forge_watch.sh alarms on one
if [ "$rc" = 0 ]; then
  st "3c MFMA_GATE_OK mode $MODE, $committed$what; the workspace's kernel: $said"
elif [ "$MODE" = log ] || [ -n "${FORGE_MFMA_ALLOW:-}" ]; then
  st "3c MFMA_GATE_NOT_HELD mode $MODE${FORGE_MFMA_ALLOW:+, allowed}, $committed$what; the workspace's kernel fails (the check exited $rc): $said ($T/logs/mfma_gate.log)"
else
  die "MFMA_GATE_FAILED rc=$rc on the workspace's kernel (the start, or the incumbent), mode gate: $said ($T/logs/mfma_gate.log); fix it, or start with FORGE_MFMA_ALLOW=<why> to record its failure and not hold it"
fi

# 3d. the starting kernel against serving, before any search: its times on this stack (the driver's --bench-mode)
# over baseline.json's (the framework's own call), case by case, into $T/start_vs_served.txt (start_vs_served.py:
# OK, LOW under FORGE_START_MIN 0.98, UNREAD). A loop does not start on a LOW start unless FORGE_START_ALLOW=<why>:
# the 384-row mxfp8_linear forge (12-15) searched from 0.925x serving, a carry of one tile configuration for three row
# counts, and two rounds only caught it up
start_vs_served() {
  (cd "$RUN/workspace" && timeout 3600 python3 driver.py --bench-mode) > "$T/logs/start_kernel_bench.log" 2>&1
  BENCH_RC=$?  # the bench's own: PREPARE_ONLY says it too
  local said
  said=$(python3 "$B/start_vs_served.py" "$T/logs/start_kernel_bench.log" "$RUN/baseline.json" "$T/start_vs_served.txt" \
    "${FORGE_START_MIN:-0.98}")
  SVS=$?
  st "START_VS_SERVED bench rc=$BENCH_RC: $said ($T/start_vs_served.txt)"
}

if [ "${PREPARE_ONLY:-}" = 1 ]; then  # the starting kernel's own times on this stack, beside baseline.json's
  start_vs_served
  st "PREPARE_ONLY: rc=$BENCH_RC $(grep -E '^(case_ms|median_ms):' "$T/logs/start_kernel_bench.log" | tr '\n' ' ' | cut -c1-600); no loop (start it with --resume)"
  # the tag's own follow-up on the same card, if it has one ($T/after_prepare.sh, given RUN, T, A and KDIR)
  if [ -f "$T/after_prepare.sh" ]; then
    env RUN="$RUN" T="$T" A="$A" KDIR="$KDIR" timeout 5400 bash "$T/after_prepare.sh" > "$T/logs/after_prepare.log" 2>&1
    st "AFTER_PREPARE rc=$?: $(tail -n 3 "$T/logs/after_prepare.log" | tr '\n' ' ' | cut -c1-400)"
  fi
  exit 0
fi

# a loop that never ran (a fresh start, or a resume of a prepare-only): its start read against serving, held where LOW
if [ ! -f "$RUN/workspace/forge_experiments/run_state.json" ]; then
  if [ -f "$T/start_vs_served.txt" ]; then
    case $(head -c 3 "$T/start_vs_served.txt") in OK:) SVS=0 ;; LOW) SVS=1 ;; *) SVS=2 ;; esac
    st "START_VS_SERVED (the prepare-only's): $(head -n 1 "$T/start_vs_served.txt")"
  else
    start_vs_served
  fi
  if [ "$SVS" = 1 ] && [ -z "${FORGE_START_ALLOW:-}" ]; then
    die "START_UNDER_SERVED: $(head -n 1 "$T/start_vs_served.txt"): no loop on a start slower than serving; mend the start (each row count its served configuration), or start with FORGE_START_ALLOW=<why>"
  fi
  [ "$SVS" = 1 ] && st "WARN START_UNDER_SERVED allowed: $FORGE_START_ALLOW"
  [ "$SVS" = 2 ] && st "WARN START_VS_SERVED unread: $(head -n 1 "$T/start_vs_served.txt" 2> /dev/null): the loop starts, its anchor unchecked"
fi

# 4. the loop, fitted to the job's end (20 min kept), in a process group of its own
# its hours: --max-hours as given, else what is left before the job's end less 20 minutes, rounded down to a tenth
loop_hours() {
  if [ -n "${MAX_HOURS:-}" ]; then echo "$MAX_HOURS"; else
    python3 -c "import datetime as d,os; e=d.datetime.fromisoformat(os.environ['END_UTC'].replace('Z','+00:00')); e=e if e.tzinfo else e.replace(tzinfo=d.timezone.utc); r=(e-d.datetime.now(d.timezone.utc)).total_seconds()/3600-1/3; print(f'{int(r*10)/10:.1f}')"
  fi
}
H=$(loop_hours)
python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 1.0 else 1)" "$H" \
  || die "only $H h left before ${END_UTC:-?} (forge-loop needs >= 1.0)"
SCRIPT=$RUN/forge_loop.sh
# a prepared run whose loop never started has no run_state.json: its first loop is forge_loop.sh, also under --resume
if [ "$FORGE_MODE" = resume ]; then
  # a resume goes on: an earlier stop's .stop (a directory since 12-14, a file before) and request go
  rm -rf "$RUN/workspace/.stop" "$RUN/stop_after"
fi
if [ "$FORGE_MODE" = resume ] && [ -e "$RUN/workspace/forge_experiments/run_state.json" ]; then
  SCRIPT=$RUN/forge_loop_resume.sh
fi
# --gpu is this container's own card: HIP_VISIBLE_DEVICES=<gpu> shows only that GPU of all eight, so --gpu 0
# would put every process KernelForge starts on GPU 0, another session's. Several cards (an op on several ranks): no
# --gpu, every process inherits HIP_VISIBLE_DEVICES with all of them (KernelForge's --gpu moves the campaign to one)
GPU_ARG=(--gpu "$FORGE_GPU")
[[ $FORGE_GPU == *,* ]] && GPU_ARG=()
# no loop without the book: the script's --skill-dir names the book, and the book holds its SKILL.md
if ! grep -q -- "--skill-dir $BOOK " "$SCRIPT" || [ ! -f "$BOOK/SKILL.md" ]; then
  die "$(basename "$SCRIPT") gives no --skill-dir $BOOK with a SKILL.md: no loop without the book"
fi
FE=$RUN/workspace/forge_experiments
# FORGE_NULL_PAIRS: the incumbent's pairs beside itself that measure the noise floor (KernelForge's 5 by default; a
# two-rank layer kernel's took 33 minutes before its rank pool, and 3 leave a 3-hour loop more rounds)
accuracy_pass  # before the loop: what accuracy.jsonl holds now (prepare's check) is no round's
pmc_start  # the kernel's counters, read by round 1 (before the loop: the device is free)
pmc_keeps  # the loop's first call: the rounds so far are no round's
# the counters' pass took minutes of the job's end (its budget is 1200 s): the loop's hours are what is left now, not what
# was left before it
H=$(loop_hours)
python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 1.0 else 1)" "$H" \
  || die "only $H h left before ${END_UTC:-?} once the counters' pass was done (forge-loop needs >= 1.0)"
# the time boxes: an implementer session (FORGE_SESSION_SEC) and the analysis (FORGE_PROFILE_SEC). KernelForge's own
# defaults, a session of 90 to 210 minutes by the campaign's length and 7200 s for the analysis, leave a loop of one to
# four hours no round; 1200 and 900 are ours. A session that ran out of its box has ended a round (one of seven in a 3.4-hour loop).
SESSION_SEC=${FORGE_SESSION_SEC:-1200}
PROFILE_SEC=${FORGE_PROFILE_SEC:-900}
# said before the loop starts: the hours, the whole sessions they hold, and what the analysis will read (KernelForge's
# analysis is documented static-only in a campaign of 2 hours or less, whatever --profiling says, and so it read in
# the loops of 1.0 and 1.8 hours we ran: FORGE_PMC is what reads counters)
st "4 LOOP_BUDGET $(python3 -c "
import sys
h, s, p = (float(a) for a in sys.argv[1:4])
kind = 'profiled (KernelForge documents hardware profiling for runs over 2 hours)' if h > 2 else 'static-only (KernelForge documents no hardware profiling at 2 hours or less; FORGE_PMC reads counters)'
print(f'{h:g} h of loop, implementer sessions up to {s / 60:g} min, the analysis up to {p / 60:g} min: '
      f'{int((h * 3600 - p) // s)} whole sessions fit; KernelForge analysis {kind}')" "$H" "$SESSION_SEC" "$PROFILE_SEC")"
setsid "$SCRIPT" --max-hours "$H" --model "$MODEL" "${GPU_ARG[@]}" --lanes 3 --session-timeout-sec "$SESSION_SEC" \
  --profile-timeout-sec "$PROFILE_SEC" --no-experience-kb --no-kb-warmstart --no-pr-kb \
  ${FORGE_NULL_PAIRS:+--null-control-pairs "$FORGE_NULL_PAIRS"} \
  >> "$T/logs/forge_loop.log" 2>&1 < /dev/null &
echo $! > "$RUN/forge_loop.pid"
# every round this container runs is judged for the book (book_check.py: each implementer against the plan it was
# given, the round by the lane its result came from) and recorded (book_round), a line in progress that also says
# which pages the plan named and the implementer did not open, each lane's verdict, and how many implementer sessions
# carried the rule in their SKILL.md and in their first message; two breaches in a row stop the loop
SEEN=$(grep -c '"iteration_result"' "$FE/events.jsonl" 2> /dev/null)
SEEN=${SEEN:-0}
# and every round's accuracy, an ACCURACY line in progress (accuracy_round.py): the least margin of its checks that
# passed, against the reference and the framework's baseline, and the cases shrunk under half the start's, read from
# the checks the driver appends to $RUN/accuracy.jsonl (KernelForge keeps no driver's output)
# a last look once the loop has ended: its last round's result can land seconds before it exits
(
  book_pass() {
    while read -r verdict; do
      [ -n "$verdict" ] || continue
      SEEN=$((SEEN + 1))
      # the round's transcripts out of the container as it ends (a container stopped before LOOP_ENDED keeps them),
      # readable outside it (they are root's, 0600): the evidence of what each round's agents opened
      mkdir -p "$RUN/claude_sessions" && cp -ru /root/.claude/projects/. "$RUN/claude_sessions/" 2> /dev/null
      chmod -R a+rX "$RUN/claude_sessions" 2> /dev/null
      book_round "$verdict"
    done < <(python3 "$B/book_check.py" "$FE" "$SEEN" "$BOOK" 2> /dev/null)
    accuracy_pass
    hazard_pass
    pmc_keeps &
  }
  # a heartbeat in progress while the loop is alive and progress has been quiet HEARTBEAT_MIN minutes (5): what the
  # loop's log last says. An analysis bundle built for 30 minutes wrote nothing, and a watch called the run idle
  # (a 3.4-hour loop)
  beat=$(date +%s) every=$((${HEARTBEAT_MIN:-5} * 60))
  while kill -0 "$(cat "$RUN/forge_loop.pid")" 2> /dev/null; do
    book_pass
    now=$(date +%s) quiet=$(($(date +%s) - $(stat -c %Y "$P" 2> /dev/null || date +%s)))
    if [ "$quiet" -ge "$every" ] && [ $((now - beat)) -ge "$every" ]; then
      st "HEARTBEAT loop alive (pgid $(cat "$RUN/forge_loop.pid")), progress quiet $((quiet / 60)) min; its log: $(grep -v '^\s*$' "$T/logs/forge_loop.log" 2> /dev/null | tail -n 1 | cut -c1-160)"
      beat=$now
    fi
    sleep 20
  done
  book_pass
) &
WATCH=$!
# the stop held to its round (stop_guard): the book gate's, or launcher.sh stop's
stop_guard "$(cat "$RUN/forge_loop.pid")" &
GUARD=$!
st "4 LOOP_STARTED $(basename "$SCRIPT") --max-hours $H, pgid $(cat "$RUN/forge_loop.pid"), log $T/logs/forge_loop.log"
wait "$(cat "$RUN/forge_loop.pid")"
rc=$?
wait "$WATCH" "$GUARD" 2> /dev/null
st "LOOP_ENDED rc=$rc; claude left: $(pgrep -fc 'claude' || echo 0)"
[ -d "$RUN/rank_pool" ] && touch "$RUN/rank_pool/stop"  # the ranks' pool ends with the loop
# the records the loop wrote as root (lessons, meta, orchestration): readable to the sessions that mine them
chmod -R a+rX "$RUN/workspace/forge_experiments" "$RUN/aklr_validate" 2> /dev/null
