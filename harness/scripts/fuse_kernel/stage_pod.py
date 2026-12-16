"""A milestone's script for a SaFE pod's runner, written from its parameters rather than by hand.

  fuse_kernel stage-pod --name NAME --tree TGZ [--measured TGZ] --out-dir DIR --model DIR --recipe REL --client DIR
      [--gpus 0,1,2,3] (--end YYYY-MM-DDTHH:MM:SSZ | --minutes N) [--warm-from WORKDIR] [--copy FILE ...]
      (--pair --conc 1,2,8,16,48 [--arms off,on,acc_on] [--accuracy 48 --niah FILE] [--acc-off-from DIR]
         [--a0 SCRIPT [--a0-seconds 4]]
       | --check --conc 1,2 [--counts SCRIPT] [--al-against DIR] [--eval-work DIR]
       | --window CONC [--a0-seconds 20] [--window-prompts N] [--window-open 45])
      [--mark MS2_OVER] --write FILE
  fuse_kernel stage-pod --name NAME --pair --arm off=TGZ@8,1 --arm cp=TGZ,MEASURED@8 --arm nri=TGZ,MEASURED@1 ...

The script the runner takes from its inbox (`# SAFE_GPUS:` its first comment) runs on the pod's own disk under
/tmp/NAME and writes what is read later to --out-dir on the shared disk: STATUS (UTC stamps; ends NAME's OVER mark), and while a
long step runs, progress.txt, that step's own STATUS copied every 120 s. What a milestone written by hand
learned is built in:
- the tree is pack-tree's: its tools (gpu_task.sh, pair.sh, serve_trace.sh, the fuse_kernel package) and TREE_INFO
  are checked before anything starts; a tree without them stops at once (a tree archived from a branch of main has
  none); a tree with no recipe at --recipe's path takes --recipe-file's copy there;
- on a pod nothing goes into the pod's Python (gpu_task box: the tree's AKLR by PYTHONPATH, its entry points from a
  dist-info under the work directory, on the image's AITER; the eval client's uv under the work directory);
- `route-check --framework vllm` before a server: a route its callee does not take ends the server's start, so none
  is started on it;
- --warm-from: the compile caches another box left on the pod copied first (831 s cold, 200 s warm): the latest served
  box's, not a validate's (a validate compiles its op alone; under --warm-min-mb copied, STATUS says the start is cold);
- --pair: pair.sh's arms (AKLR off with aklr=0, on with the measured files), then each arm's plain passes, the ops it
  served (by contract and result), its server log and the accuracy arms' results copied out: what `fuse_kernel
  milestone` reads; --acc-off-from copies an off arm's accuracy run already made (an earlier run's);
- --a0: after the arms, an AKLR-on server with the profiler and SCRIPT's load (SCRIPT CLIENT SECONDS) between, rank
  0's trace copied out;
- --check: no timed pass (a single arm reads a routing noise as large as a small op's gain): one AKLR-on server with
  real verification, a profiler window at each --conc, --counts SCRIPT on each window's trace and the server log (an
  op served or fallen back, call by call), and accuracy.sh's al phases beside --al-against's (the same requests a
  milestone's acc_on arm ran: a draft an op computes wrong shows as a lower acceptance length);
- --window: no timed arm, one AKLR-on server under the daily's load at one level and a profiler window of
  --a0-seconds (load_window.sh): the steps that level serves as they come, the prefill-carrying ones with them, for
  `fuse_kernel mixed` (a profile: looking for gains, not a test); it holds --gpus only;
- every step is skipped with too few minutes left to --end, and says so; --min-minutes sets the pair's (a five-level
  pair runs about 45 minutes warm: one cut by --end leaves a level unread, and pair.sh's accuracy arms, run after
  its timed passes, unrun; a second pass is a run of its own after the first's accuracy, gated so);
- --pair holds the whole pod (--hold, default its eight cards) and serves on --gpus: no filler beside a timed arm;
  an untimed step (--check) holds the cards it serves on, the runner filling the others: a TP4 check given --hold
  of all eight left four idle (a pod at 11% against SaFE's 30%); a --window that times kernels beside
  earlier windows takes --hold as they did, its cards beside idle as theirs were;
- --jit-seed DIR / --warm-from WORKDIR / --cold-jit: a node's first box on a stack AITER compiles module_deepgemm_opus
  single-threaded for about 20 minutes (a card has waited 25 minutes on it, a pod's cards sat at 0%): --image takes one
  of the three, and gpu_task stops a box with no compiled module and none of them;
- --image: a node's host with docker rather than a pod (gpu_task's node mode): each box from that image (pulled where
  missing), --ro's directories read-only (the weights on the node's disk), the cards under gpulock (--owner); a
  timed pair holds the node's other cards idle under gpulock while it runs, as a pod's runner holds the whole pod, and
  runs route-check in the arm's box (the host has no vLLM).
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

PROGRESS_EVERY = 120  # seconds between progress.txt copies
# a timed pair holds the whole pod and runs on --gpus: the runner's filler on the cards beside a timed arm slowed it
# (a forge's clock 5% on a node)
POD_GPUS = "0,1,2,3,4,5,6,7"
MIN_MINUTES = {"pair": 15, "a0": 18, "check": 8}  # a step starts with at least these minutes to --end


def _pair_minutes(a) -> int:
    """The minutes to --end a pair (or an arm of the --arm form) needs to start: --min-minutes where given, 0 included."""
    return MIN_MINUTES["pair"] if a.min_minutes is None else a.min_minutes


DEFAULT_WARM_MB = 300  # a default read off one model's tree (a served box's caches 347-392M, a validate's 131M): --warm-min-mb
TOOLS = (
    "TREE_INFO",
    "harness/scripts/fuse_kernel/__main__.py",
    "harness/scripts/fuse_kernel/gpu_task.sh",
    "harness/scripts/fuse_kernel/pair.sh",
    "harness/scripts/fuse_kernel/serve_trace.sh",
)
SERVED = (
    "grep -a '\\[aklr op\\]' \"$1\" 2> /dev/null | grep -oE 'contract=[a-z0-9_]+@[0-9.]+|result=[a-z_]+' "
    "| paste -d' ' - - | sort | uniq -c"
)


def q(value) -> str:
    return shlex.quote(str(value))


def _box(a) -> str:
    """A node's box: the stack's image (pulled where missing), read-only weights, the daily pod's memory cap."""
    if not a.image:
        return ""
    return (
        f" --image {q(a.image)} --pull"
        + (f" --ro {q(a.ro)}" if a.ro else "")
        + (f" --memory {q(a.box_memory)}" if a.box_memory else "")
        + (f" --jit-seed {q(a.jit_seed)}" if a.jit_seed else "")
        + (" --cold-jit" if a.cold_jit else "")
    )


def _route_check(a, tree: str, box: str) -> str:
    """route-check in the framework's own Python: a pod's (the serving image), or, on a node's host (--image), the
    box's: the host has no vLLM, and route-check there fails on importing it, so no arm would start."""
    if a.image:
        return (
            f'docker exec -e HIP_VISIBLE_DEVICES= -w "{tree}" "{box}" bash -c '
            f'"export PYTHONPATH={tree}:{tree}/harness/scripts; python3 -m fuse_kernel route-check --framework vllm"'
        )
    return f'(cd "{tree}" && PYTHONPATH="{tree}:{tree}/harness/scripts" python3 -m fuse_kernel route-check --framework vllm)'


def _head(a) -> list[str]:
    mark = a.mark or a.name.upper().replace("-", "_") + "_OVER"
    end = f"END=$(date -u -d {q(a.end)} +%s)" if a.end else f"END=$(($(date +%s) + {int(a.minutes)} * 60))"
    mode = "check" if a.check else "window" if a.window else "pair"
    return [
        "#!/bin/bash",
        f"# SAFE_GPUS: {a.hold or (a.gpus if a.check or a.window else POD_GPUS)}",
        f"# {Path(a.write).name}: written by `fuse_kernel stage-pod` ({mode}) for the SaFE pod's runner; the run on",
        "# the pod's disk, what is read later on the shared disk (STATUS, progress.txt while a step runs).",
        "set -uo pipefail",
        f"O={q(a.out_dir)}",
        f"W={q(a.work or '/tmp/' + a.name)}",
        f"TGZ={q(a.tree)}",
        f"MTGZ={q(a.measured or '')}",
        "MEAS=$W/measured",
        f"M={q(a.model)}",
        f"REL={q(a.recipe)}",
        f"RECIPE_FILE={q(a.recipe_file or '')}",
        f"CLIENT={q(a.client)}",
        f"GPUS={q(a.gpus)}",
        # the cards pair.sh puts in HIP_VISIBLE_DEVICES: a pod's job numbers its cards as the runner gave them; a node's box
        # sees only the cards it was made with, as 0..n-1 (--gpu 4,5,6,7: devices 0-3 in it, and HIP_VISIBLE_DEVICES=4,5,6,7
        # there is no device at all: the server's workers stop at "requires Triton")
        *(
            ['CARDS=$(seq -s, 0 $(($(echo "$GPUS" | tr "," "\\n" | wc -l) - 1)))']
            if a.image
            else ['CARDS="$GPUS"']
        ),
        f"NAME={q(a.name)}",
        end,
        *(
            [
                "# a node's host (docker): the boxes from the stack's image, the cards under gpulock",
                f"export GPULOCK={q(a.gpulock)} GPULOCK_OWNER={q(a.owner)}",
            ]
            if a.image
            else []
        ),
        'mkdir -p "$W/logs" "$W/src/InferenceX" "$O"',
        'st() { echo "$(date -u \'+%m-%d %H:%M:%S\') $(hostname -s) $*" >> "$O/STATUS"; }',
        'mem() { echo "cgroup memory $(($(cat /sys/fs/cgroup/memory.current 2> /dev/null || echo 0) >> 30)) of '
        '$(($(cat /sys/fs/cgroup/memory.max 2> /dev/null || echo 0) >> 30)) GiB"; }',
        f'over() {{ [ -z "${{IDLE_PID:-}}" ] || kill "$IDLE_PID" 2> /dev/null; '
        f'st "processes left: $(pgrep -fc \'vllm serve|EngineCore\' 2> /dev/null)"; st {q(mark)}; exit "${{1:-0}}"; }}',
        "left() { echo $(((END - $(date +%s)) / 60 - 3)); }",
        "# why a box failed: the install log's aklr line (whose AKLR it found), then the box's own gpu_task line (another",
        "# tree's task running in the pod, an install that failed)",
        "_why() { { grep -a '^aklr ' \"$W/logs/install.log\" | tail -n 1; grep -a '^gpu_task: ' \"$1\" | tail -n 1; } 2> /dev/null"
        " | cut -c1-300 | paste -sd ';' -; }",
        "# a long step's own STATUS on the shared disk while it runs: a watch has a line to read (started with its output to",
        "# /dev/null and stopped with its sleep: a runner that reads the script's output to its end is not held 120 s)",
        f'mirror() {{ while sleep {PROGRESS_EVERY}; do cp "$1" "$O/progress.txt" 2> /dev/null; done; }}',
        f"served() {{ {SERVED}; }}",
        "T=$W/T",
        "G=$T/harness/scripts/fuse_kernel/gpu_task.sh",
    ]


def _setup(a) -> list[str]:
    lines = [
        'rm -rf "$T" "$MEAS" "$W/run" && mkdir -p "$T" "$MEAS" "$W/run" && tar -xzf "$TGZ" -C "$T" \\',
        '  && { [ -z "$MTGZ" ] || tar -xzf "$MTGZ" -C "$MEAS"; } \\',
        '  && rm -rf "$W/src/InferenceX/inferencex-e2e" && cp -r "$CLIENT" "$W/src/InferenceX/" \\',
    ]
    for f in [*a.copy, *([a.a0] if a.a0 else []), *([a.counts] if a.counts else [])]:
        lines.append(f'  && cp {q(f)} "$W/" \\')
    if a.acc_off_from:
        lines.append(
            f'  && for f in acc_off acc_off.done acc_off.log; do cp -r {q(a.acc_off_from)}/"$f" "$W/run/"; done \\'
        )
    lines.append('  || { st "setup failed"; over 1; }')
    lines += [
        "# the recipe from the tree, else --recipe-file copied into it: a tree of a branch of main may hold none",
        '[ -f "$T/$REL" ] || { [ -n "$RECIPE_FILE" ] && [ -f "$RECIPE_FILE" ] && mkdir -p "$(dirname "$T/$REL")" \\',
        '  && cp "$RECIPE_FILE" "$T/$REL"; } || { st "no recipe ($REL in the tree, or --recipe-file)"; over 1; }',
        "# the tree is pack-tree's: the tools the pod runs, and the refs it holds",
        f"for f in {' '.join(TOOLS)}; do",
        '  [ -f "$T/$f" ] || { st "the tree has no $f: pack it with fuse_kernel pack-tree --harness-ref"; over 1; }',
        "done",
        "st \"begin: pod cards ${SAFE_JOB_GPUS:-?}, $(mem); tree md5 $(md5sum < \"$TGZ\" | cut -c1-8) ($(tr '\\n' ' ' "
        '< "$T/TREE_INFO")), measured $(find "$MEAS" -name \'*.json\' | wc -l) files, $(left) minutes to the end"',
    ]
    if a.warm_from:
        lines += [
            "# another box's compile caches on this pod: the first start is warm",
            f'if [ -d {q(a.warm_from)}/cache ] && [ ! -d "$W/cache" ]; then',
            '  mkdir -p "$W/cache"',
            f'  for d in {q(a.warm_from)}/cache/*; do [ "${{d##*/}}" = pip ] || cp -a "$d" "$W/cache/"; done',
            '  st "cache: $(du -sh "$W/cache" 2> /dev/null | cut -f1) copied"',
            "  # a validate box compiles its op alone: its caches are not a served start's (131M against 390M; the",
            "  # first start then compiled aiter's MoE modules for 12 minutes)",
            f'  [ "$(du -sm "$W/cache" 2> /dev/null | cut -f1)" -ge {a.warm_min_mb} ] \\',
            f"    || st \"(!) the cache copied is under {a.warm_min_mb}M: --warm-from a served box's work directory, not a "
            "validate's; this start is cold\"",
            "fi",
        ]
    lines += [
        f'bash "$G" box --name "$NAME" --work "$W" --gpu "$GPUS" --tree "$T" --recipe "$T/$REL" --framework vllm{_box(a)} \\',
        '  > "$W/logs/box.log" 2>&1',
        "rc=$?",
        'st "box rc=$rc: $(tail -n 1 "$W/logs/box.log" | cut -c1-160)"',
        "# a box that failed (its AKLR not the tree's, its plugin's entry points not found, another tree's task running in",
        "# a pod on stack.json's AITER) starts no server; STATUS says why",
        '[ "$rc" -eq 0 ] || { st "box failed: $(_why "$W/logs/box.log") (box.log, install.log): no server"; over 1; }',
        "# every route the tree declares against the framework's own function, as the hook checks it at the start",
        _route_check(a, "$T", "$NAME") + " \\",
        '  > "$O/routes.log" 2>&1',
        "rc=$?",
        'st "routes rc=$rc: $(tail -n 1 "$O/routes.log" | cut -c1-200)"',
        '[ "$rc" -eq 0 ] || { st "a route does not match the framework: no server"; over 1; }',
    ]
    return lines


def _pair(a) -> list[str]:
    acc = f" --accuracy {q(a.accuracy)} --niah {q(a.niah)}" if a.accuracy else ""
    lines = [
        f'if [ "$(left)" -lt {_pair_minutes(a)} ]; then',
        '  st "pair skipped: $(left) minutes to the end"',
        "else",
        '  mirror "$W/run/STATUS" > /dev/null 2>&1 &',
        "  m=$!",
        '  (cd "$T" && bash "$G" run --name "$NAME" --work "$W" --gpu "$GPUS" --tag pair --tree "$T" --recipe "$T/$REL" \\',
        '    --minutes "$(left)" --wait -- bash harness/scripts/fuse_kernel/pair.sh --recipe "$T/$REL" --model "$M" \\',
        '    --client "$W/src/InferenceX/inferencex-e2e" --out "$W/run" --on "aklr=1 AKLR_MEASURED_DIR=$MEAS" \\',
        f'    --off aklr=0 --conc {q(a.conc)} --arms {q(a.arms)} --repeat 1 --real never{acc} --cards "$CARDS") \\',
        '    > "$O/pair.out" 2>&1',
        "  rc=$?",
        '  pkill -P "$m" 2> /dev/null; kill "$m" 2> /dev/null  # the loop and its sleep: nothing left holding the output',
        '  cp "$W/run/STATUS" "$O/progress.txt" 2> /dev/null',
        "  st \"pair rc=$rc: $(tail -n 2 \"$O/pair.out\" | tr '\\n' ' ' | cut -c1-300); $(mem)\"",
        "fi",
        "# pair.sh's own STATUS beside this run's: copied as STATUS it would take the place of the lines above it",
        'for f in report.md command.txt; do cp "$W/run/$f" "$O/" 2> /dev/null; done',
        'cp "$W/run/STATUS" "$O/pair_status.txt" 2> /dev/null',
        f"for arm in {' '.join(x for x in a.arms.split(',') if x)}; do",
        '  mkdir -p "$O/$arm" && cp "$W/run/$arm"/c*_plain.json "$W/run/$arm"/*.json "$O/$arm/" 2> /dev/null',
        "  # the ops the arm served, by contract and result: the evidence an op was reached, not only validated",
        '  served "$W/run/$arm/server.log" > "$O/$arm/served.txt"',
        "  st \"$arm served: $(grep served \"$O/$arm/served.txt\" 2> /dev/null | tr -s ' ' | tr '\\n' ';' | cut -c1-600)\"",
        "done",
        "# what `fuse_kernel milestone` reads besides the plain passes: the timed arms' server logs and the accuracy results",
        'for arm in off on; do [ -f "$W/run/$arm/server.log" ] && cp "$W/run/$arm/server.log" "$O/$arm/"; done',
        "for arm in acc_on acc_off; do",
        '  [ -d "$W/run/$arm/acc" ] && mkdir -p "$O/$arm" && cp -r "$W/run/$arm/acc" "$O/$arm/"',
        "done",
        'st "for the milestone read: $(ls "$O"/off/server.log "$O"/on/server.log 2> /dev/null | wc -l) server logs, '
        '$(ls -d "$O"/acc_*/acc 2> /dev/null | wc -l) accuracy dirs"',
        "st \"processes left: $(pgrep -fc 'vllm serve|EngineCore' 2> /dev/null)\"",
    ]
    if a.a0:
        lines += _a0(a, f"bash $W/{Path(a.a0).name} $W/src/InferenceX/inferencex-e2e {int(a.a0_seconds)}")
    return lines


def _a0(a, between: str) -> list[str]:
    """A server with the profiler and a load window between (--a0's script, or --window's load_window.sh), never
    beside a timed request; its window long enough to hold a wave's edge (a daily load's requests run in waves: 4 s at
    c48 held decode steps only). Rank 0's trace, the load's numbers and the ops served copied out."""
    lines = []
    for arm in a.a0_arms.split(","):
        out, aklr = (
            ("a0", '--aklr 1 --env "AKLR_MEASURED_DIR=$MEAS"') if arm == "on" else ("a0_off", "--aklr 0")
        )
        # a cold start (716 s on a fresh pod) and a long window's traces from every rank: 25 minutes, its log
        # copied to progress.txt while it runs
        lines += [
            f'if [ "$(left)" -ge {MIN_MINUTES["a0"]} ]; then',
            f'  mirror "$W/logs/{out}.log" > /dev/null 2>&1 &',
            "  m=$!",
            f'  (cd "$T" && bash "$G" run --name "$NAME" --work "$W" --gpu "$GPUS" --tag {out} --tree "$T" \\',
            '    --recipe "$T/$REL" --minutes 25 --wait -- env HIP_VISIBLE_DEVICES="$CARDS" \\',
            '    bash harness/scripts/fuse_kernel/serve_trace.sh --recipe "$T/$REL" --model "$M" \\',
            f'    --client "$W/src/InferenceX/inferencex-e2e" --out "$W/{out}" --conc \'\' --plain 0 --profile 1 {aklr} \\',
            f'    --between "{between}") > "$O/{out}.out" 2>&1',
            "  rc=$?",
            '  pkill -P "$m" 2> /dev/null; kill "$m" 2> /dev/null',
            f'  mkdir -p "$O/{out}"',
            f'  cp "$W/{out}"/prof/a0/*rank0.*.gz "$W/{out}/a0_load.json" "$W/{out}/cmd.txt" "$O/{out}/" 2> /dev/null',
            f'  served "$W/{out}/server.log" > "$O/{out}/served.txt"',
            f'  st "{out} rc=$rc: $(grep -aE \'^(ready after|between:|a0:)\' "$O/{out}.out" "$W/{out}"/*.log 2> /dev/null '
            f"| cut -d: -f2- | tr '\\n' ' ' | cut -c1-300); rank 0 to $O/{out}: $(ls \"$O/{out}\" | tr '\\n' ' ')\"",
            "else",
            f'  st "{out} skipped: $(left) minutes to the end"',
            "fi",
        ]
    return lines


def _window(a) -> list[str]:
    """--window CONC: no timed arm, one server with the profiler under the daily's load at CONC and a window of
    --a0-seconds once the load has run --window-open seconds (fuse_kernel/load_window.sh): the steps a level serves as
    they come, decode and the steps that carry prefills, to find where that level's time goes (a profile: work that
    looks for gains, not a test). It holds --gpus only."""
    prompts = a.window_prompts or max(10 * int(a.window), 100)
    return _a0(
        a,
        f"bash $T/harness/scripts/fuse_kernel/load_window.sh $W/src/InferenceX/inferencex-e2e {int(a.a0_seconds)} "
        f"{int(a.window)} {int(prompts)} {int(a.window_open)} {len(a.gpus.split(','))}",  # a rank a card the server holds
    )


def _arms(a) -> list[str]:
    """--arm NAME=TREE[,MEASURED]@CONC ...: arms of their own trees and levels, in the order given, beside one shared
    work directory (its caches: only the first start is cold); `off` is AKLR off. Each arm is pair.sh's own arm (off,
    or on with its measured files), in its own box; out: $O/NAME/, and a pair directory a contender, $O/pair_NAME/
    holding off/ and NAME as on/, for `fuse_kernel milestone`."""
    lines = [
        'rm -rf "$W/src/InferenceX/inferencex-e2e" && cp -r "$CLIENT" "$W/src/InferenceX/" || { st "setup failed"; over 1; }',
        'st "begin: pod cards ${SAFE_JOB_GPUS:-?}, $(mem); $(left) minutes to the end"',
    ]
    if a.warm_from:
        lines += [
            f'if [ -d {q(a.warm_from)}/cache ] && [ ! -d "$W/cache" ]; then',
            '  mkdir -p "$W/cache"',
            f'  for d in {q(a.warm_from)}/cache/*; do [ "${{d##*/}}" = pip ] || cp -a "$d" "$W/cache/"; done',
            '  st "cache: $(du -sh "$W/cache" 2> /dev/null | cut -f1) copied"',
            "  # a validate box compiles its op alone: its caches are not a served start's (131M against 390M; the",
            "  # first start then compiled aiter's MoE modules for 12 minutes)",
            f'  [ "$(du -sm "$W/cache" 2> /dev/null | cut -f1)" -ge {a.warm_min_mb} ] \\',
            f"    || st \"(!) the cache copied is under {a.warm_min_mb}M: --warm-from a served box's work directory, not a "
            "validate's; this start is cold\"",
            "fi",
        ]
    lines += [
        "# arm NAME TREE MEASURED CONC: one arm, its tree's tools checked, its box, route-check, pair.sh's arm",
        "arm() {",
        "  local n=$1 tgz=$2 mtgz=$3 conc=$4 extra=${5:-} ta=$W/T_$1 ma=$W/meas_$1 which=on rc",
        '  [ "$n" = off ] && which=off',
        '  rm -rf "$ta" "$ma" "$W/run_$n" && mkdir -p "$ta" "$ma" "$W/run_$n" && tar -xzf "$tgz" -C "$ta" \\',
        '    && { [ -z "$mtgz" ] || tar -xzf "$mtgz" -C "$ma"; } || { st "$n: setup failed"; return 1; }',
        f"  for f in {' '.join(TOOLS)}; do",
        '    [ -f "$ta/$f" ] || { st "$n: the tree has no $f: pack it with fuse_kernel pack-tree --harness-ref"; return 1; }',
        "  done",
        '  st "$n: tree md5 $(md5sum < "$tgz" | cut -c1-8) ($(tr \'\\n\' \' \' < "$ta/TREE_INFO")), measured $(find "$ma" -name \'*.json\' | wc -l) files"',
        "  # the recipe from the arm's tree, else --recipe-file: a tree of a branch of main may hold no model's recipe",
        "  local rec=$ta/$REL",
        '  [ -f "$rec" ] || rec=$RECIPE_FILE',
        '  [ -n "$rec" ] && [ -f "$rec" ] || { st "$n: no recipe ($REL in the tree, or --recipe-file)"; return 1; }',
        "  local g=$ta/harness/scripts/fuse_kernel/gpu_task.sh",
        f'  bash "$g" box --name "${{NAME}}_$n" --work "$W" --gpu "$GPUS" --tree "$ta" --recipe "$rec" --framework vllm{_box(a)} \\',
        '    > "$W/logs/box_$n.log" 2>&1',
        "  rc=$?",
        '  st "$n: box rc=$rc: $(tail -n 1 "$W/logs/box_$n.log" | cut -c1-160)"',
        "  # a box that failed starts no server, and the run stops: a timed pair without one of its arms reads nothing",
        '  [ "$rc" -eq 0 ] || { st "$n: box failed: $(_why "$W/logs/box_$n.log") (box_$n.log, install.log): no server"; over 1; }',
        "  " + _route_check(a, "$ta", "${NAME}_$n") + " \\",
        '    > "$O/routes_$n.log" 2>&1',
        "  rc=$?",
        '  st "$n: routes rc=$rc: $(tail -n 1 "$O/routes_$n.log" | cut -c1-200)"',
        '  [ "$rc" -eq 0 ] || { st "$n: a route does not match the framework: no server"; return 1; }',
        f'  [ "$(left)" -ge {_pair_minutes(a)} ] || {{ st "$n skipped: $(left) minutes to the end"; return 1; }}',
        '  mirror "$W/run_$n/STATUS" > /dev/null 2>&1 &',
        "  local m=$!",
        '  (cd "$ta" && bash "$g" run --name "${NAME}_$n" --work "$W" --gpu "$GPUS" --tag "$n" --tree "$ta" \\',
        '    --recipe "$rec" --minutes "$(left)" --wait -- bash harness/scripts/fuse_kernel/pair.sh --recipe "$rec" \\',
        '    --model "$M" --client "$W/src/InferenceX/inferencex-e2e" --out "$W/run_$n" --on "aklr=1 AKLR_MEASURED_DIR=$ma${extra:+ $extra}" \\',
        '    --off aklr=0 --conc "$conc" --arms "$which" --repeat 1 --real never --cards "$CARDS") > "$O/$n.out" 2>&1',
        "  rc=$?",
        '  pkill -P "$m" 2> /dev/null; kill "$m" 2> /dev/null',
        '  cp "$W/run_$n/STATUS" "$O/${n}_status.txt" 2> /dev/null',
        '  mkdir -p "$O/$n" && cp "$W/run_$n/$which"/c*_plain.json "$W/run_$n/$which"/*.json "$W/run_$n/$which/server.log" "$O/$n/" 2> /dev/null',
        '  served "$W/run_$n/$which/server.log" > "$O/$n/served.txt"',
        "  st \"$n: rc=$rc; served: $(grep served \"$O/$n/served.txt\" 2> /dev/null | tr -s ' ' | tr '\\n' ';' | cut -c1-600)\"",
        "}",
    ]
    gates = dict(g.split("=", 1) for g in a.arm_gate)
    envs = dict(e.split("=", 1) for e in a.arm_env)
    paired = dict(p.split("=", 1) for p in a.arm_pair)  # on: off
    names = []
    lines.append("A0=$(date +%s)  # the first arm's start: a gate counts the minutes from it")
    for spec in a.arm:
        name, rest = spec.split("=", 1)
        files, conc = rest.rsplit("@", 1)
        tree, _, measured = files.partition(",")
        names.append(name)
        call = f"arm {q(name)} {q(tree)} {q(measured)} {q(conc)}" + (
            f" {q(envs[name])}" if name in envs else ""
        )
        if name in gates:
            # a time-box gate: an arm starts only within its minutes from the first arm's start, else it waits for
            # another window whole (never cut inside an arm)
            g = int(gates[name])
            lines.append(
                f'if [ $((($(date +%s) - A0) / 60)) -gt {g} ]; then st "{name} SKIPPED: $((($(date +%s) - A0) / 60)) '
                f"minutes since the first arm, over the budget's {g}: its pair goes to another window\"; else {call}; fi"
            )
        elif paired.get(name) in gates:  # a pair's other arm is gated: this one only beside it, never alone
            off = paired[name]
            lines.append(
                f'if [ -d "$O/{off}" ]; then {call}; else st "{name} SKIPPED: {off} did not run"; fi'
            )
        else:
            lines.append(call)
    lines.append("# a pair directory a contender, beside its off arm, for `fuse_kernel milestone --pair`")
    pairs = dict(p.split("=", 1) for p in a.arm_pair) or {
        n: "off" for n in names if n != "off" and "off" in names
    }
    for on, off in pairs.items():
        lines.append(
            f'[ -d "$O/{off}" ] && [ -d "$O/{on}" ] && mkdir -p "$O/pair_{on}" '
            f'&& cp -r "$O/{off}" "$O/pair_{on}/off" && cp -r "$O/{on}" "$O/pair_{on}/on"'
        )
    return lines


def _check(a) -> list[str]:
    work = a.eval_work or "$W/run"
    between = (
        f'EVALS=\\"sanity al\\" IX=$W/src/InferenceX/inferencex-e2e W={work} EVAL_MAX_MODEL_LEN=$len '
        'bash $T/harness/scripts/fuse_kernel/accuracy/accuracy.sh \\"\\$FK_OUT\\"'
    )
    lines = [
        "# the server's context bounds the evals' max_tokens, as pair.sh reads it",
        "len=$(python3 -c \"import json, sys; c = json.load(open(sys.argv[1]))['launch']['command']; "
        "print(c[c.index('--max-model-len') + 1] if '--max-model-len' in c else '')\" \"$T/$REL\")",
        f'if [ "$(left)" -lt {MIN_MINUTES["check"]} ]; then',
        '  st "check skipped: $(left) minutes to the end"',
        "else",
        '  mirror "$W/logs/check.log" > /dev/null 2>&1 &',
        "  m=$!",
        '  (cd "$T" && bash "$G" run --name "$NAME" --work "$W" --gpu "$GPUS" --tag check --tree "$T" --recipe "$T/$REL" \\',
        '    --minutes "$(left)" --wait -- env HIP_VISIBLE_DEVICES="$CARDS" bash harness/scripts/fuse_kernel/serve_trace.sh \\',
        f'    --recipe "$T/$REL" --model "$M" --client "$W/src/InferenceX/inferencex-e2e" --out "$W/check" --conc {q(a.conc)} \\',
        '    --plain 0 --profile 1 --synthetic 0 --aklr 1 --env "AKLR_MEASURED_DIR=$MEAS" \\',
        f'    --between "{between}") > "$O/check.out" 2>&1',
        "  rc=$?",
        '  pkill -P "$m" 2> /dev/null; kill "$m" 2> /dev/null  # the loop and its sleep: nothing left holding the output',
        '  st "server rc=$rc: $(grep -aE \'^(ready after|between:)\' "$O/check.out" "$W/check"/*.log 2> /dev/null '
        "| cut -d: -f2- | tr '\\n' ' ' | cut -c1-300)\"",
        "fi",
        'mkdir -p "$O/win"',
        'cp "$W/check/server.log" "$O/" 2> /dev/null',
        'served "$W/check/server.log" > "$O/served.txt"',
        "st \"served: $(tr -s ' ' < \"$O/served.txt\" | tr '\\n' ';' | cut -c1-600)\"",
        f"for c in {' '.join(a.conc.split(','))}; do",
        "  tr0=$(find \"$W/check/prof/c$c\" -name '*rank0.*.pt.trace.json.gz' 2> /dev/null | head -1)",
        '  [ -n "$tr0" ] && cp "$tr0" "$O/win/c${c}_rank0.pt.trace.json.gz"',
    ]
    if a.counts:
        script = Path(a.counts).name
        lines += [
            f'  python3 "$W/{script}" ${{tr0:+--trace "$tr0"}} --log "$W/check/server.log" --json "$O/win/counts_c$c.json" \\',
            '    > "$O/win/counts_c$c.txt" 2>&1',
            "  st \"c$c: $(tr '\\n' ' ' < \"$O/win/counts_c$c.txt\" | cut -c1-700)\"",
        ]
    lines.append("done")
    # the reference run read only: summary.py writes no summary.json into another's directory
    against = f"--against {q(a.al_against)} " if a.al_against else ""
    lines += [
        "# the acceptance lengths: this server's al phases beside the reference arm's (the same requests)",
        f'python3 "$T/harness/scripts/fuse_kernel/accuracy/summary.py" {against}"$W/check" > "$O/al.txt" 2>&1',
        "st \"al: $(grep -iE 'al[0-9]|acceptance' \"$O/al.txt\" | tr -s ' ' | tr '\\n' ';' | cut -c1-500)\"",
        "# the sanity answers: one wrong answer fails the check, whatever the acceptance length (a route serving wrong",
        "# rows only at some step sizes leaves the acceptance length as it was)",
        "s=$(grep -aho '^sanity: [A-Z]* [0-9/]*' \"$W/check\"/acc/sanity.log 2> /dev/null | tail -n 1)",
        "st \"${s:-sanity: no verdict} $([[ \"$s\" == 'sanity: PASS'* ]] || echo '(the check FAILS: wrong or missing answers, acc/sanity.log)')\"",
    ]
    return lines


def _hold_idle(a) -> list[str]:
    """--pair on a node's host (--image): the node's other cards held idle under gpulock while the arms run, as a pod's
    runner holds the whole pod (a filler or another's run beside a timed arm reads in it). The hold is taken before the first arm, or the arms do not start; it ends with the run."""
    idle = [c for c in a.node_gpus.split(",") if c not in a.gpus.split(",")]
    if not (a.image and a.pair and idle):
        return []
    cards = ",".join(idle)
    return [
        f"# the node's cards beside the timed arms ({cards}) held idle: nothing else runs beside a timed arm",
        f'$GPULOCK run --gpus {cards} --owner "$GPULOCK_OWNER" --purpose "idle beside $NAME\'s timed arms" --wait 600 \\',
        '  -- sleep 100000 > "$W/logs/idle.log" 2>&1 &',
        "IDLE_PID=$!",
        "for _ in $(seq 120); do",
        f'  $GPULOCK status 2> /dev/null | grep -E "^gpu({"|".join(idle)}): run +$GPULOCK_OWNER" | grep -q idle && break',
        '  kill -0 "$IDLE_PID" 2> /dev/null || break',
        "  sleep 5",
        "done",
        f'if [ "$($GPULOCK status 2> /dev/null | grep -E "^gpu({"|".join(idle)}): run +$GPULOCK_OWNER" | grep -c idle)" -ne {len(idle)} ]; then',
        f'  st "the cards beside the arms ({cards}) could not be held idle: no timed arm"',
        "  over 1",
        "fi",
        f'st "cards {cards} held idle beside the arms"',
    ]


def render(a) -> str:
    if a.arm:
        body = _head(a) + _hold_idle(a) + _arms(a) + ["over 0"]
    else:
        body = (
            _head(a)
            + _setup(a)
            + (_check(a) if a.check else _window(a) if a.window else _hold_idle(a) + _pair(a))
            + ["over 0"]
        )
    return "\n".join(body) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fuse_kernel stage-pod", description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True, help="the pod's work directory /tmp/NAME and the box's name")
    ap.add_argument("--tree", help="pack-tree's tarball on the shared disk (each --arm names its own)")
    ap.add_argument("--measured", help="the measured files' tarball (a repository's relative paths)")
    ap.add_argument(
        "--out-dir", required=True, help="where the run's STATUS and results go, on the shared disk"
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--recipe", required=True, help="the recipe's path in the tree")
    ap.add_argument(
        "--recipe-file",
        help="the recipe on the shared disk, for a tree that holds none (a branch of main): copied into it",
    )
    ap.add_argument("--client", required=True, help="InferenceX's inferencex-e2e directory")
    ap.add_argument("--gpus", default="0,1,2,3", help="the cards the servers run on")
    ap.add_argument(
        "--node-gpus",
        default=POD_GPUS,
        help="--image: all the cards of the node; the ones beside --gpus are held idle under gpulock during a timed pair",
    )
    ap.add_argument(
        "--box-memory",
        default="1900g",
        help="--image: the memory cap of a node's box (docker --memory): the limit of the daily's CI pod, so a node's "
        "box is no roomier than the pod it stands in for; empty: none",
    )
    ap.add_argument("--work", help="the run's directory on the machine's own disk (default /tmp/NAME)")
    ap.add_argument(
        "--hold",
        help="the cards the runner gives the script (# SAFE_GPUS:); default --pair the whole pod, --check --gpus",
    )
    end = ap.add_mutually_exclusive_group(required=True)
    end.add_argument("--end", help="UTC, e.g. 2030-01-02T03:04:05Z: no step starts that cannot end by it")
    end.add_argument("--minutes", type=int, help="the run's minutes from its start")
    ap.add_argument(
        "--min-minutes",
        type=int,
        help=f"--pair: the minutes to the end the pair needs to start (default {MIN_MINUTES['pair']}; five levels warm: 45)",
    )
    ap.add_argument("--warm-from", help="another box's work directory on the pod: its caches copied first")
    ap.add_argument(
        "--warm-min-mb", type=int, default=DEFAULT_WARM_MB,
        help="with --warm-from: the copied caches under this many MB say the start is cold (a model's own: its served box's size)",
    )  # fmt: skip
    ap.add_argument("--copy", action="append", default=[], help="a file copied into the work directory")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pair", action="store_true", help="pair.sh's arms, timed")
    mode.add_argument(
        "--check", action="store_true", help="one untimed server: ops served and acceptance length"
    )
    mode.add_argument(
        "--window",
        type=int,
        help="CONC: one untimed server under the daily's load at CONC and a profiler window of --a0-seconds (a profile)",
    )
    ap.add_argument(
        "--window-prompts", type=int, help="--window: the load's requests (default max(10 x CONC, 100))"
    )
    ap.add_argument(
        "--window-open", type=int, default=45, help="--window: the load's seconds before the window opens"
    )
    ap.add_argument("--conc", help="the levels (each --arm names its own)")
    ap.add_argument(
        "--arm",
        action="append",
        default=[],
        help="NAME=TREE[,MEASURED]@CONC, in order: an arm of its own tree and levels (off: AKLR off), with --pair",
    )
    ap.add_argument("--arms", default="off,on,acc_on")
    ap.add_argument("--accuracy", help="the accuracy arms' concurrency (pair.sh --accuracy)")
    ap.add_argument("--niah", help="the NIAH set for the accuracy arms")
    ap.add_argument("--acc-off-from", help="a run directory whose acc_off arm is copied in, not run")
    ap.add_argument(
        "--a0", help="a load script for an A0 profiler window after the arms (SCRIPT CLIENT SECONDS)"
    )
    ap.add_argument(
        "--a0-seconds", type=int, default=4, help="the window's seconds: >= a wave of the load (c48: 15)"
    )
    ap.add_argument(
        "--a0-arms", default="on", help="on, or on,off: a window of each arm, the off arm with AKLR off"
    )
    ap.add_argument("--counts", help="--check: a script read on each window's trace and the server log")
    ap.add_argument("--al-against", help="--check: the reference arm's run directory (holding acc/)")
    ap.add_argument("--eval-work", help="--check: accuracy.sh's W (its eval venv), default the run's own")
    ap.add_argument(
        "--arm-env",
        action="append",
        default=[],
        help="NAME=SETTINGS: that --arm's own settings beside its measured files (an off arm of the same tree with its "
        "op disabled: AKLR_DISABLE=<contract>@<version>, main's measured ops served on both arms alike)",
    )
    ap.add_argument(
        "--arm-pair",
        action="append",
        default=[],
        help="ON=OFF: a contender and the arm it is measured against (default: each beside the arm named off)",
    )
    ap.add_argument(
        "--arm-gate",
        action="append",
        default=[],
        help="NAME=MINUTES: that --arm starts only if the first arm started at most MINUTES ago (a time box on the arms)",
    )
    ap.add_argument("--mark", help="the STATUS line that ends the run (default NAME_OVER)")
    ap.add_argument(
        "--image", help="a node's host (docker), not a pod: the boxes' image, IMAGE@sha256 (stack.json's)"
    )
    ap.add_argument(
        "--ro", help="with --image: directories mounted read-only (the weights on the node's disk)"
    )
    ap.add_argument(
        "--jit-seed",
        help="with --image: AITER's compiled modules (DIR/*.so, the same image and AITER commit) copied into each box's "
        "aiter-jit before its install (gpu_task box --jit-seed)",
    )
    ap.add_argument(
        "--cold-jit",
        action="store_true",
        help="with --image: accept a stack AITER's 20-minute cold compile (gpu_task box stops without a seed, a warm cache or this)",
    )
    ap.add_argument(
        "--gpulock", default="gpulock", help="with --image: the gpulock command (default: on the PATH)"
    )
    ap.add_argument("--owner", default="fuse-kernel", help="with --image: the cards' gpulock owner")
    ap.add_argument("--write", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.accuracy and not a.niah:
        ap.error("--accuracy needs --niah")
    if (a.jit_seed or a.cold_jit) and not a.image:
        ap.error("--jit-seed and --cold-jit are a node's (gpu_task box on a host with docker): give --image")
    if a.arm and not a.pair:
        ap.error("--arm is a timed pair's: give --pair")
    if a.window:
        a.conc = a.conc or str(a.window)
    if not a.arm and not (a.tree and a.conc):
        ap.error("--tree and --conc, or an --arm each")
    a.write.write_text(render(a))
    a.write.chmod(0o755)
    mode = "check" if a.check else f"window c{a.window}" if a.window else "pair"
    print(f"{a.write}: {mode} for {a.gpus}, out {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
