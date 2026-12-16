#!/bin/bash
# gpu_task.sh: on a GPU node's host, run one task in a container under one gpulock card lock, in the background.
#
#   gpu_task.sh box   --name C --image IMAGE@sha256:... --work DIR --gpu N [--tree DIR] [--recipe JSON] [--framework sglang|vllm]
#                     [--pull]   (a missing image pulled, 30 minutes at most; without it a missing image stops the box)
#                     [--ro DIR[,DIR...]]
#                     [--new PATH[,PATH...]]   (a tree without .git: these paths, the change's new files, left out of
#                     the `base` commit and committed on top, so validate --base base benches them)
#                     [--memory 1900g]
#                     [--jit-seed DIR]   (AITER's compiled modules, DIR/*.so, copied into the box's aiter-jit before its
#                     install, never over one there: a stack AITER's first install compiles module_deepgemm_opus
#                     single-threaded for about 20 minutes. Only modules of the same image and AITER commit; a
#                     module another toolchain built can need a newer libstdc++ than the image has)
#                     [--cold-jit]   (a node's box on a stack AITER with no compiled module_deepgemm_opus in its
#                     aiter-jit, no seed and no copied cache, stops before it starts: this accepts the compile; the
#                     module is GPU_TASK_COLD_MODULE, the slow one of the pinned AITER, module_deepgemm_opus by default)
#   gpu_task.sh run   --name C --work DIR --gpu N --tag T [--tree DIR] [--recipe JSON] [--minutes M] [--turn] [--wait] -- CMD...
#                     (--minutes: 15, or 90 for a serve_trace task; --wait: return with the task's exit code once it ends,
#                     for a script that goes on after it; without it run returns as the task starts)
#   gpu_task.sh weights --work DIR --src HUB_SNAPSHOT_DIR [--wait]   (--wait: return once the copy is whole)
#   gpu_task.sh warm  --model WORK/models/<hub dir> [--readers 48]   (no card, no lock: on the host)
#   gpu_task.sh cpu   --name C --work DIR --tag T [--tree DIR] -- CMD   (no card, no lock)
#   gpu_task.sh poll  --work DIR --tag T
#   gpu_task.sh stop  --name C --work DIR --tag T   (its command's session: TERM, then KILL after 20 s; the lock goes
#                     back as on a normal end, once the cards' memory has; a task still waiting for its lock: the wait
#                     ends, no --name needed)
#   gpu_task.sh look  [--name C] [--work DIR]   (read only: before a lock, or to see where a copy or a box stands)
#   gpu_task.sh keep  --work DIR --tag T --to DIR
#
# box: a container that sees only the job's cards (a job that sees some cards: the render nodes it sees; one that
#   sees every card: those of --gpu N or N,M,..., which rocm-smi in the box then lists alone), capped at CPUS cores (the host's by
#   default), DIR mounted at the same path, the lock directory mounted, no core dumps; with --tree, AKLR's stack
#   for the framework installed from that checkout into DIR/cache (a checkout without .git is git-initialized
#   first: the install reads its version from git). --memory caps the container's host memory as the daily CI pod's
#   is (1900 GiB): a server that registers its host KV with the GPU driver (vLLM's CPU offload, about 209 GB a rank
#   on Kimi-K3) filled a bare node, and the pages' migration once it was ready held the first prefill 1.5 s to over
#   10 minutes, ranks spinning at 0% GPU; under the cap nothing migrates.
#   CPUS caps the box's CPU share (docker --cpus, all of the host's cores online by default, not `nproc`: that is the caller's affinity, 1 under spur exec); CPUSET pins it to some host CPUs
#   (--cpuset-cpus, e.g. 0-31): a share alone lets compile and load threads run on the cores a timing arm beside it
#   uses, a pin keeps them off.
#   SHARED: the node's shared directories mounted read-write at the same path (comma-separated; by default the
#   cluster's NFS where the node has it, none where it does not).
#   --ro: directories mounted read-only at the same path: weights already on the node in another's directory, served
#   from there with nothing written into it (a draft copied into WORK/models: serve_trace --hub WORK/models).
# run: checks that no other owner waits for a card ("wanted by"; --turn where the cards' owner gave this task its
#   turn ahead of them: it queues anyway), takes card N's lock for at most --minutes, and
#   runs CMD in the container from the tree with the stack's environment, the recipe's launch.env (the baseline
#   times the path serving takes only with it), the skill's tools on PYTHONPATH, `ulimit -c 0` and no GPU core
#   dumps. Output in DIR/logs/T.log, the exit code in DIR/logs/T.rc. One lock per task: never chain them.
# weights: the model to the node's disk before serving. A serving trace: `run ... -- bash
#   $TOOLS/fuse_kernel/serve_trace.sh --recipe ... --model WORK/models/... --out ... --client ...`.
# warm: the weights into the page cache before a server's lock (warm.py, which says how much the cache holds):
#   read under the lock, Kimi-K3's 1.5 TB kept 8 cards idle 21 minutes.
# look: the node at a glance, read only: every card's lock (who, since when, who waits), the load and free memory,
#   the box and the processes in it, the work dir's disk, each model copied or still copying, the newest logs. A
#   lock is taken only beside fillers or nothing: a measured arm next to a build or a parse reads wrong.
# poll: the task's state and its last lines. keep: copies what validate wrote since the task began (measured
#   schemas, report) to --to, keeping the repository's relative paths, and lists any core file in the tree.
# A pod (no docker: a SaFE pod is the serving image itself, its cards given by its runner in SAFE_JOB_GPUS; or
#   GPU_TASK_POD=1): the same commands with no container and no gpulock. The pod's Python is every job's: on the
#   image's AITER box installs nothing into it (no pip): AKLR is the tree's by PYTHONPATH (run puts the tree first), its
#   entry points (the framework's plugin, AITER's provider) from a dist-info written under DIR/meta from the tree's
#   pyproject, install_aklr.sh's environment written to DIR/cache/aklr.env, and aklr and its plugin checked as a
#   server's process imports them; a recipe on stack.json's AITER still installs it, and AKLR, into the pod's Python
#   (install_aklr.sh; one AITER a pod: a box on another stops), and so one tree's AKLR a pod at a time: a box of another
#   tree stops while a task of the installed one runs, and a task whose box's tree is no longer the installed one
#   stops before it starts. box checks --gpu is the job's; run starts the task on
#   the --gpu cards, by their numbers, with the same time limit, logs and exit code; cpu, poll, stop, keep and look as
#   on a node.
set -uo pipefail
usage() { awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; }
case ${1:-} in -h | --help) usage; exit 0;; "") usage; exit 2;; esac
# the per-card lock (the gpu-share skill's gpulock): GPULOCK is its command where it is not on PATH
GL=${GPULOCK:-gpulock}
# a pod: no docker, so no box container and no lock (the runner gave the job its cards)
POD=${GPU_TASK_POD:-}
[ -n "$POD" ] || { command -v docker > /dev/null 2>&1 && POD=0 || POD=1; }
# a pod on stack.json's AITER: the tree whose AKLR its one Python has, and that tree's tasks running (a file a task:
# its host session's pid, work directory and tag)
POD_TREE=${GPU_TASK_POD_TREE:-/tmp/gpu_task.pod.tree}
POD_TASKS=${GPU_TASK_POD_TASKS:-/tmp/gpu_task.pod.tasks}
# only run takes a lock (warm, weights, box and the rest take none: a Kimi-K3 test's warm stopped here for want of it)
if [ "$1" = run ] && [ "$POD" = 0 ]; then
  command -v "${GL%% *}" > /dev/null || { echo "no gpulock: set GPULOCK to its command (e.g. 'python3 <path>/gpulock.py')" >&2; exit 2; }
fi
TOOLS=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)   # harness/scripts: fuse_kernel and op_census
mode=${1:-}; shift || true
NAME=; IMAGE=; WORK=; GPU=; TREE=; FRAMEWORK=; TAG=; RECIPE=; MINUTES=; TO=; MEMORY=; MODEL=; READERS=48; RO=; TURN=0; NEW=
WAIT=0; PULL=0; SEED=; COLD=0
COLD_MODULE=${GPU_TASK_COLD_MODULE:-module_deepgemm_opus}  # the slow one of the AITER stack.json pins: another once the pin moves
while [ $# -gt 0 ]; do
  case $1 in
    --name) NAME=$2; shift 2;; --image) IMAGE=$2; shift 2;; --work) WORK=$2; shift 2;; --gpu) GPU=$2; shift 2;;
    --tree) TREE=$2; shift 2;; --framework) FRAMEWORK=$2; shift 2;; --tag) TAG=$2; shift 2;;
    --recipe) RECIPE=$2; shift 2;; --minutes) MINUTES=$2; shift 2;; --to) TO=$2; shift 2;; --src) SRC=$2; shift 2;;
    --turn) TURN=1; shift;; --memory) MEMORY=$2; shift 2;; --model) MODEL=$2; shift 2;; --readers) READERS=$2; shift 2;; --ro) RO=$2; shift 2;; --new) NEW=$2; shift 2;;
    --wait) WAIT=1; shift;; --pull) PULL=1; shift;; --jit-seed) SEED=$2; shift 2;; --cold-jit) COLD=1; shift;;
    --) shift; break;; *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
die() { echo "gpu_task: $*" >&2; exit 2; }
seed_jit() {  # --jit-seed's modules into the box's aiter-jit, none over one already there; says how many
  [ -n "$SEED" ] || return 0
  ls "$SEED"/*.so > /dev/null 2>&1 || die "--jit-seed $SEED holds no .so"
  mkdir -p "$WORK/cache/aiter-jit" || die "cannot write $WORK/cache/aiter-jit"
  local f n=0
  for f in "$SEED"/*.so; do
    [ -e "$WORK/cache/aiter-jit/$(basename "$f")" ] && continue
    cp "$f" "$WORK/cache/aiter-jit/" || die "copying $f"
    n=$((n + 1))
  done
  echo "jit seed: $n module(s) from $SEED, $(find "$WORK/cache/aiter-jit" -maxdepth 1 -name '*.so' 2> /dev/null | wc -l) in $WORK/cache/aiter-jit"
}
tree_base() {  # a tree sent without .git: one commit tagged `base` (validate --base base benches what differs from
  # it); --new's paths (comma-separated, relative to the tree) are left out of it and committed on top, so a tree sent
  # with the files a change adds already in it has them benched as new
  [ -d "$TREE/.git" ] && return 0
  (cd "$TREE" && git init -q && git add -A \
    && for p in ${NEW//,/ }; do git rm -r -q --cached -- "$p" || exit 1; done \
    && git -c user.name=gpu_task -c user.email=gpu_task@localhost commit -qm base && git tag base \
    && if [ -n "$NEW" ]; then git add -A && git -c user.name=gpu_task -c user.email=gpu_task@localhost commit -qm "new: $NEW"; fi)
}
# a pod's task takes the cards its runner gave the job (SAFE_JOB_GPUS), none other
pod_cards() {
  [ -n "${SAFE_JOB_GPUS:-}" ] || { echo "(pod: no SAFE_JOB_GPUS: nothing says cards $GPU are this job's)"; return; }
  local g
  for g in ${GPU//,/ }; do
    [[ ,$SAFE_JOB_GPUS, == *,$g,* ]] || die "card $g is not this job's (SAFE_JOB_GPUS=$SAFE_JOB_GPUS): the pod's runner gave it another"
  done
}
# a tree as the pod's Python knows it: its path and commit
tree_id() { echo "$(cd "$1" && pwd -P) $(git -C "$1" rev-parse --short=12 HEAD 2> /dev/null)"; }
# the pod's registered tasks still running, one "tag (work directory)" a line; a task whose host session is gone is
# dropped (a task killed with its pod script, or by its runner, never deregistered)
pod_running() {
  local f host work tag
  for f in "$POD_TASKS"/*; do
    [ -f "$f" ] || continue
    read -r host work tag < "$f"
    if [ -n "$host" ] && kill -0 "$host" 2> /dev/null; then echo "$tag ($work)"; else rm -f "$f"; fi
  done
}
# the recipe's framework and AITER (the image's own where it has no "aiter" key)
recipe_stack() {
  AITER=image
  if [ -n "$RECIPE" ]; then
    read -r FROM_RECIPE AITER < <(python3 -c "import json, sys; r = json.load(open(sys.argv[1])); c = ' '.join(r['launch']['command']); print('vllm' if 'vllm' in c else 'sglang', r.get('aiter', 'image'))" "$RECIPE") \
      || die "cannot read $RECIPE"
    FRAMEWORK=${FRAMEWORK:-$FROM_RECIPE}
  else
    echo "(no --recipe: the image's own AITER and ${FRAMEWORK:-sglang}; pass the recipe to install as the daily e2e does)"
  fi
  FRAMEWORK=${FRAMEWORK:-sglang}
}

case $mode in
box)
  if [ "$POD" = 1 ]; then
    { [ -n "$NAME" ] && [ -n "$WORK" ] && [ -n "$GPU" ]; } || die "box needs --name --work --gpu"
    pod_cards
    mkdir -p "$WORK/cache" "$WORK/logs" || die "cannot write $WORK"
    seed_jit
    : > "$WORK/cards"  # no container: a task's cards are the pod's own numbers
    # what a container's -e gives its tasks, for run and cpu to source
    { echo "export HSA_COREDUMP_PATTERN=/dev/null PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 AITER_JIT_DIR=$WORK/cache/aiter-jit"
      echo "export TRITON_CACHE_DIR=$WORK/cache/triton FLYDSL_RUNTIME_CACHE_DIR=$WORK/cache/flydsl-runtime AKLR_KERNEL_CACHE_DIR=$WORK/cache/aklr-kernels"
    } > "$WORK/box.$NAME.env"
    echo "pod: no container; cards $GPU of ${SAFE_JOB_GPUS:-(no SAFE_JOB_GPUS)}"
    if [ -n "$TREE" ]; then
      tree_base
      recipe_stack
      # the pod has one Python: the AITER one box installed is every box's
      mark=${GPU_TASK_POD_MARK:-/tmp/gpu_task.pod.aiter}
      if [ -f "$mark" ] && [ "$(cat "$mark")" != "$AITER" ]; then
        die "this pod's Python has the $(cat "$mark") AITER already (one AITER a pod): ${RECIPE:-the image} wants $AITER"
      fi
      if [ "$AITER" = image ]; then
        # nothing into the pod's Python (other jobs serve on it): AKLR the tree's by PYTHONPATH, its entry points from a
        # dist-info of the tree's pyproject behind it, install_aklr.sh's environment written as it writes it
        dist=$WORK/meta/aklr-0+tree.dist-info
        # shellcheck disable=SC2015  # die where any step fails
        rm -rf "$dist" && mkdir -p "$dist" && printf 'Metadata-Version: 2.1\nName: aklr\nVersion: 0+tree\n' > "$dist/METADATA" \
          && python3 - "$TREE/pyproject.toml" > "$dist/entry_points.txt" << 'PY' || die "no entry points from $TREE/pyproject.toml"
import sys
import tomllib

groups = tomllib.load(open(sys.argv[1], "rb"))["project"]["entry-points"]
assert groups, "no entry points"
for group, items in groups.items():
    print(f"[{group}]")
    for name, value in items.items():
        print(f"{name} = {value}")
PY
        printf '%s\n' "FLYDSL_RUNTIME_CACHE_DIR=$WORK/cache/flydsl-runtime" "FLYDSL_AUTOTUNE_CACHE_DIR=$WORK/cache/flydsl-autotune" \
          "TRITON_CACHE_DIR=$WORK/cache/triton" "AKLR_KERNEL_CACHE_DIR=$WORK/cache/aklr-kernels" AKLR_COMPAT_PATCHES_STRICT=1 \
          > "$WORK/cache/aklr.env"
        echo "export PYTHONPATH=$WORK/meta\${PYTHONPATH:+:\$PYTHONPATH}" >> "$WORK/box.$NAME.env"
        case $FRAMEWORK in sglang) group=sglang.srt.plugins ;; *) group=vllm.general_plugins ;; esac
        # aklr and its plugin as a server's process imports them: the tree's, from a directory not the tree's
        (cd "$WORK/logs" && PYTHONPATH="$TREE:$WORK/meta" python3 - "$TREE" "$WORK/meta" "$group" << 'PY') > "$WORK/logs/install.log" 2>&1 \
          || die "aklr is not the tree's, or its plugin is not found: $WORK/logs/install.log"
import sys
from importlib.metadata import entry_points
from pathlib import Path

import aklr

tree, meta, group = sys.argv[1:4]
assert Path(aklr.__file__).resolve().is_relative_to(Path(tree).resolve()), aklr.__file__
eps = [e for e in entry_points(group=group) if e.name == "aklr"]
assert len(eps) == 1 and str(getattr(eps[0].dist, "_path", "")).startswith(meta), eps
print("aklr", aklr.__file__, ";", group, eps[0].value, "from", eps[0].dist._path)
PY
        echo "$AITER" > "$mark"
        echo "AKLR from $TREE ($(git -C "$TREE" log -1 --format=%h)) by PYTHONPATH for $FRAMEWORK, its entry points in $WORK/meta, nothing installed into the pod's Python; serving AITER: image"
      else
        # install_aklr.sh puts the tree's AKLR into the pod's one Python: another tree's task still serving there would
        # read this tree's code from then on (two trees' jobs at once on one pod), so another tree waits for them
        this=$(tree_id "$TREE")
        if [ -f "$POD_TREE" ] && [ "$(cat "$POD_TREE")" != "$this" ]; then
          busy=$(pod_running | paste -sd, -)
          [ -z "$busy" ] || die "another tree's task runs in this pod: the pod's Python has the AKLR of $(cat "$POD_TREE"), running $busy; one tree a pod on stack.json's AITER: run this box after them"
        fi
        echo "stack.json's AITER: installed into the pod's Python, AKLR with it (install_aklr.sh); every job on this pod then serves on it"
        # shellcheck disable=SC1090  # the box's environment, written above
        (cd "$TREE" && . "$WORK/box.$NAME.env" && bash scripts/install_aklr.sh "$WORK/cache" "$FRAMEWORK" "$AITER") > "$WORK/logs/install.log" 2>&1 \
          || die "install failed: $WORK/logs/install.log"
        echo "$AITER" > "$mark"
        echo "$this" > "$POD_TREE"
        echo "$this" > "$WORK/box.$NAME.tree"  # run checks the pod's Python still has it
        echo "AKLR installed from $TREE ($(git -C "$TREE" log -1 --format=%h)) for $FRAMEWORK, serving AITER: $AITER (the pod's Python)"
      fi
      echo "$AITER" > "$WORK/box.$NAME.aiter"  # run checks a recipe's "aiter" against it
    fi
    exit 0
  fi
  { [ -n "$NAME" ] && [ -n "$IMAGE" ] && [ -n "$WORK" ] && [ -n "$GPU" ]; } || die "box needs --name --image --work --gpu"
  case $IMAGE in *@sha256:*) ;; *) die "pin the image by digest";; esac
  # docker run pulls a missing image itself, with no time limit and no word: tens of GB on a node others measure on
  if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
    [ "$PULL" = 1 ] || die "$IMAGE is not on this node: pull it first, with a time limit (timeout 1800 docker pull $IMAGE), or give --pull"
    echo "pulling $IMAGE (--pull)"; timeout 1800 docker pull "$IMAGE" > /dev/null || die "docker pull $IMAGE failed or took over 30 minutes"
  fi
  mkdir -p "$WORK/cache" "$WORK/logs"
  seed_jit
  if [ -n "$TREE" ]; then  # the install below compiles module_deepgemm_opus on a stack AITER where none is compiled
    recipe_stack
    if [ "$AITER" = stack ] && [ "$COLD" != 1 ] && [ ! -f "$WORK/cache/aiter-jit/$COLD_MODULE.so" ]; then
      die "no compiled $COLD_MODULE in $WORK/cache/aiter-jit: a stack AITER's install compiles it single-threaded for about 20 minutes (a card has waited 25 minutes on it, a pod's 8 cards sat at 0%). Give --jit-seed DIR (compiled modules of this image and AITER), copy another box's cache here first, or --cold-jit to accept the compile (the module is GPU_TASK_COLD_MODULE: the slow one of the pinned AITER)"
    fi
  fi
  # mounted below: a path docker has to create is root's, mode 755, and no gpulock can write its lock files there
  LOCKS=${GPULOCK_DIR:-/mnt/m2m_nobackup/.gpulock}
  [ -d "$LOCKS" ] || die "$LOCKS does not exist: give GPULOCK_DIR, the directory gpulock keeps its locks in (it is not made here: a directory made for everyone to write is the cluster's to decide)"
  [ -w "$LOCKS" ] || die "$LOCKS is not writable"
  # while this runs, a task started beside it (run, as soon as a slot opens) holds its lock and waits for the box
  touch "$WORK/logs/box.$NAME.building"
  trap 'rm -f "$WORK/logs/box.$NAME.building"' EXIT
  timeout 20 docker image inspect "$IMAGE" > /dev/null 2>&1 || { [ "$PULL" = 1 ] && timeout 3600 docker pull "$IMAGE"; } \
    || die "$IMAGE: docker image inspect did not answer in 20 s (no --pull: nothing is pulled)"
  docker rm -f "$NAME" > /dev/null 2>&1
  # a scheduler's job may see only its own card: the container is made by dockerd, outside the job's device
  # cgroup, so map exactly the render nodes the job sees; a job that sees all of them maps --gpu's alone
  renders=(/dev/dri/renderD*)
  # card i's render node, by the KFD topology (a GPU node has a gfx target; the CPU's has none)
  mapfile -t minors < <(for n in $(find /sys/class/kfd/kfd/topology/nodes -mindepth 1 -maxdepth 1 -printf '%f\n' | sort -n); do
    awk '/gfx_target_version/ {g = $2} /drm_render_minor/ {m = $2} END {if (g != 0) print m}' \
      "/sys/class/kfd/kfd/topology/nodes/$n/properties" 2> /dev/null
  done)
  if [ ${#renders[@]} -lt "${NODE_CARDS:-8}" ]; then # the job's cards (one, or several for a TP>1 recipe)
    DEVICES=(); for d in "${renders[@]}" /dev/dri/card*; do DEVICES+=(--device="$d"); done; VISIBLE=()
    # the job's cards in the container's order (its device 0 is the first): run maps --gpu onto them; with no
    # ROCR_VISIBLE_DEVICES in the job, the cards whose render nodes it sees (an empty list made every run fail)
    cards=${ROCR_VISIBLE_DEVICES:-$(for i in "${!minors[@]}"; do [ -e "/dev/dri/renderD${minors[$i]}" ] && echo "$i"; done | paste -sd,)}
    [ -n "$cards" ] || die "cannot tell the job's cards: no ROCR_VISIBLE_DEVICES, render nodes ${renders[*]}"
    echo "$cards" > "$WORK/cards"
  else # the job sees every card: map the --gpu ones alone (rocm-smi in the container then lists them only)
    DEVICES=(); VISIBLE=()
    for g in ${GPU//,/ }; do
      m=${minors[$g]:-}
      [ -n "$m" ] || die "no render node for card $g (topology: ${minors[*]})"
      DEVICES+=(--device="/dev/dri/renderD$m")
      [ -e "/dev/dri/card$((m - 128))" ] && DEVICES+=(--device="/dev/dri/card$((m - 128))")
    done
    echo "$GPU" > "$WORK/cards"
  fi
  MOUNTS=()
  # SHARED: the node's shared directories, mounted read-write at the same path (comma-separated; by default the
  # cluster's NFS where the node has it). One the node lacks is not created: docker would make it root's, empty
  IFS=, read -ra shared_dirs <<< "${SHARED-/shared_nfs}"
  for d in "${shared_dirs[@]}"; do [ -d "$d" ] && MOUNTS+=(-v "$d:$d"); done
  IFS=, read -ra ro_dirs <<< "$RO"
  for d in "${ro_dirs[@]}"; do [ -d "$d" ] || die "no directory $d (--ro)"; MOUNTS+=(-v "$d:$d:ro"); done
  # --init: an init reaps a stopped server's orphans (with sleep as pid 1 a capture run left 20 defunct workers)
  docker run -d --init --name "$NAME" --network host --ipc=host --device=/dev/kfd "${DEVICES[@]}" --group-add video \
    --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --ulimit core=0 --cpus "${CPUS:-$(getconf _NPROCESSORS_ONLN)}" ${CPUSET:+--cpuset-cpus "$CPUSET"} \
    ${MEMORY:+--memory "$MEMORY" --memory-swap "$MEMORY"} \
    "${VISIBLE[@]}" -e HSA_COREDUMP_PATTERN=/dev/null -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -e AITER_JIT_DIR="$WORK/cache/aiter-jit" -e TRITON_CACHE_DIR="$WORK/cache/triton" \
    -e FLYDSL_RUNTIME_CACHE_DIR="$WORK/cache/flydsl-runtime" -e AKLR_KERNEL_CACHE_DIR="$WORK/cache/aklr-kernels" \
    -v "$LOCKS:$LOCKS" -v "$WORK:$WORK" "${MOUNTS[@]}" \
    --entrypoint sleep "$IMAGE" infinity > /dev/null || die "docker run failed"
  if [ ${#renders[@]} -lt "${NODE_CARDS:-8}" ]; then want=${#renders[@]}; else want=$(echo "$GPU" | tr ',' '\n' | wc -l); fi
  docker exec "$NAME" python3 -c "import torch; n = torch.cuda.device_count(); assert n == $want, n; print(n, 'card(s):', torch.cuda.get_device_name(0))" || { docker rm -f "$NAME" > /dev/null 2>&1; die "the container does not see exactly $want card(s): removed it"; }
  if [ -n "$TREE" ]; then
    # a tree sent without .git becomes one commit tagged `base`: apply a branch's commits on it (git am) and run
    # `validate --base base`; a shallow clone of the branch (with the base commit) serves as well
    tree_base
    # the serving AITER as the daily recipe has it: the recipe's "aiter" key (stack.json's for Kimi-K3 and Muse),
    # the image's own where it has none (DeepSeek, GLM, Qwen: every box ran stack.json's before, not the recipe's)
    recipe_stack
    docker exec -w "$TREE" "$NAME" bash -c "scripts/install_aklr.sh $WORK/cache $FRAMEWORK $AITER" > "$WORK/logs/install.log" 2>&1 \
      || die "install failed: $WORK/logs/install.log"
    echo "AKLR installed from $TREE ($(git -C "$TREE" log -1 --format=%h)) for $FRAMEWORK, serving AITER: $AITER"
    echo "$AITER" > "$WORK/box.$NAME.aiter"  # run checks a recipe's "aiter" against it
  fi
  ;;
run)
  { [ -n "$NAME" ] && [ -n "$WORK" ] && [ -n "$GPU" ] && [ -n "$TAG" ] && [ $# -gt 0 ]; } || die "run needs --name --work --gpu --tag -- CMD"
  # a served model's cold start (weights, JIT, graph capture: 35-46 minutes for a TP2 MoE on vLLM 0.34)
  # outlasts a 15-minute lock: a serve_trace task takes 90 unless --minutes says otherwise
  if [ -z "$MINUTES" ]; then
    case " $* " in *serve_trace.sh*) MINUTES=90; echo "--minutes 90 (a serve_trace task: its cold start alone can take 45)";; *) MINUTES=15;; esac
  fi
  # another owner's wait only: this owner's own earlier task waiting for its lock (an 8-card lock, and a one-card
  # task queued behind it) refused the second one
  if [ "$POD" = 1 ]; then
    pod_cards
  else
    locks=$($GL status 2>&1) || die "gpulock does not run ($GL): set GPULOCK to its command (e.g. 'python3 <path>/gpulock.py')"
    others=$(echo "$locks" | grep -o "wanted by [^ |]*" | grep -v "^wanted by ${GPULOCK_OWNER:-fuse-kernel}\$" | sort -u | paste -sd,)
    if [ -n "$others" ] && [ "$TURN" != 1 ]; then echo "$locks"; die "another session waits for a card ($others): not now (--turn if the cards' owner gave you this turn)"; fi
  fi
  mkdir -p "$WORK/logs" || die "cannot write $WORK/logs"
  # a pod on stack.json's AITER: the task serves the AKLR the pod's Python has, which must still be its box's tree's
  # (another tree's box installed since, its tasks done, replaced it); the task is registered while it runs
  register=
  if [ "$POD" = 1 ] && [ -f "$WORK/box.$NAME.tree" ]; then
    have=$(cat "$POD_TREE" 2> /dev/null)
    mine=$(cat "$WORK/box.$NAME.tree")
    [ "$have" = "$mine" ] || die "the pod's Python has the AKLR of ${have:-no tree} now, box $NAME was built on $mine (a box of another tree installed since): build box $NAME again before its task"
    mkdir -p "$POD_TASKS" || die "cannot write $POD_TASKS"
    register=$POD_TASKS/$(echo "$WORK $TAG" | md5sum | cut -c1-12)
  fi
  # the AITER the box was built on against the recipe the task serves (run's --recipe, or a serve_trace task's):
  # a box built for another recipe, or with none, serves another AITER and FlyDSL than the daily e2e does (an image's
  # own AITER without aiter.plugin: no AKLR provider op attaches), and the arm measures that instead
  served=$RECIPE
  if [ -z "$served" ]; then
    args=("$@")
    for i in "${!args[@]}"; do [ "${args[$i]}" = --recipe ] && served=${args[$((i + 1))]:-}; done
    [ -z "$served" ] || [[ $served == /* ]] || served=${TREE:-$WORK}/$served
  fi
  if [ -n "$served" ] && [ -f "$WORK/box.$NAME.aiter" ]; then
    want=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get('aiter', 'image'))" "$served") \
      || die "cannot read $served"
    have=$(cat "$WORK/box.$NAME.aiter")
    [ "$want" = "$have" ] || die "box $NAME serves on the $have AITER, the recipe $served on $want: build the box with --recipe $served"
  fi
  ENV=
  if [ -n "$RECIPE" ]; then
    ENV=$(python3 -c "import json, shlex, sys; print(' '.join(f'{k}={shlex.quote(str(v))}' for k, v in json.load(open(sys.argv[1]))['launch'].get('env', {}).items()))" "$RECIPE") \
      || die "no launch.env in $RECIPE"
  fi
  CMD=$(printf '%q ' "$@")
  # a box over several of the job's cards: the task sees the locked ones only (container device numbers)
  INSIDE=
  if [ "$POD" = 1 ]; then
    INSIDE=$GPU  # no container: the job's cards by the pod's own numbers
  elif [ -n "$(tr -d '[:space:]' < "$WORK/cards" 2> /dev/null)" ]; then
    INSIDE=$(python3 -c "import sys; cards = open(sys.argv[1]).read().split()[0].split(','); want = sys.argv[2].split(','); idx = [cards.index(g) for g in want]; print(','.join(map(str, idx)) if idx != list(range(len(cards))) else '')" "$WORK/cards" "$GPU") \
      || die "--gpu $GPU is not among the cards the box was made with ($(cat "$WORK/cards")): a box sees its own cards only; make one for these (box --name <another> --gpu $GPU, the same --work and --tree)"
  fi
  cat > "$WORK/logs/$TAG.sh" << EOF
ulimit -c 0; export HSA_COREDUMP_PATTERN=/dev/null GPU_TASK_TAG=$TAG ${INSIDE:+HIP_VISIBLE_DEVICES=$INSIDE}
[ -f $WORK/box.$NAME.env ] && . $WORK/box.$NAME.env
[ -f $WORK/cache/aklr.env ] && { set -a; . $WORK/cache/aklr.env; set +a; }
export $ENV PYTHONPATH=${TREE:+$TREE:}$TOOLS\${PYTHONPATH:+:\$PYTHONPATH}
cd ${TREE:-$WORK}
# a JIT build killed mid-way (a lock's end, a stop) leaves its lock file, and the next server waits on it for good
# ("waiting for baton release"): with no other task of this box alive, no build is running
alive=\$(for f in $WORK/logs/*.sid; do [ "\$f" = $WORK/logs/$TAG.sid ] && continue; s=\$(cat "\$f" 2> /dev/null); [ -n "\$s" ] && ps -eo sid= | awk -v s="\$s" '\$1 == s' ; done | head -1)
[ -z "\$alive" ] && find $WORK/cache/aiter-jit -maxdepth 2 -name 'lock_*' -print -delete 2> /dev/null | sed 's/^/stale JIT lock removed: /'
touch $WORK/logs/$TAG.began
setsid $CMD &
pid=\$!
echo \$pid > $WORK/logs/$TAG.sid
# the time limit is kept here, inside the container: a timeout around docker exec kills only the client, and the
# task's server and clients ran on holding the card after its lock was gone
( sleep $((MINUTES * 60)); kill -TERM -- -\$pid 2> /dev/null; sleep 20; kill -9 -- -\$pid 2> /dev/null ) &
watchdog=\$!
trap 'kill -9 -- -\$pid 2> /dev/null' TERM INT
wait \$pid; rc=\$?
# the watchdog's subshell first, then its sleep: a sleep killed first lets the subshell run on into its kills of a
# process group whose number may be another's by then; and a subshell killed alone left its sleep in the container
sleeper=\$(pgrep -P \$watchdog 2> /dev/null)
kill \$watchdog 2> /dev/null
[ -n "\$sleeper" ] && kill \$sleeper 2> /dev/null
# a server's workers outlive the command (a drain after SIGTERM): stop the whole session and wait for it, so the
# lock is not released while the card still holds their memory
kill -9 -- -\$pid 2> /dev/null
for i in \$(seq 120); do ps -eo sid=,stat= | awk -v s=\$pid '\$1 == s && \$2 !~ /Z/' | grep -q . || break; sleep 1; done
# and their memory comes back tens of seconds after they are gone (a server killed at 95% VRAM)
for i in \$(seq 90); do
  # the task's every card, the fullest of them: the first card alone released an 8-card lock with four cards still at
  # 91-92% (Kimi-K3 vLLM); its own cards only, as a one-card task in a box of eight sees the others' fillers
  used=\$(rocm-smi ${INSIDE:+-d ${INSIDE//,/ }} --showmemuse 2> /dev/null | awk -F: '/VRAM%/ {gsub(/ /, "", \$NF); if (\$NF + 0 > m) m = \$NF + 0; n++} END {if (n) print m}')
  [ -z "\$used" ] || [ "\$used" -le 5 ] && break; sleep 1
done
exit \$rc
EOF
  rm -f "$WORK/logs/$TAG.rc" "$WORK/logs/$TAG.began" "$WORK/logs/$TAG.sid"
  # in the lock, on the host: a box still being built beside this run (both started at once, so that the lock is
  # asked for at once: another owner's lock taken in the 2 minutes a box takes queued a one-card check, twice) is
  # waited for, 10 minutes at most
  RUNNER="docker exec $NAME"
  [ "$POD" = 1 ] && RUNNER=  # a pod: the task script runs in the pod itself
  cat > "$WORK/logs/$TAG.host.sh" << EOF
for i in \$(seq 600); do [ -e $WORK/logs/box.$NAME.building ] || break; sleep 1; done
exec timeout $((MINUTES * 60 + 240)) $RUNNER bash $WORK/logs/$TAG.sh
EOF
  if [ "$POD" = 1 ]; then  # no lock to wait in
    setsid nohup bash -c "bash $WORK/logs/$TAG.host.sh; echo \$? > $WORK/logs/$TAG.rc${register:+; rm -f $register}" > "$WORK/logs/$TAG.log" 2>&1 < /dev/null &
    [ -z "$register" ] || echo "$! $WORK $TAG" > "$register"
  else
    setsid nohup bash -c "$GL run --gpus $GPU --owner \${GPULOCK_OWNER:-fuse-kernel} --purpose 'fuse-kernel $TAG' --wait 1800 \
      --cleanup 'docker exec $NAME bash -c \"kill -9 -- -\\\$(cat $WORK/logs/$TAG.sid) 2> /dev/null\"' -- \
      bash $WORK/logs/$TAG.host.sh; echo \$? > $WORK/logs/$TAG.rc" \
      > "$WORK/logs/$TAG.log" 2>&1 < /dev/null &
  fi
  echo $! > "$WORK/logs/$TAG.host" # the host session that waits for the lock: stop ends it before the task begins
  echo "started $TAG: $WORK/logs/$TAG.log"
  if [ "$WAIT" = 1 ]; then # until the task's rc: a script that goes on after it (copies its output, removes the box)
    until [ -s "$WORK/logs/$TAG.rc" ]; do sleep 10; done
    rc=$(cat "$WORK/logs/$TAG.rc"); tail -n 5 "$WORK/logs/$TAG.log"; echo "$TAG ended: rc=$rc"; exit "$rc"
  fi
  ;;
weights)
  # weights: copy a hub snapshot (symlinks followed) to the node's local disk in the background; WORK/models/<name>.
  # A recipe's other hub models (a draft) are copied the same way: serve_trace takes their names to these copies
  { [ -n "$WORK" ] && [ -n "${SRC:-}" ]; } || die "weights needs --work --src SNAPSHOT_DIR"
  dst="$WORK/models/$(basename "$(dirname "$(dirname "$SRC")")")"
  mkdir -p "$dst" "$WORK/logs"
  # one copy a file, 24 at once: a single stream read the cluster NFS at about 70 MB/s, parallel ones at GB/s.
  # Each source file leaves the page cache once copied (dd's nocache): Kimi-K3's 1.5 TB read and 1.5 TB written are
  # more than a 2.75 TB node holds, and the reclaim that follows takes the copy's own pages (and --warm's) as well
  rm -f "$dst/.copied"
  setsid nohup bash -c "cd '$SRC' && find -L . -type d -exec mkdir -p '$dst'/{} \; && find -L . -type f -print0 \
    | xargs -0 -P 24 -I{} sh -c 'cp -L \"\$1\" \"\$2\" && dd if=\"\$1\" iflag=nocache count=0 status=none' _ {} '$dst'/{} \
    && touch '$dst/.copied'" > "$WORK/logs/weights.$(basename "$dst").log" 2>&1 < /dev/null &
  echo $! > "$WORK/logs/weights.$(basename "$dst").pid"
  echo "copying to $dst (done when $dst/.copied exists)"
  if [ "$WAIT" = 1 ]; then
    while kill -0 "$(cat "$WORK/logs/weights.$(basename "$dst").pid")" 2> /dev/null; do sleep 10; done
    [ -f "$dst/.copied" ] || die "the copy ended without $dst/.copied: $WORK/logs/weights.$(basename "$dst").log"
    echo "copied: $dst"
  fi
  ;;
warm)
  [ -n "$MODEL" ] || die "warm needs --model WORK/models/<hub dir>"
  # a copy weights started into it still running: wait for it, or the read takes half the files
  pidf="$(dirname "$(dirname "$MODEL")")/logs/weights.$(basename "$MODEL").pid"
  if [ ! -e "$MODEL/.copied" ] && [ -f "$pidf" ]; then
    echo "waiting for the copy to $MODEL"
    while [ ! -e "$MODEL/.copied" ] && kill -0 "$(cat "$pidf")" 2> /dev/null; do sleep 5; done
    [ -e "$MODEL/.copied" ] || die "the copy to $MODEL ended with no .copied: see logs/weights.$(basename "$MODEL").log"
  fi
  python3 "$TOOLS/fuse_kernel/warm.py" "$MODEL" "$READERS"
  ;;
cpu)
  # cpu: a task in the container with no card and no lock (hits over a capture, a census parse): no GPU visible (HIP and
  # CUDA_VISIBLE_DEVICES empty; ROCR_VISIBLE_DEVICES=-1 makes ROCr abort the process)
  { [ -n "$NAME" ] && [ -n "$WORK" ] && [ -n "$TAG" ] && [ $# -gt 0 ]; } || die "cpu needs --name --work --tag -- CMD"
  mkdir -p "$WORK/logs"
  CMD=$(printf '%q ' "$@")
  if [ "$POD" = 1 ]; then
    setsid nohup bash -c "cd ${TREE:-$WORK} && { [ -f $WORK/box.$NAME.env ] && . $WORK/box.$NAME.env; export HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= PYTHONPATH=${TREE:+$TREE:}$TOOLS; $CMD; }; echo \$? > $WORK/logs/$TAG.rc" \
      > "$WORK/logs/$TAG.log" 2>&1 < /dev/null &
  else
    setsid nohup bash -c "docker exec -e HIP_VISIBLE_DEVICES= -e CUDA_VISIBLE_DEVICES= -w ${TREE:-$WORK} $NAME bash -c 'export PYTHONPATH=${TREE:+$TREE:}$TOOLS; $CMD'; echo \$? > $WORK/logs/$TAG.rc" \
      > "$WORK/logs/$TAG.log" 2>&1 < /dev/null &
  fi
  echo "started $TAG (no card): $WORK/logs/$TAG.log"
  ;;
look)
  if [ "$POD" = 1 ]; then
    echo "--- pod: the job's cards ${SAFE_JOB_GPUS:-(no SAFE_JOB_GPUS)}"; rocm-smi --showmemuse 2> /dev/null | grep VRAM%
  else
    echo "--- locks"; $GL status 2>&1 || echo "(gpulock does not run: set GPULOCK to its command)"
  fi
  echo "--- load"; uptime; free -g | sed -n '1,2p'
  if [ -n "$NAME" ] && [ "$POD" = 1 ]; then
    echo "--- box $NAME (the pod's Python): AITER $(cat "$WORK/box.$NAME.aiter" 2> /dev/null || echo '(no AKLR installed)')"
    for f in "$WORK"/logs/*.sid; do
      [ -f "$f" ] && ps -o pid,etime,stat,args -s "$(cat "$f")" 2> /dev/null | tail -n +2 | cut -c1-140
    done
  elif [ -n "$NAME" ]; then
    echo "--- box $NAME"; docker ps -a --filter "name=^${NAME}\$" --format '{{.Names}} {{.Status}} {{.Image}}'
    docker exec "$NAME" ps -eo pid,etime,stat,args 2> /dev/null | awk 'NR == 1 || $4 !~ /^(ps|sleep|\/sbin\/docker-init)/' | cut -c1-140
  fi
  if [ -n "$WORK" ]; then
    echo "--- $WORK"; df -h "$WORK" | tail -1
    for m in "$WORK"/models/*/; do
      [ -d "$m" ] && echo "  $(du -sh "$m" 2> /dev/null | cut -f1)  $(basename "$m")  $([ -f "$m/.copied" ] && echo copied || echo copying)"
    done
    find "$WORK/logs" -maxdepth 1 -type f -printf '%T@ %f\n' 2> /dev/null | sort -rn | head -6 | cut -d' ' -f2- \
      | sed 's/^/  log: /'
  fi
  ;;
poll)
  { [ -n "$WORK" ] && [ -n "$TAG" ]; } || die "poll needs --work --tag"
  if [ -f "$WORK/logs/$TAG.rc" ]; then echo "$TAG finished: rc=$(cat "$WORK/logs/$TAG.rc")"; else echo "$TAG running"; fi
  tail -n "${LINES_SHOWN:-15}" "$WORK/logs/$TAG.log"
  ;;
stop)
  # a task to end early (a hung server, a wrong arm): its command's session, recorded at its start, from inside the
  # box; the task script then waits for the cards' memory and gpulock releases the lock (Kimi-K3 vLLM: three by hand)
  { [ -n "$WORK" ] && [ -n "$TAG" ]; } || die "stop needs --work --tag (and --name once the task has begun)"
  if [ ! -f "$WORK/logs/$TAG.began" ]; then
    # still waiting for its lock (a manager reordered the node: Kimi-K3's one-card check queued behind an 8-card
    # lock): end the host session that waits, which holds no card; gpulock drops its "wanted by"
    { host=$(cat "$WORK/logs/$TAG.host" 2> /dev/null) && [ -n "$host" ]; } || die "$TAG has not begun and records no waiting session"
    kill -TERM -- -"$host" 2> /dev/null
    for i in $(seq 20); do ps -eo sid=,stat= | awk -v s="$host" '$1 == s && $2 !~ /Z/' | grep -q . || break; sleep 1; done
    kill -9 -- -"$host" 2> /dev/null
    echo "stopped $TAG before it began: its wait for the lock ended"
    exit 0
  fi
  [ -n "$NAME" ] || die "$TAG has begun: stop needs --name, its box"
  { sid=$(cat "$WORK/logs/$TAG.sid" 2> /dev/null) && [ -n "$sid" ]; } || die "$TAG has no session recorded"
  stopper="kill -TERM -- -$sid 2> /dev/null; for i in \$(seq 20); do ps -eo sid= | grep -qw $sid || exit 0; sleep 1; done; kill -9 -- -$sid 2> /dev/null"
  if [ "$POD" = 1 ]; then
    bash -c "$stopper"
  else
    docker exec "$NAME" bash -c "$stopper" || die "docker exec failed"
  fi
  for i in $(seq 180); do [ -f "$WORK/logs/$TAG.rc" ] && break; sleep 1; done
  echo "stopped $TAG: rc $(cat "$WORK/logs/$TAG.rc" 2> /dev/null || echo 'not yet written')"
  ;;
keep)
  { [ -n "$WORK" ] && [ -n "$TAG" ] && [ -n "$TO" ]; } || die "keep needs --work --tag --to"
  began="$WORK/logs/$TAG.began"; [ -f "$began" ] || die "$TAG never began"
  mkdir -p "$TO"
  root=$(realpath -m "${TREE:-$WORK}")
  # validate writes its report and the measured schemas under aklr_validation/ (or its --out) and the tree; a tree
  # inside WORK is read once, as itself (read again through WORK, its files were kept twice)
  inside=$(realpath -m --relative-to="$(realpath -m "$WORK")" "$root")
  for base in "$root" "$(realpath -m "$WORK")"; do
    [ "$base" != "$root" ] && [ "$inside" = . ] && continue
    kept=$(realpath -m --relative-to="$base" "$TO")
    (cd "$base" && find . -newer "$began" -type f \( -path "*/impls/*.json" -o -path "*/schemas/*.json" -o -name "report.*" \) \
      -not -path "./.git/*" -not -path "./$kept/*" -not -path "./logs/*" -not -path "./$inside/*" -print0 \
      | xargs -0 -r cp --parents -t "$TO")
  done
  echo "kept $(find "$TO" -type f | wc -l) files in $TO"
  find "$root" -maxdepth 3 -name "core*" -size +1M -newer "$began" 2>/dev/null | sed 's/^/core file: /'
  ;;
*) usage; echo "unknown mode $mode" >&2; exit 2;;
esac
