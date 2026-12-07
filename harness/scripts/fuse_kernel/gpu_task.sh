#!/bin/bash
# gpu_task.sh: on a GPU node's host, run one task in a container under one gpulock card lock, in the background.
#
#   gpu_task.sh box   --name C --image IMAGE@sha256:... --work DIR --gpu N [--tree DIR] [--framework sglang|vllm]
#   gpu_task.sh run   --name C --work DIR --gpu N --tag T [--tree DIR] [--recipe JSON] [--minutes 15] -- CMD...
#   gpu_task.sh weights --work DIR --src HUB_SNAPSHOT_DIR
#   gpu_task.sh cpu   --name C --work DIR --tag T [--tree DIR] -- CMD   (no card, no lock)
#   gpu_task.sh poll  --work DIR --tag T
#   gpu_task.sh keep  --work DIR --tag T --to DIR
#
# box: a container that sees only the job's cards (the render nodes the job sees; on a node whose every card it
#   sees, ROCR_VISIBLE_DEVICES=N; --gpu N or N,M,... for the lock), capped at the job's cores, DIR mounted at the same path, the lock directory mounted, no core dumps; with --tree, AKLR's stack
#   for the framework installed from that checkout into DIR/cache (a checkout without .git is git-initialized
#   first: the install reads its version from git).
# run: checks that no other session waits for a card ("wanted by"), takes card N's lock for at most --minutes, and
#   runs CMD in the container from the tree with the stack's environment, the recipe's launch.env (the baseline
#   times the path serving takes only with it), the skill's tools on PYTHONPATH, `ulimit -c 0` and no GPU core
#   dumps. Output in DIR/logs/T.log, the exit code in DIR/logs/T.rc. One lock per task: never chain them.
# weights: the model to the node's disk before serving. A serving trace: `run ... -- bash
#   $TOOLS/fuse_kernel/serve_trace.sh --recipe ... --model WORK/models/... --out ... --client ...`.
# poll: the task's state and its last lines. keep: copies what validate wrote since the task began (measured
#   schemas, report) to --to, keeping the repository's relative paths, and lists any core file in the tree.
set -uo pipefail
# the per-card lock (the gpu-share skill's gpulock): GPULOCK is its command where it is not on PATH
GL=${GPULOCK:-gpulock}
command -v "${GL%% *}" > /dev/null || { echo "no gpulock: set GPULOCK to its command (e.g. 'python3 <path>/gpulock.py')" >&2; exit 2; }
TOOLS=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)   # harness/scripts: fuse_kernel and op_census
mode=${1:-}; shift || true
NAME=; IMAGE=; WORK=; GPU=; TREE=; FRAMEWORK=sglang; TAG=; RECIPE=; MINUTES=15; TO=
while [ $# -gt 0 ]; do
  case $1 in
    --name) NAME=$2; shift 2;; --image) IMAGE=$2; shift 2;; --work) WORK=$2; shift 2;; --gpu) GPU=$2; shift 2;;
    --tree) TREE=$2; shift 2;; --framework) FRAMEWORK=$2; shift 2;; --tag) TAG=$2; shift 2;;
    --recipe) RECIPE=$2; shift 2;; --minutes) MINUTES=$2; shift 2;; --to) TO=$2; shift 2;; --src) SRC=$2; shift 2;;
    --) shift; break;; *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
die() { echo "gpu_task: $*" >&2; exit 2; }

case $mode in
box)
  [ -n "$NAME" ] && [ -n "$IMAGE" ] && [ -n "$WORK" ] && [ -n "$GPU" ] || die "box needs --name --image --work --gpu"
  case $IMAGE in *@sha256:*) ;; *) die "pin the image by digest";; esac
  mkdir -p "$WORK/cache" "$WORK/logs"
  # mounted below: a path docker has to create is root's, mode 755, and no gpulock can write its lock files there
  LOCKS=${GPULOCK_DIR:-/mnt/m2m_nobackup/.gpulock}
  mkdir -p "$LOCKS" && chmod a+rwx "$LOCKS" 2> /dev/null; [ -w "$LOCKS" ] || die "$LOCKS is not writable"
  timeout 20 docker image inspect "$IMAGE" > /dev/null 2>&1 || timeout 3600 docker pull "$IMAGE" || die "pull failed"
  docker rm -f "$NAME" > /dev/null 2>&1
  # a scheduler's job may see only its own card: the container is made by dockerd, outside the job's device
  # cgroup, so map exactly the render nodes the job sees; with all of them, ROCR_VISIBLE_DEVICES picks the card
  # (HIP and torch then see one; rocm-smi still lists all)
  renders=(/dev/dri/renderD*)
  if [ ${#renders[@]} -lt "${NODE_CARDS:-8}" ]; then # the job's cards (one, or several for a TP>1 recipe)
    DEVICES=(); for d in "${renders[@]}" /dev/dri/card*; do DEVICES+=(--device="$d"); done; VISIBLE=()
    # the job's cards in the container's order (its device 0 is the first): run maps --gpu onto them
    echo "${ROCR_VISIBLE_DEVICES:-}" > "$WORK/cards"
  else # the job sees every card: map the --gpu ones alone (rocm-smi in the container then lists them only)
    DEVICES=(); VISIBLE=()
    mapfile -t minors < <(for n in $(ls /sys/class/kfd/kfd/topology/nodes | sort -n); do
      awk '/gfx_target_version/ {g = $2} /drm_render_minor/ {m = $2} END {if (g != 0) print m}' \
        "/sys/class/kfd/kfd/topology/nodes/$n/properties" 2> /dev/null
    done)
    for g in ${GPU//,/ }; do
      m=${minors[$g]:-}
      [ -n "$m" ] || die "no render node for card $g (topology: ${minors[*]})"
      DEVICES+=(--device="/dev/dri/renderD$m")
      [ -e "/dev/dri/card$((m - 128))" ] && DEVICES+=(--device="/dev/dri/card$((m - 128))")
    done
    echo "$GPU" > "$WORK/cards"
  fi
  # --init: an init reaps a stopped server's orphans (with sleep as pid 1 a capture run left 20 defunct workers)
  docker run -d --init --name "$NAME" --network host --ipc=host --device=/dev/kfd "${DEVICES[@]}" --group-add video \
    --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --ulimit core=0 --cpus "${CPUS:-$(nproc)}" \
    "${VISIBLE[@]}" -e HSA_COREDUMP_PATTERN=/dev/null -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -e AITER_JIT_DIR="$WORK/cache/aiter-jit" -e TRITON_CACHE_DIR="$WORK/cache/triton" \
    -e FLYDSL_RUNTIME_CACHE_DIR="$WORK/cache/flydsl-runtime" -e AKLR_KERNEL_CACHE_DIR="$WORK/cache/aklr-kernels" \
    -v "$LOCKS:$LOCKS" -v "$WORK:$WORK" -v /shared_nfs:/shared_nfs \
    --entrypoint sleep "$IMAGE" infinity > /dev/null || die "docker run failed"
  want=$([ ${#renders[@]} -lt "${NODE_CARDS:-8}" ] && echo ${#renders[@]} || echo "$GPU" | tr ',' '\n' | wc -l)
  docker exec "$NAME" python3 -c "import torch; n = torch.cuda.device_count(); assert n == $want, n; print(n, 'card(s):', torch.cuda.get_device_name(0))" || { docker rm -f "$NAME" > /dev/null 2>&1; die "the container does not see exactly $want card(s): removed it"; }
  if [ -n "$TREE" ]; then
    # a tree sent without .git becomes one commit tagged `base`: apply a branch's commits on it (git am) and run
    # `validate --base base`; a shallow clone of the branch (with the base commit) serves as well
    [ -d "$TREE/.git" ] || (cd "$TREE" && git init -q && git add -A && git -c user.name=gpu_task -c user.email=gpu_task@localhost commit -qm base && git tag base)
    docker exec -w "$TREE" "$NAME" bash -c "scripts/install_aklr.sh $WORK/cache $FRAMEWORK stack" > "$WORK/logs/install.log" 2>&1 \
      || die "install failed: $WORK/logs/install.log"
    echo "AKLR's $FRAMEWORK stack installed from $TREE ($(git -C "$TREE" log -1 --format=%h))"
  fi
  ;;
run)
  [ -n "$NAME" ] && [ -n "$WORK" ] && [ -n "$GPU" ] && [ -n "$TAG" ] && [ $# -gt 0 ] || die "run needs --name --work --gpu --tag -- CMD"
  if $GL status 2>&1 | grep -q "wanted by"; then $GL status; die "another session waits for a card: not now"; fi
  mkdir -p "$WORK/logs" || die "cannot write $WORK/logs"
  ENV=
  if [ -n "$RECIPE" ]; then
    ENV=$(python3 -c "import json, shlex, sys; print(' '.join(f'{k}={shlex.quote(str(v))}' for k, v in json.load(open(sys.argv[1]))['launch'].get('env', {}).items()))" "$RECIPE") \
      || die "no launch.env in $RECIPE"
  fi
  CMD=$(printf '%q ' "$@")
  # a box over several of the job's cards: the task sees the locked ones only (container device numbers)
  INSIDE=
  if [ -s "$WORK/cards" ]; then
    INSIDE=$(python3 -c "import sys; cards = open(sys.argv[1]).read().split()[0].split(','); want = sys.argv[2].split(','); print(','.join(str(cards.index(g)) for g in want) if len(cards) > len(want) else '')" "$WORK/cards" "$GPU") \
      || die "--gpu $GPU is not among the job's cards $(cat "$WORK/cards")"
  fi
  cat > "$WORK/logs/$TAG.sh" << EOF
ulimit -c 0; export HSA_COREDUMP_PATTERN=/dev/null GPU_TASK_TAG=$TAG ${INSIDE:+HIP_VISIBLE_DEVICES=$INSIDE}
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
kill \$watchdog 2> /dev/null
# a server's workers outlive the command (a drain after SIGTERM): stop the whole session and wait for it, so the
# lock is not released while the card still holds their memory
kill -9 -- -\$pid 2> /dev/null
for i in \$(seq 120); do ps -eo sid=,stat= | awk -v s=\$pid '\$1 == s && \$2 !~ /Z/' | grep -q . || break; sleep 1; done
# and their memory comes back tens of seconds after they are gone (a server killed at 95% VRAM)
for i in \$(seq 90); do
  used=\$(rocm-smi --showmemuse 2> /dev/null | awk -F: '/VRAM%/ {gsub(/ /, "", \$NF); print \$NF; exit}')
  [ -z "\$used" ] || [ "\$used" -le 5 ] && break; sleep 1
done
exit \$rc
EOF
  rm -f "$WORK/logs/$TAG.rc"
  setsid nohup bash -c "$GL run --gpus $GPU --owner \${GPULOCK_OWNER:-fuse-kernel} --purpose 'fuse-kernel $TAG' --wait 1800 \
    --cleanup 'docker exec $NAME bash -c \"kill -9 -- -\\\$(cat $WORK/logs/$TAG.sid) 2> /dev/null\"' -- \
    timeout $((MINUTES * 60 + 240)) docker exec $NAME bash $WORK/logs/$TAG.sh; echo \$? > $WORK/logs/$TAG.rc" \
    > "$WORK/logs/$TAG.log" 2>&1 < /dev/null &
  echo "started $TAG: $WORK/logs/$TAG.log"
  ;;
weights)
  # weights: copy a hub snapshot (symlinks followed) to the node's local disk in the background; WORK/models/<name>
  [ -n "$WORK" ] && [ -n "${SRC:-}" ] || die "weights needs --work --src SNAPSHOT_DIR"
  dst="$WORK/models/$(basename "$(dirname "$(dirname "$SRC")")")"
  mkdir -p "$dst" "$WORK/logs"
  # one copy a file, 24 at once: a single stream read the cluster NFS at about 70 MB/s, parallel ones at GB/s
  rm -f "$dst/.copied"
  setsid nohup bash -c "cd '$SRC' && find -L . -type d -exec mkdir -p '$dst'/{} \; && find -L . -type f -print0 \
    | xargs -0 -P 24 -I{} cp -L {} '$dst'/{} && touch '$dst/.copied'" > "$WORK/logs/weights.log" 2>&1 < /dev/null &
  echo "copying to $dst (done when $dst/.copied exists)"
  ;;
cpu)
  # cpu: a task in the container with no card and no lock (hits over a capture, a census parse): no GPU visible
  [ -n "$NAME" ] && [ -n "$WORK" ] && [ -n "$TAG" ] && [ $# -gt 0 ] || die "cpu needs --name --work --tag -- CMD"
  mkdir -p "$WORK/logs"
  CMD=$(printf '%q ' "$@")
  setsid nohup bash -c "docker exec -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES=-1 -e CUDA_VISIBLE_DEVICES= -w ${TREE:-$WORK} $NAME bash -c 'export PYTHONPATH=${TREE:+$TREE:}$TOOLS; $CMD'; echo \$? > $WORK/logs/$TAG.rc" \
    > "$WORK/logs/$TAG.log" 2>&1 < /dev/null &
  echo "started $TAG (no card): $WORK/logs/$TAG.log"
  ;;
poll)
  [ -n "$WORK" ] && [ -n "$TAG" ] || die "poll needs --work --tag"
  if [ -f "$WORK/logs/$TAG.rc" ]; then echo "$TAG finished: rc=$(cat "$WORK/logs/$TAG.rc")"; else echo "$TAG running"; fi
  tail -n "${LINES_SHOWN:-15}" "$WORK/logs/$TAG.log"
  ;;
keep)
  [ -n "$WORK" ] && [ -n "$TAG" ] && [ -n "$TO" ] || die "keep needs --work --tag --to"
  began="$WORK/logs/$TAG.began"; [ -f "$began" ] || die "$TAG never began"
  mkdir -p "$TO"
  root=${TREE:-$WORK}
  # validate writes its report and the measured schemas under aklr_validation/ (or its --out) and the tree
  for base in "$root" "$WORK"; do
    kept=$(realpath -m --relative-to="$base" "$TO")
    (cd "$base" && find . -newer "$began" -type f \( -path "*/impls/*.json" -o -path "*/schemas/*.json" -o -name "report.*" \) \
      -not -path "./.git/*" -not -path "./$kept/*" -not -path "./logs/*" -print0 | xargs -0 -r cp --parents -t "$TO")
  done
  echo "kept $(find "$TO" -type f | wc -l) files in $TO"
  find "$root" -maxdepth 3 -name "core*" -size +1M -newer "$began" 2>/dev/null | sed 's/^/core file: /'
  ;;
*) sed -n '2,20p' "$0"; exit 2;;
esac
