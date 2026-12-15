#!/usr/bin/env bash
# A run's campaigns in their pod: one GPU, in the campaign's image. execute.py has put the pod's part of this
# checkout's scripts/ and the run's campaign/ (container.env, and spec.json for one campaign or <n>/spec.json
# for each of several) under /root/shepherd, root's alone, and runs `bash scripts/campaign/run_in_pod.sh` there
# once, as root, in a detached worker, with ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL and no runner's
# environment.
#
# A campaign runs as UID 65534, without capabilities, in a directory of its own, with only the environment
# allowed below: SaFE's key and this tree stay out of its reach. Before any campaign runs,
# root's /root/shepherd/uid holds the uid that setpriv, given the campaigns' options, actually gives. What a
# campaign returns is read as its user, through no link, into campaign/out (campaign/out/<n> for several).
# The exit code is a failing campaign's, else 1 when the outputs could not be taken, else 0; 1 also when the
# pod cannot keep a campaign in bounds, before any runs. Nothing here prints a variable's value, and the
# LLM key reaches a campaign through its environment alone, never a command's arguments.
set -uo pipefail
umask 077

CAMPAIGN_UID=65534

die() {
  echo "run_in_pod.sh: $*" >&2
  exit 1
}

# The variables of the pod a campaign keeps: its image's runtime, never one that may hold a credential.
allowed_name() {
  local name=$1
  [[ $name =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || return 1
  [[ ${name^^} =~ KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|COOKIE|PRIVATE ]] && return 1
  case $name in
    PATH | LD_LIBRARY_PATH | LANG | LANGUAGE | TZ | TERM | MAX_JOBS | GPU_ARCHS | CUDA_VISIBLE_DEVICES) return 0 ;;
    PYTHONPATH | PYTHONUNBUFFERED | PYTHONIOENCODING | PYTHONDONTWRITEBYTECODE) return 0 ;;
    VIRTUAL_ENV | CONDA_PREFIX | CONDA_DEFAULT_ENV | CPATH | LIBRARY_PATH | PKG_CONFIG_PATH | CMAKE_PREFIX_PATH) return 0 ;;
    CC | CXX | LC_* | HSA_* | HIP_* | ROCM_* | ROCR_* | HCC_* | AMD_* | MIOPEN_* | RCCL_* | NCCL_*) return 0 ;;
    AITER_* | TORCH_* | PYTORCH_* | TRITON_* | SGLANG_* | VLLM_* | OMP_*) return 0 ;;
  esac
  return 1
}

shepherd_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P) || die "no /root/shepherd"
cd "$shepherd_dir" || die "cannot enter $shepherd_dir"
scripts_dir=$shepherd_dir/scripts
staging_dir=$shepherd_dir/campaign
uid_file=$shepherd_dir/uid
rm -f "$uid_file"

[[ $(id -u) == 0 ]] || die "runs as root"
rm -rf "$staging_dir/out"

setpriv_bin=$(command -v setpriv) || die "the image has no setpriv"
bash_bin=$(command -v bash) || die "the image has no bash"
command -v python3 > /dev/null || die "the image has no python3"
[[ -n ${ANTHROPIC_API_KEY:-} && -n ${ANTHROPIC_BASE_URL:-} ]] ||
  die "ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL are not set"
[[ -f $staging_dir/container.env ]] || die "campaign/container.env is missing"
if [[ -f $staging_dir/spec.json ]]; then
  specs=("$staging_dir/spec.json")
else
  shopt -s nullglob
  specs=("$staging_dir"/[0-9]/spec.json)
  shopt -u nullglob
  ((${#specs[@]})) || die "campaign/ has no spec.json and no <n>/spec.json"
fi
gpu_count=$(find /dev/dri -name 'renderD*' 2> /dev/null | wc -l)
((gpu_count == 1)) || die "the pod has $gpu_count GPUs, not one"

# The pod's own environment is its first process's, which holds the image's runtime whatever the transport
# passes; the transport's fills in what it lacks. Only allowed names reach a campaign.
declare -A pod_env=()
while IFS= read -r name; do
  pod_env[$name]=${!name}
done < <(compgen -e)
image_environ=${SHEPHERD_IMAGE_ENVIRON:-/proc/1/environ}
if [[ -r $image_environ ]]; then
  while IFS= read -r -d '' entry; do
    [[ $entry == ?*=* ]] && pod_env[${entry%%=*}]=${entry#*=}
  done < "$image_environ"
fi
campaign_env=()
for name in "${!pod_env[@]}"; do
  if allowed_name "$name"; then campaign_env+=("$name=${pod_env[$name]}"); fi
done
while IFS= read -r line || [[ -n $line ]]; do
  [[ $line == *=* ]] || continue
  [[ ${line%%=*} =~ ^[A-Z][A-Z0-9_]*$ ]] || die "campaign/container.env names a variable no campaign takes"
  campaign_env+=("$line")
done < "$staging_dir/container.env"
campaign_env+=(
  "HIP_VISIBLE_DEVICES=${pod_env[HIP_VISIBLE_DEVICES]:-0}"
  "ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY"
  "ANTHROPIC_BASE_URL=$ANTHROPIC_BASE_URL"
)

device_group_ids=$CAMPAIGN_UID$(find /dev/kfd /dev/dri -type c -printf '%G\n' 2> /dev/null | sort -u | awk '$1 != 0 { printf ",%s", $1 }')
setpriv_args=("--reuid=$CAMPAIGN_UID" "--regid=$CAMPAIGN_UID" "--groups=$device_group_ids")
setpriv_args+=(--bounding-set=-all --inh-caps=-all --no-new-privs)

# Run as the campaigns' user, in DIR, with the campaigns' environment and the given variables: exported by
# the shell itself, so no value is ever a command's argument. Called in a subshell, which it ends.
run_dropped() {
  local dir=$1 name entry
  shift
  cd "$dir" || exit 1
  while IFS= read -r name; do unset "$name" 2> /dev/null; done < <(compgen -e)
  while read -r _ _ name; do unset -f "$name"; done < <(declare -Fx)
  for entry in "${campaign_env[@]}" "${extra_env[@]}"; do export "${entry?}"; done
  exec "$setpriv_bin" "${setpriv_args[@]}" "$@"
}

# The uid a campaign runs as, as the very options and environment it runs with give it.
extra_env=()
effective_uid=$(run_dropped / id -u 2> /dev/null)
[[ $effective_uid == "$CAMPAIGN_UID" ]] || die "setpriv gave uid '${effective_uid:0:20}', not $CAMPAIGN_UID"
if ! { printf '%s\n' "$effective_uid" > "$uid_file.new" && chmod 600 "$uid_file.new" && mv -f "$uid_file.new" "$uid_file"; }; then
  die "could not write $uid_file"
fi

pod_work_dir=$(mktemp -d "${TMPDIR:-/tmp}/shepherd-campaign.XXXXXX") || die "no directory for the campaigns"
campaign_dirs=("$pod_work_dir") artifact_dirs=("$staging_dir/out")
if ((${#specs[@]} > 1)); then
  # Several campaigns share the pod, each in a directory of its own, side by side. They share one runtime,
  # which the first of them installs, and take turns on the GPU.
  campaign_dirs=() artifact_dirs=()
  for campaign_index in "${!specs[@]}"; do
    campaign_dirs+=("$pod_work_dir/$campaign_index") artifact_dirs+=("$staging_dir/out/$campaign_index")
  done
  campaign_env+=("RUNTIME_DIR=$pod_work_dir/runtime" "SHEPHERD_GPU_LOCK_FILE=$pod_work_dir/gpu.lock")
  touch "$pod_work_dir/gpu.lock" || die "no GPU lock"
fi
for campaign_index in "${!specs[@]}"; do
  campaign_dir=${campaign_dirs[campaign_index]}
  if ! { mkdir -p "$campaign_dir/campaign" "$campaign_dir/out" "${artifact_dirs[campaign_index]}" &&
    cp -r "$scripts_dir/campaign/runtime/." "$campaign_dir/campaign/" &&
    cp "${specs[campaign_index]}" "$campaign_dir/campaign/spec.json"; }; then
    die "could not prepare campaign $campaign_index"
  fi
done
chown -R "$CAMPAIGN_UID:$CAMPAIGN_UID" "$pod_work_dir" || die "could not give the campaigns their directory"

# A line of one of several campaigns starts with its index.
prefix_campaign_logs() { if ((${#specs[@]} > 1)); then sed -u "s/^/$1 | /"; else cat; fi; }
exit_code=0 campaign_pids=()
for campaign_index in "${!specs[@]}"; do
  campaign_dir=${campaign_dirs[campaign_index]}
  (
    extra_env=("HOME=$campaign_dir" "INPUT_DIR=$campaign_dir/campaign" "OUTPUT_DIR=$campaign_dir/out")
    extra_env+=("CAMPAIGN_WORK_DIR=$campaign_dir/b")
    (run_dropped "$campaign_dir" "$bash_bin" "$campaign_dir/campaign/entrypoint.sh") 2>&1 |
      prefix_campaign_logs "$campaign_index"
  ) &
  campaign_pids+=($!)
done
for pid in "${campaign_pids[@]}"; do
  wait "$pid" || exit_code=$?
done

# Everything under the pod's directory is the campaigns' user's now and may point anywhere: root opens none
# of it. What a campaign returns is read as that user, through no link, into root's directory, from a
# directory that user may stand in.
cd / || die "cannot leave $shepherd_dir"
for campaign_index in "${!campaign_dirs[@]}"; do
  python3 -I -B "$scripts_dir/campaign/manager.py" collect-outputs --uid "$CAMPAIGN_UID" \
    --from "${campaign_dirs[campaign_index]}/out" --to "${artifact_dirs[campaign_index]}" ||
    { ((exit_code)) || exit_code=1; }
done
exit "$exit_code"
