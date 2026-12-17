#!/usr/bin/env bash
set -uo pipefail
umask 077

CAMPAIGN_UID=65534
started_at=$(date +%s)

die() {
  echo "run.sh: $*" >&2
  exit 1
}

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

shepherd_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P) || die "no /root/shepherd"
cd "$shepherd_dir" || die "cannot enter $shepherd_dir"
pod_dir=$shepherd_dir/scripts/campaign/pod
runtime_dir=$shepherd_dir/scripts/campaign/runtime
staging_dir=$shepherd_dir/campaign
checkpoint_dir=$staging_dir/checkpoint
uid_file=$shepherd_dir/uid
campaign_dirs_file=$shepherd_dir/campaign_dirs
finished_file=$shepherd_dir/finished
rm -f "$uid_file" "$campaign_dirs_file" "$finished_file"

[[ $(id -u) == 0 ]] || die "runs as root"
rm -rf "$staging_dir/out" "$checkpoint_dir"

setpriv_bin=$(command -v setpriv) || die "the image has no setpriv"
bash_bin=$(command -v bash) || die "the image has no bash"
python_bin=$(command -v python3) || die "the image has no python3"
reaper=$pod_dir/reap.py
collector=$pod_dir/collect_outputs.py
[[ -n ${ANTHROPIC_API_KEY:-} && -n ${ANTHROPIC_BASE_URL:-} ]] ||
  die "ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL are not set"
[[ -f $staging_dir/container.env ]] || die "campaign/container.env is missing"
if [[ -f $staging_dir/spec.json ]]; then
  specs=("$staging_dir/spec.json")
else
  specs=()
  while [[ -f $staging_dir/${#specs[@]}/spec.json ]]; do specs+=("$staging_dir/${#specs[@]}/spec.json"); done
  ((${#specs[@]})) || die "campaign/ has no spec.json and no <n>/spec.json"
fi
pod_minutes='' main_sha='' pod_gpus='' container_env=()
while IFS= read -r line || [[ -n $line ]]; do
  [[ $line == *=* ]] || continue
  [[ ${line%%=*} =~ ^[A-Z][A-Z0-9_]*$ ]] || die "campaign/container.env names a variable no campaign takes"
  [[ ${line%%=*} == TIMEOUT_MINUTES ]] && pod_minutes=${line#*=}
  [[ ${line%%=*} == MAIN_SHA ]] && main_sha=${line#*=}
  [[ ${line%%=*} == POD_GPUS ]] && pod_gpus=${line#*=}
  container_env+=("$line")
done < "$staging_dir/container.env"
[[ $pod_minutes =~ ^[1-9][0-9]*$ ]] || die "campaign/container.env gives no TIMEOUT_MINUTES in whole minutes"
[[ $pod_gpus =~ ^[1-9][0-9]*$ ]] || die "campaign/container.env gives no POD_GPUS in whole GPUs"
gpu_count=$(find /dev/dri -name 'renderD*' 2> /dev/null | wc -l)
((gpu_count == pod_gpus)) || die "the pod has $gpu_count GPUs, not $pod_gpus"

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
default_devices=$(seq -s, 0 $((pod_gpus - 1)))
campaign_env+=(
  "${container_env[@]}"
  "HIP_VISIBLE_DEVICES=${pod_env[HIP_VISIBLE_DEVICES]:-$default_devices}"
  "ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY"
  "ANTHROPIC_BASE_URL=$ANTHROPIC_BASE_URL"
)

device_group_ids=$CAMPAIGN_UID$(find /dev/kfd /dev/dri -type c -printf '%G\n' 2> /dev/null | sort -u | awk '$1 != 0 { printf ",%s", $1 }')
setpriv_args=("--reuid=$CAMPAIGN_UID" "--regid=$CAMPAIGN_UID" "--groups=$device_group_ids")
setpriv_args+=(--bounding-set=-all --inh-caps=-all --no-new-privs)

run_dropped() {
  local name entry
  cd / || exit 1
  while IFS= read -r name; do unset "$name" 2> /dev/null; done < <(compgen -e)
  while read -r _ _ name; do unset -f "$name"; done < <(declare -Fx)
  for entry in "${campaign_env[@]}" "${extra_env[@]}"; do export "${entry?}"; done
  exec "${supervisor[@]}" "$setpriv_bin" "${setpriv_args[@]}" "$@"
}

extra_env=() supervisor=()
effective_uid=$(run_dropped id -u 2> /dev/null)
[[ $effective_uid == "$CAMPAIGN_UID" ]] || die "setpriv gave uid '${effective_uid:0:20}', not $CAMPAIGN_UID"
if ! { printf '%s\n' "$effective_uid" > "$uid_file.new" && chmod 600 "$uid_file.new" && mv -f "$uid_file.new" "$uid_file"; }; then
  die "could not write $uid_file"
fi

pod_work_dir=$(mktemp -d "${TMPDIR:-/tmp}/shepherd-campaign.XXXXXX") || die "no directory for the campaigns"
root_dir=$(mktemp -d "${TMPDIR:-/tmp}/shepherd-root.XXXXXX") || die "no directory for the campaigns' logs"
campaign_dirs=("$pod_work_dir") artifact_dirs=("$staging_dir/out")
if ((${#specs[@]} > 1)); then
  campaign_dirs=() artifact_dirs=()
  for campaign_index in "${!specs[@]}"; do
    campaign_dirs+=("$pod_work_dir/$campaign_index") artifact_dirs+=("$staging_dir/out/$campaign_index")
  done
  campaign_env+=("RUNTIME_DIR=$pod_work_dir/runtime")
fi
for campaign_index in "${!specs[@]}"; do
  campaign_dir=${campaign_dirs[campaign_index]}
  if ! { mkdir -p "$campaign_dir/campaign" "$campaign_dir/pod" "$campaign_dir/out" "${artifact_dirs[campaign_index]}" &&
    cp -r "$runtime_dir/." "$campaign_dir/campaign/" &&
    cp "$pod_dir/result.py" "$campaign_dir/pod/" &&
    cp "${specs[campaign_index]}" "$campaign_dir/campaign/spec.json"; }; then
    die "could not prepare campaign $campaign_index"
  fi
  restored=$(dirname "${specs[campaign_index]}")/checkpoint.tar.gz
  if [[ -f $restored ]] && ! cp "$restored" "$campaign_dir/campaign/checkpoint.tar.gz"; then
    die "could not give campaign $campaign_index its checkpoint"
  fi
done
chown -R "$CAMPAIGN_UID:$CAMPAIGN_UID" "$pod_work_dir" || die "could not give the campaigns their directory"
printf '%s\n' "${campaign_dirs[@]}" > "$campaign_dirs_file" || die "could not list the campaigns' directories"

prefix_campaign_logs() { if ((${#specs[@]} > 1)); then sed -u "s/^/$1 | /"; else cat; fi; }
slot_minutes() {
  echo $(( (started_at + pod_minutes * 60 - $(date +%s)) / 60 / $1 ))
}
run_entrypoint() {
  local campaign_dir=${campaign_dirs[$1]} minutes=$2 label=$3
  shift 3
  (
    extra_env=("HOME=$campaign_dir" "INPUT_DIR=$campaign_dir/campaign" "OUTPUT_DIR=$campaign_dir/out")
    extra_env+=("CAMPAIGN_WORK_DIR=$campaign_dir/b" "TIMEOUT_MINUTES=$minutes")
    supervisor=("$python_bin" -I -B "$reaper" "$root_dir/$label.ended")
    run_dropped "$bash_bin" "$campaign_dir/campaign/entrypoint.sh" "$@"
  )
}
launch() {
  local exit_code=0
  (($2 > 0)) || { stop="the pod's time ran out"; return 1; }
  launched=1
  run_entrypoint "$@" || exit_code=$?
  if [[ ! -f $root_dir/$3.ended ]]; then
    stop="the processes of step $3 could not be shown to have ended"
    ((exit_code)) || exit_code=1
  fi
  return "$exit_code"
}

cd / || die "cannot leave $shepherd_dir"
exit_code=0 stop='' stop_log=''
if ((${#specs[@]} > 1)); then
  launch 0 "$(slot_minutes 1)" bootstrap bootstrap > "$root_dir/bootstrap.log" 2>&1 || exit_code=$?
  if ((exit_code)); then
    stop=${stop:-"the pod's shared install failed (exit $exit_code)"} stop_log=$root_dir/bootstrap.log
  fi
fi
for campaign_index in "${!specs[@]}"; do
  launched=''
  if [[ -z $stop ]]; then
    launch "$campaign_index" "$(slot_minutes $((${#specs[@]} - campaign_index)))" "$campaign_index" \
      > >(prefix_campaign_logs "$campaign_index") 2>&1 || exit_code=$?
  fi
  if [[ -n $launched ]]; then
    "$python_bin" -I -B "$collector" collect --uid "$CAMPAIGN_UID" \
      --from "${campaign_dirs[campaign_index]}/out" --to "${artifact_dirs[campaign_index]}" \
      --checkpoint-to "$checkpoint_dir/$campaign_index" ||
      { ((exit_code)) || exit_code=1; }
    echo "$campaign_index" >> "$finished_file"
  else
    "$python_bin" -I -B "$collector" unstarted --spec "${specs[campaign_index]}" --main-sha "$main_sha" \
      --reason "campaign $campaign_index was not started: $stop" --log "$stop_log" --to "${artifact_dirs[campaign_index]}"
    ((exit_code)) || exit_code=1
  fi
done
exit "$exit_code"
