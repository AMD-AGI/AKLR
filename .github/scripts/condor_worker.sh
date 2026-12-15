#!/usr/bin/env bash
# One SaFE GPU machine of the AKLR HTCondor pool, the entry point condor_pool.py gives each Deployment.
#
#   condor_worker.sh           join the pool until the lease ends, as the pod's root
#   condor_worker.sh config    print the HTCondor configuration this machine would run
#
# The machine runs HTCondor 26.0.1's master and startd and offers one static slot with all 8 GPUs, to
# one job at a time, of its pool and image only, that ends inside the lease. Jobs run as an unprivileged
# account that can open the GPUs but not read the pool's token. Before no job can fit, the startd and the
# master leave the pool, and the machine waits for SaFE to remove it: a restart never takes a new lease.
#
# Settings, from the Deployment's environment:
#   AKLR_CONDOR_POOL        the pool's name, which jobs ask for in TARGET.AKLRPool
#   AKLR_CONDOR_COLLECTOR   the collector's host:port, also the connection broker (CCB)
#   AKLR_CONDOR_IMAGE       the machine's own image, with its digest, which jobs ask for in TARGET.AKLRImage
#   AKLR_CONDOR_LEASE_END   the lease's end in seconds since the epoch, never later than SaFE's
#   AKLR_CONDOR_SECRET_ID   the SaFE general secret whose "token" is this machine's IDTOKEN
set -euo pipefail

CONDOR_URL=https://htcss-downloads.chtc.wisc.edu/tarball/26.0/26.0.1/release/condor-26.0.1-x86_64_Ubuntu24-stripped.tar.gz
CONDOR_SHA256=cc174f6e7991bfeb24990646459211d33a067bad397bc0824c5b1bb7f0e09a7f
INSTALL_DIR=/opt/aklr-condor
RELEASE_DIR=$INSTALL_DIR/condor-26.0.1-1+ubu24-x86_64_Ubuntu24-stripped
LOCAL_DIR=/var/lib/aklr-condor
JOB_USER=aklrjob
GPUS=8
GFX950=90500
VACATE_SECONDS=10
# Beyond a job's allowed_execute_duration, what the lease must still cover: its transfers and the drain.
LEASE_MARGIN_SECONDS=900
# The environment jobs get from the image: a vanilla job inherits none of the starter's.
JOB_ENVIRONMENT='PATH|LD_LIBRARY_PATH|PYTHONPATH|LANG|LC_ALL|(ROCM|HIP|HSA|ROCR|HCC|MIOPEN|RCCL|NCCL|PYTORCH)_[A-Za-z0-9_]*'
# What one STARTER_JOB_ENVIRONMENT value carries: no quote, space or $, which it would parse or expand.
JOB_VALUE='^[A-Za-z0-9_./:,;+=@%-]*$'

fail() {
  echo "condor_worker.sh: $*" >&2
  exit 1
}

check() {
  [[ ${!1-} =~ ^($2)$ ]] || fail "$1 must match $2"
}

check AKLR_CONDOR_POOL '[a-z0-9]([a-z0-9-]{0,22}[a-z0-9])?'
check AKLR_CONDOR_COLLECTOR '[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?:[1-9][0-9]{0,4}'
(( ${AKLR_CONDOR_COLLECTOR##*:} <= 65535 )) || fail "AKLR_CONDOR_COLLECTOR's port must be at most 65535"
check AKLR_CONDOR_IMAGE '[A-Za-z0-9][A-Za-z0-9._/:-]*@sha256:[0-9a-f]{64}'
check AKLR_CONDOR_LEASE_END '[1-9][0-9]{9}'
check AKLR_CONDOR_SECRET_ID '[a-z0-9]([a-z0-9.-]{0,61}[a-z0-9])?'

job_environment() {
  local name entries=(SGLANG_SET_CPU_AFFINITY=0)
  while IFS= read -r name; do
    [[ $name =~ ^($JOB_ENVIRONMENT)$ ]] || continue
    [[ ${!name} =~ $JOB_VALUE ]] || fail "$name has a character STARTER_JOB_ENVIRONMENT cannot carry"
    entries+=("$name=${!name}")
  done < <(compgen -e | sort)
  echo "\"${entries[*]}\""
}

config() {
  local environment
  environment=$(job_environment)
  cat << EOF
RELEASE_DIR = $RELEASE_DIR
LOCAL_DIR = $LOCAL_DIR
SEC_TOKEN_SYSTEM_DIRECTORY = \$(LOCAL_DIR)/tokens.d
DAEMON_LIST = MASTER, STARTD
COLLECTOR_HOST = $AKLR_CONDOR_COLLECTOR
# Behind SaFE's NAT: the access point reaches this machine through the collector's broker.
CCB_ADDRESS = \$(COLLECTOR_HOST)

use security : recommended
SEC_DEFAULT_AUTHENTICATION = REQUIRED
SEC_DEFAULT_ENCRYPTION = REQUIRED
SEC_DEFAULT_INTEGRITY = REQUIRED
SEC_READ_AUTHENTICATION = REQUIRED
SEC_CLIENT_AUTHENTICATION = REQUIRED
SEC_DEFAULT_AUTHENTICATION_METHODS = FS, IDTOKENS
SEC_CLIENT_AUTHENTICATION_METHODS = FS, IDTOKENS

NUM_SLOTS_TYPE_1 = 1
SLOT_TYPE_1 = 100%
SLOT_TYPE_1_PARTITIONABLE = False
MACHINE_RESOURCE_Mi355x = $GPUS
# The GPUs are the Mi355x resource alone, and the master leaves the host's kernel settings alone.
STARTD_DETECT_GPUS = false
ENABLE_KERNEL_TUNING = False
SLOT1_USER = $JOB_USER
STARTER_ALLOW_RUNAS_OWNER = False
DEDICATED_EXECUTE_ACCOUNT_REGEXP = $JOB_USER
STARTER_JOB_ENVIRONMENT = $environment
# The pod's cgroup is not writable without privilege: the dedicated account tracks the job's processes.
BASE_CGROUP =

AKLRPool = "$AKLR_CONDOR_POOL"
AKLRImage = "$AKLR_CONDOR_IMAGE"
AKLRLeaseEnd = $AKLR_CONDOR_LEASE_END
STARTD_ATTRS = \$(STARTD_ATTRS) AKLRPool AKLRImage AKLRLeaseEnd
MachineMaxVacateTime = $VACATE_SECONDS
AKLR_LEASE_MARGIN = $LEASE_MARGIN_SECONDS
# No job, however short, can still end inside the lease.
AKLR_RETIRED = (time() + \$(MachineMaxVacateTime) + \$(AKLR_LEASE_MARGIN) >= $AKLR_CONDOR_LEASE_END)
IS_OWNER = False
START = TARGET.AKLRPool =?= MY.AKLRPool && TARGET.AKLRImage =?= MY.AKLRImage && TARGET.RequestMi355x =?= $GPUS \\
  && isInteger(TARGET.AllowedExecuteDuration) && TARGET.AllowedExecuteDuration > 0 \\
  && time() + TARGET.AllowedExecuteDuration + \$(MachineMaxVacateTime) + \$(AKLR_LEASE_MARGIN) <= MY.AKLRLeaseEnd
SUSPEND = False
PREEMPT = False
KILL = False
# A new match for every job: the access point's priorities order each one, and START sees each one.
CLAIM_WORKLIFE = 0
MAXJOBRETIREMENTTIME = TARGET.AllowedExecuteDuration + \$(MachineMaxVacateTime) + 60
STARTD.DAEMON_SHUTDOWN = State =?= "Unclaimed" && \$(AKLR_RETIRED)
MASTER.DAEMON_SHUTDOWN = STARTD_StartTime =?= 0 && \$(AKLR_RETIRED)
EOF
}

retired() {
  (( $(date +%s) + VACATE_SECONDS + LEASE_MARGIN_SECONDS >= AKLR_CONDOR_LEASE_END ))
}

wait_for_removal() {
  echo "The lease ends at $AKLR_CONDOR_LEASE_END, too soon for any job: not joining the pool; SaFE removes this machine"
  exec sleep infinity
}

as_job() {
  setpriv --reuid="$JOB_USER" --regid="$JOB_USER" --init-groups -- "$@"
}

case ${1:-run} in
  config) config; exit ;;
  run) ;;
  *) fail "usage: condor_worker.sh [config]" ;;
esac

if retired; then
  wait_for_removal
fi
(( EUID == 0 )) || fail "runs as the pod's root, to keep the pool's token from the jobs' account"

gpus=()
for properties in /sys/class/kfd/kfd/topology/nodes/*/properties; do
  version=$(awk '$1 == "gfx_target_version" { print $2 }' "$properties")
  minor=$(awk '$1 == "drm_render_minor" { print $2 }' "$properties")
  if [[ $version == "$GFX950" && -c /dev/dri/renderD$minor ]]; then
    gpus+=("/dev/dri/renderD$minor")
  fi
done
if [[ ! -c /dev/kfd ]] || (( ${#gpus[@]} != GPUS )); then
  fail "needs /dev/kfd and $GPUS gfx950 GPUs, found ${#gpus[@]}"
fi

token=/etc/secrets/$AKLR_CONDOR_SECRET_ID/token
[[ -s $token ]] || fail "no IDTOKEN in $token"
for tool in curl sha256sum tar setpriv useradd groupadd usermod getent; do
  command -v "$tool" > /dev/null || fail "needs $tool in the image"
done

mkdir -p "$INSTALL_DIR"
curl -fsSL --proto =https --tlsv1.2 --retry 5 -o "$INSTALL_DIR/condor.tar.gz" "$CONDOR_URL"
echo "$CONDOR_SHA256  $INSTALL_DIR/condor.tar.gz" | sha256sum --check --quiet \
  || fail "the HTCondor archive's sha256 is not the pinned $CONDOR_SHA256"
tar -xzf "$INSTALL_DIR/condor.tar.gz" -C "$INSTALL_DIR" --no-same-owner
condor_libraries=$RELEASE_DIR/lib:$RELEASE_DIR/lib/condor
LD_LIBRARY_PATH=$condor_libraries "$RELEASE_DIR/bin/condor_version" | grep -qF 'CondorVersion: 26.0.1 ' \
  || fail "HTCondor 26.0.1 does not run in this image"

# The GPUs' device groups, so that the jobs' account opens them, made before the accounts below can take
# their GIDs; root's group is never one of them.
gpu_groups=()
for device in /dev/kfd "${gpus[@]}"; do
  gid=$(stat -c %g "$device")
  (( gid != 0 )) || continue
  group=$(getent group "$gid" | cut -d: -f1) || true
  if [[ -z $group ]]; then
    group=aklr-gpu-$gid
    groupadd --gid "$gid" "$group"
  fi
  gpu_groups+=("$group")
done
for user in condor "$JOB_USER"; do
  id -u "$user" > /dev/null 2>&1 \
    || useradd --system --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin "$user"
done
for group in "${gpu_groups[@]}"; do
  usermod --append --groups "$group" "$JOB_USER"
done

install -d -m 0755 -o root -g root "$LOCAL_DIR"
install -d -m 0755 -o condor -g condor "$LOCAL_DIR/log" "$LOCAL_DIR/spool" "$LOCAL_DIR/execute"
install -d -m 0700 -o root -g root "$LOCAL_DIR/tokens.d"
install -m 0600 -o root -g root "$token" "$LOCAL_DIR/tokens.d/aklr"
# The secret's own mount is read-only and readable by all: close the directory above it.
chmod 0700 /etc/secrets

# Fail closed: the jobs' account must be someone else, unable to read the token or change HTCondor,
# and able to open every GPU.
job_uid=$(id -u "$JOB_USER")
(( job_uid != 0 && job_uid != $(id -u condor) )) || fail "$JOB_USER must be neither root nor condor"
condor_gid=$(id -g condor)
for gid in $(id -G "$JOB_USER"); do
  (( gid != 0 && gid != condor_gid )) || fail "$JOB_USER must be in neither root's nor condor's group"
done
[[ $(as_job id -u) == "$job_uid" ]] || fail "cannot run a command as $JOB_USER"
for path in "$token" "$LOCAL_DIR/tokens.d/aklr"; do
  ! as_job test -r "$path" || fail "$JOB_USER can read $path"
done
for path in "$LOCAL_DIR" "$LOCAL_DIR/log" "$LOCAL_DIR/spool" "$LOCAL_DIR/execute" "$RELEASE_DIR"; do
  ! as_job test -w "$path" || fail "$JOB_USER can write $path"
done
for device in /dev/kfd "${gpus[@]}"; do
  as_job test -r "$device" -a -w "$device" || fail "$JOB_USER cannot open $device"
done

export CONDOR_CONFIG=$LOCAL_DIR/condor_config
CONDOR_IDS=$(id -u condor).$(id -g condor)
export CONDOR_IDS
config > "$CONDOR_CONFIG"
# This file's own setting, so the jobs' environment keeps the image's LD_LIBRARY_PATH.
LD_LIBRARY_PATH=$condor_libraries "$RELEASE_DIR/sbin/condor_master" -f &
master=$!
# SaFE removing the pod: stop now, ending any job, within the pod's grace period.
trap 'kill -s QUIT "$master"; wait "$master"; exit 143' TERM
status=0
wait "$master" || status=$?
if retired; then
  wait_for_removal
fi
fail "condor_master exited with $status before the lease's end"
