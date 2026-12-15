#!/bin/bash
# The HTCondor job condor_job.py submits, run in its scratch directory on the worker: the script on the
# tested commit, with a HOME, TMPDIR and Python environment of the job's own, its reports returned in
# gpu-reports whatever its exit.
set -euo pipefail

scratch=$PWD
mkdir -p gpu-reports home tmp src
# task.env: the NAME=value pairs condor_job.py passes, NUL-separated. Each pair is exported as it is.
while IFS= read -r -d '' pair; do
  export "${pair?}"
done < task.env
export HOME=$scratch/home TMPDIR=$scratch/tmp REPORTS=$scratch/gpu-reports PYTHONUNBUFFERED=1

# The image's packages and a site-packages of the job's own, where the script installs.
# A venv made from a venv's python3 sees only the base interpreter's packages.
image_site=$(python3 -c 'import sys, sysconfig; print(sysconfig.get_paths()["purelib"] if sys.prefix != sys.base_prefix else "")')
python3 -m venv --system-site-packages --without-pip venv
export VIRTUAL_ENV=$scratch/venv PATH=$scratch/venv/bin:$PATH
if [[ -n $image_site ]]; then
  # After the job's own .pth paths, which sort first, and before the base interpreter's packages.
  python3 - "$image_site" <<'EOF'
import pathlib, sys, sysconfig
line = f"import site; site.addsitedir({sys.argv[1]!r})\n"
pathlib.Path(sysconfig.get_paths()["purelib"], "zz-image-venv.pth").write_text(line)
EOF
fi

cd src
git init -q .
git fetch -q --tags "$AKLR_REPO" "$AKLR_COMMIT"
git checkout -q --detach "$AKLR_COMMIT"

started=$SECONDS
status=0
timeout --signal=TERM --kill-after=60s "${AKLR_TIMEOUT_SECONDS}s" bash ../task.sh || status=$?
# A link would hand the access point a file of the worker.
find "$REPORTS" -type l -delete
# 124, or 137 after the KILL: timeout's own codes. aklr-timeout tells condor_job.py the job timed out.
if (( (status == 124 || status == 137) && SECONDS - started >= AKLR_TIMEOUT_SECONDS )); then
  touch "$REPORTS/aklr-timeout"
fi
exit "$status"
