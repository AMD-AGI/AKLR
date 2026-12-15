# AKLR Condor CI runbook

[`workflows/condor-ci.yaml`](workflows/condor-ci.yaml) queues main's GPU legs (`aiter-test`,
`sglang-test`, `vllm-test`, full validation) on an HTCondor pool and reports each as an informational
check run `HTCondor / <leg>`. [`workflows/ci.yaml`](workflows/ci.yaml) still runs the same legs on SaFE.
Both run [`scripts/gpu_tests.sh`](scripts/gpu_tests.sh). Never make an HTCondor check required.

| Job | Runs on | Does |
|---|---|---|
| `require-code-lint` | GitHub-hosted | Allows only a SHA whose latest AKLR-CI push run on `main` passed `code-lint` |
| `submit`, `cancel`, `reconcile` | runner group `aklr-condor-ap` | [`condor_checks.py`](scripts/condor_checks.py) and [`condor_job.py`](scripts/condor_job.py) manage checks and jobs |
| `capacity` | `aklr-condor-ap`, environment `aklr-condor-capacity` | [`condor_pool.py`](scripts/condor_pool.py) creates missing SaFE workers |
| HTCondor job | 8-GPU SaFE worker | [`condor_task.sh`](scripts/condor_task.sh) fetches the commit, runs tests, returns `gpu-reports` |

## Prerequisites

- HTCondor 26.0.1 LTS on the access point (AP), central manager and workers.
- HTCondor 25.12.0 or later for CCB streaming when both the AP and workers are private.
- A durable AP host with a supported self-hosted runner, `bash`, `python3` 3.9 or later, `gh`, `jq`,
  `curl` and HTCondor tools on `PATH`. Run the collector and negotiator on durable trusted hosts.
- A publicly readable repository. Jobs fetch the tested SHA from its `https://github.com/` URL.
- Worker images from `stack.json`, pinned by `@sha256:` digest.
- Worker images that run the entry point as root and provide `curl`, `sha256sum`, `tar`, `setpriv`,
  `useradd`, `groupadd`, `usermod`, `getent` and a C library compatible with HTCondor's Ubuntu 24 build.
  Each worker needs `/dev/kfd` and exactly 8 gfx950 render nodes.

## Access point

1. Create an unprivileged runner user outside `docker`, `sudo` and other privileged groups. No other
   user submits to this schedd.
2. Include [`scripts/condor_ap.conf`](scripts/condor_ap.conf) from `main` beside the administrator's
   `COLLECTOR_HOST` and durable `SPOOL`, then set the runner user after the include:

   ```
   include : /etc/condor/aklr/condor_ap.conf
   AKLR_SUBMITTER = aklr-ci
   ```

   Run `condor_reconfig` and check `condor_config_val AKLR_SUBMITTER`.
3. In the runner's `.env`, set `AKLR_CONDOR_SPOOL` to an absolute local path owned by the runner user.
   Do not use NFS, because the spool lock uses `flock`. Set `CONDOR_CONFIG` if needed.
4. As the runner user, check `condor_q` and `condor_status`, then register the runner. Every runner in
   the group must use the same AP host, schedd, user and durable spool.

## GitHub access

Create organization runner group `aklr-condor-ap` containing only the AP runner. Give it access to this
repository only. Restrict workflow access to
`<owner>/<repo>/.github/workflows/condor-ci.yaml@refs/heads/main`. If the plan cannot restrict selected
workflows, do not register the runner. No other group or label may route to the AP.

Repository administrators set up the restricted runner group and environment. Create environment
`aklr-condor-capacity` with deployment branch `main` only. Store `AKLR_CONDOR_SAFE_APIKEY` only there.
Its SaFE account owns the workers.

`submit`, `cancel` and `reconcile` get `actions: read`, `checks: write` and `contents: read`.
`capacity` gets `contents: read` only.

## Pool security

Use these settings on the central manager, AP and workers, and ensure nothing overrides them:

```
SEC_DEFAULT_AUTHENTICATION = REQUIRED
SEC_DEFAULT_ENCRYPTION = REQUIRED
SEC_DEFAULT_INTEGRITY = REQUIRED
SEC_DEFAULT_AUTHENTICATION_METHODS = FS, IDTOKENS
```

- Keep the IDTOKENS signing key on the collector. Copy it to the AP only if the negotiator runs elsewhere.
  Never put it on workers.
- Give the AP schedd and negotiator `condor@<trust domain>` daemon tokens.
- Keep `SEC_ENABLE_MATCH_PASSWORD_AUTHENTICATION` at default `true` on the AP and workers, and
  `NEGOTIATOR_INFORM_STARTD` at default `false` on the negotiator. The schedd then reaches workers with
  match passwords, so workers need no signing key.
- Issue the worker token to a separate identity with only `ADVERTISE_STARTD` and `ADVERTISE_MASTER`.
  On the collector, allow those operations for that identity and keep it out of `ALLOW_DAEMON`,
  `ALLOW_NEGOTIATOR` and `ALLOW_ADMINISTRATOR`:

  ```bash
  condor_token_create -identity "$WORKER_IDENTITY" -authz ADVERTISE_STARTD -authz ADVERTISE_MASTER \
    -lifetime "$TOKEN_SECONDS"
  ```

- Store that token only under key `token` in the SaFE secret named by `AKLR_CONDOR_SECRET_ID`.
- Workers register with the collector as their CCB broker and reach the AP through CCB. When the AP is
  also private, register it with the same CCB server and keep `CCB_CLIENT_STREAMING` and
  `CCB_SERVER_STREAMING` enabled.
- Allow workers outbound to the collector, AP, HTCondor downloads, GitHub and test package sources.
  Allow the AP to reach the collector and the negotiator to reach the AP schedd. Allow inbound pool ports
  only from SaFE egress and pool hosts.

## Repository variables

| Variable | Value |
|---|---|
| `AKLR_CONDOR_ENABLED` | `true` enables the workflow |
| `AKLR_CONDOR_POOL` | Pool name: lowercase letters, digits and `-`, at most 24 characters |
| `AKLR_CONDOR_COLLECTOR` | Collector `host:port` |
| `AKLR_CONDOR_SECRET_ID` | SaFE secret ID containing the worker token |
| `AKLR_CONDOR_CAPACITY` | Image-key to worker-count JSON, for example `{"sglang_image": 1, "vllm_image": 1}` |
| `AKLR_CONDOR_HOURS` | Worker lifetime, default `72` |

Workers match only their exact image digest. Cover every digest used by the legs.

## SaFE capacity

Enable `capacity` only after GPUs are reserved for this CI. Without that reservation, leave
`AKLR_CONDOR_CAPACITY` empty and do not create the environment secret.

Each pass creates at most one missing 8-GPU worker. It holds while any GPU request waits, fewer than 16
GPUs are free, or a user, team or runtime quota would be exceeded. Thus one free node remains after the
new worker starts. The workload lifetime is 72 hours by default. The script starts the lease with a
small clock margin, and the worker admits jobs only when their execution limit fits before the lease end.

Dry run from `main` on the AP with the workflow's values. Load the key without echoing it:

```bash
read -rsp 'SaFE API key: ' USER_APIKEY && echo
export USER_APIKEY AKLR_CONDOR_POOL AKLR_CONDOR_COLLECTOR AKLR_CONDOR_SECRET_ID AKLR_CONDOR_CAPACITY
AKLR_CONDOR_HOURS=72 python3 .github/scripts/condor_pool.py
unset USER_APIKEY
```

## Operations

Submit only after `code-lint` succeeds in the latest AKLR-CI push run for that SHA on `main`. A pending
lint job blocks submission.

```bash
gh workflow run condor-ci.yaml --ref main -f operation=submit -f gpu_priority=medium
gh workflow run condor-ci.yaml --ref main -f operation=reconcile
gh workflow run condor-ci.yaml --ref main -f operation=cancel -f run_id=1234567890
```

Use the numeric run ID of the completed submit run for `cancel`. Cancelling that run in the GitHub UI
does not remove its HTCondor jobs.

Reconcile runs every 10 minutes and on dispatch. A job not finished 24 hours plus its leg timeout after
submission is removed and concluded `timed_out`. A rerun of a submit run cancels jobs from its earlier
attempt. Artifacts are `condor-results-<run id>-<attempt>`, kept 90 days, with
`<run>-<attempt>/<leg>/gpu-reports/`, `logs/` and `conclusion.txt`. The check summary contains the
artifact link. A successful job without `gpu-reports` concludes `failure`.

Diagnose on the AP as the runner user:

```bash
job_dir="$AKLR_CONDOR_SPOOL/$RUN_ID-$RUN_ATTEMPT-$LEG/job"
condor_q -constraint "AKLRSpool =?= \"$job_dir\"" -better-analyze
condor_history -constraint "AKLRSpool =?= \"$job_dir\""
ls "$job_dir"
```

## Acceptance and rollback

Before enabling, run the offline CPU tests:

```bash
python3 -m unittest discover -s .github/scripts/tests -p 'test_condor_*.py'
```

Accept the deployment only after one submit creates three `HTCondor / <leg>` checks, reconcile closes
them with the expected conclusion, each leg has reports and logs in the artifact, and `condor_history`
shows the jobs. Cancel one later test submit with its numeric run ID and confirm its checks close as
`cancelled`.

To stop new workers, empty `AKLR_CONDOR_CAPACITY`. Before disabling the workflow, cancel queued jobs,
then set `AKLR_CONDOR_ENABLED` to anything except `true`. Workers keep their GPUs until lease end unless
stopped in SaFE. Stop a worker only while `condor_status` shows it `Unclaimed`. To roll back code, revert
`condor-ci.yaml`, `condor_ap.conf` and the `condor_*` scripts. Keep `gpu_tests.sh`, which `ci.yaml` uses.
