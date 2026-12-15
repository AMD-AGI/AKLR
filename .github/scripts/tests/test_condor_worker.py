import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

WORKER = Path(__file__).parents[1] / "condor_worker.sh"
ACCESS_POINT = Path(__file__).parents[1] / "condor_ap.conf"
IMAGE = "lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:" + "d" * 64
HOURS = 3600

# Run as root in a user namespace, over a fake KFD topology, render nodes, /etc/secrets and /opt.
NAMESPACE = r"""
set -e
work=$1 gpus=$2 version=$3 token=$4
shift 4
mount -t tmpfs none /sys/class
nodes=/sys/class/kfd/kfd/topology/nodes
mkdir -p "$nodes/0"
echo 'gfx_target_version 0' > "$nodes/0/properties"
mount -t tmpfs none /dev/dri
for ((gpu = 1; gpu <= gpus; gpu++)); do
  mkdir "$nodes/$gpu"
  printf 'gfx_target_version %s\ndrm_render_minor %s\n' "$version" $((127 + gpu)) > "$nodes/$gpu/properties"
  touch /dev/dri/renderD$((127 + gpu))
  mount --bind /dev/null /dev/dri/renderD$((127 + gpu))
done
mkdir "$work/etc"
mount --bind /etc "$work/etc"
mount -t tmpfs none /etc
ln -s "$work"/etc/* /etc/
mkdir -p /etc/secrets/aklr-condor
if [[ $token == yes ]]; then echo header.payload.signature > /etc/secrets/aklr-condor/token; fi
mount -t tmpfs none /opt
exec bash "$@"
"""


def settings(**changes):
    values = {
        "PATH": os.environ["PATH"],
        "AKLR_CONDOR_POOL": "aklr-mi355x",
        "AKLR_CONDOR_COLLECTOR": "collector.example.com:9618",
        "AKLR_CONDOR_IMAGE": IMAGE,
        "AKLR_CONDOR_LEASE_END": str(int(time.time()) + 72 * HOURS),
        "AKLR_CONDOR_SECRET_ID": "aklr-condor",
    }
    values.update(changes)
    return values


def worker(*arguments, **changes):
    return subprocess.run(
        ["bash", str(WORKER), *arguments], env=settings(**changes), capture_output=True, text=True, timeout=60
    )


def in_namespace():
    try:
        return subprocess.run(["unshare", "-rm", "true"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


class ValidationTests(unittest.TestCase):
    def test_rejects_each_malformed_setting_before_anything_else(self):
        cases = {
            "AKLR_CONDOR_POOL": ["Aklr", "aklr_mi355x", "a" * 25, "-aklr", ""],
            "AKLR_CONDOR_COLLECTOR": ["collector.example.com", "collector:0", "collector:70000", "a b:9618"],
            "AKLR_CONDOR_IMAGE": ["lmsysorg/sglang:v1.0.0", IMAGE + "x", 'x"@sha256:' + "d" * 64],
            "AKLR_CONDOR_LEASE_END": ["soon", "-1", "1.5", ""],
            "AKLR_CONDOR_SECRET_ID": ["../token", "a/b", "Secret", ""],
        }
        for name, values in cases.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    result = worker("config", **{name: value})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(name, result.stderr)
                    self.assertEqual(result.stdout, "")

    def test_unset_setting_is_named(self):
        env = settings()
        del env["AKLR_CONDOR_COLLECTOR"]
        result = subprocess.run(["bash", str(WORKER), "config"], env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("AKLR_CONDOR_COLLECTOR", result.stderr)

    def test_job_environment_refuses_a_value_it_cannot_carry_without_printing_it(self):
        result = worker("config", HSA_SECRETLESS='a "quoted" value')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("HSA_SECRETLESS", result.stderr)
        self.assertNotIn("quoted", result.stderr + result.stdout)

    def test_unknown_command_fails(self):
        self.assertNotEqual(worker("start").returncode, 0)


class RunTests(unittest.TestCase):
    def test_lease_too_short_for_any_job_waits_without_joining(self):
        env = settings(AKLR_CONDOR_LEASE_END=str(int(time.time()) + 60))
        process = subprocess.Popen(["bash", str(WORKER)], env=env, stdout=subprocess.PIPE, text=True)
        try:
            line = process.stdout.readline()
            time.sleep(1)
            self.assertIsNone(process.poll())
        finally:
            process.kill()
            process.wait()
            process.stdout.close()
        self.assertIn("not joining", line)

    @unittest.skipIf(os.geteuid() == 0, "runs as root")
    def test_refuses_to_run_without_root(self):
        result = worker()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("root", result.stderr)


@unittest.skipUnless(in_namespace() and Path("/dev/kfd").exists(), "needs user namespaces and /dev/kfd")
class RootTests(unittest.TestCase):
    def run_as_root(self, gpus=8, version="90500", token="yes"):
        with tempfile.TemporaryDirectory() as work:
            stubs = Path(work, "bin")
            stubs.mkdir()
            curl = stubs / "curl"
            curl.write_text('#!/bin/bash\nwhile (($#)); do [[ $1 == -o ]] && echo fake > "$2"; shift; done\n')
            curl.chmod(0o755)
            env = settings(PATH=f"{stubs}:{os.environ['PATH']}")
            command = [
                "unshare",
                "-rm",
                "bash",
                "-c",
                NAMESPACE,
                "namespace",
                work,
                str(gpus),
                version,
                token,
            ]
            return subprocess.run(
                [*command, str(WORKER)], env=env, capture_output=True, text=True, timeout=60
            )

    def test_needs_eight_gpus(self):
        result = self.run_as_root(gpus=7)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("8 gfx950 GPUs", result.stderr)

    def test_needs_gfx950(self):
        result = self.run_as_root(version="90402")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("8 gfx950 GPUs", result.stderr)

    def test_needs_the_token(self):
        result = self.run_as_root(token="no")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("/etc/secrets/aklr-condor/token", result.stderr)

    def test_refuses_an_archive_other_than_the_pinned_one(self):
        result = self.run_as_root()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("sha256", result.stderr)


@unittest.skipUnless(
    shutil.which("condor_config_val") and shutil.which("classad_eval"), "needs HTCondor tools"
)
class ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lease_end = int(time.time()) + 10 * HOURS
        result = worker(
            "config",
            AKLR_CONDOR_LEASE_END=str(cls.lease_end),
            LD_LIBRARY_PATH="/opt/rocm/lib",
            HIP_FORCE_DEV_KERNARG="1",
            PYTORCH_ROCM_ARCH="gfx942;gfx950;gfx1250",
            USER_APIKEY="not-for-jobs",
            GITHUB_TOKEN="not-for-jobs",
        )
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.directory = tempfile.TemporaryDirectory()
        cls.config = Path(cls.directory.name, "condor_config")
        cls.config.write_text(result.stdout)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def value(self, name, config=None):
        env = {"PATH": os.environ["PATH"], "CONDOR_CONFIG": str(config or self.config)}
        return subprocess.run(
            ["condor_config_val", name], env=env, capture_output=True, text=True, check=True
        ).stdout.strip()

    def evaluate(self, expression, machine, job):
        files = []
        for name, ad in (("machine", machine), ("job", job)):
            path = Path(self.directory.name, f"{name}.ad")
            path.write_text("[" + "; ".join(f"{key} = {value}" for key, value in ad.items()) + "]")
            files.append(str(path))
        result = subprocess.run(
            ["classad_eval", "-my-file", files[0], "-target-file", files[1], "-quiet", expression],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    def machine(self, **changes):
        ad = {name: self.value(name) for name in ("AKLRPool", "AKLRImage", "AKLRLeaseEnd")}
        ad.update(State='"Unclaimed"', START=self.value("START"))
        ad.update(changes)
        return ad

    def job(self, **changes):
        ad = {
            "AKLRPool": '"aklr-mi355x"',
            "AKLRImage": f'"{IMAGE}"',
            "RequestMi355x": "8",
            "AllowedExecuteDuration": str(2 * HOURS),
        }
        ad.update(changes)
        return {name: value for name, value in ad.items() if value is not None}

    def test_advertises_the_pool_image_lease_and_gpus(self):
        self.assertEqual(self.value("AKLRPool"), '"aklr-mi355x"')
        self.assertEqual(self.value("AKLRImage"), f'"{IMAGE}"')
        self.assertEqual(self.value("AKLRLeaseEnd"), str(self.lease_end))
        self.assertEqual(self.value("MACHINE_RESOURCE_Mi355x"), "8")
        for name in ("AKLRPool", "AKLRImage", "AKLRLeaseEnd"):
            self.assertIn(name, self.value("STARTD_ATTRS"))

    def test_one_static_slot_one_job_per_claim(self):
        self.assertEqual(self.value("NUM_SLOTS_TYPE_1"), "1")
        self.assertEqual(self.value("SLOT_TYPE_1"), "100%")
        self.assertEqual(self.value("SLOT_TYPE_1_PARTITIONABLE").lower(), "false")
        self.assertEqual(self.value("CLAIM_WORKLIFE"), "0")

    def test_leaves_the_host_kernel_and_gpu_discovery_alone(self):
        self.assertEqual(self.value("ENABLE_KERNEL_TUNING").lower(), "false")
        self.assertEqual(self.value("STARTD_DETECT_GPUS").lower(), "false")

    def test_jobs_run_as_a_dedicated_unprivileged_account(self):
        self.assertEqual(self.value("SLOT1_USER"), "aklrjob")
        self.assertEqual(self.value("STARTER_ALLOW_RUNAS_OWNER").lower(), "false")
        self.assertEqual(self.value("DEDICATED_EXECUTE_ACCOUNT_REGEXP"), "aklrjob")

    def test_joins_through_the_collector_with_authenticated_encrypted_connections(self):
        self.assertEqual(self.value("COLLECTOR_HOST"), "collector.example.com:9618")
        self.assertEqual(self.value("CCB_ADDRESS"), "collector.example.com:9618")
        for name in ("AUTHENTICATION", "ENCRYPTION", "INTEGRITY"):
            self.assertEqual(self.value(f"SEC_DEFAULT_{name}").upper(), "REQUIRED")
        self.assertEqual(self.value("SEC_READ_AUTHENTICATION").upper(), "REQUIRED")
        self.assertIn("IDTOKENS", self.value("SEC_DEFAULT_AUTHENTICATION_METHODS"))

    def test_jobs_get_the_image_environment_and_no_secrets(self):
        environment = self.value("STARTER_JOB_ENVIRONMENT")
        self.assertIn(f"PATH={os.environ['PATH']}", environment)
        self.assertIn("LD_LIBRARY_PATH=/opt/rocm/lib", environment)
        self.assertIn("HIP_FORCE_DEV_KERNARG=1", environment)
        self.assertIn("SGLANG_SET_CPU_AFFINITY=0", environment)
        for name in ("USER_APIKEY", "GITHUB_TOKEN", "AKLR_CONDOR"):
            self.assertNotIn(name, environment)

    def test_job_environment_keeps_a_semicolon_list_as_one_variable(self):
        environment = self.value("STARTER_JOB_ENVIRONMENT")
        submit = Path(self.directory.name, "environment.sub")
        submit.write_text(f"executable = /bin/true\nenvironment = {environment}\nqueue\n")
        result = subprocess.run(
            ["condor_submit", "-dry-run", "-", str(submit)],
            env={"PATH": os.environ["PATH"], "CONDOR_CONFIG": str(self.config)},
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = next(line for line in result.stdout.splitlines() if line.startswith("Environment="))
        variables = parsed.removeprefix("Environment=").strip('"').split()
        self.assertIn("PYTORCH_ROCM_ARCH=gfx942;gfx950;gfx1250", variables)

    def test_starts_only_pool_jobs_that_end_inside_the_lease(self):
        self.assertEqual(self.value("MachineMaxVacateTime"), "10")
        machine = self.machine()
        self.assertEqual(self.evaluate("START", machine, self.job()), "true")
        refused = {
            "another pool": self.job(AKLRPool='"other"'),
            "another image": self.job(AKLRImage='"other@sha256:' + "e" * 64 + '"'),
            "fewer GPUs": self.job(RequestMi355x="4"),
            "no duration": self.job(AllowedExecuteDuration=None),
            "past the lease": self.job(AllowedExecuteDuration=str(10 * HOURS)),
            "inside the margin": self.job(AllowedExecuteDuration=str(10 * HOURS - 300)),
        }
        for case, job in refused.items():
            with self.subTest(case=case):
                self.assertNotEqual(self.evaluate("START", machine, job), "true")

    def test_retirement_outlasts_the_job_and_its_vacate(self):
        machine = self.machine(MAXJOBRETIREMENTTIME=self.value("MAXJOBRETIREMENTTIME"))
        retirement = self.evaluate("MAXJOBRETIREMENTTIME", machine, self.job())
        self.assertGreater(int(retirement), 2 * HOURS + 10)

    def test_retires_unclaimed_only_when_no_job_fits(self):
        shutdown = self.value("STARTD.DAEMON_SHUTDOWN")
        self.assertEqual(
            self.evaluate("DAEMON_SHUTDOWN", self.machine(DAEMON_SHUTDOWN=shutdown), {}), "false"
        )
        ending = int(time.time()) + 600
        ended = {
            "AKLRLeaseEnd": str(ending),
            "DAEMON_SHUTDOWN": shutdown.replace(str(self.lease_end), str(ending)),
        }
        self.assertEqual(self.evaluate("DAEMON_SHUTDOWN", self.machine(**ended), {}), "true")
        claimed = self.machine(State='"Claimed"', **ended)
        self.assertEqual(self.evaluate("DAEMON_SHUTDOWN", claimed, {}), "false")

    def test_master_leaves_after_the_startd_retires(self):
        shutdown = self.value("MASTER.DAEMON_SHUTDOWN")
        self.assertIn("STARTD_StartTime =?= 0", shutdown)
        stopped = {"STARTD_StartTime": "0", "DAEMON_SHUTDOWN": shutdown}
        self.assertEqual(self.evaluate("DAEMON_SHUTDOWN", stopped, {}), "false")

    def test_access_point_takes_pool_jobs_from_its_submitter_only(self):
        def requirement(submitter):
            config = Path(self.directory.name, "access_point")
            config.write_text(f"include : {ACCESS_POINT}\nAKLR_SUBMITTER = {submitter}\n")
            return self.value("SUBMIT_REQUIREMENT_AKLRPool", config)

        jobs = {
            "the submitter's": (
                {"Owner": '"aklr"', "RequestMi355x": "8", "AllowedExecuteDuration": "3600"},
                "true",
            ),
            "no duration": ({"Owner": '"aklr"', "RequestMi355x": "8"}, "false"),
            "another owner's": (
                {"Owner": '"alice"', "RequestMi355x": "8", "AllowedExecuteDuration": "3600"},
                "false",
            ),
            "not for the pool": ({"Owner": '"alice"'}, "true"),
        }
        accepts = requirement("aklr")
        unset = requirement("")
        for case, (job, expected) in jobs.items():
            with self.subTest(case=case):
                self.assertEqual(
                    self.evaluate("SUBMIT_REQUIREMENT", {"SUBMIT_REQUIREMENT": accepts, **job}, {}), expected
                )
        self.assertEqual(
            self.evaluate(
                "SUBMIT_REQUIREMENT", {"SUBMIT_REQUIREMENT": unset, **jobs["the submitter's"][0]}, {}
            ),
            "false",
        )


if __name__ == "__main__":
    unittest.main()
