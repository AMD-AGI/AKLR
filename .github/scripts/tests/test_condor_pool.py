import base64
import calendar
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.parse import parse_qs, unquote, urlsplit

SCRIPTS = Path(__file__).parents[1]
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("condor_pool", SCRIPTS / "condor_pool.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

SGLANG = "lmsysorg/sglang:v1@sha256:" + "a" * 64
VLLM = "vllm/vllm-openai-rocm:v1@sha256:" + "b" * 64
NOW = 1_800_000_000
KEY = "not-a-real-key-123"
WORKSPACE = "crusoe-hyperloom-cicd"


class Response:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self.body


class FakeSaFE:
    """SaFE's workload, workspace, team and effective-policy API over a list of workloads."""

    def __init__(self):
        self.user = "aklr-bot"
        self.workloads = []
        self.policy = {
            "user": self.user,
            "teams": ["aklr-team"],
            "maxResources": {"gpu": "64"},
            "teamTotals": [{"team": "aklr-team", "gpu": "64"}],
            "maxRuntime": {"seconds": 0},
        }
        self.members = {"aklr-team": [self.user, "teammate"]}
        self.workspace = {"availQuota": {"amd.com/gpu": 64}}
        self.requests = []
        # The owner of a workload another pass creates between this pass's listing and its POST.
        self.created_elsewhere_by = None
        self.truncate_lists = False

    def add(self, workload_id, phase="Running", user=None, gpu="8", created=NOW):
        resource = {"cpu": "4", "replica": 1} if gpu is None else {"gpu": gpu, "replica": 1}
        self.workloads.append(
            {
                "workloadId": workload_id,
                "userId": user or self.user,
                "phase": phase,
                "resources": [resource],
                "created": created,
            }
        )

    def start_all(self):
        for workload in self.workloads:
            if workload["phase"] == "Pending":
                workload["phase"] = "Running"

    def writes(self):
        return [request for request in self.requests if request["method"] != "GET"]

    def error(self, url, code):
        return HTTPError(url, code, "error", {}, io.BytesIO(b'{"errorCode":"x"}'))

    def open(self, request, timeout):
        url = urlsplit(request.full_url)
        self.requests.append(
            {
                "method": request.get_method(),
                "url": request.full_url,
                "authorization": request.unredirected_hdrs.get("Authorization"),
                "headers": dict(request.headers),
                "body": request.data and json.loads(request.data),
            }
        )
        assert url.scheme == "https" and url.netloc == "global.primus-safe.amd.com", url
        path = url.path.removeprefix("/api/v1")
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        if request.get_method() == "POST" and path == "/workloads":
            body = json.loads(request.data)
            exists = any(w["workloadId"] == body["workloadId"] for w in self.workloads)
            if self.created_elsewhere_by and not exists:
                self.add(body["workloadId"], phase="Pending", user=self.created_elsewhere_by)
                exists = True
            if exists:
                raise self.error(request.full_url, 409)
            self.add(body["workloadId"], phase="Pending")
            return Response({"workloadId": body["workloadId"]})
        if path == f"/workspaces/{WORKSPACE}/effective-policy":
            assert query == {"workloadKind": "Deployment"}, query
            return Response(self.policy)
        if path == f"/workspaces/{WORKSPACE}":
            return Response(self.workspace)
        if path.startswith("/teams/") and path.endswith("/members"):
            team = unquote(path.removeprefix("/teams/").removesuffix("/members"))
            if team not in self.members:
                raise self.error(request.full_url, 403)
            items = [{"userId": member} for member in self.members[team]]
            return Response({"teamId": team, "totalCount": len(items), "items": items})
        if path == "/workloads":
            assert query["workspaceId"] == WORKSPACE, query
            since = calendar.timegm(
                time.strptime(query.get("since", "1970-01-01T00:00:00.000Z"), "%Y-%m-%dT%H:%M:%S.000Z")
            )
            items = [
                {name: value for name, value in w.items() if name != "created"}
                for w in self.workloads
                if query.get("workloadId", "") in w["workloadId"]
                and ("phase" not in query or w["phase"] in query["phase"].split(","))
                and w["created"] >= since
            ]
            limit = 1 if self.truncate_lists else int(query["limit"])
            return Response({"totalCount": len(items), "items": items[:limit]})
        if path.startswith("/workloads/"):
            for workload in self.workloads:
                if workload["workloadId"] == path.removeprefix("/workloads/"):
                    return Response(workload)
            raise self.error(request.full_url, 404)
        raise AssertionError(f"unexpected request {request.get_method()} {request.full_url}")


class CondorPoolTests(unittest.TestCase):
    def setUp(self):
        self.safe = FakeSaFE()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        stack = Path(directory.name, "stack.json")
        stack.write_text(
            json.dumps({"sglang_image": SGLANG, "vllm_image": VLLM, "aiter_image": SGLANG, "aiter": "c" * 40})
        )
        worker = Path(directory.name, "condor_worker.sh")
        worker.write_text("#!/bin/bash\necho worker\n")
        self.env = {
            "USER_APIKEY": KEY,
            "AKLR_CONDOR_POOL": "ci",
            "AKLR_CONDOR_COLLECTOR": "condor.example.test:9618",
            "AKLR_CONDOR_SECRET_ID": "aklr-condor-token",
            "AKLR_CONDOR_CAPACITY": '{"sglang_image": 1, "vllm_image": 1}',
        }
        for patch in (
            mock.patch.object(MODULE, "STACK", stack),
            mock.patch.object(MODULE, "WORKER", worker),
            mock.patch.object(MODULE.SaFE, "__init__", lambda safe: setattr(safe, "http", self.safe)),
            mock.patch("time.time", return_value=NOW),
            mock.patch("time.sleep"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def run_pass(self, *argv, **env):
        output = io.StringIO()
        with mock.patch.dict(os.environ, {**self.env, **env}, clear=True), contextlib.redirect_stdout(output):
            code = MODULE.main(list(argv))
        return code, output.getvalue()

    def created(self):
        return [request["body"] for request in self.safe.writes()]

    def planned(self, key):
        """The workload a dry run against an empty workspace plans for one machine of key's image."""
        safe, self.safe = self.safe, FakeSaFE()
        _, output = self.run_pass(AKLR_CONDOR_CAPACITY=json.dumps({key: 1}))
        self.safe = safe
        return next(line.split()[2] for line in output.splitlines() if line.startswith("Would create "))

    def slot(self, workload_id, slot):
        pool, version, _, generation = workload_id.rsplit("-", 3)
        return f"{pool}-{version}-{slot}-{generation}"

    def earlier(self, workload_id):
        """The same slot's workload from an earlier generation."""
        return workload_id.rsplit("-", 1)[0] + "-1"

    def test_dry_run_plans_one_machine_without_writing(self):
        code, output = self.run_pass()
        self.assertEqual(code, 0)
        self.assertEqual(self.safe.writes(), [])
        self.assertEqual(output.count("Would create "), 1)
        self.assertIn(f"Would create {self.planned('sglang_image')} ", output)

    def test_apply_creates_one_eight_gpu_machine_a_pass(self):
        code, _ = self.run_pass("--apply")
        self.assertEqual(code, 0)
        self.assertEqual([body["workloadId"] for body in self.created()], [self.planned("sglang_image")])
        body = self.created()[0]
        self.assertEqual(body["workspaceId"], WORKSPACE)
        self.assertEqual(body["groupVersionKind"], {"kind": "Deployment", "version": "v1"})
        self.assertEqual(body["images"], [SGLANG])
        self.assertEqual(body["priority"], 0)
        self.assertEqual(len(body["resources"]), 1)
        self.assertEqual(body["resources"][0]["gpu"], "8")
        self.assertEqual(body["resources"][0]["replica"], 1)
        self.assertFalse(body["useWorkspaceStorage"])
        self.assertNotIn("privileged", body)
        self.assertNotIn("lowUtilizationExempt", body)
        self.assertEqual(body["timeout"], 72 * 3600)
        self.assertTrue(0 < body["pendingTimeout"] <= 3600)
        self.assertEqual(body["secrets"], [{"id": "aklr-condor-token", "type": "general"}])
        lease_end = body["env"]["AKLR_CONDOR_LEASE_END"]
        self.assertEqual(
            body["env"],
            {
                "AKLR_CONDOR_POOL": "ci",
                "AKLR_CONDOR_COLLECTOR": "condor.example.test:9618",
                "AKLR_CONDOR_IMAGE": SGLANG,
                "AKLR_CONDOR_SECRET_ID": "aklr-condor-token",
                "AKLR_CONDOR_LEASE_END": lease_end,
            },
        )
        self.assertTrue(NOW + 71 * 3600 < int(lease_end) <= NOW + 72 * 3600)
        command = base64.b64decode(body["entryPoints"][0]).decode()
        self.assertIn(base64.b64encode(MODULE.WORKER.read_bytes()).decode(), command)
        self.assertIn('exec bash "$f"', command)

    def test_passes_fill_the_pool_once_each_machine_runs(self):
        for _ in range(3):
            self.run_pass("--apply")
            self.safe.start_all()
        self.assertEqual(
            [body["workloadId"] for body in self.created()],
            [self.planned("sglang_image"), self.planned("vllm_image")],
        )
        self.assertEqual(self.created()[1]["images"], [VLLM])

    def test_aliases_of_one_image_add_up(self):
        for _ in range(2):
            self.run_pass("--apply", AKLR_CONDOR_CAPACITY='{"sglang_image": 1, "aiter_image": 1}')
            self.safe.start_all()
        first = self.planned("sglang_image")
        self.assertEqual([body["workloadId"] for body in self.created()], [first, self.slot(first, 1)])
        self.assertEqual({body["images"][0] for body in self.created()}, {SGLANG})

    def test_lease_length_follows_hours(self):
        self.run_pass("--apply", AKLR_CONDOR_HOURS="24")
        body = self.created()[0]
        self.assertEqual(body["timeout"], 24 * 3600)
        self.assertTrue(NOW + 23 * 3600 < int(body["env"]["AKLR_CONDOR_LEASE_END"]) <= NOW + 24 * 3600)

    def test_live_slots_are_not_created_again(self):
        self.safe.add(self.earlier(self.planned("sglang_image")), phase="Running")
        self.safe.add(self.earlier(self.planned("vllm_image")), phase="Updating")
        code, output = self.run_pass("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(self.safe.writes(), [])
        self.assertIn("Nothing to create", output)

    def test_expired_slot_is_replenished_under_a_new_id(self):
        new = self.planned("sglang_image")
        self.safe.add(self.earlier(new), phase="Stopped")
        self.run_pass("--apply", AKLR_CONDOR_CAPACITY='{"sglang_image": 1}')
        self.assertEqual([body["workloadId"] for body in self.created()], [new])

    def test_a_long_history_does_not_stop_refill(self):
        for number in range(MODULE.PAGE + 10):
            self.safe.add(f"aklr-condor-ci-00000000-0-{number}", phase="Stopped", created=NOW - 7 * 86400)
        code, _ = self.run_pass("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(len(self.created()), 1)

    def test_a_second_pass_in_the_same_window_does_not_duplicate(self):
        self.run_pass("--apply", AKLR_CONDOR_CAPACITY='{"sglang_image": 1}')
        self.safe.start_all()
        self.run_pass("--apply", AKLR_CONDOR_CAPACITY='{"sglang_image": 1}')
        self.assertEqual(len(self.created()), 1)

    def test_a_concurrent_pass_that_created_the_slot_first_is_accepted(self):
        self.safe.created_elsewhere_by = self.safe.user
        code, output = self.run_pass("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(len(self.safe.writes()), 1)
        self.assertIn("another pass", output)

    def test_a_conflict_with_a_workload_of_another_user_fails(self):
        self.safe.created_elsewhere_by = "someone-else"
        with self.assertRaises(SystemExit):
            self.run_pass("--apply")
        self.assertEqual(len(self.safe.writes()), 1)

    def test_older_versions_hold_their_machines_until_they_expire(self):
        self.safe.add("aklr-condor-ci-00000000-0-1", phase="Running")
        self.safe.add("aklr-condor-ci-00000000-1-1", phase="Running")
        code, output = self.run_pass("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(self.safe.writes(), [])
        self.assertIn("older version", output)

    def test_a_recent_workload_without_a_phase_counts_as_live(self):
        self.safe.add(self.planned("sglang_image"), phase="")
        self.run_pass("--apply", AKLR_CONDOR_CAPACITY='{"sglang_image": 1}')
        self.assertEqual(self.safe.writes(), [])

    def test_another_pool_is_left_alone(self):
        self.safe.add("aklr-condor-ci-x-12345678-0-1", phase="Stopped", user="someone-else")
        code, _ = self.run_pass("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(len(self.created()), 1)

    def test_a_pool_workload_of_another_user_fails_closed(self):
        self.safe.add(self.earlier(self.planned("sglang_image")), phase="Running", user="someone-else")
        with self.assertRaises(SystemExit):
            self.run_pass("--apply")
        self.assertEqual(self.safe.writes(), [])

    def assert_holds(self, reason):
        code, output = self.run_pass("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(self.safe.writes(), [])
        self.assertIn("Holding", output)
        self.assertIn(reason, output)
        return output

    def test_another_waiting_gpu_request_holds_without_naming_it(self):
        self.safe.add("someone-elses-job", phase="Pending", user="someone-else")
        output = self.assert_holds("1 other GPU request")
        self.assertNotIn("someone-elses-job", output)
        self.assertNotIn("someone-else", output)

    def test_own_other_waiting_gpu_request_holds(self):
        self.safe.add("aklr-ci-run", phase="NotReady")
        self.assert_holds("other GPU request")

    def test_waiting_cpu_work_does_not_hold(self):
        self.safe.add("someone-elses-cpu-job", phase="Pending", user="someone-else", gpu=None)
        self.safe.add("someone-elses-cpu-job-2", phase="Running", user="someone-else", gpu=None)
        self.run_pass("--apply")
        self.assertEqual(len(self.created()), 1)

    def test_a_waiting_machine_of_the_pool_holds_the_next(self):
        self.safe.add(self.earlier(self.planned("sglang_image")), phase="Pending")
        self.assert_holds("still waits")

    def test_the_workspace_keeps_a_free_node_beyond_the_machine(self):
        self.safe.workspace = {"availQuota": {"amd.com/gpu": 15}}
        self.assert_holds("workspace")
        self.safe.workspace = {"availQuota": {"amd.com/gpu": 16}}
        self.run_pass("--apply")
        self.assertEqual(len(self.created()), 1)

    def test_user_ceiling_holds(self):
        self.safe.add("running-job", phase="Running")
        self.safe.policy["maxResources"] = {"gpu": "8"}
        self.assert_holds("ceiling")

    def test_team_total_counts_the_team_members(self):
        self.safe.add("teammate-job", phase="Running", user="teammate")
        self.safe.add("own-job", phase="Running")
        self.safe.policy["teamTotals"] = [{"team": "aklr-team", "gpu": "16"}]
        output = self.assert_holds("team total")
        self.assertNotIn("aklr-team", output)

    def test_team_total_leaves_other_teams_out(self):
        self.safe.add("other-team-job-1", phase="Running", user="someone-else")
        self.safe.add("other-team-job-2", phase="Running", user="someone-else")
        self.safe.policy["teamTotals"] = [{"team": "aklr-team", "gpu": "16"}]
        self.run_pass("--apply")
        self.assertEqual(len(self.created()), 1)

    def test_team_total_counts_everyone_when_its_members_cannot_be_read(self):
        self.safe.add("other-team-job-1", phase="Running", user="someone-else")
        self.safe.add("other-team-job-2", phase="Running", user="someone-else")
        self.safe.policy["teamTotals"] = [{"team": "hidden-team", "gpu": "16"}]
        self.assert_holds("team total")

    def test_runtime_ceiling_below_the_lease_holds(self):
        self.safe.policy["maxRuntime"] = {"seconds": 3600}
        self.assert_holds("runtime")

    def test_an_incomplete_listing_fails_closed(self):
        self.safe.add("job-1", phase="Running", user="someone-else")
        self.safe.add("job-2", phase="Running", user="someone-else")
        self.safe.truncate_lists = True
        with self.assertRaises(SystemExit):
            self.run_pass("--apply")
        self.assertEqual(self.safe.writes(), [])

    def test_invalid_settings_fail_before_any_request(self):
        for env in (
            {"AKLR_CONDOR_POOL": "CI"},
            {"AKLR_CONDOR_POOL": "a" * 25},
            {"AKLR_CONDOR_COLLECTOR": "condor.example.test"},
            {"AKLR_CONDOR_SECRET_ID": "../token"},
            {"AKLR_CONDOR_CAPACITY": '{"aiter": 1}'},
            {"AKLR_CONDOR_CAPACITY": '{"nope_image": 1}'},
            {"AKLR_CONDOR_CAPACITY": '{"sglang_image": -1}'},
            {"AKLR_CONDOR_CAPACITY": '{"sglang_image": true}'},
            {"AKLR_CONDOR_HOURS": "0"},
            {"USER_APIKEY": ""},
        ):
            with self.subTest(env=env), self.assertRaises(SystemExit):
                self.run_pass("--apply", **env)
        self.assertEqual(self.safe.requests, [])

    def test_the_key_goes_only_to_safe_in_an_unredirected_header(self):
        _, output = self.run_pass("--apply")
        self.assertNotIn(KEY, output)
        for request in self.safe.requests:
            self.assertEqual(request["authorization"], "Bearer " + KEY)
            self.assertNotIn(KEY, json.dumps(request["headers"]))
            self.assertNotIn(KEY, json.dumps(request["body"]))


if __name__ == "__main__":
    unittest.main()
