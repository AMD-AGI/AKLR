# SPDX-License-Identifier: MIT
"""Each group's history of AKLR on / off gains: segments, changes, related PRs, and the pages showing them."""

from __future__ import annotations

import pytest
from e2e_perf import history, report
from e2e_perf.utils import read_json

from tests.benchmarks.e2e_results import CONCS, WORKLOAD, point, publish_run, results, site_from

GROUP = "models/glm52-fp4/targets/mi355x/frameworks/sglang"
GROUP_KEY = "glm52-fp4/mi355x/sglang"


def measured(
    day: int, gain: float = 1.1, image: str = "v1", failed: bool = False, concs: list[int] = CONCS, **run
) -> dict:
    enabled = [point(conc, 100 * gain, 50 * gain) for conc in concs]
    if failed:
        enabled[-1] = point(concs[-1], status="failed")
    data = results(disabled=[point(conc) for conc in concs], enabled=enabled)
    data["run"].update(
        finished_at=f"2026-12-{day:02d}T08:00:00Z",
        aklr_sha=f"{day:02d}" * 20,
        image={"run": f"example.invalid/sglang:{image}"},
        workloads=[{"id": WORKLOAD, "isl": 8192, "osl": 1024, "concurrency": concs}],
        **run,
    )
    return data


def landed_prs(base: str, head: str) -> dict:
    titles = {
        7: "feat(plugins/sglang): GLM-5.2 MXFP4 MoE decode at TP8",
        8: "feat(plugins): GLM-5.2-FP8 MoE at TP8",
        9: "feat(plugins/vllm): Kimi-K3 verify steps",
    }
    entries = [
        {"number": n, "title": t, "url": f"https://example.invalid/pull/{n}"} for n, t in titles.items()
    ]
    return {"entries": [*entries, {"number": None, "title": "perf: measurements [skip ci]"}], "error": None}


def publish_days(tmp_path, runs: list[dict], changes=landed_prs) -> dict:
    latest = {}
    for data in runs:
        run_id = str(int(data["run"]["finished_at"][8:10]) * 100)
        site_from(tmp_path, {GROUP: data}, run_id=run_id, name=f"site-{run_id}")
        latest = publish_run(
            tmp_path, tmp_path / f"site-{run_id}", run_id, commit=data["run"]["aklr_sha"], changes=changes
        )
    return latest


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("GLM-5.2 MXFP4", ["glm52"]),
        ("Muse Spark Open MXFP4", ["musespark"]),
        ("Kimi-K3 MXFP4", ["kimik3"]),
        ("Qwen3.8-Flash-Next MXFP4", ["qwen38", "qwen38flashnext"]),
    ],
)
def test_keywords_are_the_model_name_without_quantization_and_its_series(name, expected):
    assert history.keywords(name) == expected


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("feat(plugins/sglang): GLM-5.2 MXFP4 at TP8 and TP4", True),
        ("feat(mla): FlyDSL fp8_paged_mqa_logits for GLM-5.2's indexer", True),
        ("feat(plugins): GLM-5.2-FP8 MoE at TP8", False),
        ("feat: GLM-5.2 FP8 and GLM-5.2 MXFP4 decode token counts", True),
        ("feat(plugins/vllm): Kimi-K3 verify steps", False),
    ],
)
def test_a_pr_is_related_when_its_title_names_the_model_and_no_other_quantization(title, expected):
    keys = history.keywords("GLM-5.2 MXFP4")
    assert history.related(title, keys, history.quants("glm52-fp4", "GLM-5.2 MXFP4")) is expected


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("feat(plugins/sglang): Qwen3.8-Flash-Next Open FP8 prefill", False),
        ("feat(plugins/sglang): Qwen3.8-Flash-Next Open MXFP4 prefill", True),
    ],
)
def test_another_quantization_after_a_long_model_name_is_not_related(title, expected):
    name = "Qwen3.8-Flash-Next Open MXFP4"
    keys = history.keywords(name)
    assert history.related(title, keys, history.quants("qwen38-flash-next-fp4", name)) is expected


@pytest.mark.parametrize(
    "changed",
    [
        {"server_packages": {"amd-aiter": "0.1.31"}},
        {"execution": {"server_environment": {"overrides": {"SGLANG_SET_CPU_AFFINITY": "0"}}}},
    ],
)
def test_server_packages_and_environment_overrides_begin_a_segment(tmp_path, changed):
    same = {"server_packages": {"amd-aiter": "0.1.30"}}
    publish_days(tmp_path, [measured(1, **same), measured(2, **same), measured(3, **{**same, **changed})])
    runs = read_json(tmp_path / "section" / GROUP / "history.json")["runs"]
    assert runs[1]["delta"]["cross"] is False and runs[2]["delta"]["cross"] is True


def test_changes_compare_complete_runs_and_mark_a_new_segment(tmp_path):
    latest = publish_days(
        tmp_path,
        [measured(1), measured(2, gain=1.2), measured(3, gain=1.2, image="v2"), measured(4, failed=True)],
    )
    runs = read_json(tmp_path / "section" / GROUP / "history.json")["runs"]
    assert [run["run_id"] for run in runs] == ["100", "200", "300", "400"]
    assert runs[0]["delta"] is None and runs[0]["landed"] is None
    assert runs[1]["delta"]["tput"] == pytest.approx(1.2 / 1.1) and runs[1]["delta"]["cross"] is False
    assert runs[2]["delta"]["tput"] == pytest.approx(1.0) and runs[2]["delta"]["cross"] is True
    assert runs[2]["segment"] != runs[1]["segment"]
    assert runs[3]["status"] == "partial" and runs[3]["delta"] == {"skipped": True}
    assert runs[1]["landed"]["base"] == "01" * 20 and runs[1]["landed"]["count"] == 4
    assert runs[1]["landed"]["related"] == [7]
    assert runs[3]["landed"]["base"] == "03" * 20
    row = latest["groups"][GROUP_KEY]
    assert row["source"]["run_id"] == "300" and row["last_attempt"]["run_id"] == "400"
    assert row["vs_last"]["cross"] is True
    index = (tmp_path / "section/index.html").read_text()
    assert "vs last run" in index and "相比上次" in index and "跨段" in index


def test_the_group_page_charts_the_last_week_and_pages_every_run(tmp_path):
    publish_days(tmp_path, [measured(day, gain=1.1 + day / 100) for day in range(1, 10)])
    page = (tmp_path / "section" / GROUP / "index.html").read_text()
    assert page.count('data-page-size="7"') == 2 and page.count("<tr><td style=") == 2 * 9
    assert "<svg" in page and '">#7 ' in page and '">#8 ' not in page
    assert "提升趋势与相关 PR" in page and "Gain and related PRs" in page
    index = (tmp_path / "section/index.html").read_text()
    assert '<td class="">+0.8%</td>' in index


def test_the_window_keeps_the_week_up_to_the_latest_run():
    runs = [{"at": f"2026-12-{day:02d}T08:00:00Z"} for day in (1, 2, 3, 8, 9)]
    assert [run["at"][8:10] for run in history.window(runs)] == ["03", "08", "09"]


def test_landed_prs_are_reused_for_the_same_range(tmp_path):
    calls = []

    def counted(base: str, head: str) -> dict:
        calls.append((base, head))
        return landed_prs(base, head)

    publish_days(tmp_path, [measured(1), measured(2)], changes=counted)
    publish_days(tmp_path, [measured(3)], changes=counted)
    assert calls == [("01" * 20, "02" * 20), ("02" * 20, "03" * 20)]


def test_an_attempt_without_results_is_archived_and_breaks_no_segment(tmp_path):
    publish_days(tmp_path, [measured(1), measured(2)])
    site_from(tmp_path, {GROUP: None}, run_id="300", name="site-300")
    latest = publish_run(tmp_path, tmp_path / "site-300", "300", commit="03" * 20, changes=landed_prs)
    runs = read_json(tmp_path / "section" / GROUP / "history.json")["runs"]
    assert [(run["run_id"], run["status"], run["segment"] is None) for run in runs] == [
        ("100", "ok", False),
        ("200", "ok", False),
        ("300", "failed", True),
    ]
    assert runs[2]["delta"] == {"skipped": True} and runs[2]["landed"]["base"] == "02" * 20
    assert history.segment_starts(runs) == set()
    assert latest["groups"][GROUP_KEY]["last_attempt"]["run_id"] == "300"


def test_an_incomplete_retry_keeps_the_complete_results_of_its_run(tmp_path):
    publish_days(tmp_path, [measured(1), measured(2)])
    publish_days(tmp_path, [measured(2, gain=1.3, failed=True)])
    runs = read_json(tmp_path / "section" / GROUP / "history.json")["runs"]
    assert [run["status"] for run in runs] == ["ok", "ok"]
    assert runs[1]["tput"] == pytest.approx(1.1)


def test_the_latest_segment_ends_where_an_earlier_one_returns():
    runs = [{"segment": name} for name in ("a", "a", "b", None, "a", "a")]
    assert history.latest_segment(runs) == runs[3:]
    assert history.segment_starts(runs) == {2, 4}


def test_a_history_of_undated_runs_renders_without_charts(tmp_path):
    data = measured(1)
    data["run"]["finished_at"] = None
    publish_days(tmp_path, [measured(1)])
    site_from(tmp_path, {GROUP: data}, run_id="50", name="site-50")
    publish_run(tmp_path, tmp_path / "site-50", "50", commit="01" * 20, changes=landed_prs)
    history_file = tmp_path / "section" / GROUP / "history.json"
    found = read_json(history_file)
    found["runs"] = [run for run in found["runs"] if run["at"] is None]
    assert found["runs"] and history.window(found["runs"]) == []
    page = report.render_group(
        read_json(tmp_path / "section" / GROUP / "results.json"), {}, "https://x", found
    )
    assert "<svg" not in page and "Run 历史" in page


def test_points_dropped_during_the_week_keep_their_charts(tmp_path):
    publish_days(tmp_path, [measured(1), measured(2), measured(3, concs=CONCS[:-1])])
    page = (tmp_path / "section" / GROUP / "index.html").read_text()
    assert f"<strong>c{CONCS[-1]}</strong>" in page and f"<strong>c{CONCS[0]}</strong>" in page
