# SPDX-License-Identifier: MIT
"""Render the index of groups and one page per measured group: the daily RL run, AKLR on against off.

    python3 -m rl_e2e report --plan <plan>/manifest.json --results <dir> --out <site>

<dir> holds a directory per model, rl-daily-results-<model>, with the run's daily_summary.json. No path, address or
node number of where a run was made is written to the site (SANITIZE).
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from html import escape
from pathlib import Path

from agentx.utils import target_path
from e2e_perf.report import attempt_note, delta_class, num, pct, td, times
from utils.files import read_json, utc_now, write_json
from utils.gh import repo_url
from utils.report import HOME, LANGS, commit_link, header, render_document, run_link, tr
from utils.site import group_key

from rl_e2e.plan import FRAMEWORK, SCHEMA

BENCH = Path(__file__).resolve().parent
RESULTS_DIR = "rl-daily-results-{}"
TITLE = {"en": "RL end-to-end (Miles)", "zh": "RL 端到端（Miles）"}
LEAD = {
    "en": (
        "One Miles Fully-Async run with AKLR off, then one with AKLR on, on the same node with the same seed and data.",
        "Response tok/s/GPU and step time: means over the steps both runs were in a steady state.",
        "Throughput: on ÷ off. Step speed: off ÷ on.",
        "Rollout sweep: the SGLang server alone, off and on side by side on each card, judged against its measured noise.",
    ),
    "zh": (
        "先关闭再开启 AKLR，各跑一次 Miles Fully-Async 训练；同一节点，种子和数据相同。",
        "回复 tok/s/GPU、单步耗时：两次运行都处于稳态的那些步的均值。",
        "吞吐：开启 ÷ 关闭。单步速度：关闭 ÷ 开启。",
        "Rollout sweep：只测 SGLang 服务器，每张卡上关闭、开启成对测量，按实测噪声判定。",
    ),
}
# A verdict as a status of the home page (build_site.py's STATUS_LABELS), and what the pages call it.
STATUS = {"PASS": "ok", "FAIL": "failed", "INCOMPLETE": "partial", "INVALID_NO_TARGET_SERVED": "not-served"}
STATUS_LABELS = {
    "ok": ("Pass", "通过"),
    "failed": ("Failed", "未通过"),
    "partial": ("Incomplete", "未完成"),
    "not-served": ("AKLR not served", "AKLR 未生效"),
}
SWEEP_LABELS = {
    "GAIN_CONFIRMED": ("gain confirmed", "确认有收益"),
    "INCONCLUSIVE": ("inconclusive", "无定论"),
    "REGRESSION": ("regression", "回退"),
}
STEP_PARTS = (
    ("global_step_time_mean_s", "Step time", "单步耗时"),
    ("rollout_wait_s", "· waiting for rollout", "· 等待 rollout"),
    ("actor_update_s", "· actor update", "· actor 更新"),
    ("ref_logprob_s", "· reference log-probs", "· 参考 log-prob"),
    ("weight_sync_s", "· weight sync", "· 权重同步"),
)
METRICS = {
    "abs_diff": ("Log-prob difference, train against rollout", "训练与 rollout 的 log-prob 差"),
    "train_rollout_kl": ("KL, train against rollout", "训练与 rollout 的 KL"),
    "grad_norm": ("Gradient norm", "梯度范数"),
    "mean_response_len": ("Response length", "回复长度"),
    "raw_reward": ("Reward, all steps", "Reward，全部步"),
    "reward": ("Reward, last steps", "Reward，最后几步"),
    "kl_loss": ("KL loss, last steps", "KL loss，最后几步"),
    "loss": ("Loss, last steps", "Loss，最后几步"),
}

# What is left once a run's own directories are replaced by name (places_of).
SANITIZE = (
    (re.compile(r"/shared_nfs/[\w.\-/]+"), "<shared>"),
    (re.compile(r"/mnt/[\w.\-]+/[\w.\-/]+"), "<node-local>"),
    (re.compile(r"/workspace/aklr\b"), "<aklr>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<ip>"),
    # A node tag keeps its kind and loses its number, also inside an identifier (`daily_<tag>_<date>`).
    (re.compile(r"(?<![A-Za-z0-9])(mi\d{3}x-[a-z]+)-\d{2,4}(?!\d)"), r"\1"),
)


def sanitize(value, places: tuple[tuple[str, str], ...] = ()):
    """A result without the places it was made in: `places` first, then what SANITIZE matches."""
    if isinstance(value, str):
        for literal, replacement in places:
            value = value.replace(literal, replacement)
        for pattern, replacement in SANITIZE:
            value = pattern.sub(replacement, value)
        return value
    if isinstance(value, list):
        return [sanitize(v, places) for v in value]
    if isinstance(value, dict):
        return {sanitize(k, places): sanitize(v, places) for k, v in value.items()}
    return value


def places_of(summary: dict, run_dir: Path) -> tuple[tuple[str, str], ...]:
    """The directories a run was made in, longest first, each with its placeholder."""
    named = (
        (summary.get("out_dir"), "<results>"),
        (summary.get("local_dir"), "<node-local>"),
        (summary.get("aklr_root"), "<aklr>"),
        (str(BENCH), "<bench>"),
        (str(run_dir.resolve()), "<results>"),
    )
    return tuple(sorted(((p, r) for p, r in named if p and len(p) > 3), key=lambda pair: -len(pair[0])))


# ------------------------------------------------------------------ a run's results.json


def sweep_points(run_dir: Path, stage: dict) -> list[dict]:
    """The sweep's points, each with its reading and each arm's median tok/s over the cards."""
    readings = (stage.get("board") or {}).get("points") or {}
    raw = run_dir / "sweep" / Path(stage.get("raw") or "none").name
    launches = [launch for r in read_json(raw)["rounds"] for launch in r["launches"]] if raw.is_file() else []
    points = []
    for name, reading in readings.items():
        values = {
            arm: [run["values_tok_s"][name] for run in launches if run["arm"] == arm and name in run.get("values_tok_s", {})]
            for arm in ("off", "on")
        }  # fmt: skip
        points.append({"name": name, **reading, "tok_s": {arm: statistics.median(v) if v else None for arm, v in values.items()}})  # fmt: skip
    return points


def results_of(summary: dict, item: dict, run_dir: Path, run_id: str) -> dict:
    """What the site keeps of a run: enough to render its page again."""
    stages = summary["stages"]
    sweep, e2e = stages.get("sweep") or {}, stages.get("e2e") or {}
    kept = ("run_key", "aklr_sha", "image", "aiter_sha", "seed", "topology", "started", "wall_s", "publish")
    results = {
        "schema": SCHEMA,
        **{part: item[part] for part in ("model", "target", "framework")},
        "run": {"id": run_id, "finished_at": summary["ended"], **{name: summary.get(name) for name in kept}},
        "verdict": summary["verdict"],
        "reasons": summary["reasons"],
        "gain_card_blocked_because": summary.get("gain_card_blocked_because"),
        "stages": {name: {k: stage.get(k) for k in ("state", "why")} for name, stage in stages.items()},
        "sweep": {"state": (sweep.get("board") or {}).get("state"), "points": sweep_points(run_dir, sweep)},
        "pair": e2e.get("pair_verdict"),
        "served": {
            k: v for k, v in summary["served"].items() if k in ("state", "registered", "expected_ops")
        },
        "contracts": summary["dispatch_table"]["contracts"],
        "gpu_util_pct": (summary.get("gpu_util") or {}).get("mean_pct_so_far"),
    }
    return sanitize(results, places_of(summary, run_dir))


def speeds(results: dict) -> dict | None:
    """Each arm's means over the common steady steps; None where the run may not state a gain or has none."""
    if results["gain_card_blocked_because"] or not results["pair"]:
        return None
    steady = results["pair"]["reported_not_gated"]["common_legal_steady_steps"]
    return steady if steady["steps"] else None


def ratio(a, b) -> float | None:
    return a / b if a is not None and b else None


def entry(item: dict, results: dict | None, run_url: str | None) -> dict:
    """One group's row for the site manifest and latest.json."""
    row = {
        "key": group_key(*(item[part]["id"] for part in ("model", "target", "framework"))),
        **{part: item[part] for part in ("model", "target", "framework")},
        "run_key": item.get("run_key"),
        "complete": False,
        "status": "failed",
        **dict.fromkeys(("tok_off", "tok_on", "tok_ratio", "step_off", "step_on", "step_ratio", "sweep")),
        "measured_at": None,
        "aklr_sha": None,
        "run_id": None,
        "run_url": run_url,
        "error": item.get("error"),
        "publish": True,
        "report": False,
    }
    if results is None:
        row["error"] = row["error"] or "the run left no verdict"
        return row
    run, found = results["run"], speeds(results)
    if found:
        tok, step = (
            {arm: found[arm][name] for arm in ("off", "on")}
            for name in ("e2e_effective_tok_per_gpu_s", "global_step_time_mean_s")
        )
        row.update(tok_off=tok["off"], tok_on=tok["on"], tok_ratio=ratio(tok["on"], tok["off"]),
                   step_off=step["off"], step_on=step["on"], step_ratio=ratio(step["off"], step["on"]))  # fmt: skip
    row.update(
        # A red run is complete: measured again with nothing changed it is red again. One cut short is not.
        complete=results["verdict"] in ("PASS", "FAIL")
        and all((results["stages"].get(name) or {}).get("state") in ("PASS", "FAIL") for name in ("sweep", "e2e")),
        status=STATUS[results["verdict"]],
        sweep=None if results["gain_card_blocked_because"] else results["sweep"]["state"],
        measured_at=run["finished_at"],
        aklr_sha=run["aklr_sha"],
        run_id=run["id"],
        error="; ".join(results["reasons"]) or None,
        publish=run["publish"],
        report=True,
    )  # fmt: skip
    return row


# ------------------------------------------------------------------ the index


def label(lang: str, labels: dict, key: str | None) -> str:
    return tr(lang, *labels[key]) if key in labels else escape(str(key or "—"))


def table(headers: tuple[str, ...], rows: list[str]) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    return (
        '<div class="card" style="overflow-x:auto"><table>'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def index_page(entries: list[dict], lang: str, repo_url: str, generated: str, home: str) -> str:
    rows = []
    for row in entries:
        ids = [row[part]["id"] for part in ("model", "target", "framework")]
        name = escape(row["model"]["display_name"])
        if row.get("report"):
            name = f'<a href="{target_path(*ids).as_posix()}/index.html?lang={lang}">{name}</a>'
        # A row kept over an incomplete attempt shows that attempt's status and its own numbers greyed, as e2e's.
        attempt = row.get("last_attempt")
        error = str((attempt or row).get("error") or "")
        grey = "muted" if attempt else ""
        error_line = f'<br><span class="muted">{escape(error[:300])}</span>' if error else ""
        link = run_link(lang, row.get("run_id"), row.get("run_url"))
        rows.append(
            f'<tr><td>{name}<br><span class="muted">{escape(ids[1])} · {escape(ids[2])}</span></td>'
            f"<td>{label(lang, STATUS_LABELS, (attempt or row)['status'])}"
            f"{error_line}{attempt_note(lang, row)}</td>"
            f"{td(num(row['tok_off']), grey)}{td(num(row['tok_on']), grey)}"
            f"{td(times(row['tok_ratio']), grey or delta_class(row['tok_ratio']))}"
            f"{td(num(row['step_off']), grey)}{td(num(row['step_on']), grey)}"
            f"{td(times(row['step_ratio']), grey or delta_class(row['step_ratio']))}"
            f"{td(label(lang, SWEEP_LABELS, row['sweep']), grey)}"
            f"<td>{escape((row.get('measured_at') or '—')[:10])}{'<br>' + link if link else ''}</td>"
            f"<td>{commit_link(row.get('aklr_sha'), repo_url)}</td></tr>"
        )
    headers = (
        tr(lang, "Model", "模型"),
        tr(lang, "Status", "状态"),
        tr(lang, "Off tok/s/GPU", "关闭 tok/s/GPU"),
        tr(lang, "On tok/s/GPU", "开启 tok/s/GPU"),
        tr(lang, "Throughput", "吞吐"),
        tr(lang, "Off step, s", "关闭 单步 s"),
        tr(lang, "On step, s", "开启 单步 s"),
        tr(lang, "Step speed", "单步速度"),
        tr(lang, "Rollout sweep", "Rollout sweep"),
        tr(lang, "Measured", "测量时间"),
        "main",
    )
    if not rows:
        rows = [f'<tr><td colspan="{len(headers)}" class="muted">{tr(lang, "No results yet.", "暂无结果。")}</td></tr>']  # fmt: skip
    return f"""<div class="page" data-page="{lang}" lang="{tr(lang, "en", "zh-CN")}">
{header(lang, TITLE[lang], home, HOME[lang], generated)}
<main><ul>{"".join(f"<li>{item}</li>" for item in LEAD[lang])}</ul>
{table(headers, rows)}</main></div>"""


def render_index(entries: list[dict], repo_url: str, home: str = "../index.html") -> str:
    generated = utc_now()
    pages = "\n".join(index_page(entries, lang, repo_url, generated, home) for lang in LANGS)
    return render_document(dict(TITLE), pages)


# ------------------------------------------------------------------ a group's page


def shown(value) -> str:
    """A value of a check as text: numbers to four digits, a mapping as `name value` pairs."""
    if value is None or value == [] or value == {}:
        return "—"
    if isinstance(value, dict):
        return ", ".join(f"{escape(str(k).replace('_', ' '))} {shown(v)}" for k, v in value.items())
    if isinstance(value, list):
        return ", ".join(shown(v) for v in value)
    return f"{value:.4g}" if isinstance(value, float) else escape(str(value))


def check_rows(checks: dict, lang: str) -> list[tuple]:
    """(what is held, its status, off, on, limit or reason) of every check the recipe asked for."""
    rows = []

    def add(name: str, en: str, zh: str, off=None, on=None, limit=None) -> None:
        if check := checks.get(name):
            passed = check.get("status") or ("PASS" if check["pass"] else "FAIL")
            rows.append(
                (tr(lang, en, zh), passed, *(part(check) if part else None for part in (off, on, limit)))
            )

    def metrics(name: str) -> None:
        for metric, found in (checks.get(name) or {}).get("metrics", {}).items():
            off, on = (found.get(arm, found.get(f"{arm}_mean")) for arm in ("off", "on"))
            rows.append((label(lang, METRICS, metric), found["status"], off, on, found.get("limits")))

    add("1_both_runs_finished", "Steps finished", "完成的步数", lambda c: c["steps_parsed"]["off"],
        lambda c: c["steps_parsed"]["on"], lambda c: c["steps_wanted"])  # fmt: skip
    add("2_aklr_hooked_and_traced", "AKLR hook lines", "AKLR hook 行数", lambda c: c["aklr_off_hook_lines"],
        lambda c: c["hooks"], lambda c: tr(lang, "off = 0, on > 0, traced", "关闭 = 0，开启 > 0，有 trace"))  # fmt: skip
    add("3_weight_epochs_and_no_traceback", "Weight updates seen by AKLR", "AKLR 看到的权重更新次数", None,
        lambda c: c["last_epoch"], lambda c: c["expected_epochs"])  # fmt: skip
    add("9_weight_update_equal", "Tensors that differ after a weight update", "权重更新后不一致的 tensor",
        lambda c: c["off"]["unequal_tensors"], lambda c: c["on"]["unequal_tensors"], lambda c: 0)  # fmt: skip
    add("10_routing_replay_guard", "Routing replay captures the experts", "routing replay 能抓到专家", None, None,
        lambda c: c["problems"])  # fmt: skip
    metrics("4_convergence_risk_screen")
    metrics("12_tail_window")
    add("11_final_eval", "Eval accuracy after the last step", "最后一步后的评测准确率",
        lambda c: (c["arms"]["off"] or {}).get("accuracy"), lambda c: (c["arms"]["on"] or {}).get("accuracy"),
        lambda c: c["why"])  # fmt: skip
    add("7_rollout_peak_hbm", "Rollout GPU memory, GiB", "rollout 显存 GiB", lambda c: c["off"], lambda c: c["on"],
        lambda c: c["limits"])  # fmt: skip
    add("5_steady_state", "Steady steps in both runs", "两次运行共同的稳态步数", None,
        lambda c: len(c["common_legal_steady_steps"]), lambda c: f">= {c['min_steady_steps']}")  # fmt: skip
    return rows


def checks_section(results: dict, lang: str) -> str:
    if not results["pair"]:
        return ""
    good = {"FAIL": "bad", "PASS": "good"}
    rows = [
        f"<tr><td>{name}</td>{td(escape(status), good.get(status, ''))}"
        f"<td>{shown(off)}</td><td>{shown(on)}</td><td>{shown(limit)}</td></tr>"
        for name, status, off, on, limit in check_rows(results["pair"]["checks"], lang)
    ]
    headers = (tr(lang, "Check", "检查"), tr(lang, "Status", "状态"), tr(lang, "Off", "关闭"), tr(lang, "On", "开启"),
               tr(lang, "Limit or reason", "限值或原因"))  # fmt: skip
    return f"<h2>{tr(lang, 'Training checks', '训练检查')}</h2>\n{table(headers, rows)}"


def speed_section(found: dict, lang: str) -> str:
    rows = [
        f"<tr><td>{tr(lang, en, zh)}</td><td>{num(off)}</td><td>{num(on)}</td>"
        f"<td>{pct(ratio(on, off))}</td></tr>"
        for name, en, zh in STEP_PARTS
        for off, on in [(found["off"][name], found["on"][name])]
    ]
    headers = (tr(lang, "Seconds a step", "每步秒数"), tr(lang, "Off", "关闭"), tr(lang, "On", "开启"), "Δ")
    steps = found["steps"]
    note = tr(lang, f"Means over {len(steps)} steady steps, {steps[0]} to {steps[-1]}.",
              f"第 {steps[0]} 到 {steps[-1]} 步中 {len(steps)} 个稳态步的均值。")  # fmt: skip
    return f'<h2>{tr(lang, "Training step", "训练单步")}</h2>\n<p class="muted">{note}</p>\n{table(headers, rows)}'


def sweep_section(sweep: dict, lang: str) -> str:
    good = {"REGRESSION": "bad", "GAIN_CONFIRMED": "good"}
    rows = [
        f"<tr><td>{escape(point['name'])}</td><td>{num(point['tok_s']['off'])}</td><td>{num(point['tok_s']['on'])}</td>"
        f"<td>{shown(point.get('delta_pct'))}</td><td>{shown([point.get('ci_lo_pct'), point.get('ci_hi_pct')])}</td>"
        f"<td>{shown(point.get('mde_pct'))}</td>"
        f"{td(label(lang, SWEEP_LABELS, point.get('state')), good.get(point.get('state'), ''))}</tr>"
        for point in sweep["points"]
    ]
    headers = (
        tr(lang, "Point", "测点"),
        tr(lang, "Off tok/s", "关闭 tok/s"),
        tr(lang, "On tok/s", "开启 tok/s"),
        "Δ %",
        tr(lang, "95% interval, %", "95% 区间 %"),
        tr(lang, "Smallest detectable, %", "可检出的最小变化 %"),
        tr(lang, "Result", "结论"),
    )
    return f"<h2>Rollout sweep</h2>\n{table(headers, rows)}" if rows else ""


def reward_section(checks: dict, lang: str) -> str:
    curve = (checks.get("12_tail_window") or {}).get("curve") or []
    rows = [
        f"<tr><td>{point['steps'][0]}–{point['steps'][1]}</td><td>{shown(point['off'])}</td><td>{shown(point['on'])}</td></tr>"
        for point in curve
    ]
    headers = (tr(lang, "Steps", "步"), tr(lang, "Off", "关闭"), tr(lang, "On", "开启"))
    return f"<h2>{tr(lang, 'Mean reward', '平均 reward')}</h2>\n{table(headers, rows)}" if rows else ""


def served_section(results: dict, lang: str) -> str:
    rows = [
        f"<tr><td><code>{escape(c['contract'])}</code></td><td>{c['served_points']}</td><td>{c['fallback_points']}</td>"
        f"<td>{'<br>'.join(f'<code>{escape(k)}</code>' for k in c['kernels']) or '—'}</td><td>{shown(c['reasons'])}</td></tr>"
        for c in results["contracts"]
    ]
    headers = (
        tr(lang, "Operator", "算子"),
        tr(lang, "Points served", "生效点数"),
        tr(lang, "Points not served", "未生效点数"),
        "Kernel",
        tr(lang, "Why not served", "未生效原因"),
    )
    title = tr(lang, "What AKLR served", "AKLR 实际生效的算子")
    return f"<h2>{title}</h2>\n{table(headers, rows)}" if rows else ""


def group_title(results: dict, lang: str) -> str:
    return f"{results['model']['display_name']} · {TITLE[lang]}"


def group_page(results: dict, row: dict, lang: str, repo_url: str, generated: str) -> str:
    run, found = results["run"], speeds(results)
    summary = " · ".join(
        [f"<strong>{label(lang, STATUS_LABELS, row['status'])}</strong>"]
        + [
            f'{name}<strong class="{delta_class(gain)}" style="font-size:24px">{times(gain)} ({pct(gain)})</strong>'
            for name, gain in (
                (tr(lang, "Throughput, on / off: ", "吞吐，开启 / 关闭："), row["tok_ratio"]),
                (tr(lang, "Step speed, off / on: ", "单步速度，关闭 / 开启："), row["step_ratio"]),
            )
            if gain is not None
        ]
    )
    notes = [*results["reasons"], *filter(None, [results["gain_card_blocked_because"]])]
    warn = (
        f'<div class="warn"><ul>{"".join(f"<li>{escape(n)}</li>" for n in notes)}</ul></div>' if notes else ""
    )
    blocked = results["gain_card_blocked_because"]
    sections = (
        speed_section(found, lang) if found else "",
        "" if blocked else sweep_section(results["sweep"], lang),
        checks_section(results, lang),
        reward_section((results["pair"] or {}).get("checks", {}), lang),
        served_section(results, lang),
    )
    used = results["gpu_util_pct"]
    gpu_use = f"{tr(lang, 'mean GPU use', '平均 GPU 利用率')} {shown(used)}%" if used is not None else ""
    footer = " · ".join(
        part
        for part in (
            escape(run["finished_at"][:10]),
            f"AKLR {commit_link(run['aklr_sha'], repo_url)}",
            f"<code>{escape(run['image'] or '—')}</code>",
            escape(run["topology"]),
            gpu_use,
            run_link(lang, run["id"], row.get("run_url")),
        )
        if part
    )
    depth = len(target_path(*(results[part]["id"] for part in ("model", "target", "framework"))).parts)
    return f"""<div class="page" data-page="{lang}" lang="{tr(lang, "en", "zh-CN")}">
{header(lang, group_title(results, lang), "../" * depth + "index.html", TITLE[lang], generated)}
<main>{warn}
<p class="card">{summary}</p>
{chr(10).join(filter(None, sections))}
<p class="muted">{footer}</p></main></div>"""


def render_group(results: dict, row: dict, repo_url: str) -> str:
    generated = utc_now()
    pages = "\n".join(group_page(results, row, lang, repo_url, generated) for lang in LANGS)
    return render_document({lang: group_title(results, lang) for lang in LANGS}, pages)


# ------------------------------------------------------------------ a run's site


def read_run(run_dir: Path, item: dict, run_id: str) -> dict | None:
    """A group's results, or None where the run left none; a ValueError where they are not those of its plan."""
    path = run_dir / "daily_summary.json"
    if not path.is_file():
        return None
    summary = read_json(path)
    if summary["verdict"] not in STATUS:
        raise ValueError(f"the run was cut short before its verdict ({summary['verdict']})")
    if summary["run_key"] != item["run_key"]:
        raise ValueError("the results were measured for another run key")
    return results_of(summary, item, run_dir, run_id)


def build(plan: Path, results_dir: Path, out: Path, run_url: str | None) -> dict:
    """Write <group>/index.html and results.json for each measured group, the index and manifest.json."""
    repo, manifest, entries = repo_url(), read_json(plan), []
    for group in manifest["groups"]:
        if group["status"] == "skipped":
            continue
        item = {
            "model": {"id": group["model"], "display_name": group["name"]},
            "target": {"id": group["target"]},
            "framework": {"id": FRAMEWORK},
            "run_key": group["run_key"],
        }
        run_dir = results_dir / RESULTS_DIR.format(group["model"])
        try:
            results = read_run(run_dir, item, manifest["run_id"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            results = None
            item["error"] = sanitize(f"unreadable results: {type(error).__name__}: {error}")
        row = entry(item, results, run_url)
        if results is not None:
            path = out / target_path(group["model"], group["target"], FRAMEWORK)
            write_json(path / "results.json", results)
            (path / "index.html").write_text(render_group(results, row, repo))
        entries.append(row)
    site = {"schema": SCHEMA, "run_id": manifest["run_id"], "generated_at": utc_now(), "groups": entries}
    write_json(out / "manifest.json", site)
    (out / "index.html").write_text(render_index(entries, repo))
    return site


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m rl_e2e report",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--plan", type=Path, required=True, help="the plan's manifest.json")
    parser.add_argument(
        "--results", type=Path, required=True, help="the runs' results, a directory per model"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-url")
    args = parser.parse_args(argv)
    try:
        site = build(args.plan, args.results, args.out, args.run_url)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for row in site["groups"]:
        print(f"{row['key']}: {row['status']}")
    return 0
