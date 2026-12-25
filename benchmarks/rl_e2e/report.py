# SPDX-License-Identifier: MIT
"""Render the index of groups and one page per measured group: the daily RL run, AKLR on against off.

    python3 -m rl_e2e report --plan <plan>/manifest.json --results <dir> --out <site>

<dir> holds a directory per model, rl-daily-results-<model>, with the run's daily_summary.json. No path, address or
node number of where a run was made is written to the site (SANITIZE).
"""

from __future__ import annotations

import argparse
import re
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
# The checks of gates/pair_verdict.py on a group's page, and what it calls them; METRICS names those of several metrics.
CHECKS = (
    ("runs_finished", "Steps finished", "完成的步数"),
    ("aklr_hooked_and_traced", "AKLR hook lines", "AKLR hook 行数"),
    ("weight_epochs", "Weight updates seen by AKLR", "AKLR 看到的权重更新次数"),
    ("weight_update_equal", "Tensors that differ after a weight update", "权重更新后不一致的 tensor"),
    ("routing_replay_guard", "Routing replay captures the experts", "routing replay 能抓到专家"),
    ("convergence_screen",),
    ("tail_window",),
    ("final_eval", "Eval accuracy after the last step", "最后一步后的评测准确率"),
    ("rollout_memory", "Rollout GPU memory, GiB", "rollout 显存 GiB"),
    ("steady_state", "Steady steps in both runs", "两次运行共同的稳态步数"),
)
METRICS = {
    "abs_diff": ("Log-prob difference, train against rollout", "训练与 rollout 的 log-prob 差"),
    "train_rollout_kl": ("KL, train against rollout", "训练与 rollout 的 KL"),
    "grad_norm": ("Gradient norm", "梯度范数"),
    "mean_response_len": ("Response length", "回复长度"),
    "raw_reward": ("Reward, all steps", "Reward，全部步"),
    "reward": ("Reward, last steps", "Reward，最后几步"),
    "kl_loss": ("KL loss, last steps", "KL loss，最后几步"),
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


def results_of(summary: dict, item: dict, run_dir: Path, run_id: str) -> dict:
    """What the site keeps of a run: enough to render its page again. A run whose AKLR-on arm served nothing that was
    expected, or nobody knows what, states no "AKLR on against off"."""
    pair = summary["stages"]["e2e"]["verdict"] or {"checks": {}, "steady": {"steps": []}}
    states_gain = (
        summary["verdict"] != "INVALID_NO_TARGET_SERVED" and summary["served"]["state"] != "NOT_JUDGED"
    )
    results = {
        "schema": SCHEMA,
        **{part: item[part] for part in ("model", "target", "framework")},
        "run": {
            "id": run_id,
            "finished_at": summary["ended"],
            **{
                name: summary[name]
                for name in ("aklr_sha", "measured_dir", "image", "topology", "gpu_use_pct")
            },
        },
        "verdict": summary["verdict"],
        # a red run is complete: measured again with nothing changed it is red again. One cut short is not
        "complete": summary["verdict"] in ("PASS", "FAIL")
        and all(stage["state"] != "INCOMPLETE" for stage in summary["stages"].values()),
        "reasons": summary["reasons"],
        "steady": pair["steady"] if states_gain and pair["steady"]["steps"] else None,
        "sweep": summary["stages"]["sweep"]["verdict"] if states_gain else None,
        "checks": pair["checks"],
        "contracts": summary["contracts"],
    }
    return sanitize(results, places_of(summary, run_dir))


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
        "error": item.get("error") or "the run left no verdict",
        "report": False,
    }
    if results is None:
        return row
    if results["steady"]:
        off, on = results["steady"]["off"], results["steady"]["on"]
        row.update(
            tok_off=off["tok_per_gpu_s"],
            tok_on=on["tok_per_gpu_s"],
            tok_ratio=ratio(on["tok_per_gpu_s"], off["tok_per_gpu_s"]),
            step_off=off["global_step_time_mean_s"],
            step_on=on["global_step_time_mean_s"],
            step_ratio=ratio(off["global_step_time_mean_s"], on["global_step_time_mean_s"]),
        )
    row.update(
        complete=results["complete"],
        status=STATUS[results["verdict"]],
        sweep=results["sweep"] and results["sweep"]["state"],
        measured_at=results["run"]["finished_at"],
        aklr_sha=results["run"]["aklr_sha"],
        run_id=results["run"]["id"],
        error="; ".join(results["reasons"]) or None,
        report=True,
    )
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
        nothing = tr(lang, "No results yet.", "暂无结果。")
        rows = [f'<tr><td colspan="{len(headers)}" class="muted">{nothing}</td></tr>']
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


def checks_section(checks: dict, lang: str) -> str:
    """Every check of gates/pair_verdict.py that CHECKS names, one row a metric where it has several."""
    rows = []
    for name, *title in CHECKS:
        check = checks.get(name, {"metrics": {}})
        found = {name: check} if "metrics" not in check else check["metrics"]
        for metric, held in found.items():
            status = held.get("status") or ("PASS" if held["pass"] else "FAIL")
            limits = held.get("problems") or held.get("limits", held.get("why"))
            what = tr(lang, *title) if metric == name else label(lang, METRICS, metric)
            rows.append(
                f"<tr><td>{what}</td>{td(escape(status), {'FAIL': 'bad', 'PASS': 'good'}.get(status, ''))}"
                f"<td>{shown(held.get('off'))}</td><td>{shown(held.get('on'))}</td><td>{shown(limits)}</td></tr>"
            )
    headers = (
        tr(lang, "Check", "检查"),
        tr(lang, "Status", "状态"),
        tr(lang, "Off", "关闭"),
        tr(lang, "On", "开启"),
        tr(lang, "Limit or reason", "限值或原因"),
    )
    return f"<h2>{tr(lang, 'Training checks', '训练检查')}</h2>\n{table(headers, rows)}" if rows else ""


def speed_section(steady: dict | None, lang: str) -> str:
    if not steady:
        return ""
    off, on, steps = steady["off"], steady["on"], steady["steps"]
    rows = [
        f"<tr><td>{tr(lang, en, zh)}</td><td>{num(off[name])}</td><td>{num(on[name])}</td>"
        f"<td>{pct(ratio(on[name], off[name]))}</td></tr>"
        for name, en, zh in STEP_PARTS
    ]
    headers = (tr(lang, "Seconds a step", "每步秒数"), tr(lang, "Off", "关闭"), tr(lang, "On", "开启"), "Δ")
    note = tr(
        lang,
        f"Means over {len(steps)} steady steps, {steps[0]} to {steps[-1]}.",
        f"第 {steps[0]} 到 {steps[-1]} 步中 {len(steps)} 个稳态步的均值。",
    )
    title = tr(lang, "Training step", "训练单步")
    return f'<h2>{title}</h2>\n<p class="muted">{note}</p>\n{table(headers, rows)}'


def sweep_section(sweep: dict | None, lang: str) -> str:
    rows = []
    for name, point in sweep["points"].items() if sweep else ():
        cells = (
            escape(name),
            num(point["tok_s"]["off"]),
            num(point["tok_s"]["on"]),
            shown(point["delta_pct"]),
            shown([point["ci_lo_pct"], point["ci_hi_pct"]]),
            shown(point["mde_pct"]),
        )
        state = point["state"]
        color = {"REGRESSION": "bad", "GAIN_CONFIRMED": "good"}.get(state, "")
        rows.append(f"<tr>{''.join(map(td, cells))}{td(label(lang, SWEEP_LABELS, state), color)}</tr>")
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
    rows = []
    for point in checks.get("tail_window", {}).get("curve", ()):
        first, last = point["steps"]
        rows.append(f"<tr>{td(f'{first}–{last}')}{td(shown(point['off']))}{td(shown(point['on']))}</tr>")
    headers = (tr(lang, "Steps", "步"), tr(lang, "Off", "关闭"), tr(lang, "On", "开启"))
    return f"<h2>{tr(lang, 'Mean reward', '平均 reward')}</h2>\n{table(headers, rows)}" if rows else ""


def served_section(contracts: list[dict], lang: str) -> str:
    rows = []
    for contract in contracts:
        cells = (
            f"<code>{escape(contract['contract'])}</code>",
            str(contract["served_points"]),
            str(contract["fallback_points"]),
            "<br>".join(f"<code>{escape(kernel)}</code>" for kernel in contract["kernels"]) or "—",
            shown(contract["reasons"]),
        )
        rows.append(f"<tr>{''.join(map(td, cells))}</tr>")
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
    run = results["run"]
    summary = [f"<strong>{label(lang, STATUS_LABELS, row['status'])}</strong>"]
    for name, gain in (
        (tr(lang, "Throughput, on / off: ", "吞吐，开启 / 关闭："), row["tok_ratio"]),
        (tr(lang, "Step speed, off / on: ", "单步速度，关闭 / 开启："), row["step_ratio"]),
    ):
        if gain is not None:
            figure = f"{times(gain)} ({pct(gain)})"
            summary.append(
                f'{name}<strong class="{delta_class(gain)}" style="font-size:24px">{figure}</strong>'
            )
    notes = "".join(f"<li>{escape(reason)}</li>" for reason in results["reasons"])
    sections = (
        speed_section(results["steady"], lang),
        sweep_section(results["sweep"], lang),
        checks_section(results["checks"], lang),
        reward_section(results["checks"], lang),
        served_section(results["contracts"], lang),
    )
    footer = [
        escape(run["finished_at"][:10]),
        f"AKLR {commit_link(run['aklr_sha'], repo_url)}",
        f"<code>{escape(run['image'])}</code>",
        escape(run["topology"]),
        run_link(lang, run["id"], row.get("run_url")),
    ]
    if run["measured_dir"]:
        by = tr(lang, "kernels as a validation run measured them", "kernel 按一次 validate 的实测值启用")
        footer.insert(2, by)
    if run["gpu_use_pct"] is not None:
        footer.insert(-1, f"{tr(lang, 'mean GPU use', '平均 GPU 利用率')} {shown(run['gpu_use_pct'])}%")
    depth = len(target_path(*(results[part]["id"] for part in ("model", "target", "framework"))).parts)
    return f"""<div class="page" data-page="{lang}" lang="{tr(lang, "en", "zh-CN")}">
{header(lang, group_title(results, lang), "../" * depth + "index.html", TITLE[lang], generated)}
<main>{f'<div class="warn"><ul>{notes}</ul></div>' if notes else ""}
<p class="card">{" · ".join(summary)}</p>
{chr(10).join(filter(None, sections))}
<p class="muted">{" · ".join(filter(None, footer))}</p></main></div>"""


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
    if summary["verdict"] not in STATUS:  # run_daily.py writes RUNNING first
        raise ValueError("the run was ended before its verdict")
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
