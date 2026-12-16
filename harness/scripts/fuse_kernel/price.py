"""Price: each concurrency's step against what the model must move in it, line by line, and what is left to take.

`gaps` prices kernel sites against a catalogue's floors, and a new model's catalogue has none. `price` builds the
floors from the checkpoint and the served routing, for the whole step and for each line of work one would open:

  whole layer  a kernel that runs a layer whole (a monokernel): the main layers' experts, dense weights and KV
  experts      the routed experts' stages: the distinct experts serving reads a step (`fuse_kernel hits` on a
               capture; without one uniform routing's count, which reads far more: marked), their bytes from the
               safetensors headers, the draft model's own experts beside them
  attention    the attention kernels: the KV (and index) bytes a request reads a step, x the requests
  dense        every other heavy kernel (projections, shared experts, router, the LM head): the weights that are
               not experts, read once a step, or their matrix work at the step's rows where that is longer
  collective   the cross-rank kernels: an all-reduce sends 2 (tp - 1) / tp of a row's activations over the links a
               rank has to its peers, plus a fixed hand-off (fitted to the traces' all-reduces at their several
               payloads); the other collectives of a decode step together move the logits a vocabulary-parallel head
               leaves on the other ranks
  light        the rest (norms, routing, casts, quantizers no heavy kernel follows): a launch each where it must stay
               one, nothing where it can ride in a heavy kernel (the ceiling); realistically fusion takes the launches
               it removes, 1.6 us each (segments' worth column), and their work stays

A quantizer right before a heavy kernel goes with that kernel's line: folding it into the kernel is that line's
work. A catalogue's `"lines"` table, `{line: pattern on the family name}`, puts a family in a line by hand (a
quantizer the name does not tell), or in a part of one, `<line>/<part>` (`dense/gemm`): a part is priced as its line
is, the line's floor spread over the line's and its parts' time, and gets a row of its own, so that what one team
takes (one GEMM kind and its quantizer) does not read as the whole line's room.

A line's time is its kernels' time with no other kernel running (`chains`' alone time): a kernel beside a longer one
on another stream returns nothing when it gets faster. Its own time is listed beside. A line's room is its alone time
less the floor spread over its kernels by their time, alone x (1 - floor / time), as a share of the served step; the
step cannot drop under the host's time a step (the
step's CPU span: on ROCm the graph launch alone grows with the graph's kernels), however much the lines return.

Where the step forks onto a side stream and joins back (`chains`' forks: a MoE's shared expert beside its routed
experts, up to the add that joins them), alone time undercounts: the step waits on both streams together. The fork to
its join is a row of its own, `fork-join <line>` after the line most of its kernel time is in, priced as one kernel
doing it all: its time is its wall time (the fork's first kernel to the join's consumer), its floor the sum of its
kernels' shares of the floors of the lines priced by bytes (bytes add up, whichever stream reads them; a light
kernel's work rides in the one launch, beside the bytes), at least a launch and a waited load at the realistic and
sprint floors, and its room the wall less that floor. Its kernels' alone time leaves their lines' rows, their time
stays there (how much of it is in a fork is noted), so a line's floor is still spread over all of its kernels.

The step's floor is all its bytes at CEILING, a realistic one at EFFICIENCY of it and a sprint one at SPRINT, plus the
collectives at their floor (inside a whole-layer kernel, two all-reduces a layer). All three are printed: the room to
the realistic floor is what a line can expect, to the sprint floor what a kernel worked to the end takes, to the
ceiling the upper bound.

The host is priced too, from the trace's runtime calls: its time a step, the graph launch's share of it, the graph's
nodes and the host's cost of a node (on ROCm the launch grows with the nodes), the eager launches. A fusion removes
nodes as well as kernels (its riders: each line's column), so the step's bound never falls under the host's time less
what every line's riders cost it; a level whose realistic GPU floor is under the host's time is marked: the rest of
it comes only with fewer nodes. The GPU's time with no kernel running (pace's idle share: the hand-offs between
kernels, joins) is in no line, and the lines' floors leave it as it is; a fusion takes the hand-off of each launch it
removes, so the bound with the riders' share of it gone is printed beside, and with all of it gone (a whole-layer
kernel's reach).

The lines price decode steps, and a served pass also runs steps that carry a prefill (vLLM's mixed steps, SGLang's
prefill batches), where a decode step's rows are not served. Given the pass (`--served`), a level reads the share of
its wall the decode steps take (`decode_share`: the pass's output tokens a second over the tokens a decode step of
every request makes, times that step) and gives each bound three ways: the decode step's gain, the other steps' (not
priced: 0), and the wall's, the decode step's weighted by its share. MiniMax-M3.1 on vLLM, 8K in and 1K out: decode
steps took 0.92 of the wall at 1 request, 0.66 at 16 and 0.55 at 48, and a decode-step gain at 48 is half of it at
the wall.

A campaign is seldom alone on a model: a family another open change or team has taken (`--claimed`, {pattern on the
family name: who has it}) keeps its room in its line's row, is listed apart with its room by level, and the lines to
open are judged on the room left without it.
"""

from __future__ import annotations

import json
import re
import statistics
import struct
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import chains, gaps, segments

CEILING = gaps.HBM_READ  # the most a card reads from HBM (how it was measured: gaps)
# What a served weight stream reaches of CEILING at decode rows: a 384-expert MXFP4 MoE served at 96 and 288 rows
# read at 79% and 63% of it, a tuned expert stream at 8 requests about 90%; small-M GEMMs 70-80%
EFFICIENCY = 0.8
# What a tuned stream reaches of CEILING: a MoE's expert stages at 8 requests, hand-tuned, read at about 90% of it.
# The sprint floor: what a line can take with a kernel worked to the end (the realistic floor is what to expect)
SPRINT = 0.9
# A rank's write rate to one peer: one xGMI link a direction (MI355X: 7 links, one to each peer). Measured at two
# ranks: a 37 MB all-gather of logits at 52 GB/s, aiter's allgather_lastdim at 61; a one-shot all-reduce of 2.95 MB in
# 56.6 us. Eight ranks writing at once share gaps.REMOTE_WRITE.
LINK = 64e9
# What an attention's KV reads reach: gathers of 584 B rows, a top-k of a request's tokens and a window, every row. A
# served sparse MLA replayed cold on its captured calls (`fuse_kernel replay --gather`) read its gathered rows at
# 1.0 TB/s at 96 rows and 1.45 at 286 (16-23% of the ceiling), 20x over the bytes its distinct rows hold: a request's
# verify rows read the same rows 3-10x, and splitting along the tokens did not help (1 to 8 splits: the policy's
# best). 50% is a kernel that reads a request's rows once for all its verify rows, at today's rates on fewer bytes
GATHER_EFFICIENCY = 0.5
CONTEXT = 8192  # tokens a request attends to: the daily e2e's 8K in
# What a launch a heavy line keeps costs at least, whatever its bytes: the graph node and one load it waits for from
# HBM. MiniMax-M3.1-Flash's decode indexer at 1 request on MI355X (TP4, 8 rows, 72 blocks of 9 KB): vLLM's scorer
# took 4.4 us a call and its top-16 of the scores 3.9 (8.2 a layer in a graph, back to back), both priced by their
# bytes at nearly all of their time; one launch doing both, right to the bit, ran 13.5 us, and its floor is a launch,
# the block table's and the pages' loads one after the other, and the ranking: about 3.5 us
LATENCY_US = chains.LAUNCH_US + 1.0

# what a step does not read whole: encoders, embedding tables (a row each), the vision side's projector
_SKIP = re.compile(
    r"(^|\.)(vision|visual|vit|aligner|mm_projector|multi_modal_projector|audio)[._]|embed", re.I
)
_DRAFT = re.compile(r"(^|\.)(mtp|nextn|draft|eagle|dspark)(\.|_|\d)", re.I)
_LAYER = re.compile(r"layers?\.(\d+)\.")
_EXPERT = re.compile(r"\.experts\.(\d+)\.")
_FUSED_EXPERTS = re.compile(r"\.experts\.[A-Za-z_]")  # one tensor for all experts, the experts its first axis
_DOWN = re.compile(r"(\.|_)(w2|down)", re.I)  # an expert's second stage: what its first one feeds
_HEAD = re.compile(r"^(language_model\.)?(model\.)?(lm_head|head|output)\.")
_SCALE = re.compile(r"scale|zero|absmax|_inv$", re.I)  # scales: bytes read, no matrix work
_REDUCE = re.compile(r"reduce", re.I)
_QUANT = re.compile(r"quant", re.I)
# a MoE's routing and sorting read no expert's weights, however long they run (a top-k over 384 experts at 288 rows
# takes 11 us, long enough to be called heavy)
_ROUTING = re.compile(r"topk|gating|sort|rout(?:e|er|ing)", re.I)
_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I32": 4, "I64": 8, "U32": 4, "I16": 2, "U16": 2}
LINES = ("whole layer", "experts", "attention", "dense", "collective", "light")
FORK = "fork-join"  # a fork's row: "fork-join <line>" (see the module's doc)
PARTED = (
    "whole layer",
    "experts",
    "attention",
    "dense",
)  # lines priced by bytes: a part takes its share of them


def _text_config(config: dict) -> dict:
    """The language model's part of a config (multimodal checkpoints nest it)."""
    for key in ("text_config", "language_config", "llm_config"):
        if isinstance(config.get(key), dict) and "hidden_size" in config[key]:
            return config[key]
    return config


def _headers(model: Path):
    """(name, dtype, shape, bytes, draft) of every tensor in the checkpoint's safetensors files, headers only, and in
    a draft shipped beside it: a subdirectory with its own config.json and safetensors (DSpark's ``dspark/``), whose
    tensors are the draft's whatever their names."""
    drafts = [d for d in sorted(model.iterdir()) if d.is_dir() and (d / "config.json").is_file()]
    for path, draft in [
        *((p, False) for p in sorted(model.glob("*.safetensors"))),
        *((p, True) for d in drafts for p in sorted(d.glob("*.safetensors"))),
    ]:
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        for name, entry in header.items():
            if name != "__metadata__":
                start, end = entry["data_offsets"]
                yield name, entry["dtype"], entry["shape"], end - start, draft


@dataclass
class Experts:
    count: int = 0  # experts a layer
    top_k: int = 0
    layers: int = 0
    first_mb: float = 0.0  # an expert's first stage (gate and up), a layer, all ranks
    second_mb: float = 0.0  # its down projection
    params: float = 0.0  # weights an expert, a layer

    @property
    def mb(self) -> float:
        return self.first_mb + self.second_mb


@dataclass
class Weights:
    """What a step reads, from the checkpoint, before the split over the ranks."""

    hidden: int
    vocab: int
    layers: int  # the main model's
    experts: Experts
    draft_experts: Experts
    dense_mb: float  # the main layers' weights that are not experts
    draft_dense_mb: float
    head_mb: float
    dense_gflop: float  # 2 x weights a row, priced at each tensor's own dtype rate (GFLOP a row x 1/rate)
    dense_flop_s: float  # seconds a row of matrix work at the tensors' rates
    skipped_mb: float
    fp4: bool
    kv_kb_token_layer: float | None  # an estimate of the KV a token a layer from the config (None: none fits)
    kv_why: str
    notes: list = field(default_factory=list)


def _top_k(config: dict, draft: bool) -> int:
    keys = [k for k in config if k.endswith("experts_per_tok") or k in ("moe_topk", "top_k")]
    plain = [k for k in keys if k in ("num_experts_per_tok", "moe_topk", "top_k")]
    other = [k for k in keys if k not in plain]
    pick = (other or plain) if draft else (plain or other)
    return int(config[pick[0]]) if pick else 0


def weights(model: Path) -> Weights:
    """What a step reads, from `model`: a checkpoint's directory, or a hub cache's (its snapshot)."""
    if not (model / "config.json").is_file() and (model / "snapshots").is_dir():
        model = next(p for p in sorted((model / "snapshots").iterdir()) if (p / "config.json").is_file())
    config = json.loads((model / "config.json").read_text())
    text = _text_config(config)
    layers = int(text["num_hidden_layers"])
    fp4 = "fp4" in json.dumps(config.get("quantization_config", text.get("quantization_config", {}))).lower()
    per = {"main": defaultdict(float), "draft": defaultdict(float)}
    ids = {"main": set(), "draft": set()}
    moe_layers = {"main": set(), "draft": set()}
    params = {"main": 0.0, "draft": 0.0}
    dense = {"main": 0.0, "draft": 0.0}
    head = skipped = 0.0
    flop_s = gflop = 0.0
    for name, dtype, shape, size, beside in _headers(model):
        if _SKIP.search(name):
            skipped += size
            continue
        layer = _LAYER.search(name)
        part = "draft" if beside or _DRAFT.search(name) or (layer and int(layer[1]) >= layers) else "main"
        weight = not _SCALE.search(name)
        count = size * (2 if fp4 and dtype in ("I8", "U8") else 1) / _BYTES.get(dtype, 1) if weight else 0.0
        expert = _EXPERT.search(name)
        if expert or (_FUSED_EXPERTS.search(name) and len(shape) >= 3):
            stage = "second" if _DOWN.search(name) else "first"
            per[part][stage] += size
            params[part] += count
            if expert:
                ids[part].add(int(expert[1]))
            else:
                ids[part].update(range(shape[0]))
            if layer:
                moe_layers[part].add(int(layer[1]))
            continue
        if part == "main" and _HEAD.search(name):
            head += size
        else:
            dense[part] += size
        if weight and len(shape) >= 2:
            rate = gaps.RATES["bf16"] if dtype in ("BF16", "F16", "F32") else gaps.RATES["fp8"]
            gflop += 2 * count / 1e9
            flop_s += 2 * count / rate

    def experts_of(part: str) -> Experts:
        n, deep = len(ids[part]), max(len(moe_layers[part]), 1)
        if not n:
            return Experts()
        return Experts(
            count=n,
            top_k=_top_k(text, part == "draft"),
            layers=deep,
            first_mb=per[part]["first"] / n / deep / 1e6,
            second_mb=per[part]["second"] / n / deep / 1e6,
            params=params[part] / n / deep,
        )

    kv, why = _kv_estimate(text)
    return Weights(
        hidden=int(text["hidden_size"]),
        vocab=int(text.get("vocab_size") or config.get("vocab_size") or 0),
        layers=layers,
        experts=experts_of("main"),
        draft_experts=experts_of("draft"),
        dense_mb=dense["main"] / 1e6,
        draft_dense_mb=dense["draft"] / 1e6,
        head_mb=head / 1e6,
        dense_gflop=gflop,
        dense_flop_s=flop_s,
        skipped_mb=skipped / 1e6,
        fp4=fp4,
        kv_kb_token_layer=kv,
        kv_why=why,
    )


def _kv_estimate(text: dict) -> tuple[float | None, str]:
    """KB a token a layer of a plain cache in bf16, from the config: an estimate, marked; a sparse or compressed
    attention (an index, a top-k of tokens, compressed layers) reads less, and only its source says how much."""
    sparse = [k for k in text if re.search(r"index|compress|sliding|topk_blocks|sparse", k)]
    if "kv_lora_rank" in text:
        kb = 2 * (text["kv_lora_rank"] + text.get("qk_rope_head_dim", 0)) / 1e3
        why = "MLA latent + rope in bf16"
    elif "num_key_value_heads" in text:
        dim = text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"]
        kb = 2 * 2 * text["num_key_value_heads"] * dim / 1e3
        why = "K and V of the KV heads in bf16"
    else:
        return None, "no KV shape in the config"
    if sparse:
        why += f"; the config has {', '.join(sparse[:4])}: a sparse or compressed attention reads less, give --attention-mb"
    return kb, why


@dataclass
class Line:
    name: str
    kernel_us: float = 0.0  # a step, the tracer's cost taken off
    alone_us: float = 0.0
    launches: float = 0.0
    floor_us: float = 0.0  # to the ceiling
    real_us: float = 0.0  # to the realistic floor
    gb: float = 0.0  # bytes a step a rank it must move
    why: str = ""
    removable: float = 0.0  # light launches a fusion removes a step
    parent: str = ""  # a part's line (`<line>/<part>` in the catalogue's lines table)
    sprint_us: float = 0.0  # to the sprint floor (SPRINT of the ceiling)
    fused_away: float = 0.0  # its kernels a step that ride in a neighbour once fused: graph nodes fewer
    forked_us: float = (
        0.0  # its kernels' time a step between a fork and its join: their alone time is the fork's
    )
    idle_us: float = 0.0  # a fork's row: the GPU's time a step in it with none of its kernels running

    families: dict = field(default_factory=dict)  # family: alone us a step
    family_launches: dict = field(default_factory=dict)  # family: launches a step

    def room(self, which: str | bool = "ceiling") -> float:
        """us a step the line can return: its alone time less the floor spread over its kernels by their time. The
        floor `which`: "ceiling", "sprint" or "real" (True reads as "real")."""
        if not self.kernel_us:
            return 0.0
        which = "real" if which is True else "ceiling" if which is False else which
        floor = {"ceiling": self.floor_us, "sprint": self.sprint_us, "real": self.real_us}[which]
        return self.alone_us * max(0.0, 1.0 - floor / self.kernel_us)


def family_room(line: Line, name: str, alone_us: float) -> float:
    """us a step a family of `line` can return at the realistic floor: its alone time less the line's floor spread
    over the line's time, and at most its alone time less a launch and a waited load each of its launches keeps (a
    heavy line's: the light line's riders are its own floor's)."""
    keep = 1.0 - min(line.real_us / line.kernel_us, 1.0) if line.kernel_us else 0.0
    room = alone_us * keep
    if line.name not in ("light", "collective"):
        room = min(room, alone_us - line.family_launches.get(name, 0.0) * LATENCY_US)
    return max(room, 0.0)


@dataclass
class Level:
    concurrency: int
    rows: int
    step_ms: float  # served
    trace_ms: float  # the trace's step, the tracer's cost taken off
    host_ms: float | None
    lines: list
    gb: float  # the step's bytes a rank
    floor_ms: float  # at the ceiling
    real_ms: float  # at EFFICIENCY, collectives at their floor
    collective_fit: tuple | None = None
    notes: list = field(default_factory=list)
    sprint_ms: float = 0.0  # at SPRINT
    host: dict = field(
        default_factory=dict
    )  # graph_ms, nodes, eager, us_node: the host's work a step (price_host); idle: the GPU's share with no kernel
    decode_share: float | None = (
        None  # the served pass's wall in decode steps (decode_share); None: not given
    )
    decode_why: str = ""

    def gains(self, which: str | bool = "real") -> tuple[float, float, float]:
        """(the decode step's, the steps that carry a prefill, the wall's) throughput gain with every line at its
        `which` floor: the lines price decode steps only, so the other steps gain nothing here, and the wall gains the
        decode step's saving over its share of it (all of it where no share is given)."""
        bound = self.bound_ms(which)
        saved = 1.0 - bound / self.step_ms
        share = 1.0 if self.decode_share is None else self.decode_share
        return self.step_ms / bound - 1.0, 0.0, 1.0 / (1.0 - share * saved) - 1.0

    def idle_taken_ms(self, every: bool = False) -> float:
        """The GPU's time a step with no kernel running (the hand-offs between kernels, joins) that fusing every
        line's riders takes with it, a hand-off a launch removed; `every`: all of it."""
        # a fork's wall holds its own idle time (its join's wait): its room has it already
        idle = max(self.host.get("idle", 0.0) * self.step_ms - sum(l.idle_us for l in self.lines) / 1e3, 0.0)
        launches = sum(l.launches for l in self.lines)
        if every or not launches:
            return idle if every else 0.0
        return idle * min(sum(l.fused_away for l in self.lines) / launches, 1.0)

    def bound_idle_ms(self, which: str | bool = "real", every: bool = False) -> float:
        """bound_ms with the GPU's idle time fusion takes taken too (idle_taken_ms)."""
        left = self.step_ms - sum(l.room(which) for l in self.lines) / 1e3 - self.idle_taken_ms(every)
        return max(left, self.host_floor_ms())

    def host_floor_ms(self, fused: bool = True) -> float:
        """The host's time a step, less what every line's riders cost it once fused (a graph node fewer each)."""
        if not self.host_ms:
            return 0.0
        nodes = sum(l.fused_away for l in self.lines) if fused else 0.0
        return max(self.host_ms - nodes * self.host.get("us_node", 0.0) / 1e3, 0.0)

    def bound_ms(self, which: str | bool = "ceiling") -> float:
        """The step with every line at its floor, never under the host's time a step once the lines are fused."""
        left = self.step_ms - sum(l.room(which) for l in self.lines) / 1e3
        return max(left, self.host_floor_ms())


def _patterns(book: dict):
    """(whole layer, experts, attention) patterns on family names: the catalogue's segments table, else the guesses."""
    table = book.get("segments") or {}
    named = dict(segments.LABELS)
    moe = next((re.compile(p) for k, p in table.items() if re.search(r"moe|expert", k, re.I)), named["moe"])
    attention = next(
        (re.compile(p) for k, p in table.items() if re.search(r"attn|attention", k, re.I)), named["attention"]
    )
    return named["whole layer"], moe, attention


def decode_share(output_tps: float, concurrency: int, step_ms: float, acceptance: float = 1.0) -> float:
    """The share of a served pass's wall its decode steps take: the decode steps its output tokens a second make, each
    of every request's acceptance length, times a step. An estimate: a step that carries a prefill makes its decode
    requests' tokens too, counted here as a decode step's, and a wave's last steps run fewer requests."""
    return min(output_tps * step_ms / 1e3 / (concurrency * max(acceptance, 1.0)), 1.0)


_ACCEPT = (re.compile(r"Mean acceptance length: ([0-9.]+)"), re.compile(r"accept len: ([0-9.]+)"))


def served_share(
    result: Path, concurrency: int, step_ms: float, log: Path | None = None
) -> tuple[float, str]:
    """(decode_share, how) of a pass's client result (infx.bench_serving's JSON: output_throughput) at `concurrency`,
    the acceptance length from the result, else the server log's last vLLM metrics line or SGLang's decode lines'
    mean, else 1."""
    r = json.loads(result.read_text())
    accept = r.get("spec_decode_acceptance_length") or r.get("acceptance_length")
    if not accept and log and log.is_file():
        text = log.read_text(errors="replace")
        found = _ACCEPT[0].findall(text)
        sglang = [float(a) for a in _ACCEPT[1].findall(text)]
        accept = float(found[-1]) if found else sum(sglang) / len(sglang) if sglang else None
    accept = float(accept or 1.0)
    tps = float(r["output_throughput"])
    share = decode_share(tps, concurrency, step_ms, accept)
    return share, f"{tps:.0f} tok/s x {step_ms:.2f} ms / ({concurrency} x {accept:.2f})"


def classify(survey: chains.Survey, book: dict) -> dict[str, Line]:
    """A step's kernels by line, from a survey of its steps (`book` the catalogue, {} for none)."""
    known = chains.catalogue(book.get("kernels", {}))
    by_hand = [(re.compile(p), line) for line, p in (book.get("lines") or {}).items()]
    whole, moe, attention = _patterns(book)
    over = survey.tracer_us
    lines = {name: Line(name) for name in LINES}
    for _, name in by_hand:
        parent = name.split("/")[0]
        if name in lines:
            continue
        if "/" not in name or parent not in PARTED:
            raise ValueError(
                f'catalogue lines: "{name}" is neither a line ({", ".join(LINES)}) nor a part of one of '
                f'{", ".join(PARTED)} ("<line>/<part>")'
            )
        lines[name] = Line(name, parent=parent)

    def heavy_line(name: str) -> str:
        if whole.search(name):
            return "whole layer"
        if moe.search(name):
            return "light" if _ROUTING.search(name) else "experts"
        if attention.search(name):
            return "attention"
        return "dense"

    for chain in survey.chains:
        kinds = [chains.kind(n, light, known) for n, light in zip(chain.names, chain.light)]
        starts = set(chains.partition(chain, known))  # a kernel that starts no launch rides in one once fused
        for i, name in enumerate(chain.names):
            line = next((l for p, l in by_hand if p.search(name)), None)
            if line is None:
                if kinds[i] == chains.HEAVY:
                    line = heavy_line(name)
                elif _QUANT.search(name) and i + 1 < len(kinds) and kinds[i + 1] == chains.HEAVY:
                    line = heavy_line(chain.names[i + 1])
                else:
                    line = "light"
            t = max(chain.traced_us[i] - over, 0.0)
            alone = min(chain.alone_us[i], t) if chain.alone_us else t
            out = chain.forked[i] if chain.forked else 0.0  # priced in a fork's row
            lines[line].kernel_us += chain.per_step * t
            lines[line].alone_us += chain.per_step * alone * (1.0 - out)
            lines[line].forked_us += chain.per_step * t * out
            lines[line].launches += chain.per_step
            lines[line].fused_away += 0.0 if i in starts else chain.per_step
            lines[line].families[name] = lines[line].families.get(name, 0.0) + chain.per_step * alone * (
                1 - out
            )
            lines[line].family_launches[name] = lines[line].family_launches.get(name, 0.0) + chain.per_step
    for c in survey.collectives:
        t = max(c.traced_us[0] - over, 0.0)
        line = lines["collective"]
        line.kernel_us += c.per_step * t
        line.alone_us += c.per_step * min(c.alone_us[0], t)
        line.launches += c.per_step
        line.families[c.names[1]] = line.families.get(c.names[1], 0.0) + c.per_step * min(c.alone_us[0], t)
    lines["light"].removable = lines["light"].fused_away
    return lines


def fork(lines: dict[str, Line], fk: chains.Fork, over: float) -> Line:
    """`fk`'s row in `lines` (made or added to): its wall time a step, the tracer's cost of the kernels it waits on
    taken off, and as its floor each kernel's share of its line's floors, by its time, where the line is priced by
    bytes (PARTED); at least a launch and a waited load at the realistic and sprint floors. Call it once every line
    has its floors."""
    homes = []
    for name, traced in zip(fk.names, fk.traced_us):
        held = [l for l in lines.values() if not l.name.startswith(FORK) and l.family_launches.get(name)]
        homes.append(
            (name, max(held, key=lambda l: l.family_launches[name], default=None), max(traced - over, 0.0))
        )
    by_line = defaultdict(float)
    for _, home, t in homes:
        by_line[(home.parent or home.name) if home else "light"] += t
    key = f"{FORK} {max(by_line, key=by_line.get)}"
    row = lines.setdefault(key, Line(key))
    wall = max(fk.wall_us - over * fk.waits_on, 0.0)
    if not row.why:
        main = ", ".join(n for n, side in zip(fk.names, fk.side) if not side)
        beside = ", ".join(n for n, side in zip(fk.names, fk.side) if side)
        row.why = (
            f"fork to join, {fk.per_step:.0f} a step of {wall:.1f} us ({fk.idle_us:.1f} of it with none of its kernels "
            f"running): {main} beside {beside}"
        )
    else:
        row.why = row.why.removesuffix("; and more forks") + "; and more forks"
    row.kernel_us += fk.per_step * wall
    row.alone_us += fk.per_step * wall
    row.idle_us += fk.per_step * fk.idle_us
    floor = real = sprint = 0.0
    for name, home, t in homes:
        row.families[name] = row.families.get(name, 0.0) + fk.per_step * t
        if home is None or not home.kernel_us or (home.parent or home.name) not in PARTED:
            continue
        part = fk.per_step * t / home.kernel_us
        floor, real, sprint = (
            floor + home.floor_us * part,
            real + home.real_us * part,
            sprint + home.sprint_us * part,
        )
        row.gb += home.gb * part
    row.floor_us += floor
    row.real_us += max(real, fk.per_step * LATENCY_US)
    row.sprint_us += max(sprint, fk.per_step * LATENCY_US)
    return row


def host_work(calls: dict, survey: chains.Survey) -> dict:
    """The host's work a step from its runtime calls (pace.host_calls): the graph launch's milliseconds, the graph's
    nodes (the step's kernels less those launched one by one, eagerly), the eager launches, and the host's cost of a
    node (on ROCm the graph launch grows with its nodes, about 5 us each)."""
    from . import pace

    graph_ms = pace._launch_ms(calls)
    eager = sum(n for name, (n, _) in calls.items() if "Launch" in name and name not in pace.GRAPH_LAUNCH)
    nodes = max(survey.kernels_per_step - eager, 0.0)
    return {
        "graph_ms": graph_ms,
        "nodes": nodes,
        "eager": eager,
        "us_node": graph_ms * 1e3 / nodes if graph_ms and nodes else 0.0,
    }


def _ordered(lines: dict[str, Line]) -> list[Line]:
    """The lines in LINES' order, each line's parts after it, the forks' rows last."""
    out = []
    for name in LINES:
        out += [lines[name], *sorted((l for l in lines.values() if l.parent == name), key=lambda l: l.name)]
    return out + sorted((l for l in lines.values() if l.name.startswith(FORK)), key=lambda l: l.name)


def all_reduces(survey: chains.Survey) -> list[tuple[str, float, float]]:
    """(family, calls a step, own us a call) of the step's all-reduces (survey's fastest tenth: no waits)."""
    return [
        (c.names[1], c.per_step, c.traced_us[0]) for c in survey.collectives if _REDUCE.search(c.names[1])
    ]


def fit_collectives(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    """(fixed us, GB/s) of an all-reduce from (payload bytes a rank, us) at two payloads or more: a least-squares line."""
    sizes = {round(b) for b, _ in points}
    if len(sizes) < 2:
        return None
    mx = statistics.fmean(b for b, _ in points)
    my = statistics.fmean(t for _, t in points)
    sxx = sum((b - mx) ** 2 for b, _ in points)
    slope = sum((b - mx) * (t - my) for b, t in points) / sxx
    if slope <= 0:
        return None
    return max(my - slope * mx, 0.0), 1e-3 / slope


def _hit(experts: Experts, given: dict | None, rows: int) -> tuple[float, str]:
    if not experts.count:
        return 0.0, ""
    if given:
        measured = sorted(int(r) for r in given)
        if rows in measured:
            return gaps._hit_at(given, rows, experts.count, experts.top_k), "served"
        if measured[0] < rows < measured[-1]:
            below, above = max(r for r in measured if r < rows), min(r for r in measured if r > rows)
            return (
                gaps._hit_at(given, rows, experts.count, experts.top_k),
                f"interpolated between {below} and {above} rows measured: a lower bound, capture these rows",
            )
        return (
            gaps._hit_at(given, rows, experts.count, experts.top_k),
            f"carried from {measured[0]}-{measured[-1]} rows by uniform routing's ratio: an estimate, capture these rows",
        )
    return gaps._uniform_hit(
        experts.count, experts.top_k, rows
    ), "uniform (no capture: reads more than serving)"


def hits_of(text: str, counts: tuple[int, ...] | None) -> dict[int, dict]:
    """{experts a layer: {rows: experts read}} from `fuse_kernel hits` output, or from a JSON object of that shape;
    a scenario goes to the expert count its name carries (n_experts384, n_experts=128). `counts` the expert counts
    wanted; None keeps every scenario (one with no count in its name under None, the rows of those merged)."""
    text = text.strip()
    if text.startswith("{"):  # `routes --hits`: its measured widths (a missing one is no count)
        from .routes import measured

        return {int(k): {str(r): n for r, n in measured(v).items()} for k, v in json.loads(text).items()}
    out, scenario = {}, ""
    for line in text.splitlines():
        if not line.startswith(" "):
            scenario = line
        elif '"experts_hit":' in line:
            found = re.search(r"n_experts\D{0,2}(\d+)", scenario)
            n = int(found[1]) if found else None
            if counts is None:
                out.setdefault(n, {}).update(json.loads(line.split(":", 1)[1]))
            elif n in counts:
                out[n] = json.loads(line.split(":", 1)[1])
    return out


def price(
    survey: chains.Survey,
    book: dict,
    w: Weights,
    tp: int,
    concurrency: int,
    rows: int,
    step_ms: float | None,
    host_ms: float | None,
    hit: dict[int, dict],
    attention_mb: float | None,
    context: int = CONTEXT,
    fixed_us: float | None = None,
    ceiling: float = CEILING,
    efficiency: float = EFFICIENCY,
    gather: float = GATHER_EFFICIENCY,
    host: dict | None = None,
    sprint: float = SPRINT,
) -> Level:
    """One concurrency's step, line by line; `fixed_us` an all-reduce's hand-off (fit_collectives), else gaps'."""
    lines = classify(survey, book)
    notes = [survey.stall_note()] if survey.stalled else []
    trace_ms = survey.step_us / 1e3
    step = step_ms or trace_ms
    if not step_ms:
        notes.append("no served step: shares are of the trace's step")
    # a draft proposes the tokens the verify checks: a request's verify rows less the one it extends
    draft_rows = rows - concurrency if rows > concurrency else rows
    main, how = _hit(w.experts, hit.get(w.experts.count), rows)
    draft, draft_how = _hit(w.draft_experts, hit.get(w.draft_experts.count), draft_rows)
    if w.experts.count:
        notes.append(f"experts read a layer: {main:.0f} of {w.experts.count} ({how})")
    if w.draft_experts.count:
        notes.append(
            f"draft experts read a layer: {draft:.0f} of {w.draft_experts.count} at {draft_rows} rows ({draft_how})"
        )
    experts_mb = (
        main * w.experts.mb * w.experts.layers + draft * w.draft_experts.mb * w.draft_experts.layers
    ) / tp
    rate = gaps.RATES["fp4" if w.fp4 else "fp8"]
    experts_s = (
        2
        * (
            rows * w.experts.top_k * w.experts.params * w.experts.layers
            + draft_rows * w.draft_experts.top_k * w.draft_experts.params * w.draft_experts.layers
        )
        / tp
        / rate
    )
    main_dense_mb = w.dense_mb / tp
    rest_dense_mb = (w.draft_dense_mb + w.head_mb) / tp
    dense_s = rows * w.dense_flop_s / tp
    if attention_mb is not None:
        kv_mb = concurrency * attention_mb
        kv_why = f"{attention_mb:.0f} MB a request (given)"
    elif w.kv_kb_token_layer is not None:
        kv_mb = concurrency * context * w.layers * w.kv_kb_token_layer / 1e3
        kv_why = f"{w.kv_kb_token_layer:.2f} KB a token a layer x {context} tokens (est: {w.kv_why})"
    else:
        kv_mb, kv_why = 0.0, w.kv_why
    notes.append(f"attention reads {kv_mb / 1e3:.2f} GB a step: {kv_why}")

    def floor(mb: float, seconds: float = 0.0, eff: float = 1.0) -> float:
        return max(mb * 1e6 / (ceiling * eff), seconds) * 1e6

    whole = lines["whole layer"]
    if whole.kernel_us >= 0.2 * step * 1e3:
        # a monokernel runs the main layers: their bytes are its floor, and the rest's what the other lines read
        main_expert_mb = main * w.experts.mb * w.experts.layers / tp
        mono_mb = main_expert_mb + main_dense_mb + kv_mb
        whole.gb, whole.why = mono_mb / 1e3, "the main layers' experts, dense weights and KV"
        lines["experts"].gb = (experts_mb - main_expert_mb) / 1e3
        lines["experts"].why = "the draft's experts (the main layers' run in the whole-layer kernel)"
        lines["dense"].gb, lines["dense"].why = (
            rest_dense_mb / 1e3,
            "the draft's dense weights and the LM head",
        )
        lines["attention"].why = "in the whole-layer kernel"
    else:
        lines["experts"].gb, lines["experts"].why = experts_mb / 1e3, "the experts serving reads"
        lines["dense"].gb = (main_dense_mb + rest_dense_mb) / 1e3
        lines["dense"].why = "the weights that are not experts, the head and the draft's"
        lines["attention"].gb, lines["attention"].why = kv_mb / 1e3, "KV a request x the requests"
    share = {"experts": experts_s, "dense": dense_s}
    for name in ("whole layer", "experts", "attention", "dense"):
        line = lines[name]
        seconds = share.get(name, 0.0) if line.gb else 0.0
        line.floor_us = floor(line.gb * 1e3, seconds) if line.gb else 0.0
        eff = gather if name == "attention" else efficiency
        line.real_us = floor(line.gb * 1e3, seconds, eff) if line.gb else 0.0
        line.sprint_us = floor(line.gb * 1e3, seconds, eff * sprint / efficiency) if line.gb else 0.0
        # a kernel that keeps its launch spends at least the launch and a load it waits for, whatever its bytes
        line.real_us = max(line.real_us, line.launches * LATENCY_US)
        line.sprint_us = max(line.sprint_us, line.launches * LATENCY_US)
    if lines["attention"].gb:
        lines["attention"].why += (
            f" (realistic at {100 * gather:.0f}% of the ceiling: a kernel that reads a request's rows once for its "
            "verify rows; replay --gather measures today's)"
        )
    # collectives: an all-reduce's payload over the links, plus the hand-off; others at their own time
    payload = 2 * (tp - 1) / tp * rows * w.hidden * 2
    link = min(LINK * (tp - 1), gaps.REMOTE_WRITE) if tp > 1 else LINK
    hand = gaps.SYNC_US if fixed_us is None else fixed_us
    per_reduce = hand + payload / link * 1e6
    coll = lines["collective"]
    reduces = all_reduces(survey)
    others_us = coll.kernel_us - sum(n * max(us - survey.tracer_us, 0.0) for _, n, us in reduces)
    # the step's other collectives together: the logits of the vocabulary the other ranks hold, bf16
    logits = rows * w.vocab * (tp - 1) / tp * 2
    gather_us = hand + logits / link * 1e6 if others_us > 0 else 0.0
    coll.floor_us = coll.real_us = coll.sprint_us = sum(n for _, n, _ in reduces) * per_reduce + min(
        gather_us, others_us
    )
    hidden_reduces = 0.0
    if whole.gb and tp > 1:
        hidden_reduces = 2 * w.layers * per_reduce  # two a layer, inside the whole-layer kernel
        whole.floor_us += hidden_reduces
        whole.real_us += hidden_reduces
        whole.sprint_us += hidden_reduces
    coll.why = (
        f"{per_reduce:.1f} us an all-reduce ({hand:.1f} hand-off + {payload / 1e6:.2f} MB at {link / 1e9:.0f} GB/s)"
        + (f"; the logits' gather {gather_us:.0f} us ({logits / 1e6:.1f} MB)" if gather_us else "")
    )
    light = lines["light"]
    light.floor_us = (light.launches - light.removable) * chains.LAUNCH_US
    light.real_us = light.sprint_us = max(
        light.kernel_us - light.removable * chains.LAUNCH_US, light.floor_us
    )
    light.why = (
        f"{light.launches:.0f} launches, {light.removable:.0f} of them ride in a neighbour once fused: "
        "the ceiling takes their work too, the realistic floor their launches"
    )
    for parent in PARTED:  # a line's floor over the line and its parts, by their time
        group = [lines[parent], *(l for l in lines.values() if l.parent == parent)]
        total = sum(l.kernel_us for l in group)
        if len(group) == 1 or not total:
            continue
        top = lines[parent]
        floor_us, real_us, sprint_us, line_gb = top.floor_us, top.real_us, top.sprint_us, top.gb
        for l in group:
            part = l.kernel_us / total
            l.floor_us, l.real_us, l.sprint_us, l.gb = (
                floor_us * part,
                real_us * part,
                sprint_us * part,
                line_gb * part,
            )
            if l.parent:
                l.why = f"a part of {parent}: its floor spread by time"
    for fk in survey.forks:
        fork(lines, fk, survey.tracer_us)
    gb = (experts_mb + main_dense_mb + rest_dense_mb + kv_mb) / 1e3
    coll_floor = coll.floor_us + hidden_reduces
    level = Level(
        concurrency=concurrency,
        rows=rows,
        step_ms=step,
        trace_ms=trace_ms,
        host_ms=host_ms,
        lines=[l for l in _ordered(lines) if l.kernel_us or l.gb],
        gb=gb,
        floor_ms=(floor(gb * 1e3) + coll_floor) / 1e3,
        real_ms=(floor((gb * 1e3 - kv_mb), 0.0, efficiency) + floor(kv_mb, 0.0, gather) + coll_floor) / 1e3,
        notes=notes,
        sprint_ms=(
            floor((gb * 1e3 - kv_mb), 0.0, sprint)
            + floor(kv_mb, 0.0, gather * sprint / efficiency)
            + coll_floor
        )
        / 1e3,
        host=dict(host or {}),
    )
    if host_ms and level.host.get("us_node"):
        h = level.host
        fused = sum(l.fused_away for l in level.lines)
        notes.append(
            f"host: {host_ms:.2f} ms a step, {h['graph_ms']:.2f} of it launching the graph's {h['nodes']:.0f} nodes "
            f"({h['us_node']:.1f} us a node), {h['eager']:.0f} eager launches; 100 nodes fewer take "
            f"{0.1 * h['us_node']:.2f} ms off it, and fusing every line's riders ({fused:.0f} nodes) "
            f"{fused * h['us_node'] / 1e3:.2f} ms: {level.host_floor_ms():.2f} ms left"
        )
        if level.real_ms < host_ms:
            notes.append(
                f"(!) the GPU's realistic floor ({level.real_ms:.2f} ms) is under the host's time a step "
                f"({host_ms:.2f} ms): the rest of this level comes only with fewer nodes; fusing every line's riders "
                f"takes the host to {level.host_floor_ms():.2f} ms (a fusion returns its launches twice: on the GPU "
                "and on the host)"
            )
    return level


def render(level: Level, efficiency: float = EFFICIENCY) -> str:
    s = level.step_ms * 1e3
    out = [
        f"c{level.concurrency} ({level.rows} rows a call): served step {level.step_ms:.2f} ms, trace's {level.trace_ms:.2f};"
        f" {level.gb:.1f} GB a rank a step: {level.real_ms:.2f} ms at {100 * efficiency:.0f}% (realistic), "
        f"{level.sprint_ms:.2f} at {100 * SPRINT:.0f}% (sprint), {level.floor_ms:.2f} at the ceiling, with the "
        f"collectives; now {level.step_ms / level.real_ms:.1f}x / {level.step_ms / level.sprint_ms:.1f}x / "
        f"{level.step_ms / level.floor_ms:.1f}x"
        + (
            f"; the host works {level.host_ms:.2f} ms a step"
            + (" (above the realistic floor: host-bound)" if level.host_ms > level.real_ms else "")
            if level.host_ms
            else ""
        ),
    ]
    w = max([11, *(len(l.name) for l in level.lines)])
    out.append(
        f"  {'line':{w}s}  time  alone   GB   floor ms  x floor   room {100 * EFFICIENCY:.0f}% / {100 * SPRINT:.0f}% / "
        "100%   nodes fused (host ms)   (shares of the served step)"
    )
    for l in sorted(level.lines, key=lambda l: -l.room()):
        x = f"{l.kernel_us / l.floor_us:5.1f}x" if l.floor_us else "    -"
        out.append(
            f"  {l.name:{w}s} {100 * l.kernel_us / s:5.1f}% {100 * l.alone_us / s:5.1f}% {l.gb:5.2f} "
            f"{l.floor_us / 1e3:8.2f}  {x}   {100 * l.room('real') / s:4.1f} / {100 * l.room('sprint') / s:4.1f} / "
            f"{100 * l.room() / s:4.1f}%   {l.fused_away:5.0f} ({l.fused_away * level.host.get('us_node', 0.0) / 1e3:4.2f})"
            f"   {l.why}"
        )
        own = l.kernel_us - l.forked_us
        if own and l.alone_us < 0.5 * own and l.room() >= 0.005 * s:
            out.append(
                f"      (alone {100 * l.alone_us / own:.0f}% of its time: mostly beside another stream, its "
                "room is optimistic: its alone kernels' floors may be more than their share of the line's)"
            )
        if l.forked_us:
            out.append(
                f"      ({100 * l.forked_us / l.kernel_us:.0f}% of its time between a fork and its join: in its row)"
            )
        top = sorted(l.families.items(), key=lambda kv: -kv[1])[:6]
        if top and l.name.startswith(FORK):
            out.append(
                "      its kernels' own time: " + ", ".join(f"{n} {100 * us / s:.1f}%" for n, us in top)
            )
        elif top:
            out.append(
                "      alone -> realistic room: "
                + ", ".join(
                    f"{n} {100 * us / s:.1f}% -> {100 * family_room(l, n, us) / s:.1f}%" for n, us in top
                )
            )
    bound, sprint, real = level.bound_ms(), level.bound_ms("sprint"), level.bound_ms("real")
    held = level.host_floor_ms()
    out.append(
        f"  every line at its floor: realistic {real:.2f} ms ({100 * (level.step_ms / real - 1):+.0f}% throughput), "
        f"sprint {sprint:.2f} ({100 * (level.step_ms / sprint - 1):+.0f}%), ceiling {bound:.2f} "
        f"({100 * (level.step_ms / bound - 1):+.0f}%)"
        + (" (held at the host's time a step, fused)" if held and sprint <= held + 1e-9 else "")
    )
    if level.decode_share is not None:
        (dec, _, wall), (sdec, _, swall) = level.gains("real"), level.gains("sprint")
        out.append(
            f"  the wall: decode steps {100 * level.decode_share:.0f}% of it ({level.decode_why}), the steps that carry "
            f"a prefill the rest, which these lines do not price; realistic: decode steps {100 * dec:+.0f}%, the "
            f"others +0%, the wall {100 * wall:+.0f}%; sprint: {100 * sdec:+.0f}%, +0%, {100 * swall:+.0f}%"
        )
    if level.host.get("idle"):
        launches = sum(l.launches for l in level.lines)
        taken, every = level.idle_taken_ms(), level.bound_idle_ms(every=True)
        out.append(
            f"  the GPU idle {100 * level.host['idle']:.0f}% of the step ({level.idle_taken_ms(True):.2f} ms with no "
            f"kernel running: hand-offs between kernels, joins); fusing every line's riders "
            f"({sum(l.fused_away for l in level.lines):.0f} of {launches:.0f} launches) takes {taken:.2f} ms of it: every "
            f"line at its realistic floor with that, {level.bound_idle_ms():.2f} ms "
            f"({100 * (level.step_ms / level.bound_idle_ms() - 1):+.0f}%); all of it gone, {every:.2f} "
            f"({100 * (level.step_ms / every - 1):+.0f}%)"
        )
    out += [f"  {n}" for n in level.notes]
    return "\n".join(out)


def across(
    levels: list[Level], open_at: float = 0.05, hand_at: float = 0.02, claims: dict[str, str] | None = None
) -> str:
    """The levels together: each line's room by level, the mean throughput a level gains, and what to open.
    `claims`, {pattern on a kernel family name: who has it} (an open change, another team's line): those families'
    room is listed apart, and a line is opened on the room left without them."""
    patterns = [re.compile(p) for p in claims or {}]
    out = [
        f"room a line has, by level (to the realistic floor, {100 * EFFICIENCY:.0f}% / to the sprint floor, "
        f"{100 * SPRINT:.0f}%; shares of each served step):"
    ]
    present = {l.name for lv in levels for l in lv.lines}
    names = []
    for n in LINES:
        names += [m for m in [n, *sorted(m for m in present if m.startswith(n + "/"))] if m in present]
    names += sorted(m for m in present if m.startswith(FORK))
    w = max([11, *(len(n) for n in names)])
    out.append(f"  {'line':{w}s} " + "".join(f"{'c' + str(lv.concurrency):>14s}" for lv in levels))
    verdicts = []
    for n in names:
        rooms, free = [], []
        for lv in levels:
            l = next((l for l in lv.lines if l.name == n), None)
            s = lv.step_ms * 1e3
            rooms.append((l.room("real") / s, l.room("sprint") / s) if l else (0.0, 0.0))
            free.append((l.room("real") - _claimed(l, patterns)[1]) / s if l else 0.0)
        out.append(f"  {n:{w}s} " + "".join(f"{100 * a:6.1f}/{100 * b:5.1f}%  " for a, b in rooms))
        verdicts.append((max(free), n, max(b for _, b in rooms), max(a for a, _ in rooms)))
    for which in ("real", "sprint", "ceiling"):
        gains = [lv.step_ms / lv.bound_ms(which) - 1 for lv in levels]
        out.append(
            f"every line at its {which} floor: "
            + ", ".join(f"c{lv.concurrency} {100 * g:+.0f}%" for lv, g in zip(levels, gains))
            + f"; mean {100 * statistics.fmean(gains):+.0f}%"
            + (" (every line, a whole-layer kernel's too where one runs)" if which == "real" else "")
        )
    if any(lv.decode_share is not None for lv in levels):
        for which in ("real", "sprint"):
            walls = [lv.gains(which)[2] for lv in levels]
            out.append(
                f"every line at its {which} floor, the wall (decode steps at their share of it, the steps that carry "
                "a prefill as they are): "
                + ", ".join(
                    f"c{lv.concurrency} {100 * g:+.0f}%"
                    + (
                        f" ({lv.decode_share:.2f})"
                        if lv.decode_share is not None
                        else " (no pass: decode steps)"
                    )
                    for lv, g in zip(levels, walls)
                )
                + f"; mean {100 * statistics.fmean(walls):+.0f}%"
            )
    if any(lv.host.get("idle") for lv in levels):
        for every in (False, True):
            gains = [lv.step_ms / lv.bound_idle_ms(every=every) - 1 for lv in levels]
            out.append(
                "every line at its real floor and "
                + ("all the GPU's idle time gone" if every else "the idle hand-offs its riders take gone")
                + ": "
                + ", ".join(f"c{lv.concurrency} {100 * g:+.0f}%" for lv, g in zip(levels, gains))
                + f"; mean {100 * statistics.fmean(gains):+.0f}%"
            )
    if patterns:
        gains = [lv.step_ms / _bound_unclaimed(lv, patterns) - 1 for lv in levels]
        out.append(
            "every line at its real floor, the claimed families as they are: "
            + ", ".join(f"c{lv.concurrency} {100 * g:+.0f}%" for lv, g in zip(levels, gains))
            + f"; mean {100 * statistics.fmean(gains):+.0f}%"
        )
    out.append(
        f"lines by their best level's realistic room{' unclaimed' if patterns else ''} (open at {100 * open_at:.0f}%, "
        f"by hand at {100 * hand_at:.0f}%-{100 * open_at:.0f}%, below that note it only):"
    )
    for best, n, upper, whole in sorted(verdicts, reverse=True):
        what = "open" if best >= open_at else "by hand" if best >= hand_at else "note only"
        without = statistics.fmean(lv.step_ms / _bound_without(lv, n) - 1 for lv in levels)
        out.append(
            f"  {n:{w}s} {100 * best:5.1f}%"
            + (f" of {100 * whole:.1f}%, the rest claimed" if whole - best >= 0.0005 else "")
            + f" (sprint {100 * upper:4.1f}%): {what}; the mean with every other line at its realistic floor and this one as it is: "
            f"{100 * without:+.0f}%"
        )
    if claims:
        out.append(
            "claimed elsewhere, not this campaign's to open (alone -> realistic room, shares of each served step):"
        )
        for pattern, who in claims.items():
            one, cells, families = [re.compile(pattern)], [], defaultdict(float)
            for lv in levels:
                s = lv.step_ms * 1e3
                alone = room = 0.0
                for l in lv.lines:
                    a, r = _claimed(l, one)
                    alone, room = alone + a, room + r
                    for f, us in l.families.items():
                        if one[0].search(f):
                            families[f] += us
                cells.append(f"c{lv.concurrency} {100 * alone / s:.1f}% -> {100 * room / s:.1f}%")
            top = sorted(families, key=lambda f: -families[f])[:3]
            out.append(
                f"  {who}: "
                + (
                    ", ".join(cells) + "; " + ", ".join(top)
                    if top
                    else f"no family of these levels matches {pattern}"
                )
            )
    hosted = [lv for lv in levels if lv.host_ms and lv.real_ms < lv.host_ms]
    if hosted:
        out.append(
            "levels the host holds (the GPU's realistic floor under the host's time a step): "
            + ", ".join(
                f"c{lv.concurrency} ({lv.real_ms:.2f} < {lv.host_ms:.2f} ms; {lv.host_floor_ms():.2f} with every "
                "line's riders fused)"
                for lv in hosted
            )
            + ": the rest there comes only with fewer graph nodes"
        )
    whole = [lv for lv in levels if any(l.name == "whole layer" and l.kernel_us for l in lv.lines)]
    if whole and len(whole) < len(levels):
        real = [0.0 if lv in whole else lv.step_ms / lv.bound_ms("real") - 1 for lv in levels]
        sprint = [0.0 if lv in whole else lv.step_ms / lv.bound_ms("sprint") - 1 for lv in levels]
        out.append(
            f"the levels a whole-layer kernel runs ({', '.join(f'c{lv.concurrency}' for lv in whole)}) as they are, "
            f"the others at their floors: mean {100 * statistics.fmean(real):+.0f}% realistic, "
            f"{100 * statistics.fmean(sprint):+.0f}% sprint"
        )
    return "\n".join(out)


def _bound_without(level: Level, name: str) -> float:
    left = level.step_ms - sum(l.room("real") for l in level.lines if l.name != name) / 1e3
    return max(left, level.host_floor_ms())


def _claimed(line: Line, patterns: list) -> tuple[float, float]:
    """(alone us, realistic room us) a step of the line's families a claim's pattern names: their alone time less
    the line's floor spread over the line's time, as render's family list reads it."""
    keep = 1.0 - min(line.real_us / line.kernel_us, 1.0) if line.kernel_us else 0.0
    alone = sum(us for n, us in line.families.items() if any(p.search(n) for p in patterns))
    return alone, alone * keep


def _bound_unclaimed(level: Level, patterns: list) -> float:
    left = level.step_ms - sum(l.room("real") - _claimed(l, patterns)[1] for l in level.lines) / 1e3
    return max(left, level.host_floor_ms())


def as_json(level: Level) -> dict:
    out = asdict(level)
    out["bound_ms"], out["realistic_bound_ms"] = level.bound_ms(), level.bound_ms("real")
    out["sprint_bound_ms"], out["host_floor_fused_ms"] = level.bound_ms("sprint"), level.host_floor_ms()
    return out


def floors(w: Weights, survey: chains.Survey, book: dict, tp: int, hit: dict[int, dict]) -> dict:
    """Catalogue `floors` for the expert stages the steps launch: the first stage reads the experts' gate and up
    weights, the next their down projection (an expert kernel alone in its chain reads both)."""
    known = chains.catalogue(book.get("kernels", {}))
    _, moe, _ = _patterns(book)
    out = {}
    for chain in survey.chains:
        stages = [
            n
            for n, light in zip(chain.names, chain.light)
            if moe.search(n) and not _ROUTING.search(n) and chains.kind(n, light, known) == chains.HEAVY
        ]
        for i, name in enumerate(stages):
            mb = w.experts.mb if len(stages) == 1 else w.experts.first_mb if i == 0 else w.experts.second_mb
            spec = {
                "experts": w.experts.count,
                "top_k": w.experts.top_k,
                "mb_per_expert": round(mb / tp, 3),
                "dtype": "fp4" if w.fp4 else "fp8",
                "why": "fuse_kernel price: the checkpoint's expert tensors over the experts, the layers and the ranks"
                + ("" if hit.get(w.experts.count) else "; no experts_hit: run fuse_kernel hits on a capture"),
            }
            if hit.get(w.experts.count):
                spec["experts_hit"] = hit[w.experts.count]
            out.setdefault(f"^{re.escape(name)}$", spec)
    return out
