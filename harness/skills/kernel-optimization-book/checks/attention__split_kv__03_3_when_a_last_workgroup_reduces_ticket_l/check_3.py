"""attention/split_kv.md line 162 (no evidence cited): "The tag: the low bits of dispatch.id * H1 + queue address *
H2, with H1 and H2 odd. A change in the kept low bits of either input alone changes it, one queue repeats a tag only
after 2^(tag bits) dispatches, and queues at addresses a and b collide only when their dispatch ids differ by
(b - a) * H2 * H1^-1 ... An XOR tag collides whenever d1 xor d2 = a xor b ..."

Arithmetic, no GPU: the relations are checked by enumeration on the H1, H2 of the delivered DSA kernels, at the tag
widths those kernels keep (56 bits: 8-head, MBITS 8; 32 bits: 16-head at 16 splits, MBITS 32; 16 bits checked
exhaustively for the period). Also reads, from the delivered sources, how many tag bits each kernel keeps."""
import json
import random
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "attention__split_kv__03_3_when_a_last_workgroup_reduces_ticket_l", "page": "attention/split_kv.md",
        "statements": [162]}
H1 = 0x9E3779B97F4A7C15
H2 = 0x632BE59BD9B4E019


def tag(d, a, k):
    return (d * H1 + a * H2) % (1 << k)


def run():
    rng = random.Random(7)
    points, notes = [], []
    for k in (16, 32, 56):
        m = 1 << k
        # 1. a change of either input's kept low bits alone changes the tag
        fail1 = sum(tag(d, a, k) == tag(d ^ x, a, k) or tag(d, a, k) == tag(d, a ^ x, k)
                    for d, a, x in ((rng.getrandbits(64), rng.getrandbits(48), rng.randrange(1, m))
                                    for _ in range(20000)))
        # 3. collision distance of two queues: d1 - d2 = (b - a) * H2 * H1^-1 (mod 2^k), nonzero for a != b (mod 2^k)
        inv = pow(H1, -1, m)
        fail3 = 0
        dists = []
        for _ in range(2000):
            a = 0x7F0000000000 + 0x1000 * rng.randrange(1 << 16)
            b = a + 0x1000 * rng.randrange(1, 64)          # queues at nearby addresses
            dist = ((b - a) * H2 * inv) % m
            d2 = rng.getrandbits(k)
            d1 = (d2 + dist) % m
            fail3 += tag(d1, a, k) != tag(d2, b, k) or (dist == 0) != ((a - b) % m == 0)
            dists.append(min(dist, m - dist))
        # XOR tag: d1 ^ d2 = a ^ b collides; for nearby queues the distance |d1 - d2| <= a ^ b is short
        xor_short = sum(1 for _ in range(2000)
                        for a in [0x7F0000000000 + 0x1000 * rng.randrange(1 << 16)]
                        for b in [a + 0x1000 * rng.randrange(1, 64)]
                        if (a ^ b) % m < (1 << 22))
        points.append(kb.value({"op": "launch_tag", "tag_bits": k, "what": "input change keeps tag"}, [fail1],
                               what="input changes that left the tag unchanged (of 20000; the statement implies 0)", claimed=None, unit="count",
                               line=162))
        points.append(kb.value({"op": "launch_tag", "tag_bits": k, "what": "collision formula"}, [fail3],
                               what="queue pairs where the formula's distance did not collide, or was 0 for addresses unequal in the kept bits (of 2000; the statement implies 0)",
                               claimed=None, unit="count", line=162))
        notes.append(f"{k} bits: smallest multiplicative collision distance over 2000 nearby queue pairs "
                     f"{min(dists)} (of 2^{k}); XOR tag: {xor_short}/2000 nearby pairs collide at a dispatch "
                     f"distance under 2^22")
    # 2. one queue's period, exhaustively at 16 bits
    seen = {tag(d, 0x7F0000001000, 16) for d in range(1 << 16)}
    points.append(kb.value({"op": "launch_tag", "tag_bits": 16, "what": "period"}, [len(seen)],
                           what="distinct tags over 2^16 consecutive dispatches of one queue", claimed=1 << 16,
                           unit="count", tolerance_pct=0.0, line=162))
    # the tag bits the delivered kernels keep
    root = "/exp/aklr/aklr/plugins/sglang/layers/dsa_backend/impls/flydsl/"
    for name, f, mbits in (("8-head", "dsa_sparse_mla_decode_n_heads8_kv_dim576_topk2048/6e2fcc9582a2ebc7.json",
                            "MBITS = 8"),
                           ("16-head", "dsa_sparse_mla_decode_n_heads16_kv_dim576_topk2048/087d92e54bd5df50.json",
                            "MBITS = 2 * S")):
        src = json.load(open(root + f))["kernel"]["sources"][0]["content"]
        notes.append(f"{name}: '{mbits}' in source: {mbits in src}; multiplicative tag: "
                     f"{'TAG_H2' in src and 'dispatch.id' in src and 'queue.ptr' in src}")
    notes.append("16-head at 16 splits keeps 64 - 32 = 32 tag bits (its source says so)")
    return {"points": points, "finding": "; ".join(notes)}
