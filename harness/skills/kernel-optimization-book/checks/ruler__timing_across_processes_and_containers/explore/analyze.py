import json, glob, collections, sys
rows = collections.defaultdict(list)
for f in sorted(glob.glob('runs/*.jsonl')):
    if 'mix' in f or 'smoke' in f: continue
    name = f.split('/')[-1][:-6]
    for l in open(f):
        r = json.loads(l)
        for c, v in r['cases'].items():
            b = c.split(',')[0]
            rows[(name, b)].append(v)
by_b = collections.defaultdict(dict)
for (name, b), vs in sorted(rows.items()):
    k = ('ruler', 'shared1', 'shared2', 'allocX', 'allocY')
    agg = {x: [v[x] for v in vs] for x in k}
    within = max(max(a) / min(a) for a in agg.values())
    print(f"{name:10s} {b:10s} n={len(vs)} " + " ".join(f"{x} {sum(a)/len(a):.3f}" for x, a in agg.items()) + f" | within-cond max/min {within:.4f}")
    for x, a in agg.items(): by_b[b].setdefault(x, {})[name] = sum(a)/len(a)
print()
for b, d in by_b.items():
    for x, conds in d.items():
        print(b, x, f"max/min over conditions {max(conds.values())/min(conds.values()):.3f}", {c: round(v, 3) for c, v in conds.items()})
