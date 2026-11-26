"""Shared by this order's checks: load the aux-only variants beside this file and race them at one place."""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
AUX_NAME = {0: "default (aux 0)", 1: "sc0 (aux 1)", 2: "nt (aux 2)", 16: "sc1 (aux 16)", 17: "sc0|sc1 (aux 17)",
            18: "sc1|nt (aux 18)"}
_LOADED = {}


def arm(tag, aux):
    key = (tag, aux)
    if key not in _LOADED:
        _LOADED[key] = kb.load_dir(os.path.join(HERE, f"{tag}_aux{aux}"))
    return _LOADED[key]


def race(task, case, tag, auxes, *, control=None, notes=None):
    """Checks each aux arm against the baseline (the arms differ only in cache bits, so their SNR must be equal and
    above 30 dB), then times them in one paired call. Returns {aux: readings}; an arm that fails is dropped and
    named in notes."""
    runs, snr = {}, {}
    for aux in auxes:
        acc = kb.accuracy(task, arm(tag, aux).run, case)
        s = min(v.get("snr_db", -1.0) for v in acc.values())
        snr[aux] = s
        if s > 30:
            runs[aux] = arm(tag, aux).run
        elif notes is not None:
            notes.append(f"{tag} {case} aux {aux} dropped: SNR {s:.1f} dB")
    if len({round(v, 2) for a, v in snr.items() if a in runs}) > 1 and notes is not None:
        notes.append(f"{tag} {case} SNR differs between aux arms: {snr}")
    arms = {str(a): r for a, r in runs.items()}
    if control is not None and control in runs:
        arms[f"{control}_again"] = runs[control]
    t = kb.time_kernels(task, case, arms)
    return t


def pt(place, t, a, b, *, claim, line, original):
    if str(a) not in t or str(b) not in t:
        return None
    return kb.point(dict(place), t[str(a)], t[str(b)], labels=(f"C store {AUX_NAME[a]}", f"C store {AUX_NAME[b]}"),
                    claim=claim, original=original, line=line)


def control_pt(place, t, a, line):
    return kb.point(dict(place), t[str(a)], t[f"{a}_again"], labels=(AUX_NAME[a], AUX_NAME[a] + " again"),
                    control=True, line=line)
