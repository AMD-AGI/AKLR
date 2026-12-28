"""Check the hotspots.json of a diagnosis: python3 check_hotspots.py <hotspots.json>"""

import argparse
import json
from pathlib import Path

TEXTS = ("id", "metric", "where", "why", "call_site", "evidence")
FIELDS = {*TEXTS, "stack", "shapes", "dtypes", "calls_per_step", "share", "max_gain", "confidence"}
CONFIDENCES = ("confirmed", "hypothesis")
# For a max_gain that was rounded.
ROUNDING = 0.01


def check(diagnosis):
    """Raise ValueError when nobody could act on the diagnosis."""
    if not isinstance(diagnosis.get("complete"), bool) or not isinstance(diagnosis.get("hotspots"), list):
        raise ValueError("a diagnosis has `complete` and `hotspots`")
    if not diagnosis["complete"] and not diagnosis.get("missing"):
        raise ValueError("an incomplete diagnosis names what is missing")
    hotspots = diagnosis["hotspots"]
    for hotspot in hotspots:
        check_hotspot(hotspot)
    if len({hotspot["id"] for hotspot in hotspots}) != len(hotspots):
        raise ValueError("the ids of the hotspots must be unique")


def check_hotspot(hotspot):
    if absent := FIELDS - set(hotspot):
        raise ValueError(f"a hotspot has no {', '.join(sorted(absent))}")
    if not hotspot["stack"]:
        raise ValueError(f"{hotspot['id']} has no stack")
    for name in TEXTS:
        if not isinstance(hotspot[name], str) or not hotspot[name].strip():
            raise ValueError(f"{name} must be a text: {hotspot[name]!r}")
    if hotspot["confidence"] not in CONFIDENCES:
        raise ValueError(f"confidence must be one of {CONFIDENCES}: {hotspot['confidence']!r}")
    if not 0 < hotspot["share"] < 1:
        raise ValueError(f"share must be a fraction of the total time: {hotspot['share']!r}")
    if not 0 <= hotspot["max_gain"] <= 1 / (1 - hotspot["share"]) - 1 + ROUNDING:
        raise ValueError(f"max_gain is more than removing the hotspot would give: {hotspot['max_gain']!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    arguments = parser.parse_args(argv)
    try:
        check(json.loads(arguments.file.read_text()))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
