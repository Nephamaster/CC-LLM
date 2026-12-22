"""Check prediction coverage and compare outputs for identical source IDs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.evaluation.common import iter_jsonl, write_json

from .data import WORK, dataset, verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument("predictions", nargs="+", type=Path)
    p.add_argument("--reference", type=Path, nargs="+")
    p.add_argument("--dev", action="store_true")
    p.add_argument("--output", type=Path, default=WORK / "validation/audit.json")
    a = p.parse_args()
    refs = {r["id"]: r for r in (dataset("dev") if a.dev else dataset())}

    def read(paths):
        found = {}
        for path in paths:
            for r in iter_jsonl(path):
                key = r["id"]
                if key in found or key not in refs:
                    raise ValueError(f"unexpected or repeated id: {key}")
                verify(r, refs[key])
                found[key] = r["predict_raw"]
        return found

    found = read(a.predictions)
    if not found:
        raise ValueError("empty predictions")
    report = dict(
        rows=len(found),
        coverage=Counter(refs[k]["dataset"] for k in found),
        missing=Counter(r["dataset"] for k, r in refs.items() if k not in found),
    )
    if a.reference:
        reference = read(a.reference)
        if not found.keys() <= reference.keys():
            raise ValueError("reference has incomplete coverage")
        changes = [k for k, v in found.items() if v != reference[k]]
        report.update(changed=len(changes), examples=changes[:50])
    write_json(a.output, report)
    print(json.dumps(report, ensure_ascii=False))
    if report.get("changed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
