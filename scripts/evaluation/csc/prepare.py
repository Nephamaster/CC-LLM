import argparse
from pathlib import Path

from ..common import ROOT, iter_jsonl, prepare_file

FILES = {
    "cscd_ns": ("cscd_test",),
    "lemon_v2": ("car", "cot", "enc", "gam", "mec", "new", "nov"),
    "sighan13": ("rSIGHAN13",),
    "sighan14": ("rSIGHAN14",),
    "sighan15": ("rSIGHAN15",),
    "ecspell": ("law", "med", "odw"),
    "yacsc_with_ge": ("yacsc_with_ge",),
    "yacsc_no_ge": ("yacsc_no_ge",),
    "faspell_ocr": ("faspell_ocr",),
}
CORE = ("cscd_ns", "lemon_v2")
GROUPS = {
    "core": CORE,
    "extra": tuple(name for name in FILES if name not in CORE),
    "all": tuple(FILES),
    "sighan": ("sighan13", "sighan14", "sighan15"),
    "yacsc": ("yacsc_with_ge", "yacsc_no_ge"),
}


def select_files(data_dir, selection):
    paths = {}
    for key in selection.lower().split(","):
        for name in GROUPS.get(key, (key,)):
            if name not in FILES:
                raise ValueError(f"unknown CSC dataset {name!r}, choose from {[*GROUPS, *FILES]}")
            for stem in FILES[name]:
                paths[data_dir / f"{stem}.jsonl"] = name
    return paths


def rows(paths):
    for path, name in paths.items():
        expected = "rsighan" if name.startswith("sighan") else name
        subset = path.stem if expected in {"rsighan", "ecspell", "lemon_v2"} else "all"
        found = False
        for item in iter_jsonl(path):
            found = True
            if not all(isinstance(item.get(key), str) for key in ("id", "dataset", "subset", "src", "tgt")):
                raise ValueError(f"invalid CSC test row: {path}")
            if item["dataset"] != expected or item["subset"] != subset or len(item["src"]) != len(item["tgt"]):
                raise ValueError(f"invalid CSC dataset, subset or reference length in {path}: {item['id']}")
            # Each revised SIGHAN year is an independent benchmark.
            dataset = subset.lower() if expected == "rsighan" else expected
            yield {**item, "dataset": dataset, "task": "csc",
                   "messages": [{"role": "user", "content": item["src"]}]}
        if not found:
            raise ValueError(f"empty CSC test file: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/evaluation/csc")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", default="core")
    args = parser.parse_args()
    paths = select_files(args.data_dir, args.datasets)
    protocol = "csc-source-only-cscd-lemon-v2" if args.datasets == "core" else "csc-source-only"
    manifest = prepare_file(rows(paths), args.output, paths, protocol)
    if [Path(p).name for p in manifest["sources"]] != [p.name for p in paths]:
        raise ValueError("RUN_DIR contains a different CSC selection")
    print(manifest)


if __name__ == "__main__":
    main()
