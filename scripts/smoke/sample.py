"""Small, deterministic views of the supplied data. Never rewrite the originals."""
import json
import shutil
import tarfile
from pathlib import Path

from scripts.evaluation.csc.prepare import select_files


def lines(path):
    if path.exists():
        with path.open("rb") as stream:
            yield from stream
        return
    archive = path.with_suffix(".tar.xz")
    with tarfile.open(archive, "r|xz") as bundle:
        for entry in bundle:
            if entry.isfile() and Path(entry.name).name == path.name:
                yield from bundle.extractfile(entry)
                return
    raise FileNotFoundError(f"{path.name} missing in {archive}")


def sample(source, dest, cards):
    def take(relative, count, kind="copy"):
        target = dest / relative
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("w", encoding="utf-8") as out:
            written = 0
            for line in lines(source / relative):
                row = json.loads(line)
                if kind == "pt":
                    msg = row["messages"][-1]
                    if msg["role"] != "assistant" or len(msg["content"]) < 96:
                        continue
                    msg["content"] = msg["content"][:96]
                elif kind == "sft":
                    if sum(len(m["content"]) for m in row["messages"]) > 320:
                        continue
                elif kind == "ppl":
                    row["text"] = row["text"][:192]
                    if len(row["text"].strip()) < 16:
                        continue
                print(json.dumps(row, ensure_ascii=False), file=out)
                written += 1
                if written == count:
                    print(relative, written)
                    return
        raise ValueError(f"{relative}: found only {written}/{count} usable samples")

    shutil.copytree(source / "model_build", dest / "model_build")
    for phase in ("phase1", "phase2"):
        for split in ("train", "validation"):
            folder = Path("pretrain") / phase / split
            files = sorted((source / folder).glob("*.jsonl"))
            if not files:
                files = sorted((source / folder).glob("*.tar.xz"))
            if not files:
                raise FileNotFoundError(source / folder)
            name = files[0].name.replace(".tar.xz", ".jsonl")
            take(folder / name, cards * (2 if split == "train" else 1), "pt")
    for path in ("instruction/train", "instruction/dev", "downstream/csc/csc_mix_dedup", "downstream/csc/cscd_dev"):
        take(path + ".jsonl", max(4, cards), "sft")
    for domain in ("finance", "game", "general", "government", "movie", "tech"):
        take(f"evaluation/ppl/zh_{domain}.jsonl", 1, "ppl")
    for path in select_files(Path("evaluation/csc"), "all"):
        take(path, 1)
    gaokao = Path("evaluation/gaokao")
    prompts = gaokao / "Bench/Obj_Prompt.json"
    (dest / prompts).parent.mkdir(parents=True)
    shutil.copyfile(source / prompts, dest / prompts)
    for spec in json.loads((source / prompts).read_text())["examples"]:
        path = gaokao / "Data/Objective_Questions" / (spec["keyword"] + ".json")
        paper = json.loads((source / path).read_text())
        paper["example"] = paper["example"][:1]
        (dest / path).parent.mkdir(parents=True, exist_ok=True)
        (dest / path).write_text(json.dumps(paper, ensure_ascii=False))


if __name__ == "__main__":
    import sys

    sample(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
