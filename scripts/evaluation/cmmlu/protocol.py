"""Use the installed 67-subject definitions with local CSV loading."""
import os
from pathlib import Path

import yaml

from ..common import CMMLU_ARCHIVE


def cmmlu_dataset(archive, subject, **_metadata):
    """Read both splits locally. Keep numeric choices as strings."""
    import csv
    import io
    from zipfile import ZipFile
    from datasets import Dataset, DatasetDict

    columns = ("Question", "A", "B", "C", "D", "Answer")
    result = DatasetDict()
    with ZipFile(archive) as bundle:
        for split in ("dev", "test"):
            with bundle.open(f"{split}/{subject}.csv") as raw:
                reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
                records = [{key: row[key] for key in columns} for row in reader]
                result[split] = Dataset.from_list(records)
    return result


def build_bundle(destination):
    import lm_eval

    folder = Path(lm_eval.__file__).resolve().parent / "tasks/cmmlu"
    destination.mkdir(parents=True, exist_ok=False)
    archive = Path(os.environ.get("CMMLU_ZIP") or CMMLU_ARCHIVE)
    if not os.environ.get("CMMLU_ZIP") and not archive.is_file():
        from huggingface_hub import hf_hub_download

        archive = Path(hf_hub_download(
            repo_id="haonan-li/cmmlu", filename=CMMLU_ARCHIVE.name, repo_type="dataset",
            endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
        ))
    archive = archive.resolve(strict=True)
    print(f"[cmmlu] archive={archive}", flush=True)
    for path in sorted(folder.iterdir()):
        if path.suffix != ".yaml" and path.name != "_default_template_yaml":
            continue
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if "dataset_path" in config:
            config["dataset_path"] = "csv"
            config.pop("dataset_kwargs", None)
            config["num_fewshot"] = 5
        if "dataset_name" in config:
            subject = config["dataset_name"]
            config["dataset_name"] = None
            config["dataset_kwargs"] = {"archive": str(archive), "subject": subject}
        text = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
        if "dataset_name" in config:
            text += "custom_dataset: !function scripts.evaluation.cmmlu.protocol.cmmlu_dataset\n"
        (destination / path.name).write_text(text, encoding="utf-8")
    return destination
