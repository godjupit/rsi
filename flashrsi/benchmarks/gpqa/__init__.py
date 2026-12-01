"""GPQA Main with fixed domain-stratified experiment splits and shuffled options."""

import csv
import hashlib
import io
import random
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path
from types import MappingProxyType
from zipfile import ZipFile

from flashrsi.benchmarks._data import _split_counts
from flashrsi.benchmarks.supergpqa import SuperGPQA

REVISION = "56686c06f5e19865c153de0fdb11be3890014df7"
URL = f"https://raw.githubusercontent.com/idavidrein/gpqa/{REVISION}/dataset.zip"
SHA256 = "461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc"


def _main_rows(path):
    if not path.is_file():
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("Downloaded GPQA archive has an unexpected SHA-256")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(content)
        Path(out.name).replace(path)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("Local GPQA archive has an unexpected SHA-256")
    with ZipFile(io.BytesIO(content)) as archive:
        # The authors publish this password with their dataset to deter web scraping.
        with archive.open(
            "dataset/gpqa_main.csv", pwd=b"deserted-untie-orchid"
        ) as data:
            return list(csv.DictReader(io.TextIOWrapper(data, encoding="utf-8-sig")))


class GPQA(SuperGPQA):
    name = "gpqa"
    description = "GPQA Main graduate science questions, graded on the final letter."
    metadata = MappingProxyType(
        {
            "source": "https://github.com/idavidrein/gpqa",
            "revision": REVISION,
            "subset": "main",
            "archive_sha256": SHA256,
            "answer_protocol": "final_letter_v1",
            "split_policy": "Stratified by domain: 150 train, 150 test, 148 unused.",
        }
    )

    def _load_source_rows(self):
        cfg = self.config
        if (
            cfg.get("split", "auto") != "auto"
            or cfg.get("split_counts")
            or cfg.get("limit")
        ):
            raise ValueError("GPQA Main uses a fixed 150/150 experiment partition")
        seed = cfg.get("seed", 42)
        path = Path(cfg.get("archive", Path(".cache/gpqa") / REVISION / "dataset.zip"))
        domains = defaultdict(list)
        for row in _main_rows(path):
            domains[row["High-level domain"]].append(row)

        fields = sorted(domains)
        quotas = _split_counts(150, [len(domains[field]) for field in fields])
        self.partition_ids = {"train": [], "test": [], "unused": []}
        for field, quota in zip(fields, quotas, strict=True):
            group = domains[field]
            group.sort(
                key=lambda r: hashlib.sha256(
                    f"{seed}:{r['Record ID']}".encode()
                ).digest()
            )
            for i, row in enumerate(group):
                role = "train" if i < quota else "test" if i < 2 * quota else "unused"
                rid = row["Record ID"]
                self.partition_ids[role].append(rid)
                if role == "unused":
                    continue
                options = [
                    row["Correct Answer"],
                    *(row[f"Incorrect Answer {i}"] for i in (1, 2, 3)),
                ]
                order = list(range(4))
                random.Random(f"GPQA-options:{seed}:{rid}").shuffle(order)
                yield (
                    role,
                    {
                        "uuid": rid,
                        "question": row["Question"],
                        "options": [options[i] for i in order],
                        "answer_letter": "ABCD"[order.index(0)],
                        "answer": options[0],
                        "discipline": field,
                        "subfield": row["Subdomain"],
                    },
                )
