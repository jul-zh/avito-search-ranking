"""Упаковка официальным скриптом и проверка совпадения с прогнозом."""

import base64
import hashlib
import shutil
import subprocess
import sys
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from features import DATA_FOLDER, KEYS


def test_fingerprint(keys):
    digest = hashlib.sha256()
    for search, item in keys.sort_values(KEYS).itertuples(
        index=False, name=None
    ):
        digest.update(
            f"{len(search)}:{search}{len(item)}:{item}".encode("utf-8")
        )
    return digest.hexdigest()


def verify_pack(path, frame, fingerprint):
    header, test_id, payload = path.read_text(encoding="ascii").splitlines()
    candidates = frame.sort_values(KEYS).copy()
    searches = candidates.groupby("search_id", sort=False)
    sizes = searches.size().to_numpy()
    candidates["position"] = searches.cumcount()
    ranked = candidates.sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    top = ranked.groupby("search_id", sort=False).cumcount().lt(10)
    expected = ranked.loc[top, "position"].to_numpy()
    dtype = (
        "u1"
        if sizes.max() <= 256
        else "<u2" if sizes.max() <= 65536 else "<u4"
    )
    decoded = np.frombuffer(
        zlib.decompress(base64.b64decode(payload, validate=True)), dtype=dtype
    )
    if header != "BOOTCAMP-TOP10-1" or test_id != fingerprint:
        raise ValueError("Упаковка относится к другому набору кандидатов")
    if (
        not np.array_equal(decoded, expected)
        or len(decoded) != np.minimum(sizes, 10).sum()
    ):
        raise ValueError("Распакованный топ-10 отличается от ранжирования CSV")
    return {
        "pairs": len(frame),
        "searches": len(sizes),
        "top_items": len(decoded),
    }


def write_submission(archive_path, output, keys, scores):
    """Сохраняет CSV по шаблону, упаковывает его и сверяет каждую позицию."""
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "submission.csv"
    top10_path = output / "submission-top10.txt"
    fingerprint = test_fingerprint(keys)
    dtype = dict.fromkeys(KEYS, "string")
    if not np.isfinite(scores).all():
        raise ValueError("В прогнозе есть неконечные значения")
    with TemporaryDirectory() as temporary:
        stage = Path(temporary)
        with ZipFile(archive_path) as archive:
            for name in (
                "pack_submission.py",
                "test.csv.gz",
                "sample_submission.csv",
            ):
                with archive.open(f"{DATA_FOLDER}/{name}") as source:
                    with (stage / name).open("wb") as destination:
                        shutil.copyfileobj(source, destination)
        template = pd.read_csv(stage / "sample_submission.csv", dtype=dtype)[
            KEYS
        ]
        aligned = template.merge(
            keys.assign(score=scores),
            on=KEYS,
            how="left",
            sort=False,
            validate="one_to_one",
        )
        if len(aligned) != len(keys) or aligned["score"].isna().any():
            raise ValueError("Прогноз должен покрывать все пары из шаблона")
        aligned.to_csv(csv_path, index=False)
        subprocess.run(
            [
                sys.executable,
                str(stage / "pack_submission.py"),
                str(csv_path),
                "--candidates",
                str(stage / "test.csv.gz"),
                "--output",
                str(top10_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    persisted = pd.read_csv(
        csv_path, dtype=dtype, float_precision="round_trip"
    )
    facts = verify_pack(top10_path, persisted, fingerprint)
    return {
        **facts,
        "csv": csv_path.as_posix(),
        "packed": top10_path.as_posix(),
        "sha256": hashlib.sha256(top10_path.read_bytes()).hexdigest(),
    }
