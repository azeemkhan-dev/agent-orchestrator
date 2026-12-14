"""Download a BEIR dataset zip into data/beir/<name>/ with safe extraction.

    python scripts/download_beir.py scifact
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
ALLOWED = {"scifact", "nfcorpus", "fiqa", "arguana", "scidocs"}
MAX_UNPACKED_BYTES = 2 * 1024**3


def safe_extract(archive: zipfile.ZipFile, target: Path) -> None:
    """Refuse absolute paths, `..` segments and zip bombs before extracting anything."""
    root = target.resolve()
    total = 0
    for member in archive.infolist():
        destination = (root / member.filename).resolve()
        if not destination.is_relative_to(root):
            raise ValueError(f"unsafe path in archive: {member.filename}")
        total += member.file_size
    if total > MAX_UNPACKED_BYTES:
        raise ValueError(f"archive unpacks to {total} bytes; refusing")
    archive.extractall(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(ALLOWED))
    parser.add_argument("--data-dir", default="data/beir")
    args = parser.parse_args()

    target = Path(args.data_dir)
    if (target / args.name / "corpus.jsonl").exists():
        print(f"{args.name} is already in {target / args.name}")
        return
    url = BASE_URL.format(name=args.name)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / f"{args.name}.zip"
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=120) as response, zip_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        print(f"downloaded {zip_path.stat().st_size:,} bytes")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as archive:
            safe_extract(archive, target)
    print(f"extracted to {target / args.name}")


if __name__ == "__main__":
    main()
