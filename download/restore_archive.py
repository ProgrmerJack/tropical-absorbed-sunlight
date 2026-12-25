"""Download the input data of the paper from Zenodo and unpack them under data/.

Two records are read: the archive of the paper, and a small one with what derives from the reanalysis JRA-3Q, which has a
licence of its own (data/README.md).

Every file is checked against SHA256SUMS before it is unpacked. A run that was interrupted can be started again: sources that are
already unpacked are skipped, partly downloaded files are continued.

Usage:  python download/restore_archive.py                 all sources
        python download/restore_archive.py NAME [NAME ...]  single sources, e.g. extract_amip_piforcing
        python download/restore_archive.py --list           names and sizes
"""

import hashlib
import sys
import tarfile
import time
from pathlib import Path

import requests

RECORDS = ("25638177", "25629236")  # doi:10.5281/zenodo.25638177 and doi:10.5281/zenodo.25629236
API = "https://zenodo.org/api/records/{}/files"
ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "data" / "downloads"  # emptied file by file
CHUNK = 1 << 20


def files_of(record):
    """Name -> (size in bytes, address) of every file of a record."""
    answer = requests.get(API.format(record), timeout=60)
    answer.raise_for_status()
    return {f["key"]: (f["size"], f["links"]["content"]) for f in answer.json()["entries"]}


def checksums(address):
    """Name -> sha256 from the file SHA256SUMS of a record."""
    answer = requests.get(address, timeout=60)
    answer.raise_for_status()
    return {
        name: digest for digest, name in (line.split() for line in answer.text.splitlines() if line.strip())
    }


def archives():
    """Name -> (size, address, sha256) of the tar files with input data in both records."""
    found = {}
    for record in RECORDS:
        files = files_of(record)
        expected = checksums(files["SHA256SUMS"][1])
        for name, (size, address) in files.items():
            if name.startswith("data_") and name.endswith(".tar"):
                if name in found:
                    raise SystemExit(f"{name} is in both records")
                found[name] = (size, address, expected[name])
    return dict(sorted(found.items()))


def download(name, size, address, tries=10):
    """Download one file; a partial file is continued."""
    path = DOWNLOADS / name
    for attempt in range(tries):
        have = path.stat().st_size if path.exists() else 0
        if have == size:
            return path
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(address, headers=headers, stream=True, timeout=(30, 120)) as answer:
                answer.raise_for_status()
                mode = "ab" if have and answer.status_code == 206 else "wb"
                with open(path, mode) as out:
                    for block in answer.iter_content(CHUNK):
                        out.write(block)
        except requests.RequestException as error:
            print(f"  {name}: {type(error).__name__}, trying again", flush=True)
            time.sleep(10 * (attempt + 1))
    raise SystemExit(f"{name}: download failed {tries} times")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def unpack(path):
    """Unpack one archive; members outside data/ are refused."""
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.name.startswith("data/") or ".." in Path(member.name).parts:
                raise SystemExit(f"unexpected member {member.name} in {path.name}")
        archive.extractall(ROOT, filter="data")


def source_name(file_name):
    """data_extract_abc.part1of2.tar -> extract_abc"""
    return file_name.removeprefix("data_").removesuffix(".tar").split(".part")[0]


def main():
    available = archives()
    wanted = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--list" in sys.argv:
        for name, (size, _, _) in available.items():
            print(f"{source_name(name):45s} {size / 1e6:10.1f} MB")
        return
    unknown = set(wanted) - {source_name(name) for name in available}
    if unknown:
        raise SystemExit(f"not in the archive: {', '.join(sorted(unknown))}; see --list")
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    for name, (size, address, expected) in available.items():
        if wanted and source_name(name) not in wanted:
            continue
        marker = DOWNLOADS / f"{name}.unpacked"
        if marker.exists() and marker.read_text().strip() == expected:
            print(f"{name}: is there")
            continue
        print(f"{name}: {size / 1e6:.1f} MB", flush=True)
        path = download(name, size, address)
        if sha256(path) != expected:
            path.unlink()
            raise SystemExit(f"{name}: wrong checksum, start again")
        unpack(path)
        path.unlink()
        marker.write_text(expected + "\n")
    print("done")


if __name__ == "__main__":
    main()
