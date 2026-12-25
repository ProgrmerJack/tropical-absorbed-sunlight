"""Reading from public archives: one file with retries, and tokens from the environment.

Tokens and keys are read from environment variables, or from a file .env in this folder (lines NAME=value), never from the
code: EARTHDATA_TOKEN (NASA Earthdata), CEDA_TOKEN (Centre for Environmental Data Analysis), CDSAPI_KEY (Copernicus and
ECMWF data stores).
"""

import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .paths import REDUCED, ROOT

BLOCK = 1 << 20


def secret(name):
    """A token from the environment or from .env."""
    if name in os.environ:
        return os.environ[name]
    settings = ROOT / ".env"
    if settings.exists():
        for line in settings.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name:
                return value.strip().strip("\"'")
    raise SystemExit(f"{name} is not set (environment variable, or a line {name}=... in the file .env)")


def session(token=None):
    """A session that sends TOKEN; the archives of NASA pass requests on, and the token has to survive that."""
    result = requests.Session()
    result.headers["User-Agent"] = "Mozilla/5.0 (X11; Linux x86_64)"
    if token:
        result.headers["Authorization"] = f"Bearer {token}"
    return result


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(BLOCK):
            digest.update(block)
    return digest.hexdigest()


def download(address, path, connection=None, starts_with=None, checksum=None, attempts=6):
    """Fetch one file to PATH and return its sha256. An unfinished file is never left under the final name.

    A broken transfer is continued where it stopped, if the server allows it; ATTEMPTS counts those that bring nothing new.
    CHECKSUM: the sha256 that the file must have; catalogues write "1220" before it. STARTS_WITH: its first bytes.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.unlink(missing_ok=True)
    connection, failures, rejected = connection or session(), 0, 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with connection.get(address, headers=headers, stream=True, timeout=(30, 120)) as answer:
                answer.raise_for_status()
                with open(part, "ab" if have and answer.status_code == 206 else "wb") as file:
                    file.writelines(answer.iter_content(BLOCK))
        except (requests.RequestException, OSError):
            further = part.exists() and part.stat().st_size > have
            failures = 0 if further else failures + 1
            if failures == attempts:
                part.unlink(missing_ok=True)
                raise
            time.sleep(min(5 * 2**failures, 60))
            continue
        found = sha256_of(part)
        wrong = checksum and checksum.removeprefix("1220") != found
        if not wrong and (not starts_with or part.open("rb").read(len(starts_with)) == starts_with):
            part.rename(path)
            return found
        part.unlink()
        rejected += 1
        if rejected == 3:
            raise OSError(f"{address} did not send the file that was asked for")


CATALOGUE = "https://cmr.earthdata.nasa.gov/search/granules.json"


def granules(name, version=None, period=None, provider=None):
    """Files of a NASA product: title, start and address, from the catalogue of Earthdata.

    PERIOD: "first,last".
    """
    wanted = {"short_name": name, "version": version, "temporal": period, "provider": provider}
    wanted = {key: value for key, value in wanted.items() if value} | {"page_size": 2000}
    found, page = [], 1
    while True:
        answer = requests.get(CATALOGUE, params=wanted | {"page_num": page}, timeout=120)
        answer.raise_for_status()
        entries = answer.json()["feed"]["entry"]
        for entry in entries:
            links = [link["href"] for link in entry["links"] if link.get("rel", "").endswith("/data#")]
            links = [a for a in links if a.startswith("https") and not a.endswith((".met", ".xml"))]
            if links:
                found.append({"title": entry["title"], "start": entry["time_start"], "address": links[0]})
        if len(entries) < 2000:
            return sorted(found, key=lambda granule: granule["start"])
        page += 1


def granules_of_collection(identifier, period, endings):
    """Addresses of the files of a collection within PERIOD ("first,last") whose names end with one of
    ENDINGS.
    """
    wanted = {"collection_concept_id": identifier, "temporal": period, "page_size": 500}
    answer = requests.get(CATALOGUE, params=wanted, timeout=120)
    answer.raise_for_status()
    links = (link["href"] for entry in answer.json()["feed"]["entry"] for link in entry["links"])
    return [address for address in links if address.startswith("https") and address.endswith(endings)]


def read(address, connection=None, attempts=6):
    """The content of a file; a broken transfer is continued as in `download`."""
    connection, content, failures = connection or session(), b"", 0
    while True:
        have = len(content)
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with connection.get(address, headers=headers, stream=True, timeout=(30, 120)) as answer:
                answer.raise_for_status()
                content = content if answer.status_code == 206 else b""
                for block in answer.iter_content(BLOCK):
                    content += block
            return content
        except requests.RequestException:
            failures = 0 if len(content) > have else failures + 1
            if failures == attempts:
                raise
            time.sleep(min(4 * 2**failures, 60))


class RemoteFile(io.RawIOBase):
    """A file on a web server that h5py can read by byte ranges: h5py.File(RemoteFile(address)).

    Small reads go through pages that are kept. The token is sent to the first address only, not to a signed
    address that the server passes on to.
    """

    def __init__(self, address, token=None, page=1 << 18, pages_kept=48):
        self.address, self.token = address, token
        self.page, self.pages_kept = page, pages_kept
        self.pages, self.position, self.size = {}, 0, None
        self._load(0)

    def _bytes(self, first, last):
        connection = session(self.token)
        for attempt in range(8):
            try:
                headers = {"Range": f"bytes={first}-{last - 1}"}
                answer = connection.get(self.address, headers=headers, timeout=(15, 60))
                answer.raise_for_status()
                self.size = int(answer.headers["Content-Range"].split("/")[1])
                if len(answer.content) == min(last, self.size) - first:
                    return answer.content
            except (requests.RequestException, KeyError):
                if attempt == 7:
                    raise
            time.sleep(2 + 4 * attempt)
        raise OSError(f"{self.address}: unfinished answers")

    def _load(self, number):
        if number not in self.pages:
            self.pages[number] = self._bytes(number * self.page, (number + 1) * self.page)
        while len(self.pages) > self.pages_kept:
            self.pages.pop(next(iter(self.pages)))
        return self.pages[number]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer):
        wanted = max(0, min(len(buffer), self.size - self.position))
        if wanted > self.page:
            buffer[:wanted] = self._bytes(self.position, self.position + wanted)
            self.position += wanted
            return wanted
        done = 0
        while done < wanted:
            number, offset = divmod(self.position + done, self.page)
            part = self._load(number)[offset : offset + wanted - done]
            buffer[done : done + len(part)] = part
            done += len(part)
        self.position += wanted
        return wanted


def add_to_manifest(folder, entries):
    """Keep addresses and checksums of the files of a folder in its MANIFEST.json."""
    manifest = Path(folder) / "MANIFEST.json"
    stored = json.loads(manifest.read_text()) if manifest.exists() else {}
    stored.update(entries)
    manifest.write_text(json.dumps(stored, indent=1) + "\n")


# --- Earth System Grid Federation ---------------------------------------------------------------------------

ESGF_INDEX = "https://esgf-node.ornl.gov/esgf-1-5-bridge/"  # CMIP6, CMIP6Plus and input4MIPs
PIECE = 1 << 23


def esgf_files(**query):
    """{file name: (size, sha256, addresses)} of everything that the index holds for the QUERY."""
    found, start = {}, 0
    fixed = {"format": "application/solr+json", "type": "File", "limit": 300}
    while True:
        answer = session().get(ESGF_INDEX, params=fixed | {"offset": start} | query, timeout=90)
        answer.raise_for_status()
        page = answer.json()["response"]
        for entry in page["docs"]:
            addresses = [url.split("|")[0] for url in entry["url"] if "HTTPServer" in url]
            found.setdefault(entry["title"], (entry["size"], entry["checksum"][0], []))[2].extend(addresses)
        start += len(page["docs"])
        if not page["docs"] or start >= page["numFound"]:
            return found


def pangeo_catalogue():
    """Table of the CMIP6 runs in the Pangeo copy on Google Cloud: source_id, experiment_id, member_id, ...,
    zstore.
    """
    import pandas as pd

    path = REDUCED / "pangeo-cmip6.csv"
    if not path.exists():
        download("https://storage.googleapis.com/cmip6/pangeo-cmip6.csv", path)
    return pd.read_csv(path, low_memory=False)


STAC_INDEX = "https://api.stac.esgf.ceda.ac.uk/search"  # CMIP7, CMIP6Plus and CMIP6


def stac_search(collection, **wanted):
    """Datasets of a collection with the given properties: model, run, version, retracted, files (name,
    address, ...).
    """
    prefix = collection.lower()
    conditions = [
        {"op": "=", "args": [{"property": f"properties.{prefix}:{name}"}, value]}
        for name, value in wanted.items()
    ]
    query = {
        "collections": [collection],
        "limit": 250,
        "filter-lang": "cql2-json",
        "filter": {"op": "and", "args": conditions},
    }
    found = []
    while query:
        for attempt in range(5):
            try:
                answer = session().post(STAC_INDEX, json=query, timeout=60)
                answer.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(3 * (attempt + 1))
        page = answer.json()
        for item in page["features"]:
            about = item["properties"]
            files = [
                {
                    "name": name,
                    "address": asset["href"],
                    "size": asset.get("file:size"),
                    "checksum": asset.get("file:checksum") or "",
                }
                for name, asset in item["assets"].items()
                if name.endswith(".nc")
            ]
            found.append(
                {
                    "model": about[f"{prefix}:source_id"],
                    "run": about.get(f"{prefix}:variant_label") or about[f"{prefix}:member_id"],
                    "version": about["version"],
                    "retracted": about.get("retracted", False),
                    "files": files,
                }
            )
        following = [link["body"] for link in page.get("links", []) if link["rel"] == "next"]
        query = following[0] if following and page["features"] else None
    return found


def _piece(address, first, last, attempts):
    """Bytes FIRST to LAST (not included) of a file."""
    headers = {"Range": f"bytes={first}-{last - 1}"}
    for attempt in range(attempts):
        try:
            answer = session().get(address, headers=headers, timeout=(10, 60))
            answer.raise_for_status()
            if answer.status_code == 206 and len(answer.content) == last - first:
                return answer.content
            error = OSError(f"{address}: {len(answer.content)} bytes instead of {last - first}")
        except requests.RequestException as problem:
            error = problem
        time.sleep(2 + 3 * attempt)
    raise error


def esgf_download(name, entry, folder):
    """Fetch one file of `esgf_files` in pieces, from the first archive that has it, and check it against the
    catalogue.  The British archive and Globus are fast; Oak Ridge gives 0.1 MB/s a connection and comes last.
    """
    size, checksum, addresses = entry
    addresses = sorted(addresses, key=lambda a: ("ornl.gov" in a, "ucar" in a, "globus" not in a))
    if "/CMIP6/" in addresses[0]:
        british = "https://dap.ceda.ac.uk/badc/cmip6/data/CMIP6/" + addresses[0].split("CMIP6/", 1)[1]
        addresses.insert(0, british)
    path, part = Path(folder) / name, Path(folder) / f"{name}.part"
    for address in addresses * 2:  # an archive that fails now may answer the second time
        try:
            _piece(address, 0, min(size, 4096), 2)
            starts = range(0, size, PIECE)
            with ThreadPoolExecutor(4) as pool:
                pieces = pool.map(lambda a: _piece(address, a, min(size, a + PIECE), 6), starts)
                digest = hashlib.sha256()
                with open(part, "wb") as file:
                    for piece in pieces:
                        file.write(piece)
                        digest.update(piece)
        except (requests.RequestException, OSError) as error:
            print(f"  {name}: not from {address[:50]} ({type(error).__name__})", flush=True)
            continue
        if digest.hexdigest() == checksum:
            part.rename(path)
            return path, address
        print(f"  {name}: wrong checksum from {address[:50]}", flush=True)
    part.unlink(missing_ok=True)
    raise OSError(f"{name} could not be fetched")
