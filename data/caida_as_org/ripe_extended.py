"""Dated RIPE extended delegated statistics, used only for missing holder IDs."""

import bz2
import hashlib
import itertools
import os
import re
import tempfile
import urllib.error
import urllib.request
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

BASE_URL = "https://ftp.ripe.net/pub/stats/ripencc/"


def validate_date(value):
    value = str(value)
    if len(value) != 8 or not value.isdigit():
        raise ValueError(f"Expected YYYYMMDD, got {value!r}")
    datetime.strptime(value, "%Y%m%d")
    return value


def write_new(path, content):
    """Atomically install a new cache file, never replace an existing raw file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        try:
            os.link(str(temporary), str(path))
        except FileExistsError:
            if path.read_bytes() != content:
                raise FileExistsError(f"Refusing to replace different cached data: {path}")
    finally:
        temporary.unlink()


def download(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()


@dataclass(frozen=True)
class RipeSnapshot:
    date: str
    starts: tuple
    ends: tuple
    opaque_ids: tuple
    path: str
    source_url: str
    source_sha256: str
    asn_records: int
    opaque_format: str

    def lookup(self, asn):
        asn = int(asn)
        index = bisect_right(self.starts, asn) - 1
        if index >= 0 and asn < self.ends[index]:
            return self.opaque_ids[index]
        return ""


def parse_ripe_extended(path, snapshot_date):
    """Validate date, ASN summary count and nonoverlapping allocated intervals."""
    snapshot_date = validate_date(snapshot_date)
    path = Path(path)
    body = path.read_bytes()
    if path.suffix == ".bz2":
        body = bz2.decompress(body)  # also verifies compressed integrity
    elif body.startswith(b"BZh"):
        body = bz2.decompress(body)
    intervals = []
    declared = None
    actual = 0
    header_date = None
    for line_number, line in enumerate(body.decode("utf-8").splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        v = line.split("|")
        if v[0] in ("2", "2.3"):
            if len(v) < 7 or v[1] != "ripencc":
                raise ValueError("Invalid RIPE extended header")
            if header_date is not None:
                raise ValueError("Duplicate RIPE extended header")
            header_date = v[5]
            continue
        if len(v) >= 6 and v[0] == "ripencc" and v[2] == "asn" and v[-1] == "summary":
            if declared is not None:
                raise ValueError("Duplicate RIPE ASN summary")
            declared = int(v[4])
            continue
        if len(v) < 3 or v[2] != "asn":
            continue
        if v[0] != "ripencc" or len(v) < 7:
            raise ValueError(f"Malformed ASN record at line {line_number}")
        start, count = int(v[3]), int(v[4])
        if start < 0 or count <= 0 or start + count > 2**32:
            raise ValueError(f"Invalid ASN interval at line {line_number}")
        actual += 1
        if v[6] not in ("allocated", "assigned") or len(v) < 8 or not v[7]:
            continue
        if v[5] not in ("", "00000000") and validate_date(v[5]) > snapshot_date:
            raise ValueError("ASN allocation date is after the requested snapshot")
        intervals.append((start, start + count, v[7]))
    if header_date != snapshot_date:
        raise ValueError(f"RIPE snapshot date {header_date} does not match {snapshot_date}")
    if declared is None or actual != declared:
        raise ValueError(f"Truncated/mismatched RIPE ASN summary: {actual} vs {declared}")
    # RIPE's published transition made opaque IDs the default on 2016-02-03.
    # Older valid archives may contain no holder IDs; never fill them from today.
    if not intervals and snapshot_date >= "20160203":
        raise ValueError("No nonempty RIPE opaque IDs in the extended snapshot")
    intervals.sort()
    if any(a[1] > b[0] for a, b in itertools.pairwise(intervals)):
        raise ValueError("Overlapping RIPE holder intervals; refusing ambiguous identities")
    return RipeSnapshot(
        snapshot_date,
        tuple(v[0] for v in intervals),
        tuple(v[1] for v in intervals),
        tuple(v[2] for v in intervals),
        str(path.resolve()),
        BASE_URL + snapshot_date[:4] + "/delegated-ripencc-extended-" + snapshot_date + ".bz2",
        hashlib.sha256(path.read_bytes()).hexdigest(),
        actual,
        "extended_with_opaque" if intervals else "historical_without_opaque",
    )


def load_ripe_extended(snapshot_date, cache_dir, *, path=None, allow_download=True):
    date = validate_date(snapshot_date)
    if path is not None:
        body = Path(path).read_bytes()
        if body.startswith(b"BZh"):
            body = bz2.decompress(body)
        headers = [
            line.split("|")
            for line in body.decode().splitlines()
            if line.startswith(("2|ripencc|", "2.3|ripencc|"))
        ]
        if len(headers) != 1 or len(headers[0]) < 7:
            raise ValueError("Invalid RIPE archive header")
        observed = validate_date(headers[0][5])
        if observed > date:
            raise ValueError("RIPE snapshot is after the requested cutoff")
        return parse_ripe_extended(path, observed)
    target = Path(cache_dir) / ("delegated-ripencc-extended-" + date + ".bz2")
    if not target.exists():
        if not allow_download:
            cached = []
            for candidate in Path(cache_dir).glob("delegated-ripencc-extended-*.bz2"):
                match = re.fullmatch(r"delegated-ripencc-extended-(\d{8})\.bz2", candidate.name)
                if match and match[1] <= date:
                    cached.append((match[1], candidate))
            if cached:
                observed, candidate = max(cached)
                return parse_ripe_extended(candidate, observed)
            raise FileNotFoundError(f"No cached RIPE historical supplement on/before {date}")
        url = BASE_URL + date[:4] + "/" + target.name
        try:
            content = download(url)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            previous = (datetime.strptime(date, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
            cached_previous = Path(cache_dir) / ("delegated-ripencc-extended-" + previous + ".bz2")
            if cached_previous.exists():
                return parse_ripe_extended(cached_previous, previous)
            # Only absence of the requested date triggers an archive search.
            # Corruption/network errors never silently substitute another source.
            listing = download(BASE_URL).decode()
            years = sorted(
                {y for y in re.findall(r'href="(\d{4})/"', listing) if y <= date[:4]}, reverse=True
            )
            for year in years:
                listing = download(BASE_URL + year + "/").decode()
                days = sorted(
                    {
                        d
                        for d in re.findall(r'href="delegated-ripencc-extended-(\d{8})\.bz2"', listing)
                        if d < date
                    },
                    reverse=True,
                )
                for observed in days:
                    return load_ripe_extended(observed, cache_dir, allow_download=True)
            raise FileNotFoundError(f"No RIPE extended archive on/before {date}") from error
        # Validate the entire archive before installing it in the persistent cache.
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".bz2", dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        try:
            parse_ripe_extended(temporary, date)
            write_new(target, content)
        finally:
            temporary.unlink()
    return parse_ripe_extended(target, date)


def enrich_ripe(as_info, snapshot, *, include_unmapped=False):
    """Copy records, preserve CAIDA values, and annotate supplemental provenance."""
    records = dict(as_info)
    if include_unmapped:
        for start, end, opaque in zip(snapshot.starts, snapshot.ends, snapshot.opaque_ids):
            for asn in range(start, end):
                key = str(asn)
                if key not in records:
                    records[key] = {
                        "changed": "",
                        "aut_name": "",
                        "org_id": "",
                        "opaque_id": "",
                        "source": "RIPE",
                        "caida_snapshot": "",
                        "record_origin": "ripe_extended_only",
                    }
    result = {}
    for asn, original in records.items():
        record = dict(original)
        opaque = record.get("opaque_id", "")
        record["opaque_id_caida"] = opaque
        record["opaque_id_source"] = "caida" if opaque else "missing"
        if record.get("source", "").upper() == "RIPE":
            supplement = snapshot.lookup(asn)
            record["ripe_opaque_id"] = supplement
            record["ripe_snapshot"] = snapshot.date
            record["ripe_source_url"] = snapshot.source_url
            record["ripe_source_sha256"] = snapshot.source_sha256
            record["ripe_opaque_format"] = snapshot.opaque_format
            caida_date = record.get("caida_snapshot", "")
            newer = bool(caida_date and snapshot.date > caida_date)
            disagreement = bool(opaque and supplement and opaque != supplement)
            record["opaque_id_conflict"] = disagreement and not newer
            record["opaque_id_superseded"] = disagreement and newer
            # Different dates can reflect a changed identifier/holder, not a
            # same-time conflict. Keep the older raw value as provenance.
            if supplement and (not opaque or newer):
                record["opaque_id"] = supplement
                record["opaque_id_source"] = "ripe_extended"
        result[str(asn)] = record
    return result
