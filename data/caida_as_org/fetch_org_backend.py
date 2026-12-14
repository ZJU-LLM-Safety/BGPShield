"""Load dated CAIDA organizations and RIPE holder identities."""

import gzip
import json
import re
from datetime import datetime
from pathlib import Path

from .identity import identity_policy
from .ripe_extended import (
    download,
    enrich_ripe,
    load_ripe_extended,
    validate_date,
    write_new,
)

SCRIPT_DIR = Path(__file__).resolve().parent
CACHE_DIR = SCRIPT_DIR / "cache"
OUTPUT_DIR = SCRIPT_DIR / "fetched_data"
SUPPLEMENT_DIR = CACHE_DIR / "ripe_extended"
CAIDA_URL = "https://publicdata.caida.org/datasets/as-organizations/"


def get_archive_list(refresh=False, *, allow_download=True):
    """Reuse the existing catalogue; refreshing writes a new versioned catalogue."""
    indexes = sorted((CACHE_DIR / "indexes_v2").glob("*.json"), reverse=True)
    if not refresh:
        for path in indexes + [CACHE_DIR / "time2url"]:
            if not path.exists():
                continue
            try:
                value = json.loads(path.read_text())
                dates = [validate_date(d) for d in value]
                if dates:
                    return {d: CAIDA_URL + d + ".as-org2info.txt.gz" for d in dates}
            except (ValueError, TypeError):
                continue
    if not allow_download:
        raise FileNotFoundError("No valid cached CAIDA archive catalogue")
    listing = download(CAIDA_URL).decode("utf-8")
    dates = sorted(set(re.findall(r'href="(\d{8})\.as-org2info\.txt\.gz"', listing)))
    if not dates:
        raise ValueError("No CAIDA organization snapshots in archive catalogue")
    result = {validate_date(d): CAIDA_URL + d + ".as-org2info.txt.gz" for d in dates}
    payload = json.dumps(result, indent=2, sort_keys=True).encode()
    stamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    write_new(CACHE_DIR / "indexes_v2" / (stamp + ".json"), payload)
    return result


def download_and_unzip(t, url, *, allow_download=True):
    t = validate_date(t)
    target = OUTPUT_DIR / (t + ".as-org2info.txt")
    if target.exists():
        return t, target
    if not allow_download:
        raise FileNotFoundError(f"CAIDA snapshot not cached: {target}")
    if url != CAIDA_URL + t + ".as-org2info.txt.gz":
        raise ValueError("Unexpected CAIDA snapshot URL: " + url)
    body = gzip.decompress(download(url))
    if b"# format:org_id|" not in body or b"# format:aut|" not in body:
        raise ValueError("Downloaded archive lacks CAIDA organization/ASN schemas")
    write_new(target, body)
    return t, target


def load_as_org_file(filepath):
    """Parse by section schema: historical ASN records can have only five fields."""
    as_info = {}
    org_info = {}
    fields = None
    kind = None
    with open(filepath, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            line = line.strip()
            if line.startswith("# format:"):
                fields = line.split(":", 1)[1].split("|")
                if fields[0] == "aut" and {"aut", "changed", "aut_name", "org_id", "source"}.issubset(
                    fields
                ):
                    kind = "as"
                elif (
                    fields[0] == "org_id"
                    and {"org_id", "changed", "country", "source"}.issubset(fields)
                    and ("org_name" in fields or "name" in fields)
                ):
                    kind = "org"
                else:
                    raise ValueError(f"Unsupported CAIDA schema: {line}")
                continue
            if not line or line.startswith("#"):
                continue
            values = line.split("|")
            if fields is None or len(values) != len(fields):
                raise ValueError(f"CAIDA record/schema mismatch at {filepath}:{line_number}")
            record = dict(zip(fields, values))
            if kind == "as":
                key = record.pop("aut")
                if not key.isdigit():
                    raise ValueError(f"Invalid ASN at {filepath}:{line_number}")
                record.setdefault("opaque_id", "")
                target = as_info
            else:
                key = record.pop("org_id")
                if "org_name" in record:
                    record["name"] = record.pop("org_name")
                target = org_info
            if key in target and record["changed"] < target[key]["changed"]:
                continue
            target[key] = record
    if not as_info or not org_info:
        raise ValueError(f"CAIDA snapshot lacks ASN or organization records: {filepath}")
    return as_info, org_info


def archive_creation_day(filepath):
    with Path(filepath).open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("# file creation time:"):
                created = datetime.strptime(line.split(":", 1)[1].strip(), "%Y-%m-%d %H:%M:%S")
                return created.strftime("%Y%m%d")
            if not line.startswith("#"):
                break
    return None


def load_snapshot(day, offline=False):
    """Use the most recent eligible observation of each ASN before the UTC event date."""
    from datetime import timedelta

    cutoff = day.strftime("%Y%m%d")
    archive_limit = (day - timedelta(days=1)).strftime("%Y%m%d")
    index = get_archive_list(refresh=not offline, allow_download=not offline)
    merged_as = {}
    for stamp in sorted(index, reverse=True):
        if stamp > archive_limit:
            continue
        _, path = download_and_unzip(stamp, index[stamp], allow_download=not offline)
        created = archive_creation_day(path)
        if created is None or created > archive_limit:
            continue
        as_records, org_records = load_as_org_file(path)
        if any(
            re.fullmatch(r"\d{8}", r["changed"]) and r["changed"] > archive_limit
            for records in (as_records, org_records)
            for r in records.values()
        ):
            continue
        for asn, record in as_records.items():
            if asn not in merged_as:
                merged_as[asn] = dict(record, caida_snapshot=stamp)
    if not merged_as:
        raise ValueError(f"No CAIDA organizations available before {cutoff}")
    if identity_policy(cutoff) == "opaque":
        supplement = load_ripe_extended(archive_limit, SUPPLEMENT_DIR, allow_download=not offline)
        merged_as = enrich_ripe(merged_as, supplement, include_unmapped=True)
    for record in merged_as.values():
        record["identity_as_of"] = cutoff
    return merged_as
