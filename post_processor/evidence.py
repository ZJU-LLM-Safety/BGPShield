"""Historical routing evidence for representative paths."""

import bz2
import csv
import ftplib
import gzip
import ipaddress
import itertools
import json
import lzma
import re
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import requests

from data.caida_as_org.ripe_extended import write_new

TALS = ("afrinic", "apnic", "arin", "lacnic", "ripencc")
IRR_HOST = "ftp.radb.net"


def special_asn(asn):
    return asn in (0, 112, 23456) or 64496 <= asn <= 131071 or asn >= 4200000000


def collapse_prepend(path):
    return [asn for i, asn in enumerate(path) if i == 0 or asn != path[i - 1]]


def path_evidence(path, relationships):
    path = collapse_prepend(path)
    missing, witnesses = [], []
    restrictive = None
    for index, (a, b) in enumerate(itertools.pairwise(path)):
        relation = relationships.get((a, b))
        if "23456" in (a, b):
            relation = None
        if relation is None:
            if "23456" not in (a, b):
                missing.append([a, b])
            continue
        if restrictive is not None and relation != -1:
            left, previous = restrictive
            segment = path[left : index + 2]
            witnesses.append(
                {
                    "segment": segment,
                    "relations": [previous, relation],
                    "asns": segment[1:-1],
                    "localized": index == left + 1,
                }
            )
        if relation in (-1, 0):
            restrictive = index, relation
    return missing, witnesses


def covering_vrps(table, net):
    """Retain covering prefix as well as ASN/maxLength; any complete match wins."""
    records = []
    for length, bucket in table[net.version].items():
        if length > net.prefixlen:
            continue
        shift = net.max_prefixlen - length
        address = int(net.network_address) >> shift << shift
        network = ipaddress.ip_network((net.network_address.__class__(address), length))
        for asn, max_length in sorted(bucket.get(address, ())):
            records.append({"prefix": str(network), "asn": str(asn), "max_length": max_length})
    return records


def origin_status_from_vrps(prefix, asn, covering):
    """Classify covering VRPs: any full match wins; then check origin authority.

    ``covering`` contains ROAs for this prefix or its covering parent prefixes.
    A length conflict requires at least one such ROA for the announcing ASN.
    """
    length = ipaddress.ip_network(prefix, strict=False).prefixlen
    # AS0 ROAs prohibit origination; AS0 cannot be a valid BGP origin.
    authorized = [v for v in covering if str(v["asn"]) == str(asn) and str(asn) != "0"]
    if any(length <= v["max_length"] for v in authorized):
        return "valid"
    if authorized:
        return "invalid_length"
    return "invalid_asn" if covering else "NotFound"


@lru_cache(maxsize=4)
def irr_archive_index(year):
    """List dated RADb dumps; an absent year is distinct from a failed request."""
    directory = f"/radb/dbase/archive/{year}"
    try:
        with ftplib.FTP(IRR_HOST, timeout=20) as ftp:
            ftp.login()
            names = ftp.nlst(directory)
    except (ftplib.error_perm, ftplib.error_temp) as exc:
        if re.search(r"no such|not found|does not exist", str(exc), re.IGNORECASE):
            return ()
        raise
    files = {}
    for name in names:
        match = re.fullmatch(r"radb\.db\.(\d{6}|\d{8})\.gz", Path(name).name)
        if not match:
            continue
        stamp = match.group(1)
        stamp = str(year)[:2] + stamp if len(stamp) == 6 else stamp
        day = datetime.strptime(stamp, "%Y%m%d").date()
        if day.year == year:
            files[day.isoformat()] = directory + "/" + Path(name).name
    return tuple(sorted(files.items()))


def irr_route_objects(path):
    """Stream RPSL objects, including route6 and folded attribute values."""
    attributes, current = {}, None
    with gzip.open(path, "rt", encoding="ISO-8859-1") as stream:
        for line in stream:
            if not line.strip():
                if "route" in attributes or "route6" in attributes:
                    yield attributes
                attributes, current = {}, None
                continue
            if line.startswith(("#", "%")):
                continue
            match = re.match(r"^([A-Za-z][A-Za-z0-9_-]*):\s*(.*?)\s*$", line)
            if match:
                current, value = match.groups()
                current = current.lower()
                attributes.setdefault(current, []).append(value)
            elif current is not None and line[:1] in (" ", "\t", "+"):
                attributes[current][-1] += " " + line.strip().lstrip("+").strip()
        if "route" in attributes or "route6" in attributes:
            yield attributes


def irr_table_from_file(path):
    table = {4: {}, 6: {}}
    stats = {"route_objects": 0, "parsed_objects": 0, "malformed_route_objects": 0}
    for attributes in irr_route_objects(path):
        stats["route_objects"] += 1
        kind = "route6" if "route6" in attributes else "route"
        try:
            if len(attributes[kind]) != 1 or len(attributes.get("origin", [])) != 1:
                raise ValueError("Multiple prefix or origin attributes")
            net = ipaddress.ip_network(attributes[kind][0].split("#", 1)[0].strip(), strict=False)
            match = re.fullmatch(
                r"AS(\d+)(?:\.(\d+))?", attributes["origin"][0].split("#", 1)[0].strip(), re.IGNORECASE
            )
            if not match or net.version != (6 if kind == "route6" else 4):
                raise ValueError("Invalid route/origin pair")
            asn = int(match.group(1))
            if match.group(2) is not None:
                low = int(match.group(2))
                if asn > 65535 or low > 65535:
                    raise ValueError("Invalid ASDOT origin")
                asn = asn * 65536 + low
            if not 0 <= asn <= 4294967295:
                raise ValueError("Invalid ASN")
        except (ValueError, KeyError):
            stats["malformed_route_objects"] += 1
            continue
        table[net.version].setdefault(net.prefixlen, {}).setdefault(int(net.network_address), set()).add(
            str(asn)
        )
        stats["parsed_objects"] += 1
    return table, stats["parsed_objects"] > 0 and not stats["malformed_route_objects"]


class Archives:
    """Cache dated public inputs. A failed request never establishes an absent registration."""

    def __init__(self, root, offline):
        self.root = root
        self.offline = offline
        # Keep snapshots and lookups scoped to a single run and cache directory.
        self.vrps = lru_cache(maxsize=2)(self.vrps)
        self.irr = lru_cache(maxsize=2)(self.irr)
        self.registry = lru_cache(maxsize=1)(self.registry)
        self.allocation = lru_cache(maxsize=200000)(self.allocation)
        self.origin = lru_cache(maxsize=200000)(self.origin)

    def fetch(self, path, url, allow_missing=False):
        if path.exists():
            return path
        if self.offline:
            raise FileNotFoundError(path)
        response = requests.get(url, timeout=120)
        if allow_missing and response.status_code == 404:
            return None
        response.raise_for_status()
        write_new(path, response.content)
        return path

    def relationships(self, day):
        directory = self.root / "relationships"
        base = "https://publicdata.caida.org/datasets/as-relationships/serial-1/"
        if self.offline:
            dates = [p.name[:8] for p in directory.glob("????????.as-rel.txt.bz2")]
        else:
            response = requests.get(base, timeout=60)
            response.raise_for_status()
            dates = re.findall(r'href="(\d{8})\.as-rel\.txt\.bz2"', response.text)
        limit = day.strftime("%Y%m%d")
        for stamp in sorted(set(dates), reverse=True):
            if stamp >= limit:
                continue
            name = stamp + ".as-rel.txt.bz2"
            path = self.fetch(directory / name, base + name)
            edges = {}
            with bz2.open(path, "rt") as stream:
                for line in stream:
                    if line.startswith("#"):
                        match = re.search(r"source:topology\|[^|]+\|(\d{8})\|", line)
                        if match and match[1] >= limit:
                            break
                        continue
                    a, b, relation = line.strip().split("|")[:3]
                    edges[a, b] = int(relation)
                    edges[b, a] = -int(relation)
                else:
                    if edges:
                        return edges, stamp
        raise ValueError(f"No eligible AS relationships before {day}")

    def vrps(self, day):
        table = {4: {}, 6: {}}
        complete = True
        stamp = day.strftime("%Y/%m/%d")
        for ta in TALS:
            folder = self.root / "rpki" / ta / stamp
            base = f"https://ftp.ripe.net/rpki/{ta}.tal/{stamp}/"
            names = ("roas.csv.xz", "roas.csv")
            path = next((folder / name for name in names if (folder / name).is_file()), None)
            if path is None:
                if self.offline or (folder / "MISSING").exists():
                    complete = False
                    continue
                for name in names:
                    path = self.fetch(folder / name, base + name, allow_missing=True)
                    if path is not None:
                        break
                if path is None:
                    write_new(folder / "MISSING", b"")
                    complete = False
                    continue
            opener = lzma.open if path.suffix == ".xz" else open
            with opener(path, "rt") as stream:
                records = csv.DictReader(stream)
                if not {"ASN", "IP Prefix", "Max Length"}.issubset(records.fieldnames or []):
                    raise ValueError(f"Invalid VRP archive {path}")
                count = 0
                for row in records:
                    net = ipaddress.ip_network(row["IP Prefix"].strip(), strict=False)
                    asn = int(row["ASN"].strip().upper().removeprefix("AS"))
                    maximum = int(row["Max Length"].strip() or net.prefixlen)
                    table[net.version].setdefault(net.prefixlen, {}).setdefault(
                        int(net.network_address), set()
                    ).add((asn, maximum))
                    count += 1
                if not count:
                    complete = False
                    continue
        return table, complete

    def irr(self, day):
        directory = self.root / "irr"
        for offset in range(16):
            stamp = day - timedelta(days=offset)
            path = directory / f"radb-{stamp:%Y%m%d}.db.gz"
            if path.exists():
                return irr_table_from_file(path)
            if self.offline:
                continue
            remote = dict(irr_archive_index(stamp.year)).get(stamp.isoformat())
            if remote:
                from tempfile import NamedTemporaryFile

                directory.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=directory, delete=False) as stream:
                    temp = Path(stream.name)
                    try:
                        with ftplib.FTP(IRR_HOST, timeout=120) as ftp:
                            ftp.login()
                            ftp.retrbinary("RETR " + remote, stream.write)
                        stream.close()
                        result = irr_table_from_file(temp)
                        temp.replace(path)
                        return result
                    finally:
                        temp.unlink(missing_ok=True)
        if self.offline:
            return {4: {}, 6: {}}, False
        return {4: {}, 6: {}}, True

    def registry(self):
        ranges = []
        for number in (1, 2):
            name = f"as-numbers-{number}.csv"
            path = self.fetch(
                self.root / "iana" / name, "https://www.iana.org/assignments/as-numbers/" + name
            )
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    if row["Description"].startswith("See Sub-registry"):
                        continue
                    numbers = row["Number"].split("-")
                    ranges.append(
                        (
                            int(numbers[0]),
                            int(numbers[-1]),
                            row["Description"],
                            row["Registration Date"].strip(),
                        )
                    )
        return ranges

    def allocation(self, asn, day):
        number = int(asn)
        if special_asn(number):
            return "reserved"
        matches = [row for row in self.registry() if row[0] <= number <= row[1]]
        if matches:
            _, _, description, registered = min(matches, key=lambda row: row[1] - row[0])
            effective = (len(registered) == 10 and registered <= day.isoformat()) or (
                len(registered) == 7 and registered < day.isoformat()[:7]
            )
            if description.startswith("Assigned by ") and effective:
                return "assigned"
        cutoff = (day - timedelta(days=1)).isoformat()
        path = self.fetch(
            self.root / "iana" / cutoff / f"{number}.json",
            f"https://stat.ripe.net/data/allocation-history/data.json?resource=AS{number}&starttime=1990-01-01T00:00:00&endtime={day}",
        )
        data = json.loads(path.read_text())["data"]["results"]
        intervals = []
        for record in data.get("IANA", []):
            numbers = re.findall(r"\d+", record["resource"])
            first, last = int(numbers[0]), int(numbers[-1])
            status = record["status"].strip().lower()
            if first <= number <= last and status not in ("iana", "the iana"):
                for interval in record["timelines"]:
                    if interval["starttime"][:10] <= cutoff <= interval["endtime"][:10]:
                        intervals.append((last - first, status))
        if not intervals:
            return "NotFound"
        width = min(intervals)[0]
        states = {state for size, state in intervals if size == width}
        if len(states) != 1:
            return "QueryError"
        if states.pop() in ("unallocated", "reserved", "reserved for private use"):
            return "reserved" if matches else "NotFound"
        return "assigned"

    def origin(self, prefix, asn, day):
        cutoff = day - timedelta(days=1)
        net = ipaddress.ip_network(prefix, strict=False)
        table, complete = self.vrps(cutoff)
        covering = covering_vrps(table, net)
        state = origin_status_from_vrps(prefix, asn, covering)
        # A matching authorization is conclusive even when a daily archive is missing.
        if state == "valid" or (complete and state != "NotFound"):
            return state, "-", sorted({record["asn"] for record in covering})
        state = "NotFound"
        table, complete = self.irr(cutoff)
        for length, records in sorted(table[net.version].items(), reverse=True):
            if length <= net.prefixlen:
                shift = net.max_prefixlen - length
                origins = records.get(int(net.network_address) >> shift << shift)
                if origins:
                    status = "Valid" if asn in origins else "Invalid"
                    if not complete and status != "Valid":
                        status = "QueryError"
                    return state, status, sorted(origins)
        return state, "Not Found" if complete else "QueryError", []
