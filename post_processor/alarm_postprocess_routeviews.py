#!/usr/bin/env python3
"""Attach historical evidence to the detector's representative paths."""

import json
import sys
from pathlib import Path

import click
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anomaly_detector.run import ROOT, run_options, save_csv
from data.caida_as_org.fetch_org_backend import load_snapshot
from data.caida_as_org.identity import identity_key
from post_processor.evidence import Archives, path_evidence


def collect(row, archives, organizations, relationships):
    day = pd.to_datetime(float(row["timestamp"]), unit="s", utc=True).date()
    keys = []
    flags = {}
    for side in (1, 2):
        path = row[f"diff_path_{side}"].split()
        if not path or not all(asn.isdecimal() for asn in path):
            raise ValueError("Expected a concrete representative path")
        origin = path[-1]
        key = identity_key(origin, organizations)
        keys.append(key)
        missing, witnesses = path_evidence(path, relationships)
        allocations = {asn: archives.allocation(asn, day) for asn in dict.fromkeys(path)}
        rpki, irr, references = archives.origin(row[f"prefix{side}"], origin, day)
        reference_keys = {identity_key(a, organizations) for a in references if a != "0"}
        association = "-"
        if reference_keys and (
            rpki in ("invalid_asn", "invalid_length") or (rpki in ("NotFound", "unknown") and irr == "Invalid")
        ):
            association = "same" if key in reference_keys else "different"
        flags[f"origin_rpki_{side}"] = rpki
        flags[f"origin_irr_{side}"] = irr
        flags[f"origin_reference_org_{side}"] = association
        flags[f"path_evidence_{side}"] = json.dumps(
            {
                "missing": missing,
                "witnesses": witnesses,
                "allocations": allocations,
                "reference_asns": references,
            }
        )
    flags["origin_same_org"] = "same" if keys[0] == keys[1] else "different"
    return flags


@click.command()
@run_options
@click.option("--cache-dir", type=click.Path(path_type=Path), default=ROOT / "post_processor" / "cache")
@click.option("--offline", is_flag=True, help="Use cached historical archives only.")
def postprocess(routes, metrics, alarms, date, model, dimension, cache_dir, offline):
    windows = pd.read_csv(alarms / "windows.csv", dtype=str, keep_default_na=False)
    files = [alarms / name for name in windows.file if name]
    if not files:
        save_csv(pd.DataFrame(columns=["detect_time", "group_id"]), alarms / "flags.csv")
        return
    frame = pd.concat(
        [pd.read_csv(file, dtype=str, keep_default_na=False) for file in files], ignore_index=True
    )
    start = pd.to_datetime(pd.to_numeric(frame.timestamp).min(), unit="s", utc=True).date()
    archives = Archives(cache_dir, offline)
    organizations = load_snapshot(start, offline)
    relationships, stamp = archives.relationships(start)
    flags = pd.DataFrame(
        [collect(row, archives, organizations, relationships) for row in frame.to_dict("records")]
    )
    flags["relationship_snapshot"] = stamp
    save_csv(pd.concat([frame, flags], axis=1), alarms / "flags.csv")


if __name__ == "__main__":
    postprocess()
