#!/usr/bin/env python3
"""Explain each route change and summarize linked events within a UTC bucket."""

import json
import math
import sys
from pathlib import Path

import click
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anomaly_detector.run import run_options, save_csv


def origin_status(rpki, irr):
    if rpki == "valid":
        return "Valid"
    if rpki in ("invalid_asn", "invalid_length"):
        return "Invalid"
    if rpki in ("NotFound", "unknown") and irr in ("Valid", "Invalid", "Not Found"):
        return irr
    return None


def classify_change(row):
    statuses = [origin_status(row[f"origin_rpki_{side}"], row[f"origin_irr_{side}"]) for side in (1, 2)]
    origins = [row[f"diff_path_{side}"].split()[-1] for side in (1, 2)]
    contrast = "Invalid" in statuses and any(status in ("Valid", "Not Found") for status in statuses)
    different = origins[0] != origins[1] and row["origin_same_org"] == "different"
    reasons = []
    if different and contrast:
        reasons.append("Origin Change")
    if (
        different
        and statuses == ["Invalid", "Invalid"]
        and row["origin_reference_org_1"] == "different"
        and row["origin_reference_org_2"] == "same"
    ):
        reasons.append("Origin Change (potential fix)")
    paths = [json.loads(row[f"path_evidence_{side}"]) for side in (1, 2)]
    if any(path["witnesses"] for path in paths):
        reasons.append("Route Leak")
    if math.isinf(float(row["diff"])) or any(
        "reserved" in path["allocations"].values() for path in paths
    ):
        reasons.append("Path Manipulation")
    if row["origin_same_org"] == "same" and contrast:
        reasons.append("ROA Misconfiguration")
    if not reasons and any(path["missing"] for path in paths):
        reasons.append("Weak Path Tampering")
    return reasons


@click.command()
@run_options
def summarize(routes, metrics, alarms, date, model, dimension):
    frame = pd.read_csv(alarms / "flags.csv", dtype=str, keep_default_na=False)
    frame["patterns"] = [json.dumps(classify_change(row)) for row in frame.to_dict("records")]
    events = []
    for (window, group), rows in frame.groupby(["detect_time", "group_id"]):
        times = pd.to_datetime(pd.to_numeric(rows.timestamp), unit="s", utc=True)
        candidates = set()
        for value in rows.culprit.unique():
            for side in json.loads(value):
                if isinstance(side, list):
                    candidates.update(side)
        patterns = {pattern for value in rows.patterns for pattern in json.loads(value)}
        events.append(
            {
                "detect_time": window,
                "group_id": group,
                "start": times.min(),
                "end": times.max(),
                "prefixes": json.dumps(sorted(set(rows.prefix1) | set(rows.prefix2))),
                "responsible_asns": json.dumps(sorted(candidates, key=int)),
                "patterns": json.dumps(sorted(patterns)),
                "changes": len(rows),
            }
        )
    save_csv(frame, alarms / "changes.csv")
    save_csv(
        pd.DataFrame(
            events,
            columns=[
                "detect_time",
                "group_id",
                "start",
                "end",
                "prefixes",
                "responsible_asns",
                "patterns",
                "changes",
            ],
        ),
        alarms / "summary.csv",
    )
    click.echo(alarms / "summary.csv")


if __name__ == "__main__":
    summarize()
