#!/usr/bin/env python3
"""Threshold route changes using only preceding UTC buckets."""

import click
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

if __package__:
    from .run import run_options, save_csv
    from .utils import event_aggregate
else:
    from run import run_options, save_csv
    from utils import event_aggregate

PREFIX = ["prefix1", "prefix2"]


def forwarder_threshold(reference):
    counts = reference.groupby(PREFIX).forwarder.nunique().to_numpy()
    if counts.min() == counts.max():
        return float(counts[0])
    grid = np.linspace(counts.min(), counts.max(), 500)
    cdf = np.cumsum(gaussian_kde(counts)(grid))
    distance = np.abs(cdf / cdf[-1] - (grid - grid.min()) / np.ptp(grid))
    return float(grid[distance.argmax()])


def window(reference, current):
    if reference.empty or current.empty:
        return None, None, None
    reference = reference[np.isfinite(reference.diff_balance)].drop_duplicates(
        PREFIX + ["forwarder", "diff_path_1", "diff_path_2"]
    )
    if reference.empty:
        return None, None, None
    values = reference.diff_balance
    trimmed = values[values <= values.quantile(0.997)]
    threshold = trimmed.mean() + 4 * trimmed.std(ddof=0)
    minimum = forwarder_threshold(reference)
    significant = current[current.diff_balance > threshold].sort_values(
        "diff_balance", ascending=False, kind="stable"
    )
    significant = significant.drop_duplicates(PREFIX + ["forwarder"])
    events = {key: frame for key, frame in significant.groupby(PREFIX) if len(frame) > minimum}
    return threshold, minimum, event_aggregate(events) if events else None


def buckets(routes, metrics, minutes):
    groups = {}
    for route_file in sorted(routes.glob("*.csv")):
        path = metrics / f"{route_file.stem}.bm.csv"
        frame = pd.read_csv(path, dtype={name: str for name in (
            "forwarder", "path1", "path2", "diff_path_1", "diff_path_2"
        )})
        if frame.empty:
            continue
        if "metric_version" not in frame or not frame.metric_version.eq("representative_max_min_v1").all():
            raise click.ClickException(f"Regenerate outdated scores in {path}")
        if not (frame.aligned_count > 0).all() or frame["diff"].isna().any():
            raise click.ClickException(f"Invalid alignment in {path}")
        frame["diff_balance"] = frame["diff"] / frame.aligned_count
        # Collector files may straddle a detection window boundary.
        timestamps = pd.to_datetime(pd.to_numeric(frame.timestamp), unit="s", utc=True)
        for start, rows in frame.groupby(timestamps.dt.floor(f"{minutes}min")):
            groups.setdefault(start, []).append(rows)
    if not groups:
        return
    for start in pd.date_range(min(groups), max(groups), freq=f"{minutes}min"):
        frames = groups.pop(start, [])
        yield start, pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@click.command()
@run_options
@click.option("--ref-buckets", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--bucket-minutes", type=click.IntRange(1, 1440), default=60, show_default=True)
def report(routes, metrics, alarms, date, model, dimension, ref_buckets, bucket_minutes):
    from collections import deque

    history = deque(maxlen=ref_buckets)
    info = []
    for start, frame in buckets(routes, metrics, bucket_minutes):
        label = start.strftime("%Y%m%d%H%M")
        if history:
            threshold, minimum, events = window(pd.concat(history, ignore_index=True), frame)
            filename = ""
            if events is not None:
                events["detect_time"] = label
                filename = f"{label}.alarms.csv"
                save_csv(events, alarms / filename)
            info.append(
                {"detect_time": label, "metric_th": threshold, "forwarder_th": minimum, "file": filename}
            )
        history.append(frame)
    save_csv(
        pd.DataFrame(info, columns=["detect_time", "metric_th", "forwarder_th", "file"]),
        alarms / "windows.csv",
    )


if __name__ == "__main__":
    report()
