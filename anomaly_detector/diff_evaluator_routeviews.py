#!/usr/bin/env python3
"""Compute raw SAM-ED distances for each RouteViews update file."""


import click
import pandas as pd

if __package__:
    from .run import MODEL_PATHS, ROOT, run_options, save_csv
    from .utils import load_dtw
else:
    from run import MODEL_PATHS, ROOT, run_options, save_csv
    from utils import load_dtw


@click.command()
@run_options
@click.option("--epoches", "-e", type=click.IntRange(min=1), default=150)
def evaluate(routes, metrics, alarms, date, model, dimension, epoches):
    files = sorted(routes.glob("*.csv"))
    if not files:
        raise click.ClickException(f"No route changes in {routes}")
    month = date.strftime("%Y%m01")
    emb_dir = (
        ROOT
        / "BGPShield"
        / "llMmodels"
        / "moreprompt"
        / "mean"
        / "iterative_as_info"
        / month
        / MODEL_PATHS[model].name
    )
    if dimension:
        suffix = "2" if month >= "20151201" else ""
        emb_dir = emb_dir / "L2" / f"{month}.as-rel{suffix}.{epoches}.10.{dimension}"
    dtw = load_dtw(emb_dir)
    columns = ["diff", "diff_path_1", "diff_path_2", "aligned_count"]
    for path in files:
        try:
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        except pd.errors.EmptyDataError:
            frame = pd.DataFrame(
                columns=["timestamp", "forwarder", "prefix1", "prefix2", "path1", "path2"]
            )
        scores = [dtw(a, b) for a, b in zip(frame.path1, frame.path2)]
        frame[columns] = pd.DataFrame(scores, columns=columns, index=frame.index)
        if (frame.aligned_count == 0).any():
            raise click.ClickException(f"Empty AS path in {path}")
        frame["metric_version"] = "representative_max_min_v1"
        save_csv(frame, metrics / f"{path.stem}.bm.csv")


if __name__ == "__main__":
    evaluate()
