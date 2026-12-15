"""Shared RouteViews CLI options and artifact locations."""

from datetime import datetime
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile

import click

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATHS = {
    "0": Path("/hub/huggingface/models/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"),
    "1": Path("/hub/huggingface/models/Qwen/Qwen3-1.7B-Base"),
    "3": Path("/hub/huggingface/models/deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
}
MODEL_ID = click.Choice(tuple(MODEL_PATHS))


def run_options(function):
    @click.option("--collector", "-c", default="all_collectors")
    @click.option("--year", "-y", type=int, required=True)
    @click.option("--month", "-m", type=click.IntRange(1, 12), required=True)
    @click.option("--day", "-d", type=click.IntRange(1, 31), required=True)
    @click.option("--hour", "-H", type=click.IntRange(0, 23), default=12)
    @click.option("--minute", "-M", type=click.IntRange(0, 59), default=0)
    @click.option("--model", type=MODEL_ID, default="0")
    @click.option("--dimension", type=click.IntRange(min=0), default=0)
    @wraps(function)
    def command(collector, year, month, day, hour, minute, model, dimension, **options):
        date = datetime(year, month, day, hour, minute)
        label = date.strftime('%Y%m%d%H%M')
        folder = ROOT / 'routing_monitor' / 'detection_result' / collector / MODEL_PATHS[model].name
        routes = folder.parent / f"route_change_{label}"
        metrics = folder / f"llm_metric_{label}_{dimension}"
        if not dimension:
            metrics = folder / "NonReduce" / f"llm_metric_{label}"
        alarms = folder / "Llm_reported_alarms" / f"{label}_{dimension}"
        return function(routes, metrics, alarms, date, model, dimension, **options)

    return command


def save_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temp = Path(stream.name)
        try:
            frame.to_csv(stream, index=False)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
