"""CLI for geo-auto-train."""
from __future__ import annotations
import json, sys
from pathlib import Path
from typing import Optional
import click
from rich.console import Console

console = Console()

@click.group()
@click.version_option()
def cli():
    """geo-auto-train: AutoML pipeline for geospatial deep learning."""

@cli.command("train")
@click.option("--config", "-c", required=True, type=click.Path(exists=True))
def train(config: str):
    """Run a training job from a config file."""
    import yaml
    from geo_auto_train.config import TrainConfig
    with open(config) as f:
        raw = yaml.safe_load(f)
    cfg = TrainConfig(**{k: v for k, v in raw.items() if hasattr(TrainConfig, k)})
    console.print(f"[green]Training config loaded:[/green] {cfg.experiment_name}")
    console.print("[yellow]Use a full script with data loaders to run training.[/yellow]")

@cli.command("hpo")
@click.option("--config", "-c", required=True, type=click.Path(exists=True))
@click.option("--trials", "-n", default=20, type=int)
def hpo(config: str, trials: int):
    """Run hyperparameter optimization."""
    console.print(f"[cyan]HPO with {trials} trials from config: {config}[/cyan]")
    console.print("[yellow]Provide objective_fn to HyperparameterOptimizer for full HPO.[/yellow]")

@cli.command("search-arch")
@click.option("--task", "-t", required=True)
@click.option("--mode", "-m", default="random", type=click.Choice(["grid", "random"]))
@click.option("--samples", "-n", default=5, type=int)
def search_arch(task: str, mode: str, samples: int):
    """Search for best architecture."""
    from geo_auto_train.config import ArchitectureConfig
    cfg = ArchitectureConfig()
    console.print(f"[cyan]Architecture search ({mode}) for task: {task}[/cyan]")
    console.print(f"  Backbones: {cfg.backbones}")
    console.print(f"  Decoders: {cfg.decoders}")

@cli.command("export")
@click.argument("model_path", type=click.Path(exists=True))
@click.option("--format", "-f", "fmt", multiple=True, default=["onnx"])
@click.option("--output-dir", "-o", default="exports/")
@click.option("--input-shape", default="1,4,512,512")
def export(model_path: str, fmt, output_dir: str, input_shape: str):
    """Export a trained model."""
    from geo_auto_train.exporter import ModelExporter
    shape = tuple(int(x) for x in input_shape.split(","))
    exporter = ModelExporter(Path(output_dir))
    console.print(f"[cyan]Exporting {model_path} to {list(fmt)}[/cyan]")
    console.print(f"  Input shape: {shape}")
    console.print("[yellow]Load model object and call exporter.export() for full export.[/yellow]")

if __name__ == "__main__":
    cli()
