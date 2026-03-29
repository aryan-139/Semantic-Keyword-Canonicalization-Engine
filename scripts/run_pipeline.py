"""CLI entry point for the Semantic Keyword Canonicalization Engine."""

from __future__ import annotations

import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

# Allow running as `python scripts/run_pipeline.py` from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from canonicalization import pipeline

console = Console()


@click.command()
@click.argument("input_csv", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to YAML config file (default: config/default.yaml)",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Ignore cached artifacts and recompute all stages from scratch.",
)
@click.option(
    "--log-level",
    default="INFO",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
    show_default=True,
)
def main(input_csv: str, config_path: str | None, force: bool, log_level: str) -> None:
    """
    Cluster semantically similar keywords and select a canonical form for each cluster.

    INPUT_CSV must have columns: keyword_id, spelling, content_tagged_to

    Example:
        python scripts/run_pipeline.py data/raw/keywords.csv
    """
    console.rule("[bold blue]Semantic Keyword Canonicalization Engine")

    mapping = pipeline.run(
        input_path=input_csv,
        config_path=config_path,
        force_recompute=force,
        log_level=log_level,
    )

    # Summary table
    n_total = len(mapping)
    n_clusters = mapping[~mapping["is_singleton"]]["cluster_id"].nunique()
    n_singletons = int(mapping["is_singleton"].sum())
    n_remapped = int((mapping["keyword_id"] != mapping["canonical_keyword_id"]).sum())

    table = Table(title="Pipeline Results", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="dim")
    table.add_column("Value", justify="right")
    table.add_row("Total keywords", str(n_total))
    table.add_row("Clusters found", str(n_clusters))
    table.add_row("Singleton keywords", str(n_singletons))
    table.add_row("Keywords remapped", str(n_remapped))

    console.print(table)
    console.print("\n[green]Outputs written to data/outputs/[/green]")


if __name__ == "__main__":
    main()
