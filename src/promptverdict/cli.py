"""Command line interface.

Exit codes: 0 = pass or not enough evidence, 1 = regression, 2 = something went wrong,
3 = not enough evidence (only with --strict).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer
import yaml
from pydantic import ValidationError

from .cache import Cache
from .config import EvalConfig, load_config
from .providers import ProviderError, make_provider
from .report import to_dict, to_markdown
from .runner import Comparison, Runner, Verdict
from .scorers import passes

app = typer.Typer(
    help="Noise-aware regression testing for LLM prompts.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)

ConfigOption = typer.Option(..., "--config", "-c", exists=True, dir_okay=False)
CacheOption = typer.Option(Path(".promptverdict/cache.db"), "--cache")
MockOption = typer.Option(False, "--mock", help="Use the fake offline model.")


def _load(path: Path, mock: bool) -> EvalConfig:
    try:
        config = load_config(path)
    except (ValidationError, yaml.YAMLError) as exc:
        typer.echo(f"Invalid config {path}:\n{exc}", err=True)
        raise typer.Exit(2) from exc
    if mock:
        config.model.provider = "mock"
        config.model.name = "mock"
    return config


def _fail(exc: ProviderError) -> typer.Exit:
    typer.echo(f"Model error: {exc}", err=True)
    return typer.Exit(2)


@app.command()
def run(
    prompt: Path = typer.Argument(..., exists=True, dir_okay=False),
    config: Path = ConfigOption,
    cache: Path = CacheOption,
    mock: bool = MockOption,
) -> None:
    """Try one prompt and list the failing cases. Use this while writing test cases."""
    cfg = _load(config, mock)

    async def main() -> dict[str, list[str]]:
        store, provider = Cache(cache), make_provider(cfg.model)
        try:
            runner = Runner(cfg, provider, store)
            text = prompt.read_text(encoding="utf-8")
            return await runner.sample_all(text, cfg.cases, range(cfg.settings.repeats))
        finally:
            await provider.close()
            store.close()

    try:
        outputs = asyncio.run(main())
    except ProviderError as exc:
        raise _fail(exc) from exc
    total = 0.0
    for case in cfg.cases:
        scores = [passes(case, out) for out in outputs[case.id]]
        total += sum(scores) / len(scores)
        if not all(scores):
            typer.echo(f"{case.id}: {sum(scores)}/{len(scores)} passed")
            typer.echo(f"    Q: {case.input}")
            typer.echo(f"    A: {' '.join(outputs[case.id][scores.index(False)].split())[:200]}")
    typer.echo(f"\nPass rate: {total / len(cfg.cases):.1%} over {len(cfg.cases)} cases")


@app.command()
def compare(
    baseline: Path = typer.Argument(..., exists=True, dir_okay=False, help="Old prompt"),
    candidate: Path = typer.Argument(..., exists=True, dir_okay=False, help="New prompt"),
    config: Path = ConfigOption,
    cache: Path = CacheOption,
    mock: bool = MockOption,
    markdown: Path | None = typer.Option(None, help="Also write the report here."),
    json_file: Path | None = typer.Option(None, "--json", help="Write full results here."),
    strict: bool = typer.Option(False, help="Exit with 3 when there is not enough evidence."),
) -> None:
    """Compare two versions of a prompt and give a verdict."""
    cfg = _load(config, mock)

    async def main() -> tuple[Comparison, int]:
        store, provider = Cache(cache), make_provider(cfg.model)
        try:
            runner = Runner(cfg, provider, store)
            result = await runner.compare(
                baseline.read_text(encoding="utf-8"), candidate.read_text(encoding="utf-8")
            )
            return result, runner.calls
        finally:
            await provider.close()
            store.close()

    try:
        result, calls = asyncio.run(main())
    except ProviderError as exc:
        raise _fail(exc) from exc
    report = to_markdown(result, cfg.model.name)
    typer.echo(report)
    typer.echo(f"Model calls made: {calls} (the rest came from the cache)")
    if markdown:
        markdown.write_text(report, encoding="utf-8")
    if json_file:
        payload = json.dumps(to_dict(result, cfg.model.name), indent=2, ensure_ascii=False)
        json_file.write_text(payload, encoding="utf-8")
    if result.verdict is Verdict.REGRESSION:
        raise typer.Exit(1)
    if strict and result.verdict is Verdict.INCONCLUSIVE:
        raise typer.Exit(3)


if __name__ == "__main__":
    app()
