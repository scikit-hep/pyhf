"""The pyhf utils CLI subcommand."""

import logging
from pathlib import Path

import click

log = logging.getLogger(__name__)


@click.group(name="utils")
def cli():
    """Utils CLI group."""


@cli.command()
@click.option(
    "-o",
    "--output-file",
    help="The location of the output file. If not specified, prints to screen.",
    default=None,
)
def environment(output_file):
    """Print information about the pyhf environment useful for bug reports."""
    from pyhf import utils

    info = utils.environment_info()

    if output_file is None:
        click.echo(info, nl=False)
    else:
        with Path(output_file).open("w+", encoding="utf-8") as out_file:
            out_file.write(info)
        log.debug("Written to %s", output_file)
