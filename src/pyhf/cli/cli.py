"""The pyhf Command Line Interface."""

import importlib
import logging

import click

from pyhf._version import version as __version__

logging.basicConfig()
log = logging.getLogger(__name__)

_LAZY_SUBCOMMANDS = {
    "json2xml": ("pyhf.cli.rootio", "json2xml"),
    "xml2json": ("pyhf.cli.rootio", "xml2json"),
    "inspect": ("pyhf.cli.spec", "inspect"),
    "prune": ("pyhf.cli.spec", "prune"),
    "rename": ("pyhf.cli.spec", "rename"),
    "combine": ("pyhf.cli.spec", "combine"),
    "digest": ("pyhf.cli.spec", "digest"),
    "sort": ("pyhf.cli.spec", "sort"),
    "fit": ("pyhf.cli.infer", "fit"),
    "cls": ("pyhf.cli.infer", "cls"),
    "patchset": ("pyhf.cli.patchset", "cli"),
    "utils": ("pyhf.cli.utils", "cli"),
    "completions": ("pyhf.cli.complete", "cli"),
    "contrib": ("pyhf.contrib.cli", "cli"),
}


class _LazyGroup(click.Group):
    """Defer importing CLI subcommand modules until listed commands are resolved."""

    def __init__(self, *args, lazy_subcommands=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._lazy_subcommands = lazy_subcommands or {}

    def list_commands(self, ctx):
        names = set(super().list_commands(ctx))
        names.update(self._lazy_subcommands)
        return sorted(names)

    def get_command(self, ctx, cmd_name):
        if cmd_name in self._lazy_subcommands:
            mod_name, attr_name = self._lazy_subcommands[cmd_name]
            cmd = getattr(importlib.import_module(mod_name), attr_name)
            self.add_command(cmd, name=cmd_name)
            return cmd
        return super().get_command(ctx, cmd_name)


def _print_citation(ctx, param, value):  # noqa: ARG001
    if not value or ctx.resilient_parsing:
        return
    from pyhf import utils

    click.echo(utils.citation())
    ctx.exit()


@click.group(
    cls=_LazyGroup,
    lazy_subcommands=_LAZY_SUBCOMMANDS,
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.version_option(version=__version__)
@click.option(
    "--cite",
    "--citation",
    help="Print the bibtex citation for this software",
    default=False,
    is_flag=True,
    callback=_print_citation,
    expose_value=False,
    is_eager=True,
)
def pyhf():
    """Top-level CLI entrypoint."""
