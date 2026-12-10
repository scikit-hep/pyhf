"""The pyhf command line interface."""

import importlib

_LAZY_SUBCOMMANDS = {
    "cli": ("pyhf.cli.cli", "pyhf"),
    "complete": ("pyhf.cli.complete", "cli"),
    "contrib": ("pyhf.contrib.cli", "cli"),
    "infer": ("pyhf.cli.infer", "cli"),
    "rootio": ("pyhf.cli.rootio", "cli"),
    "spec": ("pyhf.cli.spec", "cli"),
}

__all__ = ["cli", "complete", "contrib", "infer", "rootio", "spec"]


def __dir__():
    return __all__


def __getattr__(name):
    if name in _LAZY_SUBCOMMANDS:
        mod_name, attr_name = _LAZY_SUBCOMMANDS[name]
        value = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(name)
