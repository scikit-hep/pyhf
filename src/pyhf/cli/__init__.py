"""The pyhf command line interface."""

import importlib
import sys
import types

_LAZY_SUBCOMMANDS = {
    "cli": ("pyhf.cli.cli", "pyhf"),
    "complete": ("pyhf.cli.complete", "cli"),
    "infer": ("pyhf.cli.infer", "cli"),
    "rootio": ("pyhf.cli.rootio", "cli"),
    "spec": ("pyhf.cli.spec", "cli"),
}


class _CliModule(types.ModuleType):
    """Keep CLI exports bound to commands even when submodules load first."""

    def __setattr__(self, name, value):
        if name in _LAZY_SUBCOMMANDS and isinstance(value, types.ModuleType):
            _, attr_name = _LAZY_SUBCOMMANDS[name]
            value = getattr(value, attr_name)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _CliModule

__all__ = ["cli", "complete", "contrib", "infer", "rootio", "spec"]


def __dir__():
    return __all__


def __getattr__(name):
    if name == "contrib":
        mod = importlib.import_module("pyhf.contrib.cli")
        globals()[name] = mod
        return mod
    if name in _LAZY_SUBCOMMANDS:
        mod_name, attr_name = _LAZY_SUBCOMMANDS[name]
        value = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(name)
