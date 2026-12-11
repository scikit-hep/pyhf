import importlib
import sys
import types

from pyhf._version import version as __version__

_LAZY_SUBMODULES = frozenset(
    {
        "compat",
        "constraints",
        "events",
        "exceptions",
        "infer",
        "interpolators",
        "modifiers",
        "parameters",
        "patchset",
        "pdf",
        "probability",
        "schema",
        "simplemodels",
        "utils",
        "workspace",
    }
)
_LAZY_ATTRS = {
    "tensor": ("pyhf.tensor", "BackendRetriever"),
    "optimize": ("pyhf.optimize", "OptimizerRetriever"),
    "get_backend": ("pyhf.tensor.manager", "get_backend"),
    "set_backend": ("pyhf.tensor.manager", "set_backend"),
    "Model": ("pyhf.pdf", "Model"),
    "Workspace": ("pyhf.workspace", "Workspace"),
    "PatchSet": ("pyhf.patchset", "PatchSet"),
}


class _PyhfModule(types.ModuleType):
    """Keep ``pyhf.tensor`` and ``pyhf.optimize`` bound to their retrievers."""

    def __setattr__(self, name, value):
        # Submodule imports (e.g. ``pyhf.tensor.manager``) bind the child
        # package object onto ``pyhf``; preserve the public retriever objects
        # instead of exposing raw subpackages.
        if name == "tensor" and isinstance(value, types.ModuleType):
            value = value.BackendRetriever
        elif name == "optimize" and isinstance(value, types.ModuleType):
            value = value.OptimizerRetriever
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _PyhfModule

__all__ = [
    "Model",
    "PatchSet",
    "Workspace",
    "__version__",
    "compat",
    "default_backend",
    "exceptions",
    "get_backend",
    "infer",
    "interpolators",
    "modifiers",
    "optimizer",
    "parameters",
    "patchset",
    "pdf",
    "probability",
    "schema",
    "set_backend",
    "simplemodels",
    "tensor",
    "tensorlib",
    "utils",
    "workspace",
]


def __dir__():
    return __all__


def __getattr__(name):
    if name == "tensorlib":
        return __getattr__("get_backend")(default=False)[0]
    if name == "optimizer":
        return __getattr__("get_backend")(default=False)[1]
    if name == "default_backend":
        return __getattr__("get_backend")(default=True)[0]
    if name in _LAZY_ATTRS:
        mod_name, attr_name = _LAZY_ATTRS[name]
        value = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"pyhf.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(name)
