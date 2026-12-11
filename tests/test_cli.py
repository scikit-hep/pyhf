import os
import subprocess
import sys

import pytest
from click.testing import CliRunner


def test_cli_import_is_lazy():
    code = (
        "import sys; "
        "from pyhf.cli import cli; "
        "assert cli is not None; "
        "heavy = {'numpy', 'scipy', 'pyhf.pdf', 'pyhf.tensor', 'pyhf.optimize'}; "
        "loaded = sorted(heavy & sys.modules.keys()); "
        "assert not loaded, loaded"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_lazy_package_preserves_backend_retriever():
    code = (
        "from pyhf.pdf import Model; "
        "import pyhf; "
        "assert Model is pyhf.Model; "
        "assert callable(pyhf.tensor.numpy_backend); "
        "assert callable(pyhf.optimize.scipy_optimizer)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_lazy_package_supports_constraints_schema_and_optimizer():
    code = (
        "import numpy as np; "
        "import pyhf; "
        "assert callable(pyhf.constraints.gaussian_constraint_combined); "
        "spec = {'channels': [{'name': 'singlechannel', 'samples': [{'name': 'signal', "
        "'data': np.array([1.0]), 'modifiers': []}]}]}; "
        "pyhf.schema.validate(spec, 'model.json')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_lazy_optimizer_fresh_import_avoids_circular_import():
    code = (
        "import pyhf; opt = pyhf.optimize.scipy_optimizer(); assert opt.name == 'scipy'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_submodule_import_preserves_command_exports():
    code = (
        "from pyhf.cli.cli import pyhf as cli_cmd; "
        "from pyhf.cli import cli, contrib; "
        "assert cli is cli_cmd; "
        "assert hasattr(contrib, 'download')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("comp_words", "comp_cword", "expected"),
    [
        ("pyhf ", "1", {"fit", "prune", "inspect", "patchset", "completions"}),
        ("pyhf prune --modifier-type ", "3", {"histosys", "normfactor"}),
        ("pyhf combine --join ", "3", {"none", "outer"}),
    ],
)
def test_lazy_cli_completion(comp_words, comp_cword, expected):
    env = dict(os.environ)
    env["_PYHF_COMPLETE"] = "bash_complete"
    env["COMP_WORDS"] = comp_words
    env["COMP_CWORD"] = comp_cword
    proc = subprocess.run(
        [sys.executable, "-c", "from pyhf.cli import cli; cli(prog_name='pyhf')"],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    completions = {
        line.split(",", 1)[1] for line in proc.stdout.splitlines() if "," in line
    }
    assert expected <= completions


def test_shell_completion_cli_bash():
    from pyhf.cli.complete import cli

    runner = CliRunner()
    result = runner.invoke(cli, ["bash"])
    assert result.exit_code == 0
    assert "_PYHF_COMPLETE=bash_source" in result.output
    assert ".bashrc" in result.output


def test_shell_completion_cli_zsh():
    from pyhf.cli.complete import cli

    runner = CliRunner()
    result = runner.invoke(cli, ["zsh"])
    assert result.exit_code == 0
    assert "_PYHF_COMPLETE=zsh_source" in result.output
    assert ".zshrc" in result.output


def test_shell_completion_cli_fish():
    from pyhf.cli.complete import cli

    runner = CliRunner()
    result = runner.invoke(cli, ["fish"])
    assert result.exit_code == 0
    assert "_PYHF_COMPLETE=fish_source" in result.output
    assert "fish/completions" in result.output


def test_shell_completion_cli_no_shell():
    from pyhf.cli.complete import cli

    runner = CliRunner()
    result = runner.invoke(cli)
    assert result.exit_code == 0
    assert "Generate shell completion code" in result.output
