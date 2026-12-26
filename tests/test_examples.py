import shlex

import pytest


@pytest.mark.usefixtures("tmp_path")
def test_2bin_1channel(script_runner):
    command = f"pyhf inspect {'docs/examples/json/2-bin_1-channel.json':s}"
    ret = script_runner.run(shlex.split(command))
    assert ret.success

    rows = [line.split() for line in ret.stdout.splitlines()]
    assert ["parameter", "sets", "2"] in rows
    assert ["parameters", "3"] in rows
    assert ["mu", "1", "unconstrained", "normfactor"] in rows
    assert ["uncorr_bkguncrt", "2", "constrained_by_poisson", "shapesys"] in rows
