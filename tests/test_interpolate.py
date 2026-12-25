import numpy as np
import pytest

import pyhf


@pytest.fixture
def random_histosets_alphasets_pair():
    def generate_shapes(histogramssets, alphasets):
        h_shape = [len(histogramssets), 0, 0, 0]
        a_shape = (len(alphasets), max(map(len, alphasets)))
        for hs in histogramssets:
            h_shape[1] = max(h_shape[1], len(hs))
            for h in hs:
                h_shape[2] = max(h_shape[2], len(h))
                for sh in h:
                    h_shape[3] = max(h_shape[3], len(sh))
        return tuple(h_shape), a_shape

    def filled_shapes(histogramssets, alphasets):
        # pad our shapes with NaNs
        histos, alphas = generate_shapes(histogramssets, alphasets)
        histos, alphas = np.ones(histos) * np.nan, np.ones(alphas) * np.nan
        for i, syst in enumerate(histogramssets):
            for j, sample in enumerate(syst):
                for k, variation in enumerate(sample):
                    histos[i, j, k, : len(variation)] = variation
        for i, alphaset in enumerate(alphasets):
            alphas[i, : len(alphaset)] = alphaset
        return histos, alphas

    nsysts = 150
    nhistos_per_syst_upto = 300
    nalphas = 1
    nbins_upto = 1

    nsyst_histos = np.random.randint(1, 1 + nhistos_per_syst_upto, size=nsysts)
    nhistograms = [np.random.randint(1, nbins_upto + 1, size=n) for n in nsyst_histos]
    random_alphas = [np.random.uniform(-1, 1, size=nalphas) for n in nsyst_histos]

    random_histogramssets = [
        [  # all histos affected by systematic $nh
            [  # sample $i, systematic $nh
                np.random.uniform(10 * i + j, 10 * i + j + 1, size=nbin).tolist()
                for j in range(3)
            ]
            for i, nbin in enumerate(nh)
        ]
        for nh in nhistograms
    ]
    h, a = filled_shapes(random_histogramssets, random_alphas)
    return h, a


def test_interpolator_structure(interpcode, random_histosets_alphasets_pair):
    histogramssets, _alphasets = random_histosets_alphasets_pair

    interpolator = pyhf.interpolators.get(interpcode)(
        histogramssets.tolist(), subscribe=False
    )
    assert callable(interpolator)
    assert hasattr(interpolator, "alphasets_shape")
    assert hasattr(interpolator, "_precompute")
    assert callable(interpolator._precompute)
    assert hasattr(interpolator, "_precompute_alphasets")
    assert callable(interpolator._precompute_alphasets)


def test_interpolator_subscription(mocker, interpcode, random_histosets_alphasets_pair):
    histogramssets, _alphasets = random_histosets_alphasets_pair
    ename = "tensorlib_changed"

    interpolator_cls = pyhf.interpolators.get(interpcode)
    spy = mocker.spy(interpolator_cls, "_precompute")

    interpolator_cls(histogramssets.tolist(), subscribe=False)
    assert spy.call_count == 1
    assert len(pyhf.events.__events.get(ename, [])) == 0
    pyhf.events.trigger(ename)()
    assert spy.call_count == 1

    # reset and go again
    spy.reset_mock()

    interpolator_cls(histogramssets.tolist(), subscribe=True)
    assert spy.call_count == 1
    assert len(pyhf.events.__events.get(ename, [])) == 1
    pyhf.events.trigger(ename)()
    assert spy.call_count == 2


@pytest.mark.usefixtures("backend")
def test_interpolator_alphaset_change(interpcode, random_histosets_alphasets_pair):
    histogramssets, alphasets = random_histosets_alphasets_pair
    interpolator = pyhf.interpolators.get(interpcode)(
        histogramssets.tolist(), subscribe=False
    )
    # set to None to force recomputation
    interpolator.alphasets_shape = None
    # expect recomputation to not fail
    interpolator._precompute_alphasets(alphasets.shape)
    # make sure it sets the right shape
    assert interpolator.alphasets_shape == alphasets.shape


@pytest.mark.usefixtures("backend")
def test_interpolator(interpcode, random_histosets_alphasets_pair):
    histogramssets, alphasets = random_histosets_alphasets_pair

    interpolator = pyhf.interpolators.get(interpcode)(
        histogramssets.tolist(), subscribe=False
    )
    assert interpolator.alphasets_shape == (histogramssets.shape[0], 1)
    interpolator.alphasets_shape = None
    interpolator(pyhf.tensorlib.astensor(alphasets.tolist()))
    assert interpolator.alphasets_shape == alphasets.shape


@pytest.mark.usefixtures("backend")
def test_validate_implementation(interpcode, random_histosets_alphasets_pair):
    histogramssets, alphasets = random_histosets_alphasets_pair

    abs_tolerance = 1e-12

    histogramssets = histogramssets.tolist()
    alphasets = pyhf.tensorlib.astensor(alphasets.tolist())

    slow_interpolator = pyhf.interpolators.get(interpcode, do_tensorized_calc=False)(
        histogramssets, subscribe=False
    )
    fast_interpolator = pyhf.interpolators.get(interpcode, do_tensorized_calc=True)(
        histogramssets, subscribe=False
    )
    slow_result = np.asarray(pyhf.tensorlib.tolist(slow_interpolator(alphasets)))
    fast_result = np.asarray(pyhf.tensorlib.tolist(fast_interpolator(alphasets)))

    assert slow_result.shape == fast_result.shape

    assert (
        pytest.approx(
            slow_result[~np.isnan(slow_result)].ravel().tolist(), abs=abs_tolerance
        )
        == fast_result[~np.isnan(fast_result)].ravel().tolist()
    )


@pytest.mark.parametrize("do_tensorized_calc", [False, True], ids=["slow", "fast"])
@pytest.mark.usefixtures("backend")
def test_code0_validation(do_tensorized_calc):
    histogramssets = [[[[0.5], [1.0], [2.0]]]]
    alphasets = pyhf.tensorlib.astensor([[-2, -1, 0, 1, 2]])
    expected = pyhf.tensorlib.astensor([[[[0], [0.5], [1.0], [2.0], [3.0]]]])

    interpolator = pyhf.interpolators.get(0, do_tensorized_calc=do_tensorized_calc)(
        histogramssets, subscribe=False
    )
    result_deltas = pyhf.tensorlib.astensor(interpolator(alphasets))

    # calculate the actual change
    histogramssets = pyhf.tensorlib.astensor(histogramssets)
    allsets_allhistos_noms_repeated = pyhf.tensorlib.einsum(
        "sa,shb->shab",
        pyhf.tensorlib.ones(pyhf.tensorlib.shape(alphasets)),
        histogramssets[:, :, 1],
    )
    results = allsets_allhistos_noms_repeated + result_deltas

    assert (
        pytest.approx(np.asarray(pyhf.tensorlib.tolist(results)).ravel().tolist())
        == np.asarray(pyhf.tensorlib.tolist(expected)).ravel().tolist()
    )


@pytest.mark.parametrize("do_tensorized_calc", [False, True], ids=["slow", "fast"])
@pytest.mark.usefixtures("backend")
def test_code1_validation(do_tensorized_calc):
    histogramssets = [[[[0.9], [1.0], [1.1]]]]
    alphasets = pyhf.tensorlib.astensor([[-2, -1, 0, 1, 2]])
    expected = pyhf.tensorlib.astensor([[[[0.9**2], [0.9], [1.0], [1.1], [1.1**2]]]])

    interpolator = pyhf.interpolators.get(1, do_tensorized_calc=do_tensorized_calc)(
        histogramssets, subscribe=False
    )
    result_deltas = interpolator(alphasets)

    # calculate the actual change
    histogramssets = pyhf.tensorlib.astensor(histogramssets)
    allsets_allhistos_noms_repeated = pyhf.tensorlib.einsum(
        "sa,shb->shab",
        pyhf.tensorlib.ones(pyhf.tensorlib.shape(alphasets)),
        histogramssets[:, :, 1],
    )
    results = allsets_allhistos_noms_repeated * result_deltas

    assert (
        pytest.approx(np.asarray(pyhf.tensorlib.tolist(results)).ravel().tolist())
        == np.asarray(pyhf.tensorlib.tolist(expected)).ravel().tolist()
    )


@pytest.mark.parametrize("do_tensorized_calc", [False, True], ids=["slow", "fast"])
def test_code2_validation(backend, do_tensorized_calc):  # noqa: ARG001
    histogramssets = [[[[0.5], [1.0], [2.0]]]]
    # Test across all three regions : alpha > 1, alpha < -1 and |alpha| <= 1
    alphasets = pyhf.tensorlib.astensor([[-2, -1, 0, 1, 2]])
    expected = pyhf.tensorlib.astensor([[[[0.75], [0.5], [1.0], [2.0], [2.25]]]])

    interpolator = pyhf.interpolators.get(2, do_tensorized_calc=do_tensorized_calc)(
        histogramssets, subscribe=False
    )
    result_deltas = pyhf.tensorlib.astensor(interpolator(alphasets))

    # Calculate the actual interpolate values: nom + delta
    histogramssets_tensor = pyhf.tensorlib.astensor(histogramssets)
    allsets_allhistos_noms_repeated = pyhf.tensorlib.einsum(
        "sa,shb->shab",
        pyhf.tensorlib.ones(pyhf.tensorlib.shape(alphasets)),
        histogramssets_tensor[:, :, 1],
    )
    results = allsets_allhistos_noms_repeated + result_deltas

    assert (
        pytest.approx(np.asarray(pyhf.tensorlib.tolist(results)).ravel().tolist())
        == np.asarray(pyhf.tensorlib.tolist(expected)).ravel().tolist()
    )


@pytest.mark.parametrize("do_tensorized_calc", [False, True], ids=["slow", "fast"])
def test_code2_fast_slow_consistency_extrapolation(
    backend,  # noqa: ARG001
    do_tensorized_calc,  # noqa: ARG001
):
    histogramssets = [[[[0.5], [1.0], [2.0]]]]
    # Only test the region alpha < -1
    alphasets = pyhf.tensorlib.astensor([[-2.0]])

    slow_interpolator = pyhf.interpolators.get(2, do_tensorized_calc=False)(
        histogramssets, subscribe=False
    )
    fast_interpolator = pyhf.interpolators.get(2, do_tensorized_calc=True)(
        histogramssets, subscribe=False
    )

    slow_result = np.asarray(pyhf.tensorlib.tolist(slow_interpolator(alphasets)))
    fast_result = np.asarray(pyhf.tensorlib.tolist(fast_interpolator(alphasets)))

    assert pytest.approx(slow_result.ravel().tolist()) == fast_result.ravel().tolist()


def test_invalid_interpcode():
    with pytest.raises(pyhf.exceptions.InvalidInterpCode):
        pyhf.interpolators.get("fake")

    with pytest.raises(pyhf.exceptions.InvalidInterpCode):
        pyhf.interpolators.get(1.2)

    with pytest.raises(pyhf.exceptions.InvalidInterpCode):
        pyhf.interpolators.get(-1)


@pytest.mark.parametrize("do_tensorized_calc", [False, True], ids=["slow", "fast"])
@pytest.mark.parametrize(
    ("lo", "expected_mid"),
    [
        (0.0, (0.3047966699843081, 1.193664108692586)),
        (-0.2, (0.1676872949843078, 1.215148483692586)),
    ],
)
@pytest.mark.usefixtures("backend")
def test_code4_nonpositive_down_variation(do_tensorized_calc, lo, expected_mid):
    histogramssets = [[[[lo], [1.0], [1.2]]]]
    alphasets = pyhf.tensorlib.astensor([[-1.0, -0.5, 0.0, 0.5, 1.0]])

    interpolator = pyhf.interpolators.get(4, do_tensorized_calc=do_tensorized_calc)(
        histogramssets, subscribe=False
    )
    results = np.asarray(pyhf.tensorlib.tolist(interpolator(alphasets))).ravel()

    assert np.all(np.isfinite(results))
    assert results == pytest.approx(
        [lo, expected_mid[0], 1.0, expected_mid[1], 1.2], abs=1e-12
    )


@pytest.mark.parametrize("do_tensorized_calc", [False, True], ids=["slow", "fast"])
@pytest.mark.usefixtures("backend")
def test_code4_nonpositive_up_variation(do_tensorized_calc):
    histogramssets = [[[[0.8], [1.0], [0.0]]]]
    alphasets = pyhf.tensorlib.astensor([[-1.0, -0.5, 0.0, 0.5, 1.0]])

    interpolator = pyhf.interpolators.get(4, do_tensorized_calc=do_tensorized_calc)(
        histogramssets, subscribe=False
    )
    results = np.asarray(pyhf.tensorlib.tolist(interpolator(alphasets))).ravel()

    assert np.all(np.isfinite(results))
    assert results == pytest.approx(
        [0.8, 1.0137252306020836, 1.0, 0.32565053138644684, 0.0], abs=1e-12
    )


def test_code4_fast_slow_consistency_nonpositive():
    histogramssets = [
        [[[0.0], [1.0], [1.2]], [[-0.2], [1.0], [1.2]], [[0.8], [1.0], [0.0]]]
    ]
    alphasets = pyhf.tensorlib.astensor([[-0.5, 0.0, 0.5]])

    slow = pyhf.interpolators.get(4, do_tensorized_calc=False)(
        histogramssets, subscribe=False
    )
    fast = pyhf.interpolators.get(4, do_tensorized_calc=True)(
        histogramssets, subscribe=False
    )
    slow_res = np.asarray(pyhf.tensorlib.tolist(slow(alphasets))).ravel()
    fast_res = np.asarray(pyhf.tensorlib.tolist(fast(alphasets))).ravel()
    assert slow_res == pytest.approx(fast_res, abs=1e-12)
