import pyhf
from pyhf import events
from pyhf.tensor.common import (
    _tensorviewer_from_sizes,
    _tensorviewer_from_slices,
)
from pyhf.tensor.manager import get_backend

__all__ = ["ParamViewer"]


def __dir__():
    return __all__


def _tensorviewer_from_parmap(par_map, batch_size):
    """
    Build a :class:`~pyhf.tensor.common._TensorViewer` over every parameter set.

    The pieces are ordered by where they start in the parameter vector, not by
    the order the parameter sets appear in the map.

    Args:
        par_map (:obj:`dict`): The model's parameter map, mapping each parameter
         set name to a dict holding its ``slice`` in the parameter vector.
        batch_size (:obj:`int` or :obj:`None`): The number of batch members, or
         :obj:`None` for an unbatched tensor.

    Returns:
        ~pyhf.tensor.common._TensorViewer: The viewer over every parameter set.
    """
    names, slices, _ = list(
        zip(
            *sorted(
                (
                    (
                        paramset_name,
                        paramset_spec["slice"],
                        paramset_spec["slice"].start,
                    )
                    for paramset_name, paramset_spec in par_map.items()
                ),
                key=lambda x: x[2],
            )
        )
    )
    return _tensorviewer_from_slices(slices, names, batch_size)


def extract_index_access(baseviewer, subviewer, indices):
    """
    Work out how to gather a selection of parameters out of a parameter tensor.

    Args:
        baseviewer (:class:`~pyhf.tensor.common._TensorViewer`): The viewer over
         the full parameter vector.
        subviewer (:class:`~pyhf.tensor.common._TensorViewer`): The viewer over
         the selected parameters, or :obj:`None` when nothing is selected.
        indices (:obj:`tensor`): The indices of the full parameter vector.

    Returns:
        :obj:`tuple`: The indices of each selected parameter set, the stitched
         indices, and the stitched indices transposed so a modifier can gather
         with them directly. All three are :obj:`None` when ``subviewer`` is
         :obj:`None`.
    """
    tensorlib, _ = get_backend()

    index_selection = []
    stitched = None
    indices_concatenated = None
    if subviewer:
        index_selection = baseviewer.split(indices, selection=subviewer.names)
        stitched = subviewer.stitch(index_selection)

        # the transpose is here so that modifier code doesn't have to do it
        indices_concatenated = tensorlib.astensor(
            (
                tensorlib.einsum("ij->ji", stitched)
                if len(tensorlib.shape(stitched)) > 1
                else stitched
            ),
            dtype="int",
        )
    return index_selection, stitched, indices_concatenated


class ParamViewer:
    """
    Helper class to extract parameter data from possibly batched input.

    A modifier does not see the full parameter vector, only the parameters it
    subscribes to, and it sees them for every batch member at once. This class
    turns the model's parameter tensor into that smaller view.

    Example:
        A model with the parameters ``mu`` and ``lumi``, where a modifier only
        subscribes to ``lumi``::

            >>> par_map = {
            ...     "mu": {"slice": slice(0, 1)},
            ...     "lumi": {"slice": slice(1, 2)},
            ... }
            >>> viewer = ParamViewer((2,), par_map, ["lumi"])
            >>> print(viewer.get([1.0, 1.5]))
            [1.5]

    Args:
        shape (:obj:`tuple`): The shape of the full parameter tensor, either
         ``(npars,)`` or ``(batch_size, npars)``.
        par_map (:obj:`dict`): The model's parameter map, mapping each parameter
         set name to a dict holding its ``slice`` in the parameter vector.
        par_selection (:obj:`list` of :obj:`str`): The parameter set names this
         viewer selects, in the order the modifier expects them.
    """

    def __init__(self, shape, par_map, par_selection):
        default_backend = pyhf.default_backend

        batch_size = shape[0] if len(shape) > 1 else None

        fullsize = default_backend.product(default_backend.astensor(shape))
        flat_indices = default_backend.astensor(range(int(fullsize)), dtype="int")
        self._all_indices = default_backend.reshape(flat_indices, shape)

        # a tensor viewer that can split and stitch parameters
        self.allpar_viewer = _tensorviewer_from_parmap(par_map, batch_size)

        # a tensor viewer that can split and stitch the selected parameters
        self.selected_viewer = _tensorviewer_from_sizes(
            [
                par_map[s]["slice"].stop - par_map[s]["slice"].start
                for s in par_selection
            ],
            par_selection,
            batch_size,
        )

        self._precompute()
        events.subscribe("tensorlib_changed")(self._precompute)

    def _precompute(self):
        tensorlib, _ = get_backend()

        self.all_indices = tensorlib.astensor(self._all_indices)
        (
            self.index_selection,
            self.stitched,
            self.indices_concatenated,
        ) = extract_index_access(
            self.allpar_viewer, self.selected_viewer, self.all_indices
        )

    def get(self, data, indices=None):
        """
        Extract the selected parameters from a parameter tensor.

        Args:
            data (:obj:`tensor`): The full parameter tensor.
            indices (:obj:`tensor`): The indices to gather with. Defaults to the
             indices of the selected parameter sets.

        Returns:
            :obj:`tensor`: The values of the selected parameters, or :obj:`None`
             if this viewer selects nothing.
        """
        if not self.index_selection:
            return None
        tensorlib, _ = get_backend()
        indices = indices if indices is not None else self.indices_concatenated
        return tensorlib.gather(tensorlib.reshape(data, (-1,)), indices)
