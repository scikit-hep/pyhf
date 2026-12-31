import pyhf
from pyhf import events
from pyhf.tensor.manager import get_backend


class _TensorViewer:
    """
    Helper class to split a concatenated tensor into named pieces and to stitch
    those pieces back together.

    The viewer holds one index array per piece. :meth:`split` gathers each piece
    out of a concatenated tensor, :meth:`stitch` puts pieces back in their
    original positions, and ``name_map`` maps a name to its index array.

    Args:
        indices (:obj:`list` of :obj:`list` of :obj:`int`): The positions each
         piece occupies in the stitched tensor.
        batch_size (:obj:`int` or :obj:`None`): The number of batch members, or
         :obj:`None` for an unbatched tensor.
        names (:obj:`list` of :obj:`str` or :obj:`None`): The name of each piece,
         used by :meth:`split` when a selection is given.
    """

    def __init__(self, indices, batch_size=None, names=None):
        # self.partition_indices has the "target" indices
        # of the stitched vector. In order to  .gather()
        # an concatennation of source arrays into the
        # desired form, one needs to gather on the "sorted"
        # indices
        # >>> source = np.asarray([9,8,7,6])
        # >>> target = np.asarray([2,1,3,0])
        # >>> source[target.argsort()]
        # array([6, 8, 9, 7])

        default_backend = pyhf.default_backend

        self.batch_size = batch_size
        self.names = names
        self._partition_indices = indices
        _concat_indices = default_backend.astensor(
            default_backend.concatenate(self._partition_indices), dtype="int"
        )
        self._sorted_indices = default_backend.tolist(_concat_indices.argsort())

        self._precompute()
        events.subscribe("tensorlib_changed")(self._precompute)

    def _precompute(self):
        tensorlib, _ = get_backend()
        self.sorted_indices = tensorlib.astensor(self._sorted_indices, dtype="int")
        self.partition_indices = [
            tensorlib.astensor(idx, dtype="int") for idx in self._partition_indices
        ]
        if self.names:
            self.name_map = dict(zip(self.names, self.partition_indices))

    def stitch(self, data):
        tensorlib, _ = get_backend()
        assert len(self.partition_indices) == len(data)

        data = tensorlib.concatenate(data, axis=-1)
        if len(tensorlib.shape(data)) == 1:
            stitched = tensorlib.gather(data, self.sorted_indices)
        else:
            data = tensorlib.einsum("...j->j...", data)
            stitched = tensorlib.gather(data, self.sorted_indices)
            stitched = tensorlib.einsum("j...->...j", stitched)
        return stitched

    def split(self, data, selection=None):
        tensorlib, _ = get_backend()
        indices = (
            self.partition_indices
            if selection is None
            else [self.name_map[n] for n in selection]
        )
        if len(tensorlib.shape(data)) == 1:
            return [tensorlib.gather(data, idx) for idx in indices]
        data = tensorlib.einsum("...j->j...", tensorlib.astensor(data))
        return [
            tensorlib.einsum("j...->...j", tensorlib.gather(data, idx))
            for idx in indices
        ]


def _tensorviewer_from_slices(target_slices, names, batch_size):
    """
    Build a :class:`_TensorViewer` from the slice each piece occupies.

    Args:
        target_slices (:obj:`list` of :obj:`slice`): The slice of the stitched
         tensor each piece occupies, in order.
        names (:obj:`list` of :obj:`str`): The name of each piece.
        batch_size (:obj:`int` or :obj:`None`): The number of batch members, or
         :obj:`None` for an unbatched tensor.

    Returns:
        :class:`_TensorViewer` or :obj:`None`: The viewer, or :obj:`None` when
         no slices are given.
    """
    default_backend = pyhf.default_backend
    ranges = [
        default_backend.astensor(range(sl.start, sl.stop)) for sl in target_slices
    ]
    if not target_slices:
        return None
    return _TensorViewer(ranges, names=names, batch_size=batch_size)


def _tensorviewer_from_sizes(sizes, names, batch_size):
    """
    Build a :class:`_TensorViewer` from the size of each piece.

    The pieces are laid out one after another, so the first piece occupies the
    first ``sizes[0]`` positions of the stitched tensor and so on. The viewer can
    stitch data with matching sizes and split it again.

    Args:
        sizes (:obj:`list` of :obj:`int`): The number of entries in each piece.
        names (:obj:`list` of :obj:`str`): The name of each piece.
        batch_size (:obj:`int` or :obj:`None`): The number of batch members, or
         :obj:`None` for an unbatched tensor.

    Returns:
        :class:`_TensorViewer` or :obj:`None`: The viewer, or :obj:`None` when
         no sizes are given.
    """
    target_slices = []
    start = 0
    for sz in sizes:
        stop = start + sz
        target_slices.append(slice(start, stop))
        start = stop

    return _tensorviewer_from_slices(target_slices, names, batch_size)
