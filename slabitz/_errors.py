"""The exceptions slabitz raises (public names: slabitz.SlabitzError and so on)."""

from __future__ import absolute_import, division, print_function


class SlabitzError(RuntimeError):
    """Base class of every error slabitz raises, except the ValueError and TypeError of
    a wrong argument.

    Attributes
    ----------
    call : int or None
        Raised by ``wait()`` or ``query()``: the failing call's position among the
        calls queued since the last wait (decode, decode_device and encode_device
        each count), from 0. None when the error came from no single call.
    """

    call = None


class _ChunkError(SlabitzError):
    """An error with per-chunk status.

    Attributes
    ----------
    indices : tuple of int
        The chunks of the failing call with a nonzero status.
    codes : numpy.ndarray or None
        The call's whole int32 status array (None if it was not read).
    """

    def __init__(self, message, indices=(), codes=None):
        super(_ChunkError, self).__init__(message)
        self.indices = tuple(int(i) for i in indices)
        self.codes = codes


class CorruptChunk(_ChunkError):
    """One or more compressed chunks are corrupt or truncated."""


class Unsupported(_ChunkError):
    """Valid compressed data uses a zstd feature slabitz does not support."""


class LimitError(_ChunkError):
    """Input or output exceeds a size limit of the library, or ``dst`` is too small."""


class NoDevice(SlabitzError, ImportError):
    """No CUDA driver, no usable GPU, or no GPU with the number asked for."""


class OutOfMemory(SlabitzError, MemoryError):
    """Device or page-locked host memory could not be allocated."""


class CudaError(SlabitzError):
    """A CUDA driver call failed."""
