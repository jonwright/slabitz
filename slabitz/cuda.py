"""Device arrays and streams on the CUDA driver alone (no cupy, no CUDA toolkit).

What `slabitz.Codec` takes and returns, for programs without cupy or torch. Arrays
of either are accepted wherever these are: everything goes through
``__cuda_array_interface__`` and DLPack.

    import slabitz.cuda as cuda

    stream = cuda.Stream()
    dst = cuda.empty((16, 2162, 2068), "uint16")   # uninitialised
    src = cuda.asarray(host_array)                 # a copy on the GPU
    host = dst.get()                               # and back

``empty``, ``zeros`` and ``asarray`` allocate on the current device: the one of the
calling thread's current CUDA context, else device 0. ``with cuda.device(1):``
selects another. Importing this module raises `slabitz.NoDevice` (an ImportError)
on a machine without a CUDA driver or GPU.
"""

from __future__ import absolute_import, division, print_function

from ._backend_drv import (
    Stream,
    asarray,
    current_device,
    device,
    device_count,
    device_name,
    empty,
    ndarray,
    synchronize,
    zeros,
)
from ._errors import CudaError

__all__ = [
    "CudaError",
    "Stream",
    "asarray",
    "current_device",
    "device",
    "device_count",
    "device_name",
    "empty",
    "ndarray",
    "synchronize",
    "zeros",
]
