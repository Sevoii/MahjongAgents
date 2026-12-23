# SPDX-License-Identifier: MIT
"""CUDA kernels compiled at run time, and what to do when the GPU fails. Imports torch only when called."""
from __future__ import annotations

import ctypes
import os
import warnings


def compile_kernel(source: str, name: str, **defines):
    """Function ``name`` of CUDA ``source`` (which includes no headers), compiled by torch with the NVRTC it ships."""
    import torch
    from torch.utils import cpp_extension

    # torch adds CUDA_HOME/include to the search path and raises when no CUDA toolkit is installed. These kernels include
    # nothing, so any directory will do.
    home = cpp_extension.CUDA_HOME
    if home is None:
        cpp_extension.CUDA_HOME = os.path.dirname(torch.__file__)
    try:
        return torch.cuda._compile_kernel("".join(f"#define {k} {v}\n" for k, v in defines.items()) + source, name)
    finally:
        cpp_extension.CUDA_HOME = home


def without_kernels(agent: str, error: Exception) -> None:
    """``agent``'s kernels did not compile: warn that it runs on plain PyTorch. Raises ``error`` if the GPU itself failed."""
    if is_cuda_error(error) and not str(error).startswith("Kernel compilation failed"):
        raise error
    warnings.warn(f"{agent}: the CUDA kernels did not compile, running on plain PyTorch (slower): "
                  f"{type(error).__name__}: {error}", RuntimeWarning, stacklevel=3)


def is_cuda_error(error: BaseException) -> bool:
    """Whether the GPU failed (out of memory, illegal memory access, lost device, ...), not the code that used it."""
    import torch

    if isinstance(error, (torch.OutOfMemoryError, getattr(torch, "AcceleratorError", torch.OutOfMemoryError))):
        return True
    return isinstance(error, RuntimeError) and any(s in str(error) for s in ("CUDA", "cuBLAS", "CUBLAS", "cuDNN", "NVRTC"))


def abandon(agent: str, error: BaseException, *objects) -> None:
    """Report that ``agent`` leaves the GPU because of ``error`` and keep its GPU ``objects`` from ever being freed: after
    an illegal memory access every CUDA call of the process fails, and torch aborts the process when one that frees memory
    does."""
    ctypes.pythonapi.Py_IncRef(ctypes.py_object((error, objects)))     # not a global: those are freed at exit
    warnings.warn(f"{agent}: GPU error, continuing on the CPU: {type(error).__name__}: {str(error).splitlines()[0][:300]}",
                  RuntimeWarning, stacklevel=3)
