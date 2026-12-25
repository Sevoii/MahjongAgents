# SPDX-License-Identifier: MIT
"""Experimental: fp16 matrix products that also sum in fp16, by calling cuBLAS directly.

torch's fp16 products always sum in fp32, which GeForce tensor cores run at half speed; it has no option for this. The
idea is from mikiri-mahjax (https://github.com/alchzh/mikiri-mahjax, MIT). Results get a little less accurate."""
from __future__ import annotations

import ctypes
import os
import sys
import weakref

import torch

_HALF, _SUM_IN_HALF, _PLAIN, _TRANSPOSED, _ANY_ALGORITHM = 2, 2, 0, 1, -1     # the values of the cuBLAS enums
_ONE, _ZERO = ctypes.c_uint16(0x3C00), ctypes.c_uint16(0)                     # 1 and 0 in fp16


def _library():
    """The cuBLAS that torch itself has loaded."""
    major = (torch.version.cuda or "").split(".")[0]
    if sys.platform == "win32":
        name = f"cublas64_{major}.dll"
        path = os.path.join(os.path.dirname(torch.__file__), "lib", name)
        lib = ctypes.CDLL(path if os.path.exists(path) else name)
    else:
        lib = ctypes.CDLL(f"libcublas.so.{major}")
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.cublasCreate_v2.argtypes = [p]
    lib.cublasDestroy_v2.argtypes = [p]
    lib.cublasSetStream_v2.argtypes = [p, p]
    lib.cublasGemmEx.argtypes = [p, i, i, i, i, i, p, p, i, i, p, i, i, p, p, i, i, i, i]
    return lib


def _check(code: int, call: str):
    if code:
        raise RuntimeError(f"cuBLAS: {call} returned {code}")


class HalfGemm:
    """``x @ w.t()`` for fp16 ``x`` [..., K] and ``w`` [N, K]. Owns a cuBLAS handle: one object per thread. Works under CUDA
    graph capture; the object must then live as long as the graph."""

    def __init__(self):
        torch.cuda.init()
        self.lib = _library()
        self.handle = ctypes.c_void_p()
        _check(self.lib.cublasCreate_v2(ctypes.byref(self.handle)), "cublasCreate")
        weakref.finalize(self, self.lib.cublasDestroy_v2, self.handle).atexit = False

    def __call__(self, x, w):
        return self._run(x, w, torch.empty(*x.shape[:-1], w.shape[0], dtype=torch.float16, device=x.device), _ZERO)

    def add_(self, y, x, w):
        """``y += x @ w.t()`` in place."""
        return self._run(x, w, y, _ONE)

    def _run(self, x, w, y, beta):
        n, k = w.shape
        m = x.numel() // k
        if not all(t.dtype == torch.float16 and t.is_cuda and t.is_contiguous() for t in (x, w, y)):
            raise ValueError("HalfGemm needs contiguous fp16 tensors on the GPU")
        if x.shape[-1] != k or y.shape[-1] != n or y.numel() != m * n:
            raise ValueError(f"HalfGemm: shapes {tuple(x.shape)} @ {tuple(w.shape)}.t() -> {tuple(y.shape)} do not match")
        if m == 0:
            return y
        _check(self.lib.cublasSetStream_v2(self.handle, torch.cuda.current_stream(x.device).cuda_stream), "cublasSetStream")
        # row-major y = x w^T is column-major y^T = w x^T
        _check(self.lib.cublasGemmEx(self.handle, _TRANSPOSED, _PLAIN, n, m, k, ctypes.byref(_ONE), w.data_ptr(), _HALF, k,
                                     x.data_ptr(), _HALF, k, ctypes.byref(beta), y.data_ptr(), _HALF, n, _SUM_IN_HALF,
                                     _ANY_ALGORITHM), "cublasGemmEx")
        return y
