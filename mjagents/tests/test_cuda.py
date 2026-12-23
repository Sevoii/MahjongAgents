# SPDX-License-Identifier: MIT
import pytest

torch = pytest.importorskip("torch")
from mjagents.cuda import compile_kernel, is_cuda_error  # noqa: E402


def test_is_cuda_error():
    assert is_cuda_error(torch.OutOfMemoryError("x")) and is_cuda_error(RuntimeError("CUDA error: unknown"))
    assert not is_cuda_error(RuntimeError("matches no legal action")) and not is_cuda_error(ValueError("CUDA"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_compiles_without_a_cuda_toolkit(monkeypatch):
    from torch.utils import cpp_extension
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", None)
    x = torch.zeros(4, device="cuda")
    compile_kernel('extern "C" __global__ void f(float* x) { x[threadIdx.x] = V; }', "f", V=3)(
        grid=(1, 1, 1), block=(4, 1, 1), args=[x])
    assert x.tolist() == [3] * 4 and cpp_extension.CUDA_HOME is None
