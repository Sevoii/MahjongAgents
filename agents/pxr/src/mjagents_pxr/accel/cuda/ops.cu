// The host's side of many steps on a stream in one call (mjagents_pxr.accel.ops.Ops): n times {what, a, b, bytes}: 0 copy b
// to a, 1 launch the graph a, 2 wait for the event a, 3 record it.
#include <cuda_runtime.h>

extern "C" int pxr_ops(const long long* op, int n, void* stream) {
  const cudaStream_t st = (cudaStream_t)stream;
  for (; n--; op += 4) {
    void *a = (void*)op[1], *b = (void*)op[2];
    const cudaError_t e = op[0] == 0   ? cudaMemcpyAsync(a, b, (size_t)op[3], cudaMemcpyDefault, st)
                          : op[0] == 1 ? cudaGraphLaunch((cudaGraphExec_t)a, st)
                          : op[0] == 2 ? cudaStreamWaitEvent(st, (cudaEvent_t)a, 0)
                                       : cudaEventRecord((cudaEvent_t)a, st);
    if (e) return (int)e;
  }
  return 0;
}
