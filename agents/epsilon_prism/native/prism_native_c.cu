// SPDX-License-Identifier: GPL-3.0-or-later
// C ABI wrapper over KoutaChan/Epsilon's CUDA inference kernels (no JNI or LibTorch).
#include "prism_native_c.h"

#include "batch_executor.h"
#include "device_stream.h"
#include "model_declaration.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>

namespace {

void write_err(char* err, int32_t err_len, const char* msg) {
  if (err == nullptr || err_len <= 0) return;
  if (msg == nullptr) {
    err[0] = '\0';
    return;
  }
  std::strncpy(err, msg, static_cast<size_t>(err_len - 1));
  err[err_len - 1] = '\0';
}

template <class Fn>
int32_t guarded(char* err, int32_t err_len, Fn&& fn) {
  write_err(err, err_len, nullptr);
  try {
    fn();
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return -1;
  } catch (...) {
    write_err(err, err_len, "unknown native CUDA error");
    return -2;
  }
}

}  // namespace

extern "C" {

PRISM_API int32_t prism_declaration_abi(void) {
  return prism::schema::version;
}

PRISM_API int32_t prism_device_check(int32_t device, char* err, int32_t err_len) {
  return guarded(err, err_len, [&] {
    cudaDeviceProp props{};
    prism::runtime::checkCuda(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");
    if (props.major < 8 || props.warpSize != 32) {
      throw std::runtime_error("CUDA inference requires Ampere+ (SM >= 8.0) BF16 MMA and 32-lane warps");
    }
    const int capability = 10 * props.major + props.minor;
    constexpr int targets[] = {__CUDA_ARCH_LIST__};
    std::string compiled;
    for (int target : targets) {
      if (target / 10 == capability) return;
      if (!compiled.empty()) compiled += ", ";
      compiled += "sm_" + std::to_string(target / 10);
    }
    throw std::runtime_error(
        "CUDA device " + std::to_string(device) + " is sm_" + std::to_string(capability) +
        "; prism_native was built for " + compiled);
  });
}

PRISM_API int32_t prism_pinned_alloc(size_t bytes, void** out_ptr, char* err, int32_t err_len) {
  return guarded(err, err_len, [&] {
    if (out_ptr == nullptr) throw std::invalid_argument("out_ptr is null");
    *out_ptr = nullptr;
    if (bytes == 0) return;
    prism::runtime::checkCuda(cudaHostAlloc(out_ptr, bytes, cudaHostAllocDefault), "cudaHostAlloc");
  });
}

PRISM_API void prism_pinned_free(void* ptr) {
  if (ptr != nullptr) {
    (void)cudaFreeHost(ptr);
  }
}

PRISM_API int32_t prism_plan_create(
    int32_t device,
    const uint8_t* declaration,
    size_t declaration_len,
    int32_t abi,
    int32_t count_offset,
    int32_t segments_offset,
    int32_t rows,
    int32_t events,
    int32_t transitions,
    int32_t actions,
    size_t input_bytes,
    size_t weight_bytes,
    void** out_plan,
    void** out_stream,
    char* err,
    int32_t err_len) {
  return guarded(err, err_len, [&] {
    if (out_plan == nullptr || out_stream == nullptr) throw std::invalid_argument("output pointer is null");
    if (declaration == nullptr || declaration_len == 0) throw std::invalid_argument("declaration is empty");
    *out_plan = nullptr;
    *out_stream = nullptr;
    prism::runtime::DeviceScope scope(device);
    cudaStream_t stream = nullptr;
    prism::runtime::checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    try {
      prism::PlanShape capacity{};
      capacity.rows = rows;
      capacity.events = events;
      capacity.transitions = transitions;
      capacity.actions = actions;
      capacity.inputBytes = input_bytes;
      capacity.weightBytes = weight_bytes;
      prism::PlanShape shape =
          prism::declaredPlan(declaration, declaration_len, abi, capacity, count_offset, segments_offset);
      auto* plan = new prism::Plan(device, stream, shape);
      *out_plan = plan;
      *out_stream = stream;
    } catch (...) {
      (void)cudaStreamDestroy(stream);
      throw;
    }
  });
}

PRISM_API int32_t prism_plan_upload_weights(
    void* plan,
    const void* pack,
    size_t pack_bytes,
    int64_t version,
    char* err,
    int32_t err_len) {
  return guarded(err, err_len, [&] {
    if (plan == nullptr) throw std::invalid_argument("plan is null");
    if (pack == nullptr || pack_bytes == 0) throw std::invalid_argument("pack is empty");
    reinterpret_cast<prism::Plan*>(plan)->uploadWeights(pack, pack_bytes, version);
  });
}

PRISM_API int32_t prism_plan_forward_async(
    void* plan,
    const void* input,
    int32_t rows,
    int32_t events,
    int32_t transitions,
    int32_t actions,
    size_t bytes,
    const size_t* sections,
    float* scores,
    int64_t version,
    char* err,
    int32_t err_len) {
  return guarded(err, err_len, [&] {
    if (plan == nullptr) throw std::invalid_argument("plan is null");
    if (input == nullptr || sections == nullptr || scores == nullptr) {
      throw std::invalid_argument("null buffer passed to forward");
    }
    if (rows < 0 || events < 0 || transitions < 0 || actions < 0) {
      throw std::invalid_argument("negative batch dimension passed to forward");
    }
    prism::BatchShape shape{};
    shape.rows = rows;
    shape.events = events;
    shape.transitions = transitions;
    shape.actions = actions;
    shape.bytes = bytes;
    for (int s = 0; s < prism::kSections; ++s) {
      shape.section[s] = sections[s];
    }
    reinterpret_cast<prism::Plan*>(plan)->forward(input, shape, scores, version);
  });
}

PRISM_API int32_t prism_plan_sync(void* stream, char* err, int32_t err_len) {
  return guarded(err, err_len, [&] {
    if (stream == nullptr) throw std::invalid_argument("stream is null");
    prism::runtime::checkCuda(
        cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)),
        "cudaStreamSynchronize");
  });
}

PRISM_API int32_t prism_plan_sync_argmax(
    void* stream,
    const float* scores,
    const int32_t* row_first_action,
    const int32_t* row_actions,
    int32_t rows,
    int32_t* out_picks,
    char* err,
    int32_t err_len) {
  return guarded(err, err_len, [&] {
    if (stream == nullptr || scores == nullptr || row_first_action == nullptr ||
        row_actions == nullptr || out_picks == nullptr) {
      throw std::invalid_argument("null pointer passed to sync_argmax");
    }
    if (rows < 0) throw std::invalid_argument("negative rows passed to sync_argmax");
    prism::runtime::checkCuda(
        cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)),
        "cudaStreamSynchronize");
    for (int32_t r = 0; r < rows; ++r) {
      const int32_t a0 = row_first_action[r];
      const int32_t n = row_actions[r];
      if (a0 < 0 || n <= 0) {
        throw std::invalid_argument("invalid action slice passed to sync_argmax");
      }
      int32_t best_idx = 0;
      float best_val = scores[a0];
      for (int32_t i = 1; i < n; ++i) {
        const float v = scores[a0 + i];
        // Matches GreedyPlayer: strict `>` keeps lowest index on ties and index 0 on NaN-at-0.
        if (v > best_val) {
          best_val = v;
          best_idx = i;
        }
      }
      out_picks[r] = best_idx;
    }
  });
}

PRISM_API void prism_plan_destroy(int32_t device, void* plan, void* stream) {
  if (plan == nullptr && stream == nullptr) return;
  try {
    prism::runtime::DeviceScope scope(device);
    if (stream != nullptr) {
      (void)cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));
    }
    if (plan != nullptr) {
      delete reinterpret_cast<prism::Plan*>(plan);
    }
    if (stream != nullptr) {
      (void)cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream));
    }
  } catch (...) {
    // Do not unwind across the C ABI during teardown.
  }
}

}  // extern "C"
