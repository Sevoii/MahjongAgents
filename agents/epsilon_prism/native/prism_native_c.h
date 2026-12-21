// SPDX-License-Identifier: GPL-3.0-or-later
// C ABI wrapper over KoutaChan/Epsilon's CUDA inference kernels (no JNI or LibTorch).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifdef PRISM_NATIVE_BUILD
#    define PRISM_API __declspec(dllexport)
#  else
#    define PRISM_API __declspec(dllimport)
#  endif
#else
#  define PRISM_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Returns the ModelDeclaration schema ABI compiled into this library.
PRISM_API int32_t prism_declaration_abi(void);

// Returns 0 if `device` supports this library's BF16 MMA kernels and compiled SM target.
PRISM_API int32_t prism_device_check(int32_t device, char* err, int32_t err_len);

// Allocates / frees page-locked host memory for async H2D/D2H transfers.
PRISM_API int32_t prism_pinned_alloc(size_t bytes, void** out_ptr, char* err, int32_t err_len);
PRISM_API void prism_pinned_free(void* ptr);

// Creates a CUDA inference Plan and its dedicated non-blocking stream.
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
    int32_t err_len);

// Uploads a packed WeightPack buffer to the Plan and synchronizes its stream.
PRISM_API int32_t prism_plan_upload_weights(
    void* plan,
    const void* pack,
    size_t pack_bytes,
    int64_t version,
    char* err,
    int32_t err_len);

// Submits a batch forward pass asynchronously on the Plan's stream.
// `sections` must point to 15 size_t offsets matching prism::Section order (256-byte aligned).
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
    int32_t err_len);

// Synchronizes the Plan's stream.
PRISM_API int32_t prism_plan_sync(void* stream, char* err, int32_t err_len);

// Synchronizes the Plan's stream and computes greedy argmax per row (exact Java NaN-at-0, lowest-index ties).
PRISM_API int32_t prism_plan_sync_argmax(
    void* stream,
    const float* scores,
    const int32_t* row_first_action,
    const int32_t* row_actions,
    int32_t rows,
    int32_t* out_picks,
    char* err,
    int32_t err_len);

// Synchronizes the Plan's stream on its device, then destroys the Plan and stream.
PRISM_API void prism_plan_destroy(int32_t device, void* plan, void* stream);

#ifdef __cplusplus
}
#endif
