// src/ds4/ds4_ernie_rx.h - the C interface between maya-ds4 (ERNIE-5.5) and a helper GPU's expert executor
// (libmaya_ds4_ernie_rx.so, built from ds4_ernie_rx.cu with the helper GPU's own runtime - HIP on an AMD card - and
// loaded with dlopen): routed experts held in that GPU's memory and computed there for a decoded token while the CPU
// lane computes the others.  No runtime handle or device pointer crosses the boundary; host arrays are the caller's.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// One pool of experts of one layout (the same three ggml types and blob layout): `slots` blobs on the helper GPU, an
/// expert's blob gate | up | down at off[0..2].
typedef struct ernx_config {
    uint32_t size, version;   // sizeof, 1
    int32_t device;           // the helper runtime's own ordinal
    int32_t dim, ff;          // the experts' input / output width and their hidden width (multiples of 256)
    int32_t type[3];          // gate, up, down: ggml type ids (gate and up of one type)
    uint64_t off[3];          // each role's byte offset in a blob
    uint64_t blob_bytes;
    uint32_t slots;
    float beta, lin;          // SiTU-GLU's beta and linear beta
} ernx_config;

/// (version 2, local) The helper GPU as the library's runtime sees it - for the engine's report of its cards.
typedef struct ernx_device {
    uint32_t size, version;   // sizeof, 1 (the caller's)
    char pci[32];             // its PCI address ("0000:03:00.0"; "" when the runtime can't say)
    char name[96];            // the runtime's name for it
    uint64_t total, free;     // its memory now, bytes
} ernx_device;

typedef struct ernx_stats {
    uint64_t pool_bytes, uploads, submits, experts;
} ernx_stats;

typedef struct ernx_api {
    uint32_t size, version;
    int (*create)(const ernx_config*, void** ctx, char* err, size_t n);
    int (*upload)(void* ctx, uint32_t slot, const void* blob, size_t bytes, char* err, size_t n);
    /// Starts out[dim] = sum_i w[i] * down(situ(gate(x), up(x))) over the 1..16 experts in slots[] (x [dim] F32, read
    /// before the call returns); returns at once.  One submit in flight a context: wait() before the next.
    int (*submit)(void* ctx, uint32_t count, const uint32_t* slots, const float* w, const float* x, char* err, size_t n);
    /// Waits for the last submit and writes its out[dim].
    int (*wait)(void* ctx, float* out, char* err, size_t n);
    int (*stats)(void* ctx, ernx_stats* out, char* err, size_t n);
    int (*destroy)(void** ctx, char* err, size_t n);
    /// (version 2, local) Starts out[r][dim] = row r's sum, as submit's, over its count[r] (0..16) experts, for rows
    /// 1..16 (x [rows][dim] F32 and slots / w row after row, read before the call returns); wait() then writes
    /// out[rows][dim].  One submit of either kind in flight a context.
    int (*submit_rows)(void* ctx, uint32_t rows, const uint32_t* count, const uint32_t* slots, const float* w,
                       const float* x, char* err, size_t n);
    /// (version 2, local) Fills *out for the runtime's device `device` (out->size and ->version set by the caller).
    int (*device)(int32_t device, ernx_device* out, char* err, size_t n);
    /// (version 3, local) Refills `slot` with blob while submits run on the context: the slot closes first (a submit
    /// naming it fails until the copy is done), the copy goes through a pinned buffer on a stream of its own, and the
    /// call returns when it has landed.  One refill at a time a context, from one thread.
    int (*upload_slot)(void* ctx, uint32_t slot, const void* blob, size_t bytes, char* err, size_t n);
    /// (version 4, local) A prompt chunk's experts on the helper, blocking: n_exp experts (their slots), expert i owning
    /// the pairs [bounds[i], bounds[i + 1]) (bounds[0] = 0, each range not empty); pair p's input is x row idx[p] (x
    /// [rows][dim] F32) and out[p][dim] its expert's output, unweighted - the prompt path's set kernels (ds4_gguf's
    /// set_gate_up / set_down), the experts gathered side by side a piece at a time.  x and out may be the caller's
    /// pinned memory (the same runtime).  One call at a time a device (the contexts of a card share the scratch).
    int (*run_set)(void* ctx, uint32_t n_exp, const uint32_t* slots, const int32_t* bounds, uint32_t rows,
                   const int32_t* idx, const float* x, float* out, char* err, size_t n);
} ernx_api;

/// a version 1 library's ernx_api: up to destroy
#define ERNX_API_V1_SIZE offsetof(ernx_api, submit_rows)
/// a version 2 library's ernx_api: up to device
#define ERNX_API_V2_SIZE offsetof(ernx_api, upload_slot)
/// a version 3 library's ernx_api: up to upload_slot
#define ERNX_API_V3_SIZE offsetof(ernx_api, run_set)

typedef const ernx_api* (*ernx_get_api_fn)(uint32_t version);

#ifdef __cplusplus
}
#endif
