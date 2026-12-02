// src/ds4/ds4_ernie_rx.cu - maya-ds4's helper-GPU expert executor for ERNIE-5.5 (see ds4_ernie_rx.h).
//
// Built apart from the engine with the helper GPU's runtime (HIP for an AMD card: tools/ds4/build_ernie_rx.sh) into a
// shared library the engine loads with dlopen (DS4_ERNIE_RX).  A decoded token's experts of one layer are computed here
// with the engine's own kernels (ds4_gguf's moe_gate_up / moe_down: ds4_iq's IQ kernels with SiTU-GLU, the weighted
// sum in plan order), asynchronously: submit() launches and returns, wait() takes the sum.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "ds4_ernie_rx.h"
#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"

#if defined(_WIN32)
#define ERNX_EXPORT __declspec(dllexport)
#else
#define ERNX_EXPORT __attribute__((visibility("default")))
#endif

namespace {

namespace gg = maya::ds4::gguf;
namespace x3 = maya::kernels::exl3;

constexpr int kMax = 16, kCall = 8;   // experts a submit; a kernel call's (the token path's plan width)
constexpr int kRows = 16, kLaunch = kRows * 2;   // (submit_rows: rows a submit; kernel calls, kMax / kCall a row)

struct GpuError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
void ck(cudaError_t e) {
    if (e != cudaSuccess) throw GpuError(cudaGetErrorString(e));
}
void require(bool b, const char* msg) {
    if (!b) throw std::runtime_error(msg);
}
int message(const char* s, char* err, size_t n) {
    if (err && n) std::snprintf(err, n, "%s", s);
    return 1;
}
struct DevScope {
    int old = -1;
    explicit DevScope(int dev) {
        ck(cudaGetDevice(&old));
        ck(cudaSetDevice(dev));
    }
    ~DevScope() {
        if (old >= 0) cudaSetDevice(old);
    }
};

struct Ctx {
    ernx_config cfg{};
    std::mutex mu;
    bool poisoned = false, pending = false;
    int parts = 0;
    int rows = 0, rl0[kRows] = {}, rpn[kRows] = {};   // the last submit's rows; each row's first call and calls
    cudaStream_t s = nullptr;
    cudaStream_t su = nullptr;       // (version 3) upload_slot's stream
    unsigned char* stage = nullptr;  // (version 3) pinned: upload_slot's blob
    bool up_busy = false;
    unsigned char* pool = nullptr;
    size_t stride = 0;
    float *x = nullptr, *h = nullptr, *out = nullptr;   // device: x [kRows][dim], h [8][ff], out [kLaunch][dim]
    unsigned long long* plan_ptr = nullptr;             // device [kLaunch][8]
    float* plan_w = nullptr;                            // device [kLaunch][8]
    float *hx = nullptr, *hout = nullptr;               // pinned: x, out [kLaunch][dim]
    unsigned long long* hplan = nullptr;
    float* hw = nullptr;
    x3::ExpertLayout lay;
    std::vector<char> filled;
    ernx_stats stats{};
};

int create(const ernx_config* cfg, void** opaque, char* err, size_t n) {
    if (!opaque) return message("null output context", err, n);
    *opaque = nullptr;
    Ctx* c = nullptr;
    try {
        require(cfg && cfg->size == sizeof(*cfg) && cfg->version == 1, "invalid config ABI");
        require(cfg->dim > 0 && cfg->ff > 0 && cfg->dim % 256 == 0 && cfg->ff % 256 == 0, "unsupported shape");
        require(cfg->slots > 0 && cfg->blob_bytes > 0, "no slots");
        require(cfg->type[0] == cfg->type[1], "gate and up of different types");
        for (int r = 0; r < 3; ++r) {
            require(gg::expert_type_ok(cfg->type[r]), "unsupported quantization");
            require(cfg->off[r] < cfg->blob_bytes, "bad blob layout");
        }
        c = new Ctx;
        c->cfg = *cfg;
        c->stride = (size_t(cfg->blob_bytes) + 255) & ~size_t(255);
        c->lay.fmt = gg::kFmtMXFP4;   // (a GGUF expert layout; the roles' types below)
        for (int r = 0; r < 3; ++r) {
            c->lay.trellis[r] = size_t(cfg->off[r]);
            c->lay.gg_type[r] = cfg->type[r];
        }
        DevScope dev(cfg->device);
        gg::set_expert_act(gg::iq::kActSitu, cfg->beta, cfg->lin);
        ck(cudaStreamCreateWithFlags(&c->s, cudaStreamNonBlocking));
        require(gg::prepare(c->s), "scratch");
        ck(cudaMalloc(reinterpret_cast<void**>(&c->pool), c->stride * cfg->slots));
        ck(cudaMalloc(reinterpret_cast<void**>(&c->x), size_t(kRows) * cfg->dim * 4));
        ck(cudaMalloc(reinterpret_cast<void**>(&c->h), size_t(kCall) * cfg->ff * 4));
        ck(cudaMalloc(reinterpret_cast<void**>(&c->out), size_t(kLaunch) * cfg->dim * 4));
        ck(cudaMalloc(reinterpret_cast<void**>(&c->plan_ptr), kLaunch * kCall * sizeof(unsigned long long)));
        ck(cudaMalloc(reinterpret_cast<void**>(&c->plan_w), kLaunch * kCall * sizeof(float)));
        ck(cudaHostAlloc(reinterpret_cast<void**>(&c->hx), size_t(kRows) * cfg->dim * 4, cudaHostAllocDefault));
        ck(cudaHostAlloc(reinterpret_cast<void**>(&c->hout), size_t(kLaunch) * cfg->dim * 4, cudaHostAllocDefault));
        ck(cudaHostAlloc(reinterpret_cast<void**>(&c->hplan), kLaunch * kCall * sizeof(unsigned long long),
                         cudaHostAllocDefault));
        ck(cudaHostAlloc(reinterpret_cast<void**>(&c->hw), kLaunch * kCall * sizeof(float), cudaHostAllocDefault));
        ck(cudaStreamCreateWithFlags(&c->su, cudaStreamNonBlocking));
        ck(cudaHostAlloc(reinterpret_cast<void**>(&c->stage), cfg->blob_bytes, cudaHostAllocDefault));
        c->filled.assign(cfg->slots, 0);
        c->stats.pool_bytes = c->stride * cfg->slots;
        *opaque = c;
        return 0;
    } catch (const std::exception& e) {
        if (c) {
            cudaFree(c->pool);
            delete c;
        }
        return message(e.what(), err, n);
    }
}

template <class F>
int invoke(void* opaque, char* err, size_t n, F fn) {
    if (!opaque) return message("null context", err, n);
    Ctx* c = static_cast<Ctx*>(opaque);
    std::lock_guard<std::mutex> lk(c->mu);
    try {
        require(!c->poisoned, "context poisoned by a runtime failure");
        DevScope dev(c->cfg.device);
        fn(*c);
        return 0;
    } catch (const GpuError& e) {
        c->poisoned = true;
        return message(e.what(), err, n);
    } catch (const std::exception& e) {
        return message(e.what(), err, n);
    }
}

int upload(void* opaque, uint32_t slot, const void* blob, size_t bytes, char* err, size_t n) {
    return invoke(opaque, err, n, [&](Ctx& c) {
        require(slot < c.cfg.slots && blob != nullptr && bytes == c.cfg.blob_bytes, "bad upload");
        ck(cudaMemcpy(c.pool + size_t(slot) * c.stride, blob, bytes, cudaMemcpyHostToDevice));
        c.filled[slot] = 1;
        ++c.stats.uploads;
    });
}

// (version 3, local) a slot refilled beside the submits: closed under the lock, the blob staged and copied on su
// with the context unlocked (a submit of other slots runs meanwhile), opened again when the copy has landed
int upload_slot(void* opaque, uint32_t slot, const void* blob, size_t bytes, char* err, size_t n) {
    if (!opaque) return message("null context", err, n);
    Ctx* c = static_cast<Ctx*>(opaque);
    {
        std::lock_guard<std::mutex> lk(c->mu);
        if (c->poisoned) return message("context poisoned by a runtime failure", err, n);
        if (!(slot < c->cfg.slots && blob != nullptr && bytes == c->cfg.blob_bytes && !c->up_busy))
            return message("bad refill", err, n);
        c->filled[slot] = 0;
        c->up_busy = true;
    }
    int rc = 0;
    try {
        std::memcpy(c->stage, blob, bytes);
        DevScope dev(c->cfg.device);
        ck(cudaMemcpyAsync(c->pool + size_t(slot) * c->stride, c->stage, bytes, cudaMemcpyHostToDevice, c->su));
        ck(cudaStreamSynchronize(c->su));
    } catch (const GpuError& e) {
        std::lock_guard<std::mutex> lk(c->mu);
        c->poisoned = true;
        rc = message(e.what(), err, n);
    } catch (const std::exception& e) {
        rc = message(e.what(), err, n);
    }
    std::lock_guard<std::mutex> lk(c->mu);
    c->up_busy = false;
    if (rc == 0) {
        c->filled[slot] = 1;
        ++c->stats.uploads;
    }
    return rc;
}

int submit_rows(void* opaque, uint32_t rows, const uint32_t* count, const uint32_t* slots, const float* w,
                const float* x, char* err, size_t n) {
    return invoke(opaque, err, n, [&](Ctx& c) {
        require(!c.pending, "a submit is already in flight");
        require(rows >= 1 && rows <= kRows && count && slots && w && x, "bad submit arguments");
        uint32_t total = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            require(count[r] <= kMax, "bad submit arguments");
            total += count[r];
        }
        require(total >= 1, "bad submit arguments");
        const int D = c.cfg.dim;
        // the plans first (a call a row's 1..8 experts), checked before anything is queued
        int nl = 0;
        uint32_t at = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            c.rl0[r] = nl;
            c.rpn[r] = (int) ((count[r] + kCall - 1) / kCall);
            for (int p = 0; p < c.rpn[r]; ++p, ++nl) {
                const int i0 = p * kCall, k = std::min<int>(kCall, (int) count[r] - i0);
                for (int i = 0; i < kCall; ++i) {
                    c.hplan[nl * kCall + i] = 0;
                    c.hw[nl * kCall + i] = 0.0f;
                }
                for (int i = 0; i < k; ++i) {
                    const uint32_t sl = slots[at + uint32_t(i0 + i)];
                    require(sl < c.cfg.slots && c.filled[sl], "slot not filled");
                    c.hplan[nl * kCall + i] = (unsigned long long) (c.pool + size_t(sl) * c.stride);
                    c.hw[nl * kCall + i] = w[at + uint32_t(i0 + i)];
                }
            }
            at += count[r];
        }
        std::memcpy(c.hx, x, size_t(rows) * D * 4);
        ck(cudaMemcpyAsync(c.x, c.hx, size_t(rows) * D * 4, cudaMemcpyHostToDevice, c.s));
        ck(cudaMemcpyAsync(c.plan_ptr, c.hplan, size_t(nl) * kCall * sizeof(unsigned long long), cudaMemcpyHostToDevice,
                           c.s));
        ck(cudaMemcpyAsync(c.plan_w, c.hw, size_t(nl) * kCall * sizeof(float), cudaMemcpyHostToDevice, c.s));
        for (uint32_t r = 0; r < rows; ++r)
            for (int p = 0; p < c.rpn[r]; ++p) {
                const int li = c.rl0[r] + p;
                x3::MoeArgs a;
                a.plan_ptr = c.plan_ptr + li * kCall;
                a.plan_w = c.plan_w + li * kCall;
                a.lay = c.lay;
                a.k = std::min<int>(kCall, (int) count[r] - p * kCall);
                a.n_embd = D;
                a.n_ff = c.cfg.ff;
                a.limit = c.cfg.beta;
                const int e0 = gg::launch_errors();
                gg::moe_gate_up(a, c.x + size_t(r) * D, c.h, c.s);
                gg::moe_down(a, c.h, nullptr, c.out + size_t(li) * D, c.s);
                ck(cudaGetLastError());
                require(gg::launch_errors() == e0, "a kernel launch failed");
            }
        ck(cudaMemcpyAsync(c.hout, c.out, size_t(nl) * D * 4, cudaMemcpyDeviceToHost, c.s));
        c.rows = (int) rows;
        c.parts = nl;
        c.pending = true;
        ++c.stats.submits;
        c.stats.experts += total;
    });
}

int submit(void* opaque, uint32_t count, const uint32_t* slots, const float* w, const float* x, char* err, size_t n) {
    if (count < 1) return message("bad submit arguments", err, n);
    return submit_rows(opaque, 1, &count, slots, w, x, err, n);
}

int wait(void* opaque, float* out, char* err, size_t n) {
    return invoke(opaque, err, n, [&](Ctx& c) {
        require(c.pending && out != nullptr, "nothing submitted");
        c.pending = false;
        ck(cudaStreamSynchronize(c.s));
        const int D = c.cfg.dim;
        for (int r = 0; r < c.rows; ++r) {   // (a row's calls summed in order, as submit's were)
            float* o = out + size_t(r) * D;
            if (c.rpn[r] == 0) {
                std::fill(o, o + D, 0.0f);
                continue;
            }
            std::memcpy(o, c.hout + size_t(c.rl0[r]) * D, size_t(D) * 4);
            for (int p = 1; p < c.rpn[r]; ++p)
                for (int e = 0; e < D; ++e) o[e] += c.hout[size_t(c.rl0[r] + p) * D + e];
        }
    });
}

int device(int32_t dev, ernx_device* out, char* err, size_t n) {
    if (out == nullptr || out->size < sizeof(ernx_device) || out->version != 1) return message("bad device info", err, n);
    try {
        DevScope ds(dev);
        size_t fr = 0, tot = 0;
        ck(cudaMemGetInfo(&fr, &tot));
        out->total = tot;
        out->free = fr;
        if (cudaDeviceGetPCIBusId(out->pci, (int) sizeof out->pci, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            out->pci[0] = 0;
        }
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess)
            std::snprintf(out->name, sizeof out->name, "%s", p.name);
        else {
            (void) cudaGetLastError();
            out->name[0] = 0;
        }
        return 0;
    } catch (const std::exception& e) {
        return message(e.what(), err, n);
    }
}

int stats(void* opaque, ernx_stats* out, char* err, size_t n) {
    return invoke(opaque, err, n, [&](Ctx& c) {
        require(out != nullptr, "null stats");
        *out = c.stats;
    });
}

int destroy(void** opaque, char* err, size_t n) {
    if (!opaque || !*opaque) return 0;
    Ctx* c = static_cast<Ctx*>(*opaque);
    *opaque = nullptr;
    int rc = 0;
    try {
        std::lock_guard<std::mutex> lk(c->mu);
        DevScope dev(c->cfg.device);
        if (c->s) cudaStreamSynchronize(c->s);
        if (c->su) cudaStreamSynchronize(c->su);
        cudaFreeHost(c->stage);
        cudaFree(c->pool);
        cudaFree(c->x);
        cudaFree(c->h);
        cudaFree(c->out);
        cudaFree(c->plan_ptr);
        cudaFree(c->plan_w);
        cudaFreeHost(c->hx);
        cudaFreeHost(c->hout);
        cudaFreeHost(c->hplan);
        cudaFreeHost(c->hw);
    } catch (const std::exception& e) {
        rc = message(e.what(), err, n);
    }
    delete c;
    return rc;
}

const ernx_api kApi = {sizeof(ernx_api), 3, create, upload, submit, wait, stats, destroy, submit_rows, device,
                       upload_slot};

}  // namespace

extern "C" ERNX_EXPORT const ernx_api* ernx_get_api(uint32_t version) {
    return version >= 1 && version <= 3 ? &kApi : nullptr;   // (version 2: submit_rows and device; 3: upload_slot)
}
