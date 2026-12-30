// ggml Direct3D 11 backend
//
// A port of the D3D12 backend to D3D11, for GPUs and drivers where D3D12 is missing or broken:
//  - the op encoders and the HLSL kernels are the D3D12 backend's; kernels compile at runtime to cs_5_0
//    with d3dcompiler_47.dll (FXC), which is part of Windows
//  - every tensor buffer gets a fake GPU address; a dispatch turns each address into a cached raw UAV
//  - one immediate context, no explicit barriers (D3D11 orders dependent dispatches itself)

#include "ggml-d3d11.h"

#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"
#include "ggml-d3d11-reorder.hpp"

#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include "ggml-d3d11-shaders.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11_4.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef GGML_D3D11_DEBUG
#define D3D11_LOG_DEBUG(...) GGML_LOG_DEBUG("ggml_d3d11: " __VA_ARGS__)
#else
#define D3D11_LOG_DEBUG(...)
#endif

// Below 16 columns the matvec kernel is as fast or faster (MTT S80 pp8 -9%, R9700 pp2 -27%, 2026-09-21)
// rows of dst per tiled workgroup (TILE_M in mul_mat_tiled.hlsl; 64 or 128)
#ifndef GGML_D3D11_TILE_M
#define GGML_D3D11_TILE_M           128   // v0.3.0: 128 rows per tiled workgroup (exp353 and later all measured with 128); env-free, per-type override: Q6_K 64
#endif
// Q6_K runs faster with 64 rows per workgroup (exp327 vs exp338: 47.5 vs 48.4 t/s pp512 on Intel), every other type with GGML_D3D11_TILE_M.
// exp1200: F32 weights also take 64 rows (exp1196, ZX C-960: the 128-row F32 tile is 97 % of octo's GPU time, ~400 ms per dispatch;
// D3D12 keeps F32 on 64 rows since exp1170 for the Iris Xe).
static uint32_t ggml_d3d11_tile_m(ggml_type t) {
    return (t == GGML_TYPE_Q6_K || t == GGML_TYPE_F32) ? 64u : (uint32_t) GGML_D3D11_TILE_M;
}
#ifndef GGML_D3D11_TILED_MMID_DEFAULT
#define GGML_D3D11_TILED_MMID_DEFAULT 16   // exp358: MUL_MAT_ID tiled gate (tokens), separate from the dense MUL_MAT gate; env GGML_D3D11_TILED_MMID
#endif
#ifndef GGML_D3D11_MV_MULTI_DEFAULT
#define GGML_D3D11_MV_MULTI_DEFAULT 1   // exp360: word-window mat-vec for 2..4 columns per dispatch (Q4_0, Q8_0); env GGML_D3D11_MV_MULTI
#endif
#ifndef GGML_D3D11_TILED_DEFAULT
#define GGML_D3D11_TILED_DEFAULT    16
#endif
#define D3D11_WG_SIZE               256
#define D3D11_MAX_WG_PER_DIM        65535
#define D3D11_MAX_ROOT_UAVS         12   // 2 DWORDs each in the root signature
#define D3D11_VA_WRITTEN            (1ull << 62)   // tag bit on a binding address: the dispatch writes this tensor
#define D3D11_BINDING_ALIGNMENT     256   // root CBV alignment, also used for tensor UAV base addresses
#define D3D11_PARAM_SLOT_SIZE       256
#define D3D11_PARAM_SLOT_COUNT      8192
#define D3D11_QUERY_CAPACITY        (2 * D3D11_PARAM_SLOT_COUNT)
#define D3D11_STAGING_SIZE          (64ull * 1024 * 1024)
#define D3D11_TAIL_SIZE             (16ull * 1024 * 1024)   // exp1631
#define D3D11_UPLOAD_WAIT_BYTES     (256ull * 1024 * 1024)   // see ggml_backend_d3d11_buffer_set_tensor
#define D3D11_MEMSET_BYTES_PER_THREAD 16
// Windows moves whole buffers to system memory when a process is over its VRAM budget. With 256 MiB
// buffers less of the hot data moved (MTT S80, a 13.7 GB model over a 13 GB budget: tg32 5.5 -> 8.5 t/s).
#define D3D11_DEFAULT_MAX_ALLOC     (256ull * 1024 * 1024)
// a buffer with raw views holds at most 2^27 32-bit elements (512 MiB): CreateUnorderedAccessView fails with
// E_INVALIDARG on any view of a larger buffer (gemma-4 per-layer token embedding, 536871168 bytes)
#define D3D11_MAX_BUFFER_BYTES      ((4ull << D3D11_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP) - 256)
// the largest tensor: its buffer gets one binding alignment of slack. A buffer of exactly 512 MiB (2^27 words) can be created,
// but the runtime then refuses every view of it (exp1550: it counts the words modulo 2^27)
#define D3D11_MAX_TENSOR_BYTES      (D3D11_MAX_BUFFER_BYTES - 256)
#define D3D11_DEFAULT_SUBMIT_BATCH  64    // dispatches per command list (GGML_D3D11_SUBMIT_BATCH)

#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))
// work budget per submission for kernels with long per-thread loops (flash attention, gated delta net,
// argsort): small enough that one command list stays well inside the Windows GPU timeout on slow cards
#define D3D11_FLASH_ATTN_WORK (1ull << 25)
#define D3D11_FLASH_ATTN_BLK      32                    // KV entries per flash attention block thread
#define D3D11_FLASH_ATTN_WG       64                    // threads per group of flash attention pass 1 and COMBINE
#define D3D11_FLASH_ATTN_TMP_MAX  (64ull * 1024 * 1024)   // cap on the block results buffer

/* Minimal COM smart pointer (avoids a WRL dependency for MinGW builds) */

template <typename T> struct com_ptr {
    T * p = nullptr;

    com_ptr() = default;
    com_ptr(const com_ptr & o) : p(o.p) { if (p) { p->AddRef(); } }
    com_ptr(com_ptr && o) noexcept : p(o.p) { o.p = nullptr; }
    com_ptr & operator=(const com_ptr & o) {
        if (this != &o) { reset(); p = o.p; if (p) { p->AddRef(); } }
        return *this;
    }
    com_ptr & operator=(com_ptr && o) noexcept {
        if (this != &o) { reset(); p = o.p; o.p = nullptr; }
        return *this;
    }
    ~com_ptr() { reset(); }

    void reset() { if (p) { p->Release(); p = nullptr; } }
    T ** put() { reset(); return &p; }
    T * get() const { return p; }
    T * operator->() const { return p; }
    explicit operator bool() const { return p != nullptr; }
};

static double ggml_d3d11_time_us() {
    static LARGE_INTEGER freq = {};
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double) now.QuadPart * 1e6 / (double) freq.QuadPart;
}

static void ggml_d3d11_check(HRESULT hr, const char * what) {
    if (FAILED(hr)) {
        GGML_LOG_ERROR("ggml_d3d11: %s failed with HRESULT 0x%08lx\n", what, (unsigned long) hr);
        GGML_ABORT("ggml_d3d11: %s failed", what);
    }
}

static std::string ggml_d3d11_wide_to_utf8(const wchar_t * w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) {
        WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    }
    return s;
}

static std::wstring ggml_d3d11_utf8_to_wide(const std::string & s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(n > 0 ? n - 1 : 0, L'\0');
    if (n > 1) {
        MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    }
    return w;
}

// All device buffers report the same fake host base pointer; a tensor's byte offset inside its
// buffer is recovered from tensor->data (same scheme as the WebGPU backend).
static void * const d3d11_ptr_base = (void *) (uintptr_t) 0x1000;  // NOLINT

static size_t ggml_d3d11_tensor_offset(const ggml_tensor * tensor) {
    const ggml_tensor * base_tensor = tensor->view_src ? tensor->view_src : tensor;
    return (size_t) ((uintptr_t) base_tensor->data - (uintptr_t) d3d11_ptr_base) + tensor->view_offs;
}

/* Structs */

// the D3D12 op encoders pass GPU addresses and shader model levels; D3D11 has neither, so both are emulated
typedef uint64_t D3D11_GPU_VIRTUAL_ADDRESS;
enum D3D_SHADER_MODEL { D3D_SHADER_MODEL_6_0 = 0x60 };
enum d3d11_heap_type { D3D11_HEAP_TYPE_DEFAULT };

struct d3d11_caps {
    D3D_SHADER_MODEL shader_model = D3D_SHADER_MODEL_6_0;
    bool             native_16bit = true;    // f16 loads and stores are emulated with 32-bit words
    bool             wave_ops     = false;
    uint32_t         wave_min     = 0;
    uint32_t         wave_max     = 0;
    bool             uma          = false;
};

struct d3d11_pipeline {
    com_ptr<ID3D11ComputeShader> cs;
    std::string                  name;
    std::string                  shader_name;   // with source and defines: to build the slot-alias variants
    const char *                 source = nullptr;
    std::vector<std::string>     defines;
};

struct d3d11_device_ctx;

// a device buffer with a fake GPU address; reference counted so that com_ptr can hold it
struct d3d11_res {
    std::atomic<long>     refs{ 1 };
    d3d11_device_ctx *    dev  = nullptr;
    com_ptr<ID3D11Buffer> buf;
    uint64_t              va   = 0;
    size_t                size = 0;

    void     AddRef() { refs++; }
    void     Release();
    uint64_t GetGPUVirtualAddress() const { return va; }
};

struct d3d11_device_ctx {
    std::string name;   // "D3D110"
    std::string desc;   // adapter description
    uint32_t    vendor_id     = 0;
    bool        f16_atomic_unsafe = false;   // exp1105: InterlockedAnd/Or f16 stores crash this GPU (ZX C-960)
    size_t      dedicated_mem = 0;
    size_t      shared_mem    = 0;
    size_t      max_alloc     = D3D11_DEFAULT_MAX_ALLOC;
    size_t      max_buffer    = D3D11_MAX_BUFFER_BYTES + 256;   // largest single buffer (exp1465: 256 MiB on Zhaoxin)
    d3d11_caps  caps;

    com_ptr<IDXGIAdapter1>       adapter;
    com_ptr<ID3D11Device>        device;
    com_ptr<ID3D11DeviceContext> ctx;
    com_ptr<ID3D11Buffer>        cbuf;        // kernel parameters, rewritten before every dispatch
    com_ptr<ID3D11Buffer>        iq_tables[3]; // codebooks of iq1_s, iq2_s, iq3_s for register b1, see ggml_d3d11_iq_table
    com_ptr<ID3D11Query>         done_query;  // event query for submit_and_wait
    // fence + event for submit_and_wait (D3D11.4): the CPU sleeps instead of spinning on done_query.
    // Null when the runtime or driver has no fences, or with GGML_D3D11_SPIN_WAIT.
    com_ptr<ID3D11DeviceContext4> ctx4;
    com_ptr<ID3D11Fence>          fence;
    HANDLE                        fence_event = nullptr;
    uint64_t                      fence_value = 0;
    uint32_t                     max_uavs = 8;
    com_ptr<ID3D11InfoQueue>     info;        // debug layer messages, with GGML_D3D11_DEBUG

    // fake address space: buffer base -> buffer, and address -> raw UAV starting there
    uint64_t                                                          next_va = 1ull << 40;
    std::map<uint64_t, d3d11_res *>                                   res_map;
    std::map<std::pair<uint64_t, uint64_t>, com_ptr<ID3D11UnorderedAccessView>> uavs;   // (start, end)
    std::unordered_map<uint64_t, uint64_t> bind_end;   // start -> end of the tensors bound for the next dispatch
    // outputs of the nodes being encoded: a dispatch at node i can only write nodes i and after (fused ones)
    const ggml_tensor *                    out_nodes[8] = {};
    std::unordered_set<uint64_t>           prefetch_sigs;   // exp398: shape signatures of graphs already collected
    std::unordered_set<uint64_t>           compute_sigs;    // exp401: same for graph_compute
    com_ptr<d3d11_res> alias_copy[D3D11_MAX_ROOT_UAVS];   // per slot: copy of a slot that shares a buffer

    // staging for set/get tensor
    com_ptr<ID3D11Buffer> readback_buf;

    // exp1631: what the host read after the graph with this key; copied into tail_buf behind the next graph with the same key,
    // so that one wait serves the graph and all its reads
    struct host_read {
        ID3D11Buffer * res;
        size_t         off, size, dst;   // dst = place in tail_buf
        bool           used;
    };
    std::unordered_map<uint64_t, std::vector<host_read>> graph_reads;
    std::vector<host_read>                               tail_reads;             // the copies in tail_buf
    com_ptr<ID3D11Buffer>                                tail_buf;
    uint64_t                                             graph_key  = 0;         // the last computed graph, 0 = none
    bool                                                 tail_valid = false;     // nothing was written since that graph
    uint64_t                                             n_tail_hit = 0;

    // flash attention block results, grown on demand
    com_ptr<d3d11_res> fa_tmp;
    size_t             fa_tmp_size = 0;
    // exp1055: split-K partial products of the tiled MUL_MAT, grown on demand
    com_ptr<d3d11_res> sk_tmp;
    size_t             sk_tmp_size = 0;
    uint64_t           fa_work     = D3D11_FLASH_ATTN_WORK;   // adapted to the measured submit time
    bool               fa_work_fixed = false;                 // GGML_D3D11_FA_WORK: no adaptation

    uint32_t submit_batch       = D3D11_DEFAULT_SUBMIT_BATCH;
    uint32_t dispatches_in_list = 0;

    std::unordered_map<std::string, d3d11_pipeline> pipelines;

    // parallel compilation: a collect pass over a new graph queues the missing pipelines, worker threads build them
    struct pipeline_job {
        std::string              key;
        const char *             source;
        std::vector<std::string> defines;
        D3D_SHADER_MODEL         min_sm;
    };
    bool                      collecting       = false;
    std::vector<pipeline_job> pipeline_jobs;
    std::mutex                pipelines_mutex;
    int                       last_graph_nodes = -1;

    bool recording = false;

    // counters printed at exit when GGML_D3D11_STATS is set
    bool     stats            = false;
    uint64_t n_graphs         = 0;
    uint64_t n_nodes          = 0;
    uint64_t n_dispatches     = 0;
    uint64_t n_submits        = 0;
    uint64_t n_set_tensor     = 0;
    uint64_t bytes_unflushed  = 0;   // set_tensor bytes queued since the last submit
    uint64_t n_get_tensor     = 0;
    uint64_t bytes_set        = 0;
    uint64_t bytes_get        = 0;
    double   t_wait_us        = 0;
    double   t_submit_us      = 0;
    double   t_compile_us     = 0;
    uint64_t n_compiles       = 0;
    bool     no_fuse          = false;
    uint32_t mm_tpr_max       = D3D11_WG_SIZE;
    uint32_t tiled_min_cols   = GGML_D3D11_TILED_DEFAULT;
    uint32_t tiled_mmid_min_cols = GGML_D3D11_TILED_MMID_DEFAULT;   // exp358
    uint32_t tiled_type_cols[GGML_TYPE_COUNT] = {};   // exp365: dense tiled gate per weight type (device x type table in ggml_d3d11_init_device); 0 = tiled_min_cols
    bool     mv_multi         = GGML_D3D11_MV_MULTI_DEFAULT != 0;   // exp360
    com_ptr<d3d11_res> mmid_scratch;
    uint64_t           n_srv = 0;              // exp1641: dispatches with a read-only view
    int                reg_dot = 0;            // exp1647, exp1648: kernel without group memory; 1 = 16+ columns, 2 = any number
    int                srv_mode = 0;           // exp1641: read-only views in matrix products, 1 = weights, 2 = also src1 (copied)
    com_ptr<d3d11_res> src1_copy;              // exp1641: src1 of the current product
    std::map<std::pair<uint64_t, uint64_t>, com_ptr<ID3D11ShaderResourceView>> srvs;
    size_t             mmid_scratch_size = 0;
    com_ptr<d3d11_res> topk_scratch;          // full sorted index rows of a long TOP_K, see ggml_d3d11_argsort
    size_t             topk_scratch_size = 0;
    std::string disable_ops;
    std::mutex  rejected_mutex;
    std::map<std::string, uint64_t> rejected;
    uint64_t n_flush_arena    = 0;
    uint64_t n_flush_batch    = 0;
    double   t_graph_us       = 0;
    double   t_graph_submit_us = 0;  // the part of t_submit_us spent inside graph_compute
    double   t_graph_wait_us   = 0;  // the part of t_wait_us spent inside graph_compute
    double   t_set_us         = 0;
    double   t_get_us         = 0;

    // GGML_D3D11_PROFILE: GPU time per pipeline from timestamp queries around every dispatch, read back after
    // each fence wait; the alias copies around a dispatch (two views of one buffer) are timed on their own
    bool                                               profile = false;
    std::map<std::string, std::pair<double, uint64_t>> prof;
    com_ptr<ID3D11Query>                               prof_disjoint;
    std::vector<com_ptr<ID3D11Query>>                  prof_ts;    // 4 per dispatch: copies in, dispatch, copies back
    std::vector<std::pair<std::string, bool>>          prof_names; // per dispatch: pipeline, had alias copies

    std::recursive_mutex mutex;

    ggml_backend_buffer_type buft = {};
};

void d3d11_res::Release() {
    if (--refs > 0) {
        return;
    }
    if (dev) {
        std::lock_guard<std::recursive_mutex> lock(dev->mutex);
        dev->res_map.erase(va);
        dev->uavs.erase(dev->uavs.lower_bound({ va, 0 }), dev->uavs.lower_bound({ va + size, 0 }));
        dev->srvs.erase(dev->srvs.lower_bound({ va, 0 }), dev->srvs.lower_bound({ va + size, 0 }));
    }
    delete this;
}

struct ggml_backend_d3d11_buffer_context {
    std::shared_ptr<d3d11_device_ctx> dev;
    com_ptr<d3d11_res>                res;
    D3D11_GPU_VIRTUAL_ADDRESS         va = 0;
    size_t                            size = 0;
    // exp396: a weight over the single-buffer limit lives in several resources; parts[i] holds the logical bytes
    // [i * part_stride, (i + 1) * part_stride) (whole rows). Empty for every ordinary buffer.
    std::vector<com_ptr<d3d11_res>>   parts;
    size_t                            part_stride = 0;
};

struct ggml_backend_d3d11_context {
    std::shared_ptr<d3d11_device_ctx> dev;
    std::string                       name;
};

// the registry owns the device contexts; buffers and backends hold shared references
static std::shared_ptr<d3d11_device_ctx> ggml_d3d11_shared_dev(d3d11_device_ctx * dev);
static void ggml_d3d11_atexit();

/* Device helpers */

static com_ptr<d3d11_res> ggml_d3d11_create_buffer(d3d11_device_ctx & dev, size_t size, d3d11_heap_type heap_type,
                                                   const wchar_t * name) {
    GGML_UNUSED(heap_type);
    GGML_UNUSED(name);
    size = (size + 255) & ~(size_t) 255;
    if (size > D3D11_MAX_BUFFER_BYTES) {
        GGML_LOG_ERROR("ggml_d3d11: buffer of %zu bytes is over the D3D11 raw view limit of 512 MiB\n", size);
        return {};
    }
    if (size > dev.max_buffer) {
        GGML_LOG_ERROR("ggml_d3d11: buffer of %zu bytes is over this device's limit of %zu MiB\n", size, dev.max_buffer >> 20);
        return {};
    }
    D3D11_BUFFER_DESC desc = {};
    desc.ByteWidth         = (UINT) size;
    desc.Usage             = D3D11_USAGE_DEFAULT;
    desc.BindFlags         = D3D11_BIND_UNORDERED_ACCESS | (dev.srv_mode != 0 ? D3D11_BIND_SHADER_RESOURCE : 0);
    desc.MiscFlags         = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    com_ptr<ID3D11Buffer> buf;
    HRESULT hr = dev.device->CreateBuffer(&desc, nullptr, buf.put());
    if (FAILED(hr)) {
        GGML_LOG_ERROR("ggml_d3d11: failed to allocate %zu bytes, HRESULT 0x%08lx\n", size, (unsigned long) hr);
        return {};
    }
    std::lock_guard<std::recursive_mutex> lock(dev.mutex);
    com_ptr<d3d11_res> res;
    res.p       = new d3d11_res();
    res.p->dev  = &dev;
    res.p->buf  = buf;
    res.p->size = size;
    res.p->va   = dev.next_va;
    dev.next_va += (size + 0xffffull) & ~0xffffull;
    dev.res_map[res.p->va] = res.p;
    return res;
}

static d3d11_res * ggml_d3d11_find_res(d3d11_device_ctx & dev, uint64_t va) {
    auto it = dev.res_map.upper_bound(va);
    GGML_ASSERT(it != dev.res_map.begin());
    --it;
    GGML_ASSERT(va < it->first + it->second->size);
    return it->second;
}

static void ggml_d3d11_print_debug(d3d11_device_ctx & dev);

// raw UAV over [start, end) of a buffer, by fake addresses
static ID3D11UnorderedAccessView * ggml_d3d11_uav(d3d11_device_ctx & dev, uint64_t start, uint64_t end) {
    auto it = dev.uavs.find({ start, end });
    if (it != dev.uavs.end()) {
        return it->second.get();
    }
    d3d11_res *    res = ggml_d3d11_find_res(dev, start);
    const uint64_t off = start - res->va;
    GGML_ASSERT(off % 4 == 0 && end > start && end <= res->va + res->size);
    D3D11_UNORDERED_ACCESS_VIEW_DESC d = {};
    d.Format              = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension       = D3D11_UAV_DIMENSION_BUFFER;
    d.Buffer.FirstElement = (UINT) (off / 4);
    d.Buffer.NumElements  = (UINT) ((end - start + 3) / 4);
    d.Buffer.Flags        = D3D11_BUFFER_UAV_FLAG_RAW;
    com_ptr<ID3D11UnorderedAccessView> uav;
    const HRESULT hr = dev.device->CreateUnorderedAccessView(res->buf.get(), &d, uav.put());
    if (FAILED(hr)) {
        GGML_LOG_ERROR("ggml_d3d11: UAV of %u elements at element %u in a buffer of %llu bytes\n", d.Buffer.NumElements,
                       d.Buffer.FirstElement, (unsigned long long) res->size);
        ggml_d3d11_print_debug(dev);
    }
    ggml_d3d11_check(hr, "CreateUnorderedAccessView");
    return (dev.uavs[{ start, end }] = uav).get();
}

// exp1641: raw read-only view over [start, end) of a buffer
static ID3D11ShaderResourceView * ggml_d3d11_srv(d3d11_device_ctx & dev, uint64_t start, uint64_t end) {
    com_ptr<ID3D11ShaderResourceView> & srv = dev.srvs[{ start, end }];
    if (!srv) {
        d3d11_res * res = ggml_d3d11_find_res(dev, start);
        D3D11_SHADER_RESOURCE_VIEW_DESC d = {};
        d.Format                = DXGI_FORMAT_R32_TYPELESS;
        d.ViewDimension         = D3D11_SRV_DIMENSION_BUFFEREX;
        d.BufferEx.FirstElement = (UINT) ((start - res->va) / 4);
        d.BufferEx.NumElements  = (UINT) ((end - start + 3) / 4);
        d.BufferEx.Flags        = D3D11_BUFFEREX_SRV_FLAG_RAW;
        ggml_d3d11_check(dev.device->CreateShaderResourceView(res->buf.get(), &d, srv.put()), "CreateShaderResourceView");
    }
    return srv.get();
}

static void ggml_d3d11_begin(d3d11_device_ctx & dev, bool compute) {
    GGML_UNUSED(compute);
    GGML_ASSERT(!dev.recording);
    dev.recording = true;
    if (dev.profile) {
        dev.ctx->Begin(dev.prof_disjoint.get());
    }
}

static ID3D11Query * ggml_d3d11_prof_stamp(d3d11_device_ctx & dev, size_t i) {
    while (dev.prof_ts.size() <= i) {
        D3D11_QUERY_DESC qd = { D3D11_QUERY_TIMESTAMP, 0 };
        com_ptr<ID3D11Query> q;
        ggml_d3d11_check(dev.device->CreateQuery(&qd, q.put()), "CreateQuery (timestamp)");
        dev.prof_ts.push_back(std::move(q));
    }
    return dev.prof_ts[i].get();
}

// after the fence wait: add the GPU time of every dispatch of this submission to dev.prof
static void ggml_d3d11_prof_collect(d3d11_device_ctx & dev) {
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj = {};
    while (dev.ctx->GetData(dev.prof_disjoint.get(), &dj, sizeof(dj), 0) == S_FALSE) {
        SwitchToThread();
    }
    if (!dj.Disjoint && dj.Frequency != 0) {
        for (size_t k = 0; k < dev.prof_names.size(); k++) {
            UINT64 t[4] = {};
            for (int j = 0; j < 4; j++) {
                while (dev.ctx->GetData(dev.prof_ts[4 * k + j].get(), &t[j], sizeof(UINT64), 0) == S_FALSE) {
                    SwitchToThread();
                }
            }
            const double us = 1e6 / (double) dj.Frequency;
            auto & e = dev.prof[dev.prof_names[k].first];
            e.first += (t[2] - t[1]) * us;
            e.second++;
            if (dev.prof_names[k].second) {
                auto & c = dev.prof["(alias copies)"];
                c.first += ((t[1] - t[0]) + (t[3] - t[2])) * us;
                c.second++;
            }
        }
    }
    dev.prof_names.clear();
}

// GGML_D3D11_DEBUG: print the debug layer messages stored since the last call
static void ggml_d3d11_print_debug(d3d11_device_ctx & dev) {
    if (!dev.info) {
        return;
    }
    const UINT64 n = dev.info->GetNumStoredMessages();
    for (UINT64 i = 0; i < n; i++) {
        SIZE_T len = 0;
        dev.info->GetMessage(i, nullptr, &len);
        std::vector<char> buf(len);
        auto * msg = (D3D11_MESSAGE *) buf.data();
        if (SUCCEEDED(dev.info->GetMessage(i, msg, &len))) {
            GGML_LOG_WARN("ggml_d3d11: debug layer: %.*s\n", (int) msg->DescriptionByteLength, msg->pDescription);
        }
    }
    dev.info->ClearStoredMessages();
}

// flush the queued work and wait until the GPU has finished it
static void ggml_d3d11_submit_and_wait(d3d11_device_ctx & dev) {
    GGML_ASSERT(dev.recording);
    const double ts = ggml_d3d11_time_us();
    if (dev.profile) {
        dev.ctx->End(dev.prof_disjoint.get());
    }
    if (dev.fence) {
        const uint64_t v = ++dev.fence_value;
        dev.ctx4->Signal(dev.fence.get(), v);
        dev.ctx->Flush();
        const double t0 = ggml_d3d11_time_us();
        dev.t_submit_us += t0 - ts;
        if (dev.fence->GetCompletedValue() < v &&
            SUCCEEDED(dev.fence->SetEventOnCompletion(v, dev.fence_event))) {
            WaitForSingleObject(dev.fence_event, INFINITE);
        }
        dev.t_wait_us += ggml_d3d11_time_us() - t0;
    } else {
        dev.ctx->End(dev.done_query.get());
        dev.ctx->Flush();
        const double t0 = ggml_d3d11_time_us();
        dev.t_submit_us += t0 - ts;
        BOOL done = FALSE;
        while (dev.ctx->GetData(dev.done_query.get(), &done, sizeof(done), 0) == S_FALSE) {
            SwitchToThread();
        }
        dev.t_wait_us += ggml_d3d11_time_us() - t0;
    }
    dev.n_submits++;
    if (dev.profile) {
        ggml_d3d11_prof_collect(dev);
    }
    ggml_d3d11_print_debug(dev);
    dev.recording          = false;
    dev.dispatches_in_list = 0;
    dev.bytes_unflushed    = 0;

    HRESULT removed = dev.device->GetDeviceRemovedReason();
    if (FAILED(removed)) {
        GGML_LOG_ERROR("ggml_d3d11: device removed, reason 0x%08lx\n", (unsigned long) removed);
        fflush(stderr);
        GGML_ABORT("ggml_d3d11: device removed");
    }
}

/* Shader compilation */

// compiled DXBC is cached in d3d11-shader-cache next to ggml-d3d11.dll; GGML_D3D11_NO_SHADER_CACHE disables it.
// Unwritable folders just skip the cache.
static const std::wstring & ggml_d3d11_shader_cache_dir() {
    static const std::wstring dir = []() -> std::wstring {
        if (getenv("GGML_D3D11_NO_SHADER_CACHE") != nullptr) {
            return L"";
        }
        HMODULE module = nullptr;
        wchar_t path[MAX_PATH];
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                (LPCWSTR) &ggml_d3d11_shader_cache_dir, &module) ||
            GetModuleFileNameW(module, path, MAX_PATH) - 1 >= MAX_PATH - 1) {
            return L"";
        }
        std::wstring d = path;
        d = d.substr(0, d.find_last_of(L"\\/") + 1) + L"d3d11-shader-cache";
        CreateDirectoryW(d.c_str(), nullptr);
        return d;
    }();
    return dir;
}

static uint64_t ggml_d3d11_fnv(uint64_t h, const void * data, size_t size) {
    const unsigned char * b = (const unsigned char *) data;
    for (size_t i = 0; i < size; i++) {
        h = (h ^ b[i]) * 0x100000001b3ULL;
    }
    return h;
}

static std::wstring ggml_d3d11_hash_file(const std::wstring & dir, uint64_t h) {
    std::wstring name = L"\\0000000000000000.dxbc";
    for (int i = 16; i > 0; i--, h >>= 4) {
        name[i] = L"0123456789abcdef"[h & 0xf];
    }
    return dir + name;
}

// "NAME=VALUE" args -> FXC macros; the strings stay owned by names/values
static std::vector<D3D_SHADER_MACRO> ggml_d3d11_macros(const std::vector<std::string> & args, std::vector<std::string> & names,
                                                       std::vector<std::string> & values) {
    names.clear();
    values.clear();
    for (const auto & a : args) {
        const size_t eq = a.find('=');
        names.push_back(a.substr(0, eq));
        values.push_back(eq == std::string::npos ? "1" : a.substr(eq + 1));
    }
    std::vector<D3D_SHADER_MACRO> macros;
    for (size_t i = 0; i < args.size(); i++) {
        macros.push_back({ names[i].c_str(), values[i].c_str() });
    }
    macros.push_back({ nullptr, nullptr });
    return macros;
}

// copies a file of the old name to the new name; where that fails (cache folder not writable) the old file is used in place
static std::wstring ggml_d3d11_adopt_old_file(const std::wstring & old_file, const std::wstring & file) {
    if (GetFileAttributesW(file.c_str()) == INVALID_FILE_ATTRIBUTES &&
        GetFileAttributesW(old_file.c_str()) != INVALID_FILE_ATTRIBUTES &&
        !CopyFileW(old_file.c_str(), file.c_str(), TRUE) &&
        GetFileAttributesW(file.c_str()) == INVALID_FILE_ATTRIBUTES) {   // another process may have just made it
        return old_file;
    }
    return file;
}

// The file name is a hash of the PREPROCESSED source and the FXC flags. D3DPreprocess runs with the same defines as
// the compile; "#line" lines, blank lines and leading/trailing blanks are dropped. An edit to a comment, to the
// #if block of other variants or to the line numbers then recompiles only the variants whose code really changed
// (before: any edit of a .hlsl file recompiled all of its variants). A file under the older raw-source name (fxc-4)
// was compiled from this exact source, so it is copied to the new name on first use: older caches stay valid.
// D3DPreprocess costs a few ms per variant (~11 s for the ~2500 listed ones on the R9700), so each old -> new pair is
// kept in keys-fxc5.txt in the cache folder ("<old> <new>" per line, one short append each): later runs preprocess
// only variants they have not seen. The old hash covers source, defines and flags, so a stored pair never goes stale.
// Do not add a global salt: a full recompile is slow on weak CPUs.
static std::wstring ggml_d3d11_shader_cache_file(const char * source, const std::vector<std::string> & args, UINT flags) {
    const std::wstring & dir = ggml_d3d11_shader_cache_dir();
    if (dir.empty()) {
        return L"";
    }
    uint64_t h = ggml_d3d11_fnv(0xcbf29ce484222325ULL, "fxc-4", 5);
    if (flags != D3DCOMPILE_OPTIMIZATION_LEVEL3) {   // default flags are not hashed: keeps older cache files valid
        h = ggml_d3d11_fnv(h, &flags, sizeof(flags));
    }
    h = ggml_d3d11_fnv(h, source, strlen(source));
    for (const auto & a : args) {
        h = ggml_d3d11_fnv(h, a.c_str(), a.size() + 1);
    }
    // h covers source, defines and flags: it keys the in-memory result, so each variant is preprocessed once
    static std::mutex                        memo_mutex;
    static std::map<uint64_t, std::wstring>  memo;
    static std::map<uint64_t, uint64_t>      stored;   // keys-fxc5.txt
    static bool                              stored_read = false;
    const std::wstring keys_file = dir + L"\\keys-fxc5.txt";
    const std::wstring old_file  = ggml_d3d11_hash_file(dir, h);
    {
        std::lock_guard<std::mutex> lock(memo_mutex);
        auto it = memo.find(h);
        if (it != memo.end()) {
            return it->second;
        }
        if (!stored_read) {
            stored_read = true;
            if (FILE * f = _wfopen(keys_file.c_str(), L"rb")) {
                char line[64];
                while (fgets(line, sizeof(line), f)) {
                    // only complete "<16 hex> <16 hex>\n" lines: a line another process is appending is skipped
                    if (strlen(line) != 34 || line[16] != ' ' || line[33] != '\n' ||
                        strspn(line, "0123456789abcdef") != 16 || strspn(line + 17, "0123456789abcdef") != 16) {
                        continue;
                    }
                    stored[strtoull(line, nullptr, 16)] = strtoull(line + 17, nullptr, 16);
                }
                fclose(f);
            }
        }
        auto st = stored.find(h);
        if (st != stored.end()) {
            const std::wstring file = ggml_d3d11_adopt_old_file(old_file, ggml_d3d11_hash_file(dir, st->second));
            memo[h] = file;
            return file;
        }
    }
    std::wstring       file     = old_file;   // D3DPreprocess failed: keep the raw-source name
    std::vector<std::string> names, values;
    const std::vector<D3D_SHADER_MACRO> macros = ggml_d3d11_macros(args, names, values);
    com_ptr<ID3DBlob> pp, errors;
    if (SUCCEEDED(D3DPreprocess(source, strlen(source), "pp", macros.data(), nullptr, pp.put(), errors.put())) && pp) {
        uint64_t k = ggml_d3d11_fnv(0xcbf29ce484222325ULL, "fxc-5", 5);
        if (flags != D3DCOMPILE_OPTIMIZATION_LEVEL3) {
            k = ggml_d3d11_fnv(k, &flags, sizeof(flags));
        }
        const char * p   = (const char *) pp->GetBufferPointer();
        const char * end = p + pp->GetBufferSize();
        while (p < end) {
            const char * e = (const char *) memchr(p, '\n', end - p);
            const char * next = e ? e + 1 : end;
            if (!e) {
                e = end;
            }
            while (p < e && (*p == ' ' || *p == '\t')) {
                p++;
            }
            while (e > p && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\0')) {
                e--;
            }
            if (e > p && !(e - p >= 5 && memcmp(p, "#line", 5) == 0)) {
                k = ggml_d3d11_fnv(k, p, e - p);
                k = ggml_d3d11_fnv(k, "\n", 1);
            }
            p = next;
        }
        file = ggml_d3d11_hash_file(dir, k);
        if (FILE * f = _wfopen(keys_file.c_str(), L"ab")) {   // one short append: parallel processes do not mix lines
            fprintf(f, "%016llx %016llx\n", (unsigned long long) h, (unsigned long long) k);
            fclose(f);
        }
        file = ggml_d3d11_adopt_old_file(old_file, file);
    }
    std::lock_guard<std::mutex> lock(memo_mutex);
    memo[h] = file;
    return file;
}

static std::vector<uint8_t> ggml_d3d11_read_file(const std::wstring & file) {
    std::vector<uint8_t> data;
    FILE * f = file.empty() ? nullptr : _wfopen(file.c_str(), L"rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        long size = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (size > 0) {
            data.resize((size_t) size);
            if (fread(data.data(), 1, data.size(), f) != data.size()) {
                data.clear();
            }
        }
        fclose(f);
    }
    if (data.size() < 32 || memcmp(data.data(), "DXBC", 4) != 0) {
        data.clear();
    }
    return data;
}

// write to a per-process temp name and rename, so concurrent processes never see a partial file
static void ggml_d3d11_write_file(const std::wstring & file, const void * data, size_t size) {
    if (file.empty()) {
        return;
    }
    const std::wstring tmp = file + L"." + std::to_wstring(GetCurrentProcessId()) + L".tmp";
    FILE * f = _wfopen(tmp.c_str(), L"wb");
    if (!f) {
        return;
    }
    const bool ok = fwrite(data, 1, size, f) == size;
    fclose(f);
    if (!ok || !MoveFileExW(tmp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileW(tmp.c_str());
    }
}

// FXC at level 3 gives wrong values for these types (GET_ROWS on R9700 and Iris Xe; right with the
// optimizer off). iq1_s (packed grid) also needs the optimizer off.
static UINT ggml_d3d11_compile_flags(const std::string & key) {
    UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
    for (const char * t : { "Q3_K", "IQ2_S", "IQ3_S", "IQ1_S" }) {
        if (key.find(std::string("SRC0_") + t) != std::string::npos) {
            flags = D3DCOMPILE_SKIP_OPTIMIZATION;
        }
    }
    // exp1619: the big prompt tile has its own Q3_K code; BT_NOOPT = without the optimizer, for comparison
    if (key.find("BIG_TILE") != std::string::npos && key.find("BT_NOOPT") == std::string::npos) {
        flags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
    }
    return flags;
}

// each used shader adds a line "source<TAB>key<TAB>define..." to this file; the next process
// compiles the listed shaders that are not in the cache on all CPU cores (see ggml_d3d11_prewarm)
static std::wstring ggml_d3d11_shader_list_file() {
    const std::wstring & dir = ggml_d3d11_shader_cache_dir();
    return dir.empty() ? L"" : dir + L"\\shaders.txt";
}

// counts shaders compiled from source (cache hits are not counted) and says so at most once a second,
// so a long first run shows it is compiling rather than hung
static std::mutex g_compile_mutex;
static size_t     g_compile_done  = 0;
static size_t     g_compile_total = 0;   // cache misses queued so far, for "N of M"

static void ggml_d3d11_note_queued(size_t n) {
    std::lock_guard<std::mutex> lock(g_compile_mutex);
    g_compile_total += n;
}

static void ggml_d3d11_note_compile() {
    static std::chrono::steady_clock::time_point t_print;
    std::lock_guard<std::mutex> lock(g_compile_mutex);
    const auto now = std::chrono::steady_clock::now();
    const size_t n = ++g_compile_done;
    g_compile_total = std::max(g_compile_total, n);
    if (n == 1) {
        t_print = now;
    } else if (now - t_print >= std::chrono::seconds(1)) {
        t_print = now;
        // straight to stderr: llama-cli hides every log below error level once it has started
        fprintf(stderr, "\nggml_d3d11: compiling shaders, %zu of %zu\n", n, g_compile_total);
        fflush(stderr);
    }
}

// FXC macros for one shader; they are also part of its cache key
static std::vector<std::string> ggml_d3d11_compile_args(const std::vector<std::string> & defines) {
    // USE_16BIT selects SM 6.2 16-bit loads; without it common.hlsli emulates them with 32-bit words
    // a pipeline may set its own WG_SIZE (flash attention: fewer threads, more registers per thread)
    const bool own_wg = std::any_of(defines.begin(), defines.end(), [](const std::string & d) { return d.rfind("WG_SIZE=", 0) == 0; });
    std::vector<std::string> args = { "GGML_D3D11" };
    if (!own_wg) {
        args.insert(args.begin(), "WG_SIZE=" + std::to_string(D3D11_WG_SIZE));
    }
    for (const auto & d : defines) {
        if (d != "USE_16BIT") {
            args.push_back(d);
        }
    }
    return args;
}

// FXC needs a few hundred MB per big shader; with one compile per hardware thread the peak can pass 4 GB and D3DCompile
// returns E_OUTOFMEMORY ("out of memory during compilation"). At most `permits` compiles run at once (GGML_D3D11_COMPILE_THREADS
// overrides, default min(hardware threads, 3)); a compile that still runs out of memory is retried alone, with every permit held.
struct d3d11_compile_gate {
    std::mutex              m;
    std::condition_variable cv;
    int                     free_permits = 0;
    int                     permits      = 0;
    int                     list_permits = 0;   // "#threads=N" line of shaders.txt (set before the first compile)
    void init() {
        std::lock_guard<std::mutex> lock(m);
        if (permits == 0) {
            // exp388: 8 (v0.3.0: 3); user 2026-10-13 "compile them 8 at a time". A compile that runs out of memory is
            // still retried alone with every permit held (see below), so a high value costs time, not correctness.
            permits = (int) std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
            if (list_permits > 0) {
                permits = list_permits;
            }
            if (const char * e = getenv("GGML_D3D11_COMPILE_THREADS")) {
                permits = std::max(1, atoi(e));
            }
            free_permits = permits;
        }
    }
    void acquire(int n) {
        init();
        n = std::min(n, permits);
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&] { return free_permits >= n; });
        free_permits -= n;
    }
    void release(int n) {
        {
            std::lock_guard<std::mutex> lock(m);
            free_permits += std::min(n, permits);
        }
        cv.notify_all();
    }
};
static d3d11_compile_gate g_compile_gate;

// returns the DXBC from the disk cache, or compiles it with FXC and caches it; thread safe
static std::vector<uint8_t> ggml_d3d11_get_dxbc(const std::string &              key,
                                                const char *                     source,
                                                const std::vector<std::string> & defines,
                                                std::wstring &                   cache_file,
                                                bool                             prewarm = false) {
    const std::vector<std::string> args = ggml_d3d11_compile_args(defines);
    const UINT flags = ggml_d3d11_compile_flags(key);
    cache_file       = ggml_d3d11_shader_cache_file(source, args, flags);
    std::vector<uint8_t> dxbc = ggml_d3d11_read_file(cache_file);
    if (!dxbc.empty()) {
        return dxbc;
    }
    std::vector<std::string> names, values;
    const std::vector<D3D_SHADER_MACRO> macros = ggml_d3d11_macros(args, names, values);

    com_ptr<ID3DBlob> code, errors;
    g_compile_gate.acquire(1);
    HRESULT hr = D3DCompile(source, strlen(source), key.c_str(), macros.data(), nullptr, "main", "cs_5_0",
                            flags, 0, code.put(), errors.put());
    g_compile_gate.release(1);
    for (int attempt = 0; hr == E_OUTOFMEMORY && attempt < 2; attempt++) {
        // out of memory: run this compile alone (all permits), after the other compiles have finished
        code.reset();
        errors.reset();
        g_compile_gate.acquire(1 << 20);
        hr = D3DCompile(source, strlen(source), key.c_str(), macros.data(), nullptr, "main", "cs_5_0",
                        flags, 0, code.put(), errors.put());
        g_compile_gate.release(1 << 20);
    }
    if (FAILED(hr)) {
        if (prewarm) {
            GGML_LOG_WARN("ggml_d3d11: skipping listed shader %s after compilation failed:\n%s\n", key.c_str(),
                          errors ? (const char *) errors->GetBufferPointer() : "(no output)");
            return {};
        }
        GGML_LOG_ERROR("ggml_d3d11: shader compilation failed for %s:\n%s\n", key.c_str(),
                       errors ? (const char *) errors->GetBufferPointer() : "(no output)");
        fflush(stderr);
        GGML_ABORT("ggml_d3d11: shader compilation failed");
    }
    if (errors && errors->GetBufferSize() > 1) {
        GGML_LOG_WARN("ggml_d3d11: FXC warnings for %s:\n%s\n", key.c_str(), (const char *) errors->GetBufferPointer());
    }
    ggml_d3d11_note_compile();
    const uint8_t * bytes = (const uint8_t *) code->GetBufferPointer();
    dxbc.assign(bytes, bytes + code->GetBufferSize());
    ggml_d3d11_write_file(cache_file, dxbc.data(), dxbc.size());
    return dxbc;
}

// keys already in the list file, read by ggml_d3d11_prewarm
static std::mutex                   g_listed_mutex;
static std::map<std::string, bool>  g_listed;

// adds a shader to the list file once; one short append per line, so parallel processes do not mix lines
static void ggml_d3d11_list_shader(const std::string & key, const char * source, const std::vector<std::string> & defines) {
    const std::wstring file = ggml_d3d11_shader_list_file();
    {
        std::lock_guard<std::mutex> lock(g_listed_mutex);
        if (g_listed[key]) {
            return;
        }
        g_listed[key] = true;
    }
    for (const auto & t : hlsl_table) {
        if (t.source != source || file.empty()) {
            continue;
        }
        std::string line = std::string(t.name) + "\t" + key;
        for (const auto & d : defines) {
            line += "\t" + d;
        }
        line += "\n";
        std::lock_guard<std::mutex> lock(g_listed_mutex);
        if (FILE * f = _wfopen(file.c_str(), L"ab")) {
            fwrite(line.data(), 1, line.size(), f);
            fclose(f);
        }
        return;
    }
}

// compiles the listed shaders that are missing from the cache, on all CPU cores, in the background.
// test-backend-ops makes one small graph per case and needs about one new shader each time, so without
// this all compilation runs on one core.
static void ggml_d3d11_prewarm() {
    struct item {
        std::string              key;
        const char *             source;
        std::vector<std::string> defines;
    };
    std::vector<item> items;
    std::lock_guard<std::mutex> lock(g_listed_mutex);
    std::map<std::string, bool> & seen = g_listed;
    FILE * f = nullptr;
    const std::wstring file = ggml_d3d11_shader_list_file();
    if (file.empty() || (f = _wfopen(file.c_str(), L"rb")) == nullptr) {
        return;
    }
    char buf[4096];
    bool wait_all = false;   // "#wait" line: compile the missing shaders before the device init returns (cache-fill runs)
    while (fgets(buf, sizeof(buf), f)) {
        std::vector<std::string> fields;
        std::string              line = buf;
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
            line.pop_back();
        }
        if (line == "#wait") {
            wait_all = true;
            continue;
        }
        if (line.compare(0, 9, "#threads=") == 0) {
            g_compile_gate.list_permits = std::max(1, atoi(line.c_str() + 9));
            continue;
        }
        for (size_t pos = 0; pos <= line.size();) {
            const size_t tab = std::min(line.find('\t', pos), line.size());
            fields.push_back(line.substr(pos, tab - pos));
            pos = tab + 1;
        }
        if (fields.size() < 2 || seen[fields[1]]) {
            continue;
        }
        seen[fields[1]] = true;
        for (const auto & t : hlsl_table) {
            if (fields[0] == t.name) {
                items.push_back({ fields[1], t.source, std::vector<std::string>(fields.begin() + 2, fields.end()) });
            }
        }
    }
    fclose(f);

    // drop the ones already in the cache
    std::vector<item> missing;
    for (auto & it : items) {
        const std::vector<std::string> args = ggml_d3d11_compile_args(it.defines);   // same key as ggml_d3d11_get_dxbc
        const std::wstring cf = ggml_d3d11_shader_cache_file(it.source, args, ggml_d3d11_compile_flags(it.key));
        if (GetFileAttributesW(cf.c_str()) == INVALID_FILE_ATTRIBUTES) {
            missing.push_back(std::move(it));
        }
    }
    if (missing.empty()) {
        return;
    }
    const size_t n_threads = std::min<size_t>(missing.size(), std::max(1u, std::thread::hardware_concurrency()));
    GGML_LOG_INFO("ggml_d3d11: compiling %zu listed shaders on %zu threads in the background\n", missing.size(), n_threads);
    auto shared = std::make_shared<std::vector<item>>(std::move(missing));
    auto next   = std::make_shared<std::atomic<size_t>>(0);
    std::vector<std::thread> workers;
    for (size_t t = 0; t < n_threads; t++) {
        std::thread th([shared, next, wait_all]() {
            if (!wait_all) {
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            for (size_t i; (i = (*next)++) < shared->size();) {
                const item & it = (*shared)[i];
                std::wstring cf;
                ggml_d3d11_get_dxbc(it.key, it.source, it.defines, cf, /*prewarm=*/true);
            }
        });
        if (wait_all) {
            workers.push_back(std::move(th));
        } else {
            th.detach();
        }
    }
    for (auto & w : workers) {
        w.join();
    }
}

// builds one pipeline from the disk cache or by compiling with FXC; thread safe
static d3d11_pipeline ggml_d3d11_build_pipeline(d3d11_device_ctx &               dev,
                                               const std::string &              key,
                                               const char *                     source,
                                               const std::vector<std::string> & defines) {
    const double t_compile0 = ggml_d3d11_time_us();

    std::wstring               cache_file;
    const std::vector<uint8_t> dxbc = ggml_d3d11_get_dxbc(key, source, defines, cache_file);
    ggml_d3d11_list_shader(key, source, defines);
    d3d11_pipeline pipeline;
    pipeline.name        = key;
    pipeline.shader_name = key.substr(0, key.find(" -D"));
    pipeline.source      = source;
    pipeline.defines     = defines;
    HRESULT hr = dev.device->CreateComputeShader(dxbc.data(), dxbc.size(), nullptr, pipeline.cs.put());
    if (FAILED(hr)) {
        GGML_LOG_ERROR("ggml_d3d11: CreateComputeShader failed for %s (HRESULT 0x%08lx)\n", key.c_str(), (unsigned long) hr);
        DeleteFileW(cache_file.c_str());
        fflush(stderr);
        GGML_ABORT("ggml_d3d11: pipeline creation failed");
    }
    std::lock_guard<std::mutex> lock(dev.pipelines_mutex);
    dev.n_compiles++;
    dev.t_compile_us += ggml_d3d11_time_us() - t_compile0;
    return pipeline;
}

// defines: list of "NAME" or "NAME=VALUE"
static d3d11_pipeline & ggml_d3d11_get_pipeline(d3d11_device_ctx &               dev,
                                                const char *                     shader_name,
                                                const char *                     source,
                                                const std::vector<std::string> & defines,
                                                D3D_SHADER_MODEL                 min_sm = D3D_SHADER_MODEL_6_0) {
    std::string key = shader_name;
    for (const auto & d : defines) {
        key += " -D" + d;
    }
    auto it = dev.pipelines.find(key);
    if (it != dev.pipelines.end()) {
        return it->second;
    }
    if (dev.collecting) {
        static d3d11_pipeline placeholder;
        const bool queued = std::any_of(dev.pipeline_jobs.begin(), dev.pipeline_jobs.end(),
                                        [&](const d3d11_device_ctx::pipeline_job & j) { return j.key == key; });
        if (!queued) {
            dev.pipeline_jobs.push_back({ key, source, defines, min_sm });
        }
        return placeholder;
    }
    d3d11_pipeline pipeline = ggml_d3d11_build_pipeline(dev, key, source, defines);
    return dev.pipelines.emplace(key, std::move(pipeline)).first->second;
}

// user-mode driver version as a.b.c.d, the number Device Manager shows
static std::string ggml_d3d11_driver_version(IDXGIAdapter1 * adapter) {
    LARGE_INTEGER v;
    if (FAILED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &v))) {
        return "unknown";
    }
    char buf[64];
    snprintf(buf, sizeof(buf), "%u.%u.%u.%u", (unsigned) HIWORD(v.HighPart), (unsigned) LOWORD(v.HighPart),
             (unsigned) HIWORD(v.LowPart), (unsigned) LOWORD(v.LowPart));
    return buf;
}

// builds the queued pipelines on worker threads (FXC and CreateComputeShader are thread safe)
static void ggml_d3d11_build_pipeline_jobs(d3d11_device_ctx & dev) {
    std::vector<d3d11_device_ctx::pipeline_job> jobs;
    jobs.swap(dev.pipeline_jobs);
    if (jobs.empty()) {
        return;
    }
    size_t n_missing = 0;
    for (const auto & j : jobs) {
        const std::wstring cf = ggml_d3d11_shader_cache_file(j.source, ggml_d3d11_compile_args(j.defines),
                                                             ggml_d3d11_compile_flags(j.key));
        n_missing += GetFileAttributesW(cf.c_str()) == INVALID_FILE_ATTRIBUTES;
    }
    ggml_d3d11_note_queued(n_missing);
    const size_t        n_threads = std::min<size_t>(jobs.size(), std::max(1u, std::thread::hardware_concurrency()));
    std::atomic<size_t> next{ 0 };
    auto worker = [&]() {
        for (size_t i; (i = next++) < jobs.size();) {
            const auto &   j = jobs[i];
            d3d11_pipeline p = ggml_d3d11_build_pipeline(dev, j.key, j.source, j.defines);
            std::lock_guard<std::mutex> lock(dev.pipelines_mutex);
            dev.pipelines.emplace(j.key, std::move(p));
        }
    };
    std::vector<std::thread> threads;
    for (size_t t = 1; t < n_threads; t++) {
        threads.emplace_back(worker);
    }
    worker();
    for (auto & th : threads) {
        th.join();
    }
}

/* Dispatch encoding */

static inline void ggml_d3d11_workgroups_2d(uint32_t total_wg, uint32_t & wg_x, uint32_t & wg_y) {
    wg_y = std::max(1u, CEIL_DIV(total_wg, (uint32_t) D3D11_MAX_WG_PER_DIM));
    wg_x = CEIL_DIV(total_wg, wg_y);
}

static inline uint32_t ggml_d3d11_u32_from_f32(float value) {
    uint32_t u;
    memcpy(&u, &value, sizeof(u));
    return u;
}

struct d3d11_binding {
    D3D11_GPU_VIRTUAL_ADDRESS va;
    uint32_t                  elem_offset;   // misalignment in elements, passed to the kernel
};

/* exp396: segmented weights (one 2D weight over 512 MiB held as several D3D11 resources) */
#define D3D11_SEG_PART_BYTES (384ull << 20)
#define D3D11_SEG_MAX_BYTES  (3ull << 30)

static bool ggml_d3d11_is_d3d11_buffer(const ggml_tensor * t);

// a weight that may be held in segments: plain 2D, contiguous rows, over the single-buffer limit, rows well below one part
static bool ggml_d3d11_seg_weight(const ggml_tensor * t) {
    return t != nullptr && t->view_src == nullptr && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == ggml_type_size(t->type) &&
           t->nb[1] == ggml_row_size(t->type, t->ne[0]) && t->nb[1] <= (4ull << 20) &&
           ggml_nbytes(t) > D3D11_MAX_TENSOR_BYTES && ggml_nbytes(t) <= D3D11_SEG_MAX_BYTES;
}

static const ggml_backend_d3d11_buffer_context * ggml_d3d11_seg_ctx(const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr || !ggml_d3d11_is_d3d11_buffer(t)) {
        return nullptr;
    }
    auto * c = (const ggml_backend_d3d11_buffer_context *) t->buffer->context;
    return c->parts.empty() ? nullptr : c;
}

// true when the tensor lives in a segmented buffer and its bytes are not inside one part
static bool ggml_d3d11_seg_spans(const ggml_tensor * t) {
    const ggml_backend_d3d11_buffer_context * c = ggml_d3d11_seg_ctx(t);
    if (c == nullptr || ggml_nbytes(t) == 0) {
        return false;
    }
    const size_t off = ggml_d3d11_tensor_offset(t);
    return off / c->part_stride != (off + ggml_nbytes(t) - 1) / c->part_stride;
}

// MUL_MAT with a segmented (or still unplaced) weight as src0, one dst per column set: the only op allowed over the limit
static bool ggml_d3d11_seg_mul_mat_ok(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT || op->src[0] == nullptr || op->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * b = op->src[1];
    return ggml_d3d11_seg_weight(w) && (w->data == nullptr || ggml_d3d11_seg_ctx(w) != nullptr) &&   // data == nullptr: the loader's probe (zero-size buffer)
           b->type == GGML_TYPE_F32 && b->ne[2] == 1 && b->ne[3] == 1 && b->nb[0] == sizeof(float) && op->type == GGML_TYPE_F32 &&
           op->ne[2] == 1 && op->ne[3] == 1 && ggml_is_contiguous(op);
}

static D3D11_GPU_VIRTUAL_ADDRESS ggml_d3d11_tensor_va(const ggml_tensor * t) {
    auto * buf_ctx = (ggml_backend_d3d11_buffer_context *) t->buffer->context;
    GGML_ASSERT(buf_ctx->parts.empty());   // a segmented weight is only bound through ggml_d3d11_bind_tensor
    return buf_ctx->va;
}

// Bind at the largest 256-byte aligned offset at or before the tensor such that the distance is a
// whole number of type blocks, so the kernel can index the remainder in elements.
static d3d11_binding ggml_d3d11_bind_tensor(const ggml_tensor * t) {
    size_t       offset    = ggml_d3d11_tensor_offset(t);
    const size_t type_size = ggml_type_size(t->type);
    auto *       bctx      = (ggml_backend_d3d11_buffer_context *) t->buffer->context;
    // exp396: in a segmented buffer the tensor (or the row chunk the caller made of it) is inside one part; bind in that part
    D3D11_GPU_VIRTUAL_ADDRESS base_va  = bctx->va;
    size_t                    buf_size = bctx->size;
    if (!bctx->parts.empty()) {
        const size_t pi = offset / bctx->part_stride;
        GGML_ASSERT(pi < bctx->parts.size() && (offset + ggml_nbytes(t) - 1) / bctx->part_stride == pi);
        base_va  = bctx->parts[pi]->GetGPUVirtualAddress();
        buf_size = bctx->parts[pi]->size;
        offset  -= pi * bctx->part_stride;
    }
    size_t aligned = offset & ~((size_t) D3D11_BINDING_ALIGNMENT - 1);
    // In a buffer that fits one raw view, bind from the buffer start: all its tensors then share one view, so a
    // dispatch that reads and writes one buffer needs no copy (slot aliasing, see ggml_d3d11_dispatch)
    if (buf_size <= D3D11_MAX_BUFFER_BYTES && offset % type_size == 0 && offset / type_size <= UINT32_MAX) {
        aligned = 0;
    }
    while ((offset - aligned) % type_size != 0) {
        GGML_ASSERT(aligned >= D3D11_BINDING_ALIGNMENT);
        aligned -= D3D11_BINDING_ALIGNMENT;
    }
    d3d11_binding b;
    b.va          = base_va + aligned;
    b.elem_offset = (uint32_t) ((offset - aligned) / type_size);
    // D3D11 refuses overlapping UAVs of one buffer, so each view covers only its tensor
    auto *         buf_ctx = bctx;
    const uint64_t end     = std::min<uint64_t>(base_va + ((offset + ggml_nbytes(t) + 3) & ~(size_t) 3), base_va + buf_size);
    uint64_t &     e       = buf_ctx->dev->bind_end[b.va];
    e = std::max(e, end);
    // a written tensor (a node output) is tagged in the address, so the dispatch knows the written slot
    // even when a read slot has the same address (an in-place op)
    for (const ggml_tensor * o : buf_ctx->dev->out_nodes) {
        if (o != nullptr && o == t) {
            b.va |= D3D11_VA_WRITTEN;
        }
    }
    return b;
}

// exp1641: src1 copied into its own buffer, so that it can be read through a read-only view while dst is written
static d3d11_binding ggml_d3d11_src1_copy(d3d11_device_ctx & dev, const ggml_tensor * src1, d3d11_binding b) {
    if (dev.srv_mode != 2 || dev.collecting || !ggml_is_contiguous(src1)) {
        return b;
    }
    const size_t   n   = ggml_nbytes(src1);
    const uint64_t va  = b.va & ~D3D11_VA_WRITTEN;
    d3d11_res *    res = ggml_d3d11_find_res(dev, va);
    const uint64_t off = va - res->va + (uint64_t) b.elem_offset * ggml_type_size(src1->type);
    if (!dev.src1_copy || dev.src1_copy->size < n) {
        dev.src1_copy = ggml_d3d11_create_buffer(dev, std::max<size_t>(n, 1 << 20), D3D11_HEAP_TYPE_DEFAULT, nullptr);
        GGML_ASSERT(dev.src1_copy);
    }
    const D3D11_BOX box = { (UINT) off, 0, 0, (UINT) (off + n), 1, 1 };
    dev.ctx->CopySubresourceRegion(dev.src1_copy->buf.get(), 0, 0, 0, 0, res->buf.get(), 0, &box);
    return { dev.src1_copy->va, 0 };
}

// exp1568: a weight bound from the start of its buffer, whatever its block size: elem_offset counts whole blocks, rem the bytes left over
static d3d11_binding ggml_d3d11_bind_weight(const ggml_tensor * t, uint32_t & rem) {
    auto *       bctx      = (ggml_backend_d3d11_buffer_context *) t->buffer->context;
    const size_t offset    = ggml_d3d11_tensor_offset(t);
    const size_t type_size = ggml_type_size(t->type);
    GGML_ASSERT(bctx->parts.empty() && bctx->size <= D3D11_MAX_BUFFER_BYTES);
    d3d11_binding b;
    b.va          = bctx->va;
    b.elem_offset = (uint32_t) (offset / type_size);
    rem           = (uint32_t) (offset % type_size);
    uint64_t & e  = bctx->dev->bind_end[b.va];
    e = std::max<uint64_t>(e, std::min<uint64_t>(b.va + ((offset + ggml_nbytes(t) + 3) & ~(size_t) 3), b.va + bctx->size));
    return b;
}

// The codebook buffer (register b1) of a pipeline, or null. iq1_s, iq2_s and iq3_s compile with the optimizer off (see
// ggml_d3d11_compile_flags); FXC then fills a static table in every thread (MTT S80: 100 ms instead of a few per mat-vec).
static ID3D11Buffer * ggml_d3d11_iq_table(d3d11_device_ctx & dev, const std::vector<std::string> & defines) {
    int t = -1;
    for (const auto & d : defines) {
        t = d == "SRC0_IQ1_S" ? 0 : d == "SRC0_IQ2_S" ? 1 : d == "SRC0_IQ3_S" ? 2 : t;
    }
    if (t < 0) {
        return nullptr;
    }
    com_ptr<ID3D11Buffer> & buf = dev.iq_tables[t];
    if (!buf) {
        std::vector<uint32_t> data(t == 0 ? 1024 : t == 1 ? 2048 : 512);
        if (t == 0) {
            // 2 bits per value (value + 1), 16 bits per entry
            for (size_t i = 0; i < 2048 * 8; i++) {
                const uint32_t v = (uint32_t) (((const int8_t *) iq1s_grid)[i] + 1);
                data[i / 16] |= v << (2 * (i % 16));
            }
        } else if (t == 1) {
            for (size_t i = 0; i < 1024; i++) {
                data[i]        = (uint32_t) iq2s_grid[i];
                data[i + 1024] = (uint32_t) (iq2s_grid[i] >> 32);
            }
        } else {
            memcpy(data.data(), iq3s_grid, 512 * sizeof(uint32_t));
        }
        D3D11_BUFFER_DESC bd = {};
        bd.ByteWidth = (UINT) (data.size() * sizeof(uint32_t));
        bd.Usage     = D3D11_USAGE_IMMUTABLE;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        const D3D11_SUBRESOURCE_DATA init = { data.data(), 0, 0 };
        ggml_d3d11_check(dev.device->CreateBuffer(&bd, &init, buf.put()), "CreateBuffer (iq table)");
    }
    return buf.get();
}

// records one dispatch on the immediate context (params get nwg_x appended)
static void ggml_d3d11_dispatch(d3d11_device_ctx &                             dev,
                                d3d11_pipeline &                               pipeline,
                                std::vector<uint32_t>                          params,
                                const std::vector<D3D11_GPU_VIRTUAL_ADDRESS> & uavs,
                                uint32_t                                       total_wg) {
    GGML_ASSERT(dev.recording);
    GGML_ASSERT(uavs.size() <= dev.max_uavs && uavs.size() <= D3D11_MAX_ROOT_UAVS);
    if (dev.collecting) {
        dev.bind_end.clear();
        return;
    }

    uint32_t wg_x, wg_y;
    ggml_d3d11_workgroups_2d(total_wg, wg_x, wg_y);
    params.push_back(wg_x);
    GGML_ASSERT(params.size() * sizeof(uint32_t) <= D3D11_PARAM_SLOT_SIZE);

    if (dev.dispatches_in_list >= dev.submit_batch) {
        // keep the GPU busy on long graphs
        dev.ctx->Flush();
        dev.n_flush_batch++;
        dev.dispatches_in_list = 0;
    }
    dev.dispatches_in_list++;

    D3D11_MAPPED_SUBRESOURCE m = {};
    ggml_d3d11_check(dev.ctx->Map(dev.cbuf.get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m), "Map (params)");
    memcpy(m.pData, params.data(), params.size() * sizeof(uint32_t));
    dev.ctx->Unmap(dev.cbuf.get(), 0);

    const size_t prof_k = dev.prof_names.size();
    if (dev.profile) {
        dev.ctx->End(ggml_d3d11_prof_stamp(dev, 4 * prof_k));
    }
    // ranges: a bound tensor ends where its data ends, other buffers (scratch) at the buffer end
    const size_t n = uavs.size();
    uint64_t     lo[D3D11_MAX_ROOT_UAVS], hi[D3D11_MAX_ROOT_UAVS];
    bool         out[D3D11_MAX_ROOT_UAVS] = {};
    d3d11_res *  rs[D3D11_MAX_ROOT_UAVS];
    // address 0: an unused slot (a D3D12 placeholder), bound as a null UAV
    for (size_t i = 0; i < n; i++) {
        if (uavs[i] == 0) {
            rs[i] = nullptr;
            lo[i] = hi[i] = 0;
            continue;
        }
        const uint64_t va = uavs[i] & ~D3D11_VA_WRITTEN;
        out[i]  = (uavs[i] & D3D11_VA_WRITTEN) != 0;
        rs[i]   = ggml_d3d11_find_res(dev, va);
        lo[i]   = va;
        auto it = dev.bind_end.find(va);
        hi[i]   = it != dev.bind_end.end() ? it->second : rs[i]->va + rs[i]->size;
    }
    dev.bind_end.clear();
    // exp1641: slots of a matrix product that can be read-only views: src1 (0) and the weights (1, 4, 7), if no other
    // slot binds their buffer for writing. All weight slots or none, they share one parameter type in the shader
    bool srv[D3D11_MAX_ROOT_UAVS] = {};
    if (dev.srv_mode != 0 && (pipeline.source == hlsl_mul_mat_vec || pipeline.source == hlsl_mul_mat_tiled)) {
        const auto has = [&](const char * d) { return std::find(pipeline.defines.begin(), pipeline.defines.end(), d) != pipeline.defines.end(); };
        const size_t nw = pipeline.source != hlsl_mul_mat_vec || has("MMID") ? 1 : has("N_MATS=3") ? 3 : has("N_MATS=2") ? 2 : 1;
        bool can[D3D11_MAX_ROOT_UAVS] = {};
        can[0] = true;
        for (size_t w = 0; w < nw; w++) { can[1 + 3 * w] = true; }
        for (size_t i = 0; i < n; i++) {
            srv[i] = can[i] && rs[i] && !out[i];
            for (size_t j = 0; j < n; j++) {
                srv[i] = srv[i] && (rs[j] != rs[i] || (can[j] && !out[j]));
            }
        }
        bool all = true;
        for (size_t w = 0; w < nw; w++) { all = all && srv[1 + 3 * w]; }
        for (size_t w = 0; w < nw; w++) { srv[1 + 3 * w] = all; }
        if (!all) {
            for (size_t w = 0; w < nw; w++) { srv[0] = srv[0] && rs[0] != rs[1 + 3 * w]; }
        }
    }
    // exp1652: F16 keys and values of flash attention, if no other slot uses their buffer
    if (dev.srv_mode != 0 && pipeline.source == hlsl_flash_attn && n >= 3) {
        static const bool on = [] { const char * e = getenv("GGML_D3D11_SRV_FA"); return e == nullptr || atoi(e) != 0; }();
        const auto has = [&](const char * d) { return std::find(pipeline.defines.begin(), pipeline.defines.end(), d) != pipeline.defines.end(); };
        bool ok = on && !has("COMBINE") && has("K_F16") && has("V_F16") && rs[1] && rs[2] && !out[1] && !out[2];
        for (size_t j = 0; j < n; j++) {
            ok = ok && (j == 1 || j == 2 || (rs[j] != rs[1] && rs[j] != rs[2]));
        }
        srv[1] = srv[2] = ok;
    }
    // D3D11 refuses two UAVs of one buffer in one dispatch, even when their ranges do not overlap.
    // Of the slots that share a buffer, one keeps it: the written one (a node output), else the last.
    // The others use copies; a written copy is copied back after the dispatch.
    uint64_t back_lo[D3D11_MAX_ROOT_UAVS] = {};
    int      alias[D3D11_MAX_ROOT_UAVS];
    std::fill(alias, alias + D3D11_MAX_ROOT_UAVS, -1);
    for (size_t i = 0; i < n; i++) {
        if (!rs[i] || srv[i]) {
            continue;
        }
        size_t keep = i;
        for (size_t j = 0; j < n; j++) {
            if (rs[j] == rs[i] && !srv[j] && (out[j] ? (!out[keep] || j > keep) : (!out[keep] && j > keep))) {
                keep = j;
            }
        }
        if (keep == i) {
            continue;
        }
        if (lo[i] == lo[keep]) {
            // both bound from the buffer start (ggml_d3d11_bind_tensor): slot i uses slot keep's view, whose end
            // covers both tensors (bind_end), through the pipeline variant with ALIAS_i=keep
            alias[i] = (int) keep;
            continue;
        }
        GGML_ASSERT(!out[i] || lo[i] != rs[i]->va); // a copy-back from a buffer-start view would rewrite other tensors
        // one copy buffer per slot: two slots in one copy buffer would conflict again
        const uint64_t size = hi[i] - lo[i];
        com_ptr<d3d11_res> & cp = dev.alias_copy[i];
        if (!cp || cp->size < size) {
            cp = ggml_d3d11_create_buffer(dev, std::max<size_t>(size, 1 << 20), D3D11_HEAP_TYPE_DEFAULT, nullptr);
            GGML_ASSERT(cp);
        }
        D3D11_BOX box = { (UINT) (lo[i] - rs[i]->va), 0, 0, (UINT) (hi[i] - rs[i]->va), 1, 1 };
        dev.ctx->CopySubresourceRegion(cp->buf.get(), 0, 0, 0, 0, rs[i]->buf.get(), 0, &box);
        back_lo[i] = out[i] ? lo[i] : 0;
        lo[i] = cp->va;
        hi[i] = cp->va + size;
    }
    ID3D11UnorderedAccessView * views[D3D11_MAX_ROOT_UAVS] = {};
    d3d11_pipeline * pl = &pipeline;
    std::vector<std::string> alias_defines;
    for (size_t i = 0; i < n; i++) {
        views[i] = rs[i] && alias[i] < 0 && !srv[i] ? ggml_d3d11_uav(dev, lo[i], hi[i]) : nullptr;
        if (srv[i]) {
            alias_defines.push_back("ALIAS_" + std::to_string(i) + "=s" + std::to_string(i));
            if (i == 1 && pipeline.source != hlsl_flash_attn) {
                alias_defines.push_back("SRV_W");
            }
        }
        if (alias[i] >= 0) {
            alias_defines.push_back("ALIAS_" + std::to_string(i) + "=" + std::to_string(alias[i]));
        }
    }
    if (std::any_of(srv, srv + n, [](bool x) { return x; })) {
        alias_defines.push_back("SRV_VIEWS");
    }
    if (!alias_defines.empty()) {
        std::vector<std::string> defs = pipeline.defines;
        defs.insert(defs.end(), alias_defines.begin(), alias_defines.end());
        pl = &ggml_d3d11_get_pipeline(dev, pipeline.shader_name.c_str(), pipeline.source, defs);
    }
    ID3D11Buffer * cb = dev.cbuf.get();
    dev.ctx->CSSetShader(pl->cs.get(), nullptr, 0);
    dev.ctx->CSSetConstantBuffers(0, 1, &cb);
    if (ID3D11Buffer * iq = ggml_d3d11_iq_table(dev, pl->defines)) {
        dev.ctx->CSSetConstantBuffers(1, 1, &iq);
    }
    dev.ctx->CSSetUnorderedAccessViews(0, std::min<UINT>(dev.max_uavs, D3D11_MAX_ROOT_UAVS), views, nullptr);
    bool any_srv = false;
    for (size_t i = 0; i < n; i++) {
        if (srv[i]) {   // after the UAVs: a buffer still bound for writing would leave the read-only view empty
            ID3D11ShaderResourceView * v = ggml_d3d11_srv(dev, lo[i], hi[i]);
            dev.ctx->CSSetShaderResources((UINT) i, 1, &v);
            any_srv = true;
        }
    }
    bool aliased = false;
    for (size_t i = 0; i < n; i++) {
        aliased = aliased || (rs[i] && lo[i] != (uavs[i] & ~D3D11_VA_WRITTEN));
    }
    if (dev.profile) {
        dev.ctx->End(ggml_d3d11_prof_stamp(dev, 4 * prof_k + 1));
    }
    dev.ctx->Dispatch(wg_x, wg_y, 1);
    if (any_srv) {
        ID3D11ShaderResourceView * none[8] = {};
        dev.ctx->CSSetShaderResources(0, 8, none);
        dev.n_srv++;
    }
    if (dev.profile) {
        dev.ctx->End(ggml_d3d11_prof_stamp(dev, 4 * prof_k + 2));
    }
    dev.n_dispatches++;
    for (size_t i = 0; i < n; i++) {
        if (back_lo[i] != 0) {
            // tensors start on D3D11_BINDING_ALIGNMENT, so [lo, hi) holds no bytes of other tensors
            const D3D11_BOX box = { 0, 0, 0, (UINT) (hi[i] - lo[i]), 1, 1 };
            dev.ctx->CopySubresourceRegion(rs[i]->buf.get(), 0, (UINT) (back_lo[i] - rs[i]->va), 0, 0,
                                           dev.alias_copy[i]->buf.get(), 0, &box);
        }
    }
    if (dev.profile) {
        dev.ctx->End(ggml_d3d11_prof_stamp(dev, 4 * prof_k + 3));
        dev.prof_names.emplace_back(pl->name, aliased);
    }
}

// memset [offset, offset+size) bytes of a buffer with a replicated byte value; standalone submission
static void ggml_d3d11_buffer_memset(d3d11_device_ctx & dev, D3D11_GPU_VIRTUAL_ADDRESS va, size_t offset, size_t size, uint8_t value) {
    if (size == 0) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(dev.mutex);
    dev.tail_valid = false;   // exp1631
    const uint32_t val32 = (uint32_t) value * 0x01010101u;

    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "memset", hlsl_memset,
                                                        { "BYTES_PER_THREAD=" + std::to_string(D3D11_MEMSET_BYTES_PER_THREAD) });
    ggml_d3d11_begin(dev, true);
    const size_t chunk_max = 1ull << 30;
    size_t done = 0;
    while (done < size) {
        const size_t   abs_off   = offset + done;
        const size_t   base      = abs_off & ~((size_t) D3D11_BINDING_ALIGNMENT - 1);
        const uint32_t rel_off   = (uint32_t) (abs_off - base);
        const uint32_t n         = (uint32_t) std::min(size - done, chunk_max);
        const uint32_t span      = rel_off + n;
        const uint32_t threads   = CEIL_DIV(span, (uint32_t) D3D11_MEMSET_BYTES_PER_THREAD);
        ggml_d3d11_dispatch(dev, pipeline, { rel_off, n, val32 }, { va + base }, CEIL_DIV(threads, (uint32_t) D3D11_WG_SIZE));
        done += n;
    }
    ggml_d3d11_submit_and_wait(dev);
}

/* Op encoders */

static std::string ggml_d3d11_type_define(ggml_type type, const char * prefix) {
    std::string s = prefix;
    switch (type) {
        case GGML_TYPE_F32: s += "_F32"; break;
        case GGML_TYPE_F16: s += "_F16"; break;
        case GGML_TYPE_I32: s += "_I32"; break;
        case GGML_TYPE_BF16: s += "_BF16"; break;
        default: GGML_ABORT("ggml_d3d11: unsupported type %s", ggml_type_name(type));
    }
    return s;
}

static bool ggml_d3d11_mul_mat_vec_type(ggml_type t);
static void ggml_d3d11_get_rows_quant(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst, bool cpyq);

static uint32_t ggml_d3d11_quantize_dst_qk(ggml_type t);
static void ggml_d3d11_quantize_rows(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst);

// CPY of f32 / f16 rows into a quantised type that set_rows_q.hlsl writes: contiguous dst, same shape, whole blocks per row
static bool ggml_d3d11_cpy_quantize_type(const ggml_tensor * src, const ggml_tensor * dst) {
    const uint32_t qk = ggml_d3d11_quantize_dst_qk(dst->type);
    // f32 only, like the Vulkan backend: f16 -> q4_1 differed from the CPU at rounding ties (exp213/214)
    return qk != 0 && src->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(src, dst) && ggml_is_contiguous(dst) && src->nb[0] == ggml_type_size(src->type) &&
           src->ne[0] % qk == 0 && ggml_nbytes(dst) < (1ull << 31);
}

// CPY of a quantised (or bf16) source to f32: dequant through get_rows_q (rows in blocks) / the typed kernel
static bool ggml_d3d11_cpy_dequant_type(const ggml_tensor * src, const ggml_tensor * dst) {
    return dst->type == GGML_TYPE_F32 && ggml_is_quantized(src->type) && ggml_d3d11_mul_mat_vec_type(src->type) &&
           ggml_are_same_shape(src, dst) && dst->nb[0] == 4 && src->ne[0] % ggml_blck_size(src->type) == 0 &&
           src->nb[1] % ggml_type_size(src->type) == 0 && src->nb[2] % ggml_type_size(src->type) == 0 &&
           src->nb[3] % ggml_type_size(src->type) == 0 && ggml_nrows(dst) <= UINT32_MAX / 32;
}

// a same-type copy that the typed cpy kernel cannot express (bf16, i16, i8, quantised blocks, f16 without 16-bit ops)
static bool ggml_d3d11_cpy_raw_type(const d3d11_caps & caps, const ggml_tensor * src, const ggml_tensor * dst) {
    const ggml_type t = src->type;
    if (t != dst->type || t == GGML_TYPE_F32 || t == GGML_TYPE_I32 || (t == GGML_TYPE_F16 && caps.native_16bit)) {
        return false;
    }
    if (ggml_blck_size(t) > 1) {
        // blocks contiguous along dim 0 in both tensors
        return src->nb[0] == ggml_type_size(t) && dst->nb[0] == ggml_type_size(t);
    }
    return true;
}

static void ggml_d3d11_cpy_raw(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const size_t   ts   = ggml_type_size(src->type);
    const int64_t  blck = ggml_blck_size(src->type);
    const std::string ch = ts % 4 == 0 ? "CH4" : ts % 2 == 0 ? "CH2" : "CH1";
    const std::vector<std::string> defines = { ch, "TS=" + std::to_string(ts) };
    const std::string name = "cpy_raw_" + ch + "_" + std::to_string(ts);
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, name.c_str(), hlsl_cpy_raw, defines);

    const d3d11_binding bsrc = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bdst = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne   = (uint32_t) (ggml_nelements(dst) / blck);

    std::vector<uint32_t> params = {
        ne, bsrc.elem_offset, bdst.elem_offset,
        (uint32_t) (src->nb[0] / ts), (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (dst->nb[0] / ts), (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        (uint32_t) (src->ne[0] / blck), (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) (dst->ne[0] / blck), (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bsrc.va, bdst.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_cpy(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_d3d11_cpy_quantize_type(src, dst)) {
        ggml_d3d11_quantize_rows(dev, src, nullptr, dst);
        return;
    }
    if (ggml_d3d11_cpy_dequant_type(src, dst)) {
        ggml_d3d11_get_rows_quant(dev, src, nullptr, dst, true);
        return;
    }
    if (ggml_d3d11_cpy_raw_type(dev.caps, src, dst)) {
        ggml_d3d11_cpy_raw(dev, src, dst);
        return;
    }
    std::vector<std::string> defines = { ggml_d3d11_type_define(src->type, "SRC"), ggml_d3d11_type_define(dst->type, "DST") };
    if (src->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F16) {
        defines.push_back("USE_16BIT");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "cpy", hlsl_cpy, defines);

    const d3d11_binding bsrc = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bdst = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne   = (uint32_t) ggml_nelements(dst);
    const size_t        ts   = ggml_type_size(src->type);
    const size_t        td   = ggml_type_size(dst->type);

    std::vector<uint32_t> params = {
        ne, bsrc.elem_offset, bdst.elem_offset,
        (uint32_t) (src->nb[0] / ts), (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (dst->nb[0] / td), (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bsrc.va, bdst.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// exp1105: f16 outputs as whole 32-bit words (two values per thread) instead of two atomics per value; GGML_D3D11_F16_WORDS=0 = old path
// exp1105 part 7: default on only where f16 atomics are unsafe (ZX C-960); GGML_D3D11_F16_WORDS=1/0 forces it on/off on any GPU
static bool ggml_d3d11_f16_words(const d3d11_device_ctx & dev) {
    static const int env = [] { const char * e = getenv("GGML_D3D11_F16_WORDS"); return e ? (atoi(e) != 0 ? 1 : 0) : -1; }();
    return env >= 0 ? env != 0 : dev.f16_atomic_unsafe;
}

static void ggml_d3d11_binary_op(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    const char * op_define = nullptr;
    switch (dst->op) {
        case GGML_OP_ADD: op_define = "OP_ADD"; break;
        case GGML_OP_SUB: op_define = "OP_SUB"; break;
        case GGML_OP_MUL: op_define = "OP_MUL"; break;
        case GGML_OP_DIV: op_define = "OP_DIV"; break;
        default: GGML_ABORT("ggml_d3d11: unexpected binary op");
    }
    std::vector<std::string> defines = { ggml_d3d11_type_define(dst->type, "TYPE"), op_define };
    if (dst->type == GGML_TYPE_F16) {
        defines.push_back("USE_16BIT");
    }
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const bool words = dst->type == GGML_TYPE_F16 && ne % 2 == 0 && bd.elem_offset % 2 == 0 && ggml_d3d11_f16_words(dev);
    if (words) {
        defines.push_back("F16_WORDS");
    }
    if (dst->type == GGML_TYPE_F16 && !words && dev.f16_atomic_unsafe && ggml_d3d11_f16_words(dev)) {
        GGML_ABORT("ggml_d3d11: %s f16 dst would use atomic f16 stores (crash risk on this GPU), offset %u", ggml_op_name(dst->op), bd.elem_offset);
    }
    // In-place operations on permuted views must write back at the input strides.
    if (!ggml_is_contiguous(dst)) {
        GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_are_same_stride(src0, dst));
        defines.push_back("DST_SRC0_STRIDES");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "binary", hlsl_binary, defines);
    const size_t        t0 = ggml_type_size(src0->type);
    const size_t        t1 = ggml_type_size(src1->type);

    std::vector<uint32_t> params = {
        ne, b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[0] / t0), (uint32_t) (src0->nb[1] / t0), (uint32_t) (src0->nb[2] / t0), (uint32_t) (src0->nb[3] / t0),
        (uint32_t) (src1->nb[0] / t1), (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        (uint32_t) src1->ne[0], (uint32_t) src1->ne[1], (uint32_t) src1->ne[2], (uint32_t) src1->ne[3],
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, CEIL_DIV(words ? ne / 2 : ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_scale(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "scale", hlsl_scale, {});

    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const size_t        ts = ggml_type_size(src->type);
    const size_t        td = ggml_type_size(dst->type);

    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        ne, (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 0)),   // scale
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 1)),   // bias
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// SET_ROWS into q8_0 (quantized KV cache): two dispatches, rows of even and odd dst row numbers
// block size of the quantised types that set_rows_q.hlsl can write, 0 for any other type
static uint32_t ggml_d3d11_quantize_dst_qk(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ4_NL: return 32;
        case GGML_TYPE_Q2_0: return 64;
        case GGML_TYPE_Q1_0: return 128;
        default: return 0;
    }
}

// quantise rows of src into dst: SET_ROWS (idx != null) or CPY (idx == null: row i goes to row i)
static void ggml_d3d11_quantize_rows(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst) {
    std::string define = "QT_";
    define += ggml_type_name(dst->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    std::vector<std::string> defines = { define };
    if (src->type == GGML_TYPE_F16) {
        defines.push_back("SRC_F16");
        defines.push_back("USE_16BIT");
    }
    if (idx == nullptr) {
        defines.push_back("IDENT");
    } else if (idx->type == GGML_TYPE_I64) {
        defines.push_back("I64_IDX");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "set_rows_q", hlsl_set_rows_q, defines);

    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bi = ggml_d3d11_bind_tensor(idx ? idx : src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const size_t        ti = idx ? ggml_type_size(idx->type) : 4;
    const size_t        td = ggml_type_size(dst->type);
    const uint32_t      n_rows = (uint32_t) (src->ne[1] * src->ne[2] * src->ne[3]);

    std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        idx ? (uint32_t) (idx->nb[0] / ti) : 0u, idx ? (uint32_t) (idx->nb[1] / ti) : 0u, idx ? (uint32_t) (idx->nb[2] / ti) : 0u,
        (uint32_t) (dst->nb[1] / td), (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        idx ? (uint32_t) idx->ne[1] : 1u, idx ? (uint32_t) idx->ne[2] : 1u, 0,
    };
    for (uint32_t parity = 0; parity < 2; parity++) {
        params.back() = parity;
        ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bi.va, bd.va }, CEIL_DIV(n_rows, (uint32_t) D3D11_WG_SIZE));
    }
}

static void ggml_d3d11_set_rows(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst) {
    if (ggml_is_empty(src) || ggml_is_empty(idx)) {
        return;
    }
    if (ggml_d3d11_quantize_dst_qk(dst->type)) {
        ggml_d3d11_quantize_rows(dev, src, idx, dst);
        return;
    }
    std::vector<std::string> defines = { dst->type == GGML_TYPE_BF16 ? "DST_BF16" : ggml_d3d11_type_define(dst->type, "DST") };
    if (src->type == GGML_TYPE_F16) {
        defines.push_back("SRC_F16");
    }
    if (dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16 || src->type == GGML_TYPE_F16) {
        defines.push_back("USE_16BIT");
    }
    if (idx->type == GGML_TYPE_I64) {
        defines.push_back("I64_IDX");
    }
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bi = ggml_d3d11_bind_tensor(idx);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const size_t        ti = ggml_type_size(idx->type);
    const size_t        td = ggml_type_size(dst->type);
    const uint32_t      ne = (uint32_t) ggml_nelements(src);
    const bool words = dst->type == GGML_TYPE_F16 && src->ne[0] % 2 == 0 && bd.elem_offset % 2 == 0 &&
                       (dst->nb[1] / td) % 2 == 0 && (dst->nb[2] / td) % 2 == 0 && (dst->nb[3] / td) % 2 == 0 && ggml_d3d11_f16_words(dev);
    if (words) {
        defines.push_back("F16_WORDS");
    }
    // exp1105 part 6: no word path (e.g. the transposed V cache, ne0 = 1) on a GPU where f16 atomics crash -> two parity passes
    const bool rmw = dst->type == GGML_TYPE_F16 && !words && dev.f16_atomic_unsafe && ggml_d3d11_f16_words(dev);
    std::vector<std::string> defines1 = defines;
    if (rmw) {
        defines.push_back("F16_RMW_PASS=0");
        defines1.push_back("F16_RMW_PASS=1");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "set_rows", hlsl_set_rows, defines);

    std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (idx->nb[0] / ti), (uint32_t) (idx->nb[1] / ti), (uint32_t) (idx->nb[2] / ti),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        (uint32_t) idx->ne[1], (uint32_t) idx->ne[2],
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bi.va, bd.va }, CEIL_DIV(words ? ne / 2 : ne, (uint32_t) D3D11_WG_SIZE));
    if (rmw) {
        d3d11_pipeline & pipeline1 = ggml_d3d11_get_pipeline(dev, "set_rows", hlsl_set_rows, defines1);
        ggml_d3d11_dispatch(dev, pipeline1, params, { bs.va, bi.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
    }
}

static bool ggml_d3d11_mul_mat_vec_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
            return true;
        default:
            return false;
    }
}

// one matrix of a fused mul_mat_vec dispatch: dst = src0 * src1 (+ add, broadcast like ggml_add)
struct d3d11_mat_slot {
    ggml_tensor * src0;
    ggml_tensor * dst;   // the MUL_MAT node, or the fused ADD node
    ggml_tensor * add;   // addend of the fused ADD, or null
};

// types the tiled prompt kernel dequantizes (mul_mat_tiled.hlsl)
static bool ggml_d3d11_tiled_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K:
        // these reuse dot_row from dequant_row.hlsli
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
            return true;
        default:
            return false;
    }
}

// Is this product worth the tiled kernel, and can that kernel express it? Long prompts only: for a
// handful of columns the matvec kernel wins, because a tile of 32 columns would be mostly padding.
static bool ggml_d3d11_reg_dot(const d3d11_device_ctx & dev, const ggml_tensor * src0, const ggml_tensor * src1) {
    return dev.reg_dot != 0 && src1->type == GGML_TYPE_F32 && (src0->ne[0] % 32 == 0 || src0->type == GGML_TYPE_F32) &&   // exp1677: F32 with any K
           (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 ||
            src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K);   // exp1649: the last four
}

static bool ggml_d3d11_use_tiled(const d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                 ggml_tensor * dst) {
    if (dev.reg_dot == 2 && src0->ne[0] % 32 == 0 && ggml_d3d11_reg_dot(dev, src0, src1) && dst->type == GGML_TYPE_F32) {
        return true;   // exp1648
    }
    const uint32_t t_cols = (uint32_t) src0->type < (uint32_t) GGML_TYPE_COUNT ? dev.tiled_type_cols[src0->type] : 0;   // exp365
    const uint32_t gate   = t_cols != 0 ? t_cols : dev.tiled_min_cols;
    return gate != 0 && (uint32_t) dst->ne[1] >= gate &&
           ggml_d3d11_tiled_type(src0->type) && src0->ne[0] % 32 == 0 &&
           (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) && dst->type == GGML_TYPE_F32;
}

// exp682: float weights whose K is not a multiple of 32 (K % 4 != 0 by default, every K with GGML_D3D11_TILED_TAIL=2) and enough columns for the tiled kernel
static bool ggml_d3d11_use_tiled_tail(const d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    static const char * env = getenv("GGML_D3D11_TILED_TAIL");
    const int mode = env ? atoi(env) : 1;
    if (mode == 0 || src0->ne[0] % 32 == 0 || (mode == 1 && src0->ne[0] % 4 == 0)) {
        return false;
    }
    const uint32_t t_cols = (uint32_t) src0->type < (uint32_t) GGML_TYPE_COUNT ? dev.tiled_type_cols[src0->type] : 0;
    const uint32_t gate   = t_cols != 0 ? t_cols : dev.tiled_min_cols;
    return gate != 0 && (uint32_t) dst->ne[1] >= gate && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
           (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) && dst->type == GGML_TYPE_F32;
}

// dst = src0 * src1 with a TILE_M x TILE_N tile of dst per workgroup; see mul_mat_tiled.hlsl
// dst_ld != 0: dst is a row slice whose columns are dst_ld floats apart (segmented weights, exp1032)
// exp1055: number of K chunks for the tiled MUL_MAT (1 = no split). A float weight with a huge K and few output tiles
// leaves most of the GPU idle; the chunks run as batches of one dispatch, splitk_reduce.hlsl sums them.
static uint32_t ggml_d3d11_splitk_n(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    static const int env = [] { const char * e = getenv("GGML_D3D11_SPLITK"); return e ? atoi(e) : -1; }();
    if (env == 0 || (src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) || src1->type != GGML_TYPE_F32 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return 1;
    }
    const uint64_t k     = (uint64_t) src0->ne[0];
    const uint64_t tiles = (uint64_t) CEIL_DIV((uint32_t) dst->ne[0], ggml_d3d11_tile_m(src0->type)) * CEIL_DIV((uint32_t) dst->ne[1], 32u);
    uint32_t s = 1;
    if (env > 1) {
        s = (uint32_t) env;
    } else {
        if (k < 16384 || tiles >= 256) {
            return 1;
        }
        while (s < 32 && tiles * s < 512 && k / (s * 2) >= 4096) {
            s *= 2;
        }
    }
    while (s > 1 && k % (s * 32) != 0) {
        s /= 2;
    }
    if ((uint64_t) s * dst->ne[0] * dst->ne[1] * sizeof(float) > (256ull << 20)) {
        return 1;
    }
    return s;
}

static void ggml_d3d11_mul_mat_splitk(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst,
                                      uint32_t dst_ld, uint32_t n_split) {
    std::vector<std::string> defines = { src0->type == GGML_TYPE_F16 ? "SRC0_F16" : "SRC0_F32" };
    if (ggml_d3d11_tile_m(src0->type) != 64) {
        defines.push_back("TILE_M=" + std::to_string(ggml_d3d11_tile_m(src0->type)));
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "mul_mat_tiled", hlsl_mul_mat_tiled, defines);
    d3d11_pipeline & reduce   = ggml_d3d11_get_pipeline(dev, "splitk_reduce", hlsl_splitk_reduce, {});

    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        t0 = ggml_type_size(src0->type);
    const size_t        t1 = ggml_type_size(src1->type);
    const uint32_t      m  = (uint32_t) dst->ne[0];
    const uint32_t      n  = (uint32_t) dst->ne[1];
    const uint32_t      kc = (uint32_t) (src0->ne[0] / n_split);

    const size_t need = (size_t) n_split * m * n * sizeof(float);
    if (dev.sk_tmp_size < need) {
        // the old buffer may still be referenced by recorded dispatches: run them before releasing it
        if (dev.dispatches_in_list > 0) {
            ggml_d3d11_submit_and_wait(dev);
            ggml_d3d11_begin(dev, true);
        }
        size_t size = 1ull << 20;
        while (size < need) {
            size *= 2;
        }
        dev.sk_tmp      = ggml_d3d11_create_buffer(dev, size, D3D11_HEAP_TYPE_DEFAULT, L"ggml_d3d11_splitk_tmp");
        dev.sk_tmp_size = size;
    }
    const D3D11_GPU_VIRTUAL_ADDRESS tmp_va = dev.sk_tmp->GetGPUVirtualAddress();

    // chunk z is batch z: src0 and src1 advance by kc elements per batch, the partial product z lands at z * m * n
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, 0u,
        m, n, kc,
        (uint32_t) (src0->nb[1] / t0), kc, 0u,
        (uint32_t) (src1->nb[1] / t1), kc, 0u,
        n_split, 1u, 1u,
        n_split,
    };
    const uint32_t tiles_m = CEIL_DIV(m, ggml_d3d11_tile_m(src0->type));
    const uint32_t tiles_n = CEIL_DIV(n, 32u);
    ggml_d3d11_dispatch(dev, pipeline, params, { b1.va, b0.va, tmp_va }, tiles_m * tiles_n * n_split);
    const std::vector<uint32_t> rparams = { bd.elem_offset, m, n, n_split, dst_ld != 0 ? dst_ld : m };
    ggml_d3d11_dispatch(dev, reduce, rparams, { tmp_va, bd.va }, CEIL_DIV(m * n, 256u));
}

static void ggml_d3d11_mul_mat_tiled(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                     ggml_tensor * dst, uint32_t dst_ld = 0) {
    if (const uint32_t n_split = ggml_d3d11_splitk_n(src0, src1, dst); n_split > 1) {
        ggml_d3d11_mul_mat_splitk(dev, src0, src1, dst, dst_ld, n_split);
        return;
    }
    std::string define = "SRC0_";
    define += ggml_type_name(src0->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    std::vector<std::string> defines = { define };
    if (src1->type == GGML_TYPE_F16) {
        defines.push_back("SRC1_F16");
    }
    // exp1253 (port of the D3D12 fp32 big tile): 128 x 64 tile, 8 x 4 values per thread, for prompts of 64+ columns.
    // GGML_D3D11_BIGTILE=1/0 forces it on/off. Default on for Moore Threads (0x1ed5; MTT S80 pp512 Qwen3.5-9B Q4_K_M 57.5 -> 150.5 t/s,
    // MUL_MAT 2800/2800, exp1446/exp1450), off elsewhere until measured
    static const char * bt_env = getenv("GGML_D3D11_BIGTILE");
    // exp1491: also on for Intel (0x8086; Iris Xe pp512 +6..+25 %, MUL_MAT 2800/2800, MUL_MAT_ID 1291/1291, exp1487/exp1490)
    const bool bt_on = bt_env ? atoi(bt_env) != 0 : (dev.vendor_id == 0x1ed5 || dev.vendor_id == 0x8086);
    // the big tile packs src1 to 16-bit floats: not allowed when the graph asks for BF16 or F32 precision (values above 65504)
    const ggml_prec src1_prec = ggml_prec_get_src(dst, 1);
    const bool      src1_f32  = src1_prec == GGML_PREC_F32 || src1_prec == GGML_PREC_BF16;
    // exp1619: Q3_K in the big tile: 0 = no, 1 = yes, 2 = yes, compiled without the optimizer
    static const int bt_q3k_env = [] { const char * e = getenv("GGML_D3D11_BT_Q3K"); return e ? atoi(e) : -1; }();
    const int        bt_q3k     = std::max(bt_q3k_env, 0);   // off: Iris Xe 228 -> 121 ms per product (exp1619), but "device removed" in 3 of 4 speed tests (exp1650)
    const bool big = bt_on && !src1_f32 && dst->ne[1] >= 64 && src0->ne[0] % 32 == 0 &&
                     (src0->type == GGML_TYPE_Q4_0 || (bt_q3k != 0 && src0->type == GGML_TYPE_Q3_K) || src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_K ||
                      src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_F16);
    const bool     reg    = !big && ggml_d3d11_reg_dot(dev, src0, src1);
    const bool     one    = reg && dst->ne[1] == 1;
    const bool     few    = reg && dst->ne[1] < 16 && !one;
    // exp1651: { rows, columns, threads } per thread / group
    static const std::array<uint32_t, 3> rd1 = [] { std::array<uint32_t, 3> v = { 16, 1, 32 }; if (const char * e = getenv("GGML_D3D11_RD1")) { sscanf(e, "%u,%u", &v[0], &v[2]); } return v; }();
    static const std::array<uint32_t, 3> rdn = [] { std::array<uint32_t, 3> v = { 8, 4, 128 }; if (const char * e = getenv("GGML_D3D11_RDN")) { sscanf(e, "%u,%u,%u", &v[0], &v[1], &v[2]); } return v; }();
    const uint32_t rd_r   = one ? rd1[0] : few ? 8u : rdn[0];
    const uint32_t rd_c   = one ? 1u : few ? 4u : rdn[1];
    const uint32_t tile_n = big ? 64u : one ? 1u : few ? 4u : 32u;
    const uint32_t tile_m = big ? 128u : reg ? (one ? rd1[2] : few ? 32u : rdn[2]) / (tile_n / rd_c) * rd_r : ggml_d3d11_tile_m(src0->type);
    if (big) {
        for (const char * d : { "BIG_TILE", "BT_TM=128", "BT_TN=64", "BT_RM=8", "BT_RN=4", "BT_LAYOUT=1", "BT_ASPLIT=1", "BT_AMODE=2",
                                "BT_BVEC=1", "BT_HALF=1" }) {
            defines.push_back(d);
        }
        if (src0->type == GGML_TYPE_Q3_K && bt_q3k == 2) {
            defines.push_back("BT_NOOPT");
        }
    } else {
        if (src0->ne[0] % 32 != 0) {
            defines.push_back("K_TAIL");   // exp685: last K tile guarded (F32 / F16 weights only, see ggml_d3d11_use_tiled_tail)
        }
        if (tile_m != 64) {
            defines.push_back("TILE_M=" + std::to_string(tile_m));
        }
        if (reg) {
            defines.push_back("REG_DOT");
            if (tile_n != 32) {
                defines.push_back("TILE_N=" + std::to_string(tile_n));
            }
            defines.push_back("RD_C=" + std::to_string(rd_c));
            defines.push_back("RD_R=" + std::to_string(rd_r));
        }
    }
    if (dst_ld != 0) {
        defines.push_back("DST_S1");
    }
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    // exp1173 (port of DX12 exp1172): F16 weights whose rows all start 4-byte aligned are staged with one Load4 per 8 values instead
    // of 8 unaligned dword loads (offset and every stride an even number of halves)
    static const bool no_f16_al = getenv("GGML_D3D11_NO_F16_AL") != nullptr;
    if (src0->type == GGML_TYPE_F16 && !no_f16_al && b0.elem_offset % 2 == 0 && src0->nb[1] % 4 == 0 && src0->nb[2] % 4 == 0 &&
        src0->nb[3] % 4 == 0) {
        defines.push_back("F16_AL");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "mul_mat_tiled", hlsl_mul_mat_tiled, defines);

    const d3d11_binding b1 = ggml_d3d11_src1_copy(dev, src1, ggml_d3d11_bind_tensor(src1));
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        t0 = ggml_type_size(src0->type);
    const size_t        t1 = ggml_type_size(src1->type);

    const uint32_t broadcast2 = (uint32_t) (src1->ne[2] / src0->ne[2]);
    const uint32_t broadcast3 = (uint32_t) (src1->ne[3] / src0->ne[3]);

    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) src0->ne[0],
        (uint32_t) (src0->nb[1] / t0), (uint32_t) (src0->nb[2] / t0), (uint32_t) (src0->nb[3] / t0),
        (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        (uint32_t) dst->ne[2], broadcast2, broadcast3,
        (uint32_t) (dst->ne[2] * dst->ne[3]),
    };
    if (dst_ld != 0) {
        params.push_back(dst_ld);
    }

    // tile sizes must match TILE_M and TILE_N in mul_mat_tiled.hlsl
    const uint32_t tiles_m  = CEIL_DIV((uint32_t) dst->ne[0], tile_m);
    const uint32_t tiles_n  = CEIL_DIV((uint32_t) dst->ne[1], tile_n);
    const uint32_t batches  = (uint32_t) (dst->ne[2] * dst->ne[3]);
    ggml_d3d11_dispatch(dev, pipeline, params, { b1.va, b0.va, bd.va }, tiles_m * tiles_n * batches);
}

// up to 3 matrices sharing src1 in one dispatch; every matrix owns a range of workgroups
// float weights with k % 4 != 0: the vectorised kernels cannot read them, one scalar thread per dst element does
static bool ggml_d3d11_mul_mat_scalar_needed(const ggml_tensor * src0) {
    return !ggml_is_quantized(src0->type) && src0->ne[0] % 4 != 0;
}

static void ggml_d3d11_mul_mat_scalar(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    std::vector<std::string> defines = { src0->type == GGML_TYPE_F32 ? "SRC0_F32" : src0->type == GGML_TYPE_F16 ? "SRC0_F16" : "SRC0_BF16" };
    if (src1->type == GGML_TYPE_F16) {
        defines.push_back("SRC1_F16");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "mul_mat_scalar", hlsl_mul_mat_scalar, defines);
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        t0 = ggml_type_size(src0->type);
    const size_t        t1 = ggml_type_size(src1->type);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) src0->ne[0], (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) (src0->nb[1] / t0), (uint32_t) (src0->nb[2] / t0), (uint32_t) (src0->nb[3] / t0),
        (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        (uint32_t) (dst->ne[2] / src0->ne[2]), (uint32_t) (dst->ne[3] / src0->ne[3]),
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_mul_mat_segmented(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst);

// is the split kernel used for this product (one column at a time on Moore Threads)? exp1548
static bool ggml_d3d11_split_kernel(const d3d11_device_ctx & dev, const ggml_tensor * src0, const ggml_tensor * src1) {
    static const int env = [] { const char * e = getenv("GGML_D3D11_MV_SPLIT"); return e ? atoi(e) : 1; }();
    return (env == 2 || (env == 1 && dev.vendor_id == 0x1ED5)) && src1->type == GGML_TYPE_F32 &&
           (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K);
}

// exp1568: glu = 1 (SWIGLU) or 2 (GEGLU): mats = { gate, up }, both with the GLU node as dst; split kernel only (see ggml_d3d11_fusable_glu)
static void ggml_d3d11_mul_mat_group(d3d11_device_ctx & dev, ggml_tensor * src1, const std::vector<d3d11_mat_slot> & mats, int glu = 0) {
    GGML_ASSERT(!mats.empty() && mats.size() <= 3);
    ggml_tensor * src0 = mats[0].src0;
    if (mats.size() == 1 && mats[0].add == nullptr && ggml_d3d11_seg_spans(src0)) {
        ggml_d3d11_mul_mat_segmented(dev, src0, src1, mats[0].dst);
        return;
    }
    if (mats.size() == 1 && mats[0].add == nullptr && ggml_d3d11_use_tiled_tail(dev, src0, src1, mats[0].dst)) {
        ggml_d3d11_mul_mat_tiled(dev, src0, src1, mats[0].dst);
        return;
    }
    if (ggml_d3d11_mul_mat_scalar_needed(src0)) {
        GGML_ASSERT(mats.size() == 1 && mats[0].add == nullptr);
        ggml_d3d11_mul_mat_scalar(dev, src0, src1, mats[0].dst);
        return;
    }
    // a single unfused product with many columns goes to the tiled kernel instead
    if (mats.size() == 1 && mats[0].add == nullptr &&
        ggml_d3d11_use_tiled(dev, src0, src1, mats[0].dst)) {
        ggml_d3d11_mul_mat_tiled(dev, src0, src1, mats[0].dst);
        return;
    }
    std::string define = "SRC0_";
    define += ggml_type_name(src0->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    // threads per row: one unit of work (4 floats or one 32-wide block) per thread, power of two, at most WG_SIZE
    const uint32_t units = (uint32_t) (ggml_is_quantized(src0->type) ? src0->ne[0] / 32 : src0->ne[0] / 4);
    uint32_t       tpr   = 1;
    while (tpr < units && tpr < D3D11_WG_SIZE && tpr < dev.mm_tpr_max) {
        tpr *= 2;
    }
    bool fuse_add = false;
    for (const auto & m : mats) {
        fuse_add = fuse_add || m.add != nullptr;
    }
    // single-column (decode) products skip the per-element column loop (+50% decode on the MTT S80).
    // Not for F32 weights: on the S80 that variant failed MUL_MAT f32 k=256 bs=[3,2] nr=[1,2] (ERR 0.3,
    // deterministic) while F16 and the quant types passed the same shape; cause not found yet.
    // exp826/exp828: on the MTT S80 the generic column loop made a 2-token batch of a Q4_K_M 9B cost 4.6x one token (399 vs 86 ms);
    // 2..15 columns of types without the MULTI_COL kernel run as single-column dispatches instead (port of DX12 exp797).
    // GGML_D3D11_MV_PERCOL=N sets the column limit on any GPU (0 = off).
    static const int percol_env = [] { const char * e = getenv("GGML_D3D11_MV_PERCOL"); return e ? atoi(e) : -1; }();
    const uint32_t percol_max = percol_env >= 0 ? (uint32_t) percol_env : 15u;   // exp846: all GPUs (RX R9700 4.8x at 4-8 tokens, exp841)
    const bool     mc_type  = dev.mv_multi && (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q8_0) &&
                              src0->ne[0] % 32 == 0 && src1->type == GGML_TYPE_F32;
    const bool     per_col  = mats[0].dst->ne[1] > 1 && (uint32_t) mats[0].dst->ne[1] <= percol_max && !mc_type;
    const bool     one_col  = (mats[0].dst->ne[1] == 1 || per_col) && src0->type != GGML_TYPE_F32;
    const uint32_t max_cols = one_col ? 1 : 4;
    // exp360: 2..4 columns with the word-window kernels (each weight word decoded once, FMA into up to 4 columns)
    const bool multi_col = dev.mv_multi && !one_col && mats[0].dst->ne[1] > 1 &&
                           (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q8_0) &&
                           src0->ne[0] % 32 == 0 && src1->type == GGML_TYPE_F32;
    std::vector<std::string> defines = { define, "TPR=" + std::to_string(tpr), "N_MATS=" + std::to_string(mats.size()) };
    if (one_col || multi_col) {
        defines.push_back("ONE_COL");
    }
    if (multi_col) {
        defines.push_back("MULTI_COL");
    }
    // exp1105 part 8: src1 column in groupshared for one-thread-per-row single-column Q4_0/Q8_0 products (default: Zhaoxin 0x1d17)
    {
        static const int lds_env = [] { const char * e = getenv("GGML_D3D11_MV_LDS"); return e ? (atoi(e) != 0 ? 1 : 0) : -1; }();
        const bool lds_on = lds_env >= 0 ? lds_env != 0 : dev.vendor_id == 0x1d17 && dev.srv_mode == 0;
        if (lds_on && one_col && !multi_col && (src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_1) &&
            src1->type == GGML_TYPE_F32 && src0->ne[0] % 32 == 0 && src0->ne[0] <= 4096) {
            const int64_t lds_k = src0->ne[0] <= 1024 ? 1024 : src0->ne[0] <= 2048 ? 2048 : 4096;   // part 9: few variants (FXC is slow on the C-960 host)
            defines.push_back("SRC1_LDS=" + std::to_string(lds_k));
            // exp1105 part 11: 2 threads per row with src1 in groupshared (ZX C-960 r25: +31 % tg over 1); defines[1] is the TPR define
            static const bool tpr_env = getenv("GGML_D3D11_MM_TPR") != nullptr;
            if (dev.vendor_id == 0x1d17 && !tpr_env && tpr == 1 && units >= 2) {
                tpr        = 2;
                defines[1] = "TPR=2";
            }
        }
    }
    // On the AMD Vega iGPU every N_MATS=2 kernel without FUSE_ADD hung the GPU (DEVICE_HUNG, 2026-09-19); taking
    // the FUSE_ADD variant for groups (add_flag 0 skips the add at run time) avoids it. Why the variant matters is
    // not known. It is not free - about 7% of tg128 on an Intel Iris Xe - so it is limited to AMD integrated GPUs;
    // the R9700, the S80 and the Intel pass MUL_MAT_VEC_FUSION and generate correctly without it.
    if (fuse_add || (mats.size() > 1 && dev.vendor_id == 0x1002 && dev.caps.uma)) {
        defines.push_back("FUSE_ADD");
    }
    if (src1->type == GGML_TYPE_F16) {
        defines.push_back("SRC1_F16");
    }
    // exp1548 (DX12 exp1536): the MTT S80 is busy only from ~50000 threads on, whole-number operations and shifts are slow there.
    // Kernel with the blocks of a row split over SPLIT_S groups of 128 threads and SPLIT_M rows per thread that share the src1 values.
    // GGML_D3D11_MV_SPLIT=0 turns it off, 2 turns it on for every GPU
    const bool split = one_col && !multi_col && ggml_d3d11_split_kernel(dev, src0, src1);
    uint32_t split_m = 0;
    if (split) {
        uint64_t rows = 0;
        for (const auto & m : mats) {
            rows += (uint64_t) m.dst->ne[0];
        }
        split_m = rows <= 2048 && !glu ? 1u : 2u;
        const uint32_t split_s = rows <= 2048 && !glu ? 4u : 2u;
        defines.push_back("SPLIT_S=" + std::to_string(split_s));
        defines.push_back("SPLIT_M=" + std::to_string(split_m));
        defines.push_back("WG_SIZE=" + std::to_string(128 * split_s));
    }
    GGML_ASSERT(split || (!glu && mats.size() == 1));
    const bool w_rem = mats.size() > 1;   // weights bound from the buffer start, see ggml_d3d11_bind_weight
    if (w_rem) {
        defines.push_back("W_REM");
    }
    if (glu) {
        defines.push_back("FUSE_GLU=" + std::to_string(glu));
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "mul_mat_vec", hlsl_mul_mat_vec, defines);
    const uint32_t rows_per_wg = glu ? 16u : split ? 16u * split_m : D3D11_WG_SIZE / tpr;

    const d3d11_binding b1 = ggml_d3d11_src1_copy(dev, src1, ggml_d3d11_bind_tensor(src1));
    const size_t        t0 = ggml_type_size(src0->type);   // block size in bytes for quant types
    const size_t        t1 = ggml_type_size(src1->type);
    ggml_tensor * dst0 = mats[0].dst;

    std::vector<uint32_t> params = {
        b1.elem_offset, (uint32_t) dst0->ne[1], (uint32_t) src0->ne[0],
        (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        (uint32_t) src0->ne[2], (uint32_t) src0->ne[3],
        (uint32_t) (src1->ne[2] / src0->ne[2]), (uint32_t) (src1->ne[3] / src0->ne[3]),
        0,   // col0, set per chunk below
        0, 0 // wg_start_1, wg_start_2
    };
    const size_t col0_idx = 10;
    std::vector<D3D11_GPU_VIRTUAL_ADDRESS> uavs = { b1.va };
    uint32_t total_wg = 0;
    uint32_t rem[3]   = {};
    for (size_t i = 0; i < 3; i++) {
        if (i >= mats.size()) {
            for (int j = 0; j < 14; j++) {
                params.push_back(0);
            }
            continue;
        }
        const d3d11_mat_slot & m  = mats[i];
        const d3d11_binding    b0 = w_rem ? ggml_d3d11_bind_weight(m.src0, rem[i]) : ggml_d3d11_bind_tensor(m.src0);
        const d3d11_binding    bd = ggml_d3d11_bind_tensor(m.dst);
        const d3d11_binding    ba = m.add ? ggml_d3d11_bind_tensor(m.add) : d3d11_binding{ 0, 0 };
        if (i > 0) {
            params[10 + i] = glu ? 0xFFFFFFFFu : total_wg;   // glu: every group computes both matrices
        }
        params.insert(params.end(), {
            b0.elem_offset, bd.elem_offset, (uint32_t) m.dst->ne[0],
            (uint32_t) (m.src0->nb[1] / t0), (uint32_t) (m.src0->nb[2] / t0), (uint32_t) (m.src0->nb[3] / t0),
            m.add ? 1u : 0u, ba.elem_offset,
            m.add ? (uint32_t) m.add->ne[1] : 1u, m.add ? (uint32_t) m.add->ne[2] : 1u, m.add ? (uint32_t) m.add->ne[3] : 1u,
            m.add ? (uint32_t) (m.add->nb[1] / 4) : 0u, m.add ? (uint32_t) (m.add->nb[2] / 4) : 0u, m.add ? (uint32_t) (m.add->nb[3] / 4) : 0u,
        });
        uavs.insert(uavs.end(), { b0.va, bd.va, ba.va });
        if (!glu || i == 0) {
            total_wg += CEIL_DIV((uint32_t) m.dst->ne[0], rows_per_wg) * (uint32_t) (m.dst->ne[2] * m.dst->ne[3]);
        }
    }
    if (w_rem) {
        params.insert(params.end(), { rem[0], rem[1], rem[2] });
    }
    // columns are processed 4 at a time; every chunk re-reads src0 (fine for decode, slow for long prompts)
    for (uint32_t col0 = 0; col0 < (uint32_t) dst0->ne[1]; col0 += max_cols) {
        params[col0_idx] = col0;
        ggml_d3d11_dispatch(dev, pipeline, params, uavs, total_wg);
    }
}

// MUL_MAT_ID: dst[:, slot, token] = as[:, :, ids[slot, token]]^T * src1[:, slot % ne11, token]
// mul_mat_id for long prompts: group the (token, slot) pairs by expert, then one tiled product per expert
// tile. The same plan as mm_ids_helper + mmq in the CUDA backend. Returns false when not eligible.
static bool ggml_d3d11_mul_mat_id_tiled(d3d11_device_ctx & dev, ggml_tensor * as, ggml_tensor * src1, ggml_tensor * ids,
                                        ggml_tensor * dst) {
    const uint32_t n_used    = (uint32_t) ids->ne[0];
    const uint32_t n_tokens  = (uint32_t) ids->ne[1];
    const uint32_t n_experts = (uint32_t) as->ne[2];
    // MAX_EXPERTS in mul_mat_id_prep.hlsl
    if (dev.tiled_mmid_min_cols == 0 || n_tokens < dev.tiled_mmid_min_cols || n_experts > 1024 || as->ne[3] != 1 ||
        !ggml_d3d11_tiled_type(as->type) || as->ne[0] % 32 != 0 || src1->type != GGML_TYPE_F32 ||
        dst->nb[0] != sizeof(float)) {
        return false;
    }
    const uint32_t n_pairs   = n_used * n_tokens;
    const uint32_t max_tiles = CEIL_DIV(n_pairs, 32u) + std::min(n_experts + 1, n_pairs);
    const uint32_t list_base = 1 + 3 * max_tiles;
    const size_t   need      = (size_t) (list_base + n_pairs) * 4;
    if (!dev.collecting && need > dev.mmid_scratch_size) {
        // commands already recorded may still use the old buffer: run them before it is replaced
        ggml_d3d11_submit_and_wait(dev);
        ggml_d3d11_begin(dev, true);
        const size_t size = std::max(need, dev.mmid_scratch_size * 2);
        dev.mmid_scratch  = ggml_d3d11_create_buffer(dev, size, D3D11_HEAP_TYPE_DEFAULT, L"ggml_d3d11 mmid scratch");
        GGML_ASSERT(dev.mmid_scratch);
        dev.mmid_scratch_size = size;
    }
    const D3D11_GPU_VIRTUAL_ADDRESS scratch_va = dev.mmid_scratch ? dev.mmid_scratch->GetGPUVirtualAddress() : 0;

    const d3d11_binding bi = ggml_d3d11_bind_tensor(ids);
    d3d11_pipeline & prep = ggml_d3d11_get_pipeline(dev, "mul_mat_id_prep", hlsl_mul_mat_id_prep, {});
    ggml_d3d11_dispatch(dev, prep, { bi.elem_offset, (uint32_t) (ids->nb[1] / 4), n_used, n_tokens, n_experts, list_base },
                        { bi.va, scratch_va }, 1);

    std::string define = "SRC0_";
    define += ggml_type_name(as->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "mul_mat_tiled", hlsl_mul_mat_tiled, ggml_d3d11_tile_m(as->type) != 64 ? std::vector<std::string>{ define, "MMID", "TILE_M=" + std::to_string(ggml_d3d11_tile_m(as->type)) } : std::vector<std::string>{ define, "MMID" });

    const d3d11_binding b0 = ggml_d3d11_bind_tensor(as);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        t0 = ggml_type_size(as->type);

    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) dst->ne[0], 0u, (uint32_t) as->ne[0],
        (uint32_t) (as->nb[1] / t0), (uint32_t) (as->nb[2] / t0), 0u,
        (uint32_t) (src1->nb[1] / 4), (uint32_t) (src1->nb[2] / 4), 0u,
        1u, 1u, 1u, 1u,
        n_used, (uint32_t) src1->ne[1], (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), list_base,
    };
    // TILE_M in mul_mat_tiled.hlsl; workgroups past the real tile count do nothing
    const uint32_t tiles_m = CEIL_DIV((uint32_t) dst->ne[0], ggml_d3d11_tile_m(as->type));
    ggml_d3d11_dispatch(dev, pipeline, params, { b1.va, b0.va, bd.va, scratch_va }, tiles_m * max_tiles);
    return true;
}

static void ggml_d3d11_mul_mat_id_scalar(d3d11_device_ctx & dev, ggml_tensor * as, ggml_tensor * src1, ggml_tensor * ids,
                                          ggml_tensor * dst) {
    std::vector<std::string> defines = { as->type == GGML_TYPE_F32 ? "SRC0_F32" : as->type == GGML_TYPE_F16 ? "SRC0_F16" : "SRC0_BF16" };
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "mul_mat_id_scalar", hlsl_mul_mat_id_scalar, defines);
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(as);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bi = ggml_d3d11_bind_tensor(ids);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        t0 = ggml_type_size(as->type);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset, bi.elem_offset,
        (uint32_t) as->ne[0], (uint32_t) dst->ne[0], (uint32_t) ids->ne[0],
        (uint32_t) (as->nb[1] / t0), (uint32_t) (as->nb[2] / t0),
        (uint32_t) (src1->nb[1] / 4), (uint32_t) (src1->nb[2] / 4), (uint32_t) src1->ne[1],
        (uint32_t) (ids->nb[1] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va, bi.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_mul_mat_id(d3d11_device_ctx & dev, ggml_tensor * as, ggml_tensor * src1, ggml_tensor * ids,
                                  ggml_tensor * dst) {
    if (ggml_d3d11_mul_mat_scalar_needed(as)) {
        ggml_d3d11_mul_mat_id_scalar(dev, as, src1, ids, dst);
        return;
    }
    std::string define = "SRC0_";
    define += ggml_type_name(as->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    const uint32_t units = (uint32_t) (ggml_is_quantized(as->type) ? as->ne[0] / 32 : as->ne[0] / 4);
    uint32_t       tpr   = 1;
    while (tpr < units && tpr < D3D11_WG_SIZE && tpr < dev.mm_tpr_max) {
        tpr *= 2;
    }
    if (ggml_d3d11_mul_mat_id_tiled(dev, as, src1, ids, dst)) {
        return;
    }
    std::vector<std::string> defines = { define, "TPR=" + std::to_string(tpr), "N_MATS=1", "MMID" };
    // exp1679: every workgroup has one column, so the one-column kernels fit (not F32, as in ggml_d3d11_mul_mat_group).
    // GGML_D3D11_MMID_FAST=1/0 forces it on/off; on by default where it was measured (Intel, Moore Threads)
    static const char * fast_env = getenv("GGML_D3D11_MMID_FAST");
    const bool fast = fast_env ? atoi(fast_env) != 0 : (dev.vendor_id == 0x8086 || dev.vendor_id == 0x1ed5);
    if (fast && as->type != GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        defines.push_back("ONE_COL");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "mul_mat_vec", hlsl_mul_mat_vec, defines);

    const d3d11_binding b0 = ggml_d3d11_bind_tensor(as);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bi = ggml_d3d11_bind_tensor(ids);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        t0 = ggml_type_size(as->type);
    const size_t        t1 = ggml_type_size(src1->type);

    std::vector<uint32_t> params = {
        b1.elem_offset, 1u, (uint32_t) as->ne[0],
        (uint32_t) (src1->nb[1] / t1), (uint32_t) (src1->nb[2] / t1), (uint32_t) (src1->nb[3] / t1),
        1u, 1u, 1u, 1u,
        0u,                              // col0
        (uint32_t) ids->ne[1], 0u,       // wg_start_1 carries the token count for MMID, wg_start_2 unused
    };
    // matrix slot 0 describes the expert matrices; slots 1 and 2 stay empty
    params.insert(params.end(), {
        b0.elem_offset, bd.elem_offset, (uint32_t) as->ne[1],
        (uint32_t) (as->nb[1] / t0), (uint32_t) (as->nb[2] / t0), (uint32_t) (as->nb[3] / t0),
        0u, bd.elem_offset, 1u, 1u, 1u, 0u, 0u, 0u,
    });
    for (int i = 0; i < 28; i++) {
        params.push_back(0);
    }
    params.insert(params.end(), {
        bi.elem_offset, (uint32_t) (ids->nb[1] / 4), (uint32_t) ids->ne[0], (uint32_t) src1->ne[1],
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
    });

    const uint32_t rows_per_wg = D3D11_WG_SIZE / tpr;
    const uint32_t total_wg    = CEIL_DIV((uint32_t) as->ne[1], rows_per_wg) *
                                 (uint32_t) (ids->ne[0] * ids->ne[1]);
    ggml_d3d11_dispatch(dev, pipeline, params, { b1.va, b0.va, bd.va, 0, bi.va }, total_wg);
}

static void ggml_d3d11_mul_mat(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    ggml_d3d11_mul_mat_group(dev, src1, { { src0, dst, nullptr } });
}

// exp396: dst = src0 * src1 with src0 held in several parts. One mat-vec per part and column: src0 = the rows of one part,
// src1 = column c, dst = the matching slice of dst column c (contiguous: dst is [rows, cols] column-major). The views are
// plain tensors inside one part, so the ordinary one-column kernel runs unchanged (no shader edit, shader cache stays valid).
static void ggml_d3d11_mul_mat_segmented(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    const ggml_backend_d3d11_buffer_context * c = ggml_d3d11_seg_ctx(src0);
    GGML_ASSERT(c != nullptr && src0->nb[1] > 0 && src0->ne[2] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && dst->ne[2] == 1);
    const size_t rb   = src0->nb[1];
    const size_t rpp  = c->part_stride / rb;          // rows per part
    const size_t rows = (size_t) src0->ne[1];
    const char * base = (const char *) d3d11_ptr_base;
    const size_t off0 = ggml_d3d11_tensor_offset(src0);
    const size_t off1 = ggml_d3d11_tensor_offset(src1);
    const size_t offd = ggml_d3d11_tensor_offset(dst);
    const ggml_tensor * saved_out[8];
    std::copy(std::begin(dev.out_nodes), std::end(dev.out_nodes), saved_out);
    for (size_t r0 = 0; r0 < rows; r0 += rpp) {
        const size_t nr = std::min(rpp, rows - r0);
        ggml_tensor s0  = *src0;
        s0.ne[1]        = (int64_t) nr;
        s0.nb[2]        = s0.nb[3] = rb * nr;
        s0.data         = (void *) (base + off0 + r0 * rb);
        s0.view_src     = nullptr;
        s0.view_offs    = 0;
        // exp1032: enough columns for the tiled kernel = one dispatch for all columns of this part (it wrote dst rows r0..r0+nr
        // of every column through the column stride); before, every column re-read the whole part (DiffusionGemma-26B: 70 % of
        // the GPU time). GGML_D3D11_SEG_TILED=0 restores the per-column mat-vecs.
        static const bool seg_tiled = [] { const char * e = getenv("GGML_D3D11_SEG_TILED"); return e == nullptr || atoi(e) != 0; }();
        if (seg_tiled && src1->ne[1] > 1 && dst->nb[1] % sizeof(float) == 0 && ggml_d3d11_use_tiled(dev, &s0, src1, dst)) {
            ggml_tensor d = *dst;
            d.ne[0]       = (int64_t) nr;
            d.nb[2]       = d.nb[3] = dst->nb[1] * (size_t) dst->ne[1];
            d.data        = (void *) (base + offd + r0 * sizeof(float));
            d.view_src    = nullptr;
            d.view_offs   = 0;
            std::fill(std::begin(dev.out_nodes), std::end(dev.out_nodes), nullptr);
            dev.out_nodes[0] = &d;
            ggml_d3d11_mul_mat_tiled(dev, &s0, src1, &d, (uint32_t) (dst->nb[1] / sizeof(float)));
            continue;
        }
        for (int64_t col = 0; col < src1->ne[1]; col++) {
            ggml_tensor s1 = *src1;
            s1.ne[1]       = 1;
            s1.nb[2]       = s1.nb[3] = src1->nb[1];
            s1.data        = (void *) (base + off1 + (size_t) col * src1->nb[1]);
            s1.view_src    = nullptr;
            s1.view_offs   = 0;
            ggml_tensor d  = *dst;
            d.ne[0]        = (int64_t) nr;
            d.ne[1]        = 1;
            d.nb[1]        = d.nb[2] = d.nb[3] = nr * sizeof(float);
            d.data         = (void *) (base + offd + ((size_t) col * dst->ne[0] + r0) * sizeof(float));
            d.view_src     = nullptr;
            d.view_offs    = 0;
            std::fill(std::begin(dev.out_nodes), std::end(dev.out_nodes), nullptr);
            dev.out_nodes[0] = &d;   // the written slot is tagged by tensor identity
            ggml_d3d11_mul_mat_group(dev, &s1, { { &s0, &d, nullptr } });
        }
    }
    std::copy(std::begin(saved_out), std::end(saved_out), dev.out_nodes);
}

// can `add_node` (an ADD consuming `mm`) be folded into the matvec that produces `mm`? returns the addend
static ggml_tensor * ggml_d3d11_fusable_addend(const ggml_tensor * mm, const ggml_tensor * add_node) {
    if (add_node->src[0] != mm && add_node->src[1] != mm) {
        return nullptr;
    }
    ggml_tensor * other = add_node->src[0] == mm ? add_node->src[1] : add_node->src[0];
    if (other == mm || other->type != GGML_TYPE_F32 || other->nb[0] != sizeof(float) || other->ne[0] != mm->ne[0]) {
        return nullptr;
    }
    // ggml_add broadcasts src1 onto src0: when mm is src1, the shapes must match outright
    if (add_node->src[1] == mm && !ggml_are_same_shape(mm, other)) {
        return nullptr;
    }
    for (int d = 1; d < 4; d++) {
        if (other->ne[d] != 1 && other->ne[d] != mm->ne[d]) {
            return nullptr;
        }
    }
    if (add_node->type != GGML_TYPE_F32 || !ggml_is_contiguous(add_node)) {
        return nullptr;
    }
    return other;
}

static bool ggml_d3d11_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if ((a->view_src ? a->view_src : a)->buffer != (b->view_src ? b->view_src : b)->buffer) {
        return false;   // the data pointers of every D3D11 buffer start at the same number
    }
    const char * alo = (const char *) a->data;
    const char * blo = (const char *) b->data;
    return alo < blo + ggml_nbytes(b) && blo < alo + ggml_nbytes(a);
}

// exp1568: a gate and an up product (nodes i, i + 1) whose only reader is the SWIGLU / GEGLU at node i + 2: one dispatch writes the GLU result.
// Only for the split matrix-vector kernel (the caller checks that). GGML_D3D11_FUSE_GLU=0/1; on by default for Moore Threads.
// Returns 0 (not fused), 1 (SWIGLU) or 2 (GEGLU) and then changes mats to { gate, up } with the GLU node as dst.
static int ggml_d3d11_fusable_glu(const ggml_cgraph * cgraph, int i, int j, ggml_tensor * src1, std::vector<d3d11_mat_slot> & mats) {
    if (mats.size() != 2 || j != i + 2 ||
        mats[0].add || mats[1].add || j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_GLU) {
        return 0;
    }
    ggml_tensor *     glu = cgraph->nodes[j];
    const ggml_glu_op op  = ggml_get_glu_op(glu);
    if ((op != GGML_GLU_OP_SWIGLU && op != GGML_GLU_OP_GEGLU) || !glu->src[1] || ggml_nrows(glu) != 1 || glu->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(glu) ||
        !ggml_are_same_shape(mats[0].dst, mats[1].dst) || ggml_d3d11_ranges_overlap(glu, src1) ||
        !ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { i + 2 })) {
        return 0;
    }
    if (glu->src[0] == mats[1].dst && glu->src[1] == mats[0].dst) {
        std::swap(mats[0], mats[1]);
    } else if (glu->src[0] != mats[0].dst || glu->src[1] != mats[1].dst) {
        return 0;
    }
    mats[0].dst = mats[1].dst = glu;
    return op == GGML_GLU_OP_SWIGLU ? 1 : 2;
}

// one view covers the whole buffer of t, see ggml_d3d11_bind_weight
static bool ggml_d3d11_whole_view(const ggml_tensor * t) {
    const auto * c = (const ggml_backend_d3d11_buffer_context *) (t->view_src ? t->view_src : t)->buffer->context;
    return c->parts.empty() && c->size <= D3D11_MAX_BUFFER_BYTES;
}

// encode the MUL_MAT at node i together with up to two following MUL_MATs that share src1, each with its
// optional bias/residual ADD; returns the number of graph nodes consumed
static int ggml_d3d11_encode_mul_mat_group(d3d11_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * first = cgraph->nodes[i];
    ggml_tensor * src1  = first->src[1];
    if (ggml_d3d11_seg_spans(first->src[0])) {
        ggml_d3d11_mul_mat(dev, first->src[0], src1, first);   // exp396: row-chunked, no tiled kernel, no fusion
        return 1;
    }
    if (ggml_d3d11_mul_mat_scalar_needed(first->src[0])) {
        ggml_d3d11_mul_mat(dev, first->src[0], src1, first);
        return 1;
    }
    // long prompts: the tiled kernel alone, no grouping or ADD fusion (the matvec path made pp512 up to 25x slower)
    if (ggml_d3d11_use_tiled(dev, first->src[0], src1, first)) {
        ggml_d3d11_mul_mat_tiled(dev, first->src[0], src1, first);
        return 1;
    }
    std::vector<d3d11_mat_slot> mats;
    int j = i;
    // exp1568: several products in one dispatch, only for the split kernel (one column); all tensors of one buffer share a view, so no copies.
    // GGML_D3D11_MV_GROUP=0/1 (groups of up to 3) and GGML_D3D11_FUSE_GLU=0/1 (gate + up + GLU); on by default for Moore Threads
    static const char * group_on_env = getenv("GGML_D3D11_MV_GROUP");
    const bool group_on = group_on_env ? atoi(group_on_env) != 0 : dev.vendor_id == 0x1ed5;   // exp1678: MTT S80 Qwen3.5-9B Q4_K_M tg64 18.3 -> 20.5 t/s with all joins
    static const char * glu_on_env = getenv("GGML_D3D11_FUSE_GLU");
    const bool glu_on = glu_on_env ? atoi(glu_on_env) != 0 : dev.vendor_id == 0x1ed5;
    const bool   can_group = (group_on || glu_on) && !dev.no_fuse && dev.max_uavs >= 10 && first->ne[1] == 1 && ggml_d3d11_split_kernel(dev, first->src[0], src1) &&
                             ggml_d3d11_whole_view(first->src[0]);
    const size_t max_mats  = can_group ? (group_on ? 3 : 2) : 1;
    while (j < cgraph->n_nodes && mats.size() < max_mats) {
        ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT || node->src[2] || node->src[3] || node->src[1] != src1 || (node->flags & GGML_TENSOR_FLAG_COMPUTE) != (first->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) ||
            node->src[0]->type != first->src[0]->type || node->src[0]->ne[0] != first->src[0]->ne[0] ||
            node->src[0]->ne[2] != first->src[0]->ne[2] || node->src[0]->ne[3] != first->src[0]->ne[3] ||
            node->src[0]->nb[0] != ggml_type_size(node->src[0]->type) || (!mats.empty() && !ggml_d3d11_whole_view(node->src[0]))) {
            break;
        }
        bool independent = true;
        for (const auto & m : mats) {
            independent = independent && node->src[0] != m.dst;
        }
        if (!independent) {
            break;
        }
        d3d11_mat_slot slot = { node->src[0], node, nullptr };
        int consumed = 1;
        if (!dev.no_fuse && ggml_can_fuse(cgraph, j, { GGML_OP_MUL_MAT, GGML_OP_ADD })) {
            ggml_tensor * addend = ggml_d3d11_fusable_addend(node, cgraph->nodes[j + 1]);
            // b += mul_mat(a, b): the fused kernel would overwrite src1 while other workgroups still read it
            bool ok = addend != nullptr && addend != node->src[1] && cgraph->nodes[j + 1]->data != node->src[1]->data;
            for (const auto & m : mats) {
                ok = ok && addend != m.dst && addend != m.src0;
            }
            if (ok) {
                slot.dst = cgraph->nodes[j + 1];
                slot.add = addend;
                consumed = 2;
            }
        }
        mats.push_back(slot);
        j += consumed;
    }
    if (mats.empty()) {
        // first node did not pass the group checks (e.g. non-contiguous dst): plain path
        ggml_d3d11_mul_mat(dev, first->src[0], src1, first);
        return 1;
    }
    if (const int glu = glu_on ? ggml_d3d11_fusable_glu(cgraph, i, j, src1, mats) : 0) {
        ggml_d3d11_mul_mat_group(dev, src1, mats, glu);
        return 3;
    }
    if (!group_on && mats.size() > 1) {   // collected for the GLU only
        mats.resize(1);
        j = i + (mats[0].add ? 2 : 1);
    }
    ggml_d3d11_mul_mat_group(dev, src1, mats);
    return j - i;
}

static const char * ggml_d3d11_float_type_define(ggml_type t, std::vector<std::string> & defines) {
    defines.push_back(t == GGML_TYPE_F16 ? "TYPE_F16" : "TYPE_F32");
    if (t == GGML_TYPE_F16) {
        defines.push_back("USE_16BIT");
    }
    return nullptr;
}

// rms_norm, optionally fused with a following MUL by `wgt` (then `dst` is the MUL node and `norm` the RMS_NORM node)
static void ggml_d3d11_rms_norm(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * norm, ggml_tensor * dst, ggml_tensor * wgt) {
    std::vector<std::string> defines;
    if (wgt) {
        defines.push_back("FUSE_MUL");
    }
    if (norm->op == GGML_OP_L2_NORM) {
        defines.push_back("L2_NORM");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "rms_norm", hlsl_rms_norm, defines);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const d3d11_binding bw = wgt ? ggml_d3d11_bind_tensor(wgt) : d3d11_binding{ 0, 0 };
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset, (uint32_t) (src->nb[0] / 4),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(norm, 0)),
        bw.elem_offset,
        wgt ? (uint32_t) wgt->ne[1] : 1u, wgt ? (uint32_t) wgt->ne[2] : 1u, wgt ? (uint32_t) wgt->ne[3] : 1u,
        wgt ? (uint32_t) (wgt->nb[1] / 4) : 0u, wgt ? (uint32_t) (wgt->nb[2] / 4) : 0u, wgt ? (uint32_t) (wgt->nb[3] / 4) : 0u,
        ggml_d3d11_u32_from_f32(1.0f),   // post_scale
    };
    std::vector<D3D11_GPU_VIRTUAL_ADDRESS> uavs = { bs.va, bd.va };
    if (wgt) {
        uavs.push_back(bw.va);
    }
    ggml_d3d11_dispatch(dev, pipeline, params, uavs, n_rows);
}

// ARGSORT and TOP_K share one kernel; TOP_K keeps the k largest (dst->ne[0]) in no particular order
static void ggml_d3d11_argsort(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (dst->op == GGML_OP_TOP_K || (ggml_sort_order) ggml_get_op_params_i32(dst, 0) == GGML_SORT_ORDER_DESC) {
        defines.push_back("SORT_DESC");
    }
    if (src->ne[0] > 1024) {
        // long rows: bitonic network on the index array, in dst (ARGSORT) or in a scratch buffer from which the
        // first k indices of every row are then copied to dst (TOP_K)
        const bool topk = dst->op == GGML_OP_TOP_K;
        d3d11_pipeline & bp = ggml_d3d11_get_pipeline(dev, "argsort_bitonic", hlsl_argsort_bitonic, defines);
        const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
        const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
        const uint32_t ne0   = (uint32_t) src->ne[0];
        const uint32_t rows  = (uint32_t) ggml_nrows(src);
        uint32_t       np2   = 1;
        while (np2 < ne0) {
            np2 <<= 1;
        }
        D3D11_GPU_VIRTUAL_ADDRESS out_va  = bd.va;
        uint32_t                  out_off = bd.elem_offset;
        if (topk) {
            const size_t need = (size_t) rows * ne0 * 4;
            if (!dev.collecting && need > dev.topk_scratch_size) {
                // commands already recorded may still use the old buffer: run them before it is replaced
                if (dev.dispatches_in_list > 0) {
                    ggml_d3d11_submit_and_wait(dev);
                    ggml_d3d11_begin(dev, true);
                }
                const size_t size = std::max(need, dev.topk_scratch_size * 2);
                dev.topk_scratch  = ggml_d3d11_create_buffer(dev, size, D3D11_HEAP_TYPE_DEFAULT, L"ggml_d3d11 topk scratch");
                GGML_ASSERT(dev.topk_scratch);
                dev.topk_scratch_size = size;
            }
            out_va  = dev.topk_scratch ? dev.topk_scratch->GetGPUVirtualAddress() : 0;
            out_off = 0;
        }
        auto run = [&](uint32_t h, uint32_t flip, uint32_t mode, uint32_t total) {
            const std::vector<uint32_t> prm = { bs.elem_offset, out_off, (uint32_t) (src->nb[1] / 4), ne0,
                                                np2 / 2, h, flip, mode, total };
            ggml_d3d11_dispatch(dev, bp, prm, { bs.va, out_va }, CEIL_DIV(total, (uint32_t) D3D11_WG_SIZE));
        };
        run(1, 0, 0, rows * ne0);
        for (uint32_t k = 2; k <= np2; k <<= 1) {
            for (uint32_t h = k / 2; h >= 1; h >>= 1) {
                run(h, h == k / 2 ? 1u : 0u, 1, rows * (np2 / 2));
            }
        }
        if (topk) {
            // dst[r, i] = scratch[r, i] for i < k: a raw 4-byte copy of a k-wide view of the scratch rows
            const uint32_t k = (uint32_t) dst->ne[0];
            d3d11_pipeline & cp = ggml_d3d11_get_pipeline(dev, "cpy_raw_CH4_4", hlsl_cpy_raw, { "CH4", "TS=4" });
            const uint32_t n_out = (uint32_t) ggml_nelements(dst);
            const std::vector<uint32_t> prm = {
                n_out, 0u, bd.elem_offset,
                1u, ne0, ne0 * (uint32_t) src->ne[1], ne0 * (uint32_t) (src->ne[1] * src->ne[2]),
                (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
                k, (uint32_t) src->ne[1], (uint32_t) src->ne[2],
                k, (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
            };
            ggml_d3d11_dispatch(dev, cp, prm, { out_va, bd.va }, CEIL_DIV(n_out, (uint32_t) D3D11_WG_SIZE));
        }
        return;
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "argsort", hlsl_argsort, defines);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(src);
    std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset, (uint32_t) (src->nb[1] / 4), (uint32_t) src->ne[0], (uint32_t) dst->ne[0], 0, 0,
    };
    // every element is compared with its whole row: ne0^2 work per row, bounded per command list
    const uint64_t row_work = (uint64_t) src->ne[0] * (uint64_t) src->ne[0];
    const uint32_t chunk    = (uint32_t) std::max<uint64_t>(1, D3D11_FLASH_ATTN_WORK / row_work);
    const bool     big      = (uint64_t) n_rows * row_work > D3D11_FLASH_ATTN_WORK;
    for (uint32_t row0 = 0; row0 < n_rows; row0 += chunk) {
        params[5] = row0;
        params[6] = std::min(chunk, n_rows - row0);
        if (big && dev.dispatches_in_list > 0) {
            dev.n_flush_batch++;
            ggml_d3d11_submit_and_wait(dev);
            ggml_d3d11_begin(dev, true);
        }
        ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, params[6]);
    }
}

static void ggml_d3d11_repeat(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const size_t esz = ggml_type_size(dst->type);
    std::vector<std::string> defines;
    if (esz != 4) {
        defines.push_back("ELEM" + std::to_string(esz * 8));
    }
    const std::string name = esz == 4 ? "repeat" : "repeat_e" + std::to_string(esz * 8);
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, name.c_str(), hlsl_repeat, defines);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / esz), (uint32_t) (src->nb[1] / esz), (uint32_t) (src->nb[2] / esz), (uint32_t) (src->nb[3] / esz),
        (uint32_t) (dst->nb[0] / esz), (uint32_t) (dst->nb[1] / esz), (uint32_t) (dst->nb[2] / esz), (uint32_t) (dst->nb[3] / esz),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_im2col(d3d11_device_ctx & dev, ggml_tensor * dst) {
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src    = dst->src[1];
    const int32_t *     op     = (const int32_t *) dst->op_params;
    const bool          is_2D  = op[6] == 1;

    std::vector<std::string> defines;
    if (dst->type == GGML_TYPE_F16) {
        defines = { "DST_F16", "USE_16BIT" };
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "im2col", hlsl_im2col, defines);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[is_2D ? 3 : 2] / 4), (uint32_t) (src->nb[is_2D ? 2 : 1] / 4),
        is_2D ? (uint32_t) (src->nb[1] / 4) : 0u, (uint32_t) (src->nb[0] / 4),
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4], (uint32_t) op[5],
        (uint32_t) (is_2D ? src->ne[2] : src->ne[1]), (uint32_t) (is_2D ? src->ne[1] : 1), (uint32_t) src->ne[0],
        (uint32_t) (is_2D ? kernel->ne[1] : 1), (uint32_t) kernel->ne[0],
        (uint32_t) (is_2D ? dst->ne[2] : 1), (uint32_t) dst->ne[1], ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_im2col_3d(d3d11_device_ctx & dev, ggml_tensor * dst) {
    if (ggml_nelements(dst) == 0) {
        return;   // input with fewer than IC channels: N = ne[3] / IC = 0, nothing to compute
    }
    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src    = dst->src[1];
    const int32_t *     op     = (const int32_t *) dst->op_params;
    const uint32_t      IC     = (uint32_t) op[9];

    std::vector<std::string> defines;
    if (dst->type == GGML_TYPE_F16) {
        defines = { "DST_F16", "USE_16BIT" };
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "im2col_3d", hlsl_im2col_3d, defines);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      N  = (uint32_t) (src->ne[3] / IC);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[3] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[1] / 4),
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4],
        (uint32_t) op[5], (uint32_t) op[6], (uint32_t) op[7], (uint32_t) op[8],
        IC, (uint32_t) src->ne[2], (uint32_t) src->ne[1], (uint32_t) src->ne[0],
        (uint32_t) kernel->ne[2], (uint32_t) kernel->ne[1], (uint32_t) kernel->ne[0],
        (uint32_t) (dst->ne[3] / N), (uint32_t) dst->ne[2], (uint32_t) dst->ne[1], ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_upscale(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const int32_t mode_flags = ggml_get_op_params_i32(dst, 0);
    float sf0 = (float) dst->ne[0] / src->ne[0];
    float sf1 = (float) dst->ne[1] / src->ne[1];
    const float sf2 = (float) dst->ne[2] / src->ne[2];
    const float sf3 = (float) dst->ne[3] / src->ne[3];
    float pixel_offset = 0.5f;
    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        pixel_offset = 0.0f;
        sf0 = dst->ne[0] > 1 && src->ne[0] > 1 ? (float) (dst->ne[0] - 1) / (src->ne[0] - 1) : sf0;
        sf1 = dst->ne[1] > 1 && src->ne[1] > 1 ? (float) (dst->ne[1] - 1) / (src->ne[1] - 1) : sf1;
    }
    std::vector<std::string> defines;
    if ((mode_flags & 0xFF) == GGML_SCALE_MODE_BILINEAR && (mode_flags & GGML_SCALE_FLAG_ANTIALIAS)) {
        defines.push_back("ANTIALIAS");
    } else if ((mode_flags & 0xFF) == GGML_SCALE_MODE_BILINEAR) {
        defines.push_back("BILINEAR");
    }
    if ((mode_flags & 0xFF) == GGML_SCALE_MODE_BICUBIC) {
        defines.push_back("BICUBIC");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "upscale", hlsl_upscale, defines);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / 4), (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], ne,
        ggml_d3d11_u32_from_f32(sf0), ggml_d3d11_u32_from_f32(sf1), ggml_d3d11_u32_from_f32(sf2), ggml_d3d11_u32_from_f32(sf3),
        ggml_d3d11_u32_from_f32(pixel_offset),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_pool_2d(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const int32_t * op = (const int32_t *) dst->op_params;
    std::vector<std::string> defines;
    if (src->type == GGML_TYPE_F16) {
        defines.push_back("SRC_F16");
    }
    if ((ggml_op_pool) op[0] == GGML_OP_POOL_MAX) {
        defines.push_back("POOL_MAX");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "pool_2d", hlsl_pool_2d, defines);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) dst->ne[0], (uint32_t) dst->ne[1],
        (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4], (uint32_t) op[5], (uint32_t) op[6],
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// FILL: the memset kernel with the constant's bit pattern (f16: the half value twice per word)
static void ggml_d3d11_fill(d3d11_device_ctx & dev, ggml_tensor * dst) {
    const float c = ggml_get_op_params_f32(dst, 0);
    uint32_t pattern;
    if (dst->type == GGML_TYPE_F16) {
        const uint32_t h = ggml_fp32_to_fp16(c);
        pattern = h | (h << 16);
    } else {
        pattern = ggml_d3d11_u32_from_f32(c);
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "memset", hlsl_memset,
                                                        { "BYTES_PER_THREAD=" + std::to_string(D3D11_MEMSET_BYTES_PER_THREAD) });
    const size_t   offset = ggml_d3d11_tensor_offset(dst);
    const size_t   base   = offset & ~((size_t) D3D11_BINDING_ALIGNMENT - 1);
    const uint32_t rel    = (uint32_t) (offset - base);
    const uint32_t n      = (uint32_t) ggml_nbytes(dst);
    const uint32_t threads = CEIL_DIV(rel + n, (uint32_t) D3D11_MEMSET_BYTES_PER_THREAD);
    ggml_d3d11_dispatch(dev, pipeline, { rel, n, pattern }, { ggml_d3d11_tensor_va(dst) + base },
                        CEIL_DIV(threads, (uint32_t) D3D11_WG_SIZE));
}

// MEAN reuses the sum_rows kernel, which divides by the row length when MEAN is defined
static void ggml_d3d11_sum_rows(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst, bool mean = false) {
    std::vector<std::string> defines;
    if (mean) {
        defines.push_back("MEAN");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, mean ? "sum_rows_mean" : "sum_rows", hlsl_sum_rows, defines);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(src);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], n_rows,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// SUM: every element of src into one scalar, a single workgroup walking the whole tensor
static void ggml_d3d11_sum(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "sum", hlsl_sum, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) ggml_nrows(src),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, 1);
}

// ARGMAX: index of the largest element of each row, one workgroup per row
static void ggml_d3d11_argmax(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "argmax", hlsl_argmax, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) src->ne[1];
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4),
        (uint32_t) src->ne[0], n_rows,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// ARANGE: no input tensor, dst[i] = start + step * i
static void ggml_d3d11_arange(d3d11_device_ctx & dev, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "arange", hlsl_arange, {});
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const float start = ggml_get_op_params_f32(dst, 0);
    const float step  = ggml_get_op_params_f32(dst, 2);
    const std::vector<uint32_t> params = {
        bd.elem_offset, ne, ggml_d3d11_u32_from_f32(start), ggml_d3d11_u32_from_f32(step),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// ROLL: cyclic shift along all four axes, one workgroup per destination row
static void ggml_d3d11_roll(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "roll", hlsl_roll, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], (uint32_t) dst->ne[3],
        (uint32_t) ggml_get_op_params_i32(dst, 0), (uint32_t) ggml_get_op_params_i32(dst, 1),
        (uint32_t) ggml_get_op_params_i32(dst, 2), (uint32_t) ggml_get_op_params_i32(dst, 3),
        n_rows,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// PAD: src copied into a larger dst at the left pads; outside, zero or a wrapped source element
static void ggml_d3d11_pad(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const bool circular = ggml_get_op_params_i32(dst, 8) != 0;
    std::vector<std::string> defines;
    if (circular) {
        defines.push_back("CIRCULAR");
    }
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, circular ? "pad_circular" : "pad", hlsl_pad, defines);
    // Reduce circular offsets to one period before the shader's unsigned subtraction.
    auto left_pad = [&](int dim) {
        const int32_t pad = ggml_get_op_params_i32(dst, 2 * dim);
        const int64_t size = src->ne[dim];
        return (uint32_t) (circular && size > 0 ? (pad % size + size) % size : pad);
    };
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / 4), (uint32_t) (src->nb[1] / 4),
        (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], ne,
        left_pad(0), left_pad(1), left_pad(2), left_pad(3),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// PAD_REFLECT_1D: mirror the row into both margins, one workgroup per row
static void ggml_d3d11_pad_reflect_1d(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "pad_reflect_1d", hlsl_pad_reflect_1d, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) src->ne[0], (uint32_t) ggml_get_op_params_i32(dst, 0), n_rows,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// TIMESTEP_EMBEDDING: cos/sin ladder per input timestep, one workgroup per timestep
static void ggml_d3d11_timestep_embedding(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, "timestep_embedding", hlsl_timestep_embedding, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      dim        = (uint32_t) ggml_get_op_params_i32(dst, 0);
    const uint32_t      max_period = (uint32_t) ggml_get_op_params_i32(dst, 1);
    const uint32_t      ne00       = (uint32_t) src->ne[0];
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset, (uint32_t) (dst->nb[1] / 4),
        ne00, dim / 2, dim, ggml_d3d11_u32_from_f32(-logf((float) max_period)),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, ne00);
}

// SET / ACC: dst takes a copy of src0, then src1 lands in the view described by op_params.
// Two dispatches, because the copy has to be complete before the scatter overwrites part of it.
static void ggml_d3d11_set_acc(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                               ggml_tensor * dst, bool acc) {
    if (src0->data != dst->data) {
        ggml_d3d11_cpy(dev, src0, dst);
    }
    std::vector<std::string> defines;
    if (acc) {
        defines.push_back("ACC");
    }
    if (dst->type == GGML_TYPE_I32) {
        defines.push_back("RAW");
    }
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, acc ? "set_acc_add" : dst->type == GGML_TYPE_I32 ? "set_raw" : "set_acc", hlsl_set_acc, defines);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(src1);
    // the view strides and offset are byte counts in op_params; the kernel indexes in elements
    const std::vector<uint32_t> params = {
        b1.elem_offset, bd.elem_offset,
        (uint32_t) (src1->nb[1] / 4), (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) (ggml_get_op_params_i32(dst, 0) / 4), (uint32_t) (ggml_get_op_params_i32(dst, 1) / 4),
        (uint32_t) (ggml_get_op_params_i32(dst, 2) / 4), (uint32_t) (ggml_get_op_params_i32(dst, 3) / 4),
        (uint32_t) src1->ne[0], (uint32_t) src1->ne[1], (uint32_t) src1->ne[2],
        n_rows,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b1.va, bd.va }, n_rows);
}

// CUMSUM: inclusive prefix sum along each row
static void ggml_d3d11_cumsum(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "cumsum", hlsl_cumsum, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(src);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], n_rows,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// TRI: keep one triangle of each matrix, zero the rest
static void ggml_d3d11_tri(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "tri", hlsl_tri, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
        (uint32_t) ggml_get_op_params_i32(dst, 0),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// COUNT_EQUAL: number of positions where the two i32 tensors agree, into an i64 scalar
static void ggml_d3d11_count_equal(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                   ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "count_equal", hlsl_count_equal, {});
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset * (uint32_t) ggml_type_size(dst->type),
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        (uint32_t) (src1->nb[1] / 4), (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        (uint32_t) ggml_nrows(src0),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, 1);
}

// LEAKY_RELU: negative inputs scaled by the slope in op_params
static void ggml_d3d11_leaky_relu(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    ggml_d3d11_float_type_define(dst->type, defines);
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "leaky_relu", hlsl_leaky_relu, defines);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (dst->nb[1] / ts),
        (uint32_t) dst->ne[0], n_rows,
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// GROUP_NORM: one workgroup per (channel group, batch)
static void ggml_d3d11_group_norm(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "group_norm", hlsl_group_norm, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t n_channels = (uint32_t) src->ne[2];
    const uint32_t n_groups   = (uint32_t) ggml_get_op_params_i32(dst, 0);
    const uint32_t n_batches  = (uint32_t) src->ne[3];
    float eps;
    memcpy(&eps, (const int32_t *) dst->op_params + 1, sizeof(float));
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        n_channels, n_groups, CEIL_DIV(n_channels, n_groups), n_batches,
        ggml_d3d11_u32_from_f32(eps),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_groups * n_batches);
}

// DIAG: vector to diagonal matrix, one workgroup per destination row
static void ggml_d3d11_diag(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "diag", hlsl_diag, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// POOL_1D: sliding window along the row only
static void ggml_d3d11_pool_1d(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (src->type == GGML_TYPE_F16) {
        defines = { "SRC_F16", "USE_16BIT" };
    }
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, src->type == GGML_TYPE_F16 ? "pool_1d_f16" : "pool_1d",
                                hlsl_pool_1d, defines);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const int32_t * opts   = (const int32_t *) dst->op_params;
    const uint32_t  n_rows = (uint32_t) ggml_nrows(src);
    const size_t    ts     = ggml_type_size(src->type);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (dst->nb[1] / 4),
        (uint32_t) src->ne[0], (uint32_t) dst->ne[0],
        (uint32_t) opts[1], (uint32_t) opts[2], (uint32_t) opts[3],
        (uint32_t) (opts[0] == GGML_OP_POOL_MAX ? 1 : 0),
        n_rows,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

static void ggml_d3d11_dsv4_hc_pre(d3d11_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * x = dst->src[0];
    ggml_tensor * w = dst->src[1];
    const bool gated = ggml_get_op_params_i32(dst, 1) != 0;

    std::vector<std::string> defines;
    if (gated) {
        defines.push_back("GATED");
    }
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, gated ? "dsv4_hc_pre_gated" : "dsv4_hc_pre", hlsl_dsv4_hc_pre, defines);
    const d3d11_binding bx = ggml_d3d11_bind_tensor(x);
    const d3d11_binding bw = ggml_d3d11_bind_tensor(w);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bx.elem_offset, bw.elem_offset, bd.elem_offset,
        (uint32_t) (x->nb[0] / 4), (uint32_t) (x->nb[1] / 4), (uint32_t) (x->nb[2] / 4),
        (uint32_t) (w->nb[0] / 4), (uint32_t) (w->nb[1] / 4), (uint32_t) (w->nb[2] / 4),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4),
        (uint32_t) x->ne[0], (uint32_t) x->ne[1],
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bx.va, bw.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// gate_raw != nullptr: the post weights are gate_out * sigmoid(gate_in * gate_raw) (fused chain), dst->src[2] is not read
static void ggml_d3d11_dsv4_hc_post(d3d11_device_ctx & dev, ggml_tensor * dst, ggml_tensor * gate_raw = nullptr,
                                    float gate_in = 1.0f, float gate_out = 1.0f) {
    ggml_tensor * x = dst->src[0];
    ggml_tensor * r = dst->src[1];
    ggml_tensor * p = gate_raw ? gate_raw : dst->src[2];
    ggml_tensor * c = dst->src[3];

    std::vector<std::string> defines;
    if (c) {
        defines.push_back("HAS_COMB");
    }
    if (gate_raw) {
        defines.push_back("GATE");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(
        dev, gate_raw ? (c ? "dsv4_hc_post_comb_gate" : "dsv4_hc_post_gate") : (c ? "dsv4_hc_post_comb" : "dsv4_hc_post"),
        hlsl_dsv4_hc_post, defines);
    const d3d11_binding bx = ggml_d3d11_bind_tensor(x);
    const d3d11_binding br = ggml_d3d11_bind_tensor(r);
    const d3d11_binding bp = ggml_d3d11_bind_tensor(p);
    // with no comb matrix the slot still has to be bound; the residual stands in and is never read
    const d3d11_binding bc = ggml_d3d11_bind_tensor(c ? c : r);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bx.elem_offset, br.elem_offset, bp.elem_offset, bc.elem_offset, bd.elem_offset,
        (uint32_t) (x->nb[0] / 4), (uint32_t) (x->nb[1] / 4),
        (uint32_t) (r->nb[0] / 4), (uint32_t) (r->nb[1] / 4), (uint32_t) (r->nb[2] / 4),
        (uint32_t) (p->nb[0] / 4), (uint32_t) (p->nb[1] / 4),
        (uint32_t) (c ? c->nb[0] / 4 : 0), (uint32_t) (c ? c->nb[1] / 4 : 0), (uint32_t) (c ? c->nb[2] / 4 : 0),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        (uint32_t) x->ne[0], (uint32_t) r->ne[1],
        ne, ggml_d3d11_u32_from_f32(gate_in), ggml_d3d11_u32_from_f32(gate_out),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bx.va, br.va, bp.va, bc.va, bd.va },
                        CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// exp1385: TOP_K_MASK, one workgroup per dst row (see hlsl/top_k_mask.hlsl)
static void ggml_d3d11_top_k_mask(d3d11_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * mask   = dst->src[0];
    ggml_tensor * top_k  = dst->src[1];
    ggml_tensor * score  = dst->src[2];
    ggml_tensor * blocks = dst->src[3];
    ggml_tensor * extra  = dst->src[4];

    const bool     f16  = dst->type == GGML_TYPE_F16;
    const uint32_t n_kv = (uint32_t) mask->ne[0];
    const uint32_t ts   = (uint32_t) ggml_type_size(dst->type);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);

    std::vector<std::string> defines;
    if (f16) {
        defines.push_back("F16");
        // whole-word fill when every dst row starts on a 4-byte boundary and holds whole words
        if (n_kv % 2 == 0 && bd.elem_offset % 2 == 0 && (dst->nb[1] % 4) == 0 && (dst->nb[2] % 4) == 0 && (dst->nb[3] % 4) == 0) {
            defines.push_back("ALIGNED");
        }
    }
    if (score) {
        defines.push_back("HAS_SCORE");
    }
    if (blocks) {
        defines.push_back("HAS_BLOCKS");
    }
    if (extra) {
        defines.push_back("HAS_EXTRA");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "top_k_mask", hlsl_top_k_mask, defines);

    const d3d11_binding bm  = ggml_d3d11_bind_tensor(mask);
    const d3d11_binding bk  = ggml_d3d11_bind_tensor(top_k);
    const d3d11_binding bs  = score  ? ggml_d3d11_bind_tensor(score)  : bm;
    const d3d11_binding bb  = blocks ? ggml_d3d11_bind_tensor(blocks) : bm;
    const d3d11_binding be  = extra  ? ggml_d3d11_bind_tensor(extra)  : bm;
    auto el = [](const ggml_tensor * t, int d) { return (uint32_t) (t->nb[d] / ggml_type_size(t->type)); };
    const uint32_t n_pick = (uint32_t) (blocks ? blocks->ne[1] : score ? score->ne[0] : mask->ne[0]);
    const std::vector<uint32_t> params = {
        bm.elem_offset, bk.elem_offset, bs.elem_offset, bb.elem_offset, be.elem_offset, bd.elem_offset,
        n_kv, (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) mask->ne[1], (uint32_t) mask->ne[2], (uint32_t) mask->ne[3],
        (uint32_t) top_k->ne[0], n_pick, (uint32_t) (blocks ? blocks->ne[0] : 1), (uint32_t) (extra ? extra->ne[0] : 0),
        el(mask, 1), el(mask, 2), el(mask, 3),
        (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        el(top_k, 0), el(top_k, 1), el(top_k, 2), el(top_k, 3),
        score ? el(score, 0) : 0u, score ? el(score, 1) : 0u, score ? el(score, 2) : 0u, score ? el(score, 3) : 0u,
        blocks ? el(blocks, 0) : 0u, blocks ? el(blocks, 1) : 0u,
        extra ? el(extra, 0) : 0u, extra ? el(extra, 1) : 0u, extra ? el(extra, 2) : 0u, extra ? el(extra, 3) : 0u,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bm.va, bk.va, bs.va, bb.va, be.va, bd.va }, (uint32_t) ggml_nrows(dst));
}

static void ggml_d3d11_dsv4_hc_comb(d3d11_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * m = dst->src[0];
    ggml_tensor * s = dst->src[1];
    ggml_tensor * b = dst->src[2];

    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "dsv4_hc_comb", hlsl_dsv4_hc_comb, {});
    const d3d11_binding bm = ggml_d3d11_bind_tensor(m);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(s);
    const d3d11_binding bb = ggml_d3d11_bind_tensor(b);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t n_tokens = (uint32_t) m->ne[1];
    const std::vector<uint32_t> params = {
        bm.elem_offset, bs.elem_offset, bb.elem_offset, bd.elem_offset,
        (uint32_t) (m->nb[0] / 4), (uint32_t) (m->nb[1] / 4),
        (uint32_t) (s->nb[0] / 4), (uint32_t) (b->nb[0] / 4),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
        (uint32_t) ggml_get_op_params_i32(dst, 1),
        n_tokens,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bm.va, bs.va, bb.va, bd.va },
                        CEIL_DIV(n_tokens, (uint32_t) D3D11_WG_SIZE));
}

// OPT_STEP_SGD / OPT_STEP_ADAMW: dst is a view of src0, so the update lands in src0's own buffer
static void ggml_d3d11_opt_step(d3d11_device_ctx & dev, ggml_tensor * dst, bool adamw) {
    ggml_tensor * w = dst->src[0];
    ggml_tensor * g = dst->src[1];
    ggml_tensor * m = adamw ? dst->src[2] : g;
    ggml_tensor * v = adamw ? dst->src[3] : g;
    ggml_tensor * p = adamw ? dst->src[4] : dst->src[2];

    std::vector<std::string> defines;
    if (adamw) {
        defines.push_back("ADAMW");
    }
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, adamw ? "opt_step_adamw" : "opt_step_sgd", hlsl_opt_step, defines);
    // w (and m, v for AdamW) are written in place and are not node outputs: tag them as written.
    // SGD has no m and v; their slots are null.
    d3d11_binding       bw = ggml_d3d11_bind_tensor(w);
    const d3d11_binding bg = ggml_d3d11_bind_tensor(g);
    d3d11_binding       bm = adamw ? ggml_d3d11_bind_tensor(m) : d3d11_binding{ 0, 0 };
    d3d11_binding       bv = adamw ? ggml_d3d11_bind_tensor(v) : d3d11_binding{ 0, 0 };
    const d3d11_binding bp = ggml_d3d11_bind_tensor(p);
    bw.va |= D3D11_VA_WRITTEN;
    if (adamw) {
        bm.va |= D3D11_VA_WRITTEN;
        bv.va |= D3D11_VA_WRITTEN;
    }
    const uint32_t ne = (uint32_t) ggml_nelements(w);
    const std::vector<uint32_t> params = {
        bw.elem_offset, bg.elem_offset, bm.elem_offset, bv.elem_offset, bp.elem_offset, ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bw.va, bg.va, bm.va, bv.va, bp.va },
                        CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_silu_back(d3d11_device_ctx & dev, ggml_tensor * dy, ggml_tensor * x, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "silu_back", hlsl_silu_back, {});
    const d3d11_binding bg = ggml_d3d11_bind_tensor(dy);
    const d3d11_binding bx = ggml_d3d11_bind_tensor(x);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = { bg.elem_offset, bx.elem_offset, bd.elem_offset, ne };
    ggml_d3d11_dispatch(dev, pipeline, params, { bg.va, bx.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_repeat_back(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "repeat_back", hlsl_repeat_back, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], (uint32_t) dst->ne[3],
        (uint32_t) (src->ne[0] / dst->ne[0]), (uint32_t) (src->ne[1] / dst->ne[1]),
        (uint32_t) (src->ne[2] / dst->ne[2]), (uint32_t) (src->ne[3] / dst->ne[3]),
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_rms_norm_back(d3d11_device_ctx & dev, ggml_tensor * dz, ggml_tensor * x, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "rms_norm_back", hlsl_rms_norm_back, {});
    const d3d11_binding bz = ggml_d3d11_bind_tensor(dz);
    const d3d11_binding bx = ggml_d3d11_bind_tensor(x);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bz.elem_offset, bx.elem_offset, bd.elem_offset,
        (uint32_t) (dz->nb[1] / 4), (uint32_t) (dz->nb[2] / 4), (uint32_t) (dz->nb[3] / 4),
        (uint32_t) (x->nb[1] / 4), (uint32_t) (x->nb[2] / 4), (uint32_t) (x->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bz.va, bx.va, bd.va }, n_rows);
}

static void ggml_d3d11_soft_max_back(d3d11_device_ctx & dev, ggml_tensor * dy, ggml_tensor * y, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "soft_max_back", hlsl_soft_max_back, {});
    const d3d11_binding bg = ggml_d3d11_bind_tensor(dy);
    const d3d11_binding by = ggml_d3d11_bind_tensor(y);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bg.elem_offset, by.elem_offset, bd.elem_offset, (uint32_t) dst->ne[0], n_rows,
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bg.va, by.va, bd.va }, n_rows);
}

// the loss is a single scalar, so the whole reduction runs in one workgroup
static void ggml_d3d11_cross_entropy_loss(d3d11_device_ctx & dev, ggml_tensor * s0, ggml_tensor * s1, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "cross_entropy_loss", hlsl_cross_entropy_loss, {});
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(s0);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(s1);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset, (uint32_t) s0->ne[0], (uint32_t) ggml_nrows(s0),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, 1);
}

static void ggml_d3d11_cross_entropy_loss_back(d3d11_device_ctx & dev, ggml_tensor * dst) {
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, "cross_entropy_loss_back", hlsl_cross_entropy_loss_back, {});
    const d3d11_binding bg = ggml_d3d11_bind_tensor(dst->src[0]);
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(dst->src[1]);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(dst->src[2]);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bg.elem_offset, b0.elem_offset, b1.elem_offset, bd.elem_offset, (uint32_t) dst->ne[0], n_rows,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bg.va, b0.va, b1.va, bd.va }, n_rows);
}

static void ggml_d3d11_get_rows_back(d3d11_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * src = dst->src[0];
    ggml_tensor * ids = dst->src[1];

    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "get_rows_back", hlsl_get_rows_back, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bi = ggml_d3d11_bind_tensor(ids);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) dst->ne[0], n_rows, (uint32_t) ggml_nelements(ids),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (dst->nb[1] / 4),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bi.va, bd.va }, n_rows);
}

static void ggml_d3d11_im2col_back(d3d11_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * src0 = dst->src[0];   // gradients of the im2col output
    ggml_tensor * src1 = dst->src[1];   // the convolution kernel, only its shape is used

    const int32_t s0 = ggml_get_op_params_i32(dst, 0);
    const int32_t s1 = ggml_get_op_params_i32(dst, 1);
    const int32_t p0 = ggml_get_op_params_i32(dst, 2);
    const int32_t p1 = ggml_get_op_params_i32(dst, 3);
    const int32_t d0 = ggml_get_op_params_i32(dst, 4);
    const int32_t d1 = ggml_get_op_params_i32(dst, 5);
    const bool is_2D = ggml_get_op_params_i32(dst, 6) == 1;

    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "im2col_back", hlsl_im2col_back, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    // in the 1D case the CPU pins ioh to 0 and ignores s1/p1/d1, so neutral values give the same result
    const std::vector<uint32_t> params = {
        (uint32_t) (is_2D ? dst->ne[3] : dst->ne[2]),
        (uint32_t) (is_2D ? dst->ne[2] : dst->ne[1]),
        (uint32_t) (is_2D ? dst->ne[1] : 1),
        (uint32_t) dst->ne[0],
        (uint32_t) (is_2D ? src1->ne[1] : 1),
        (uint32_t) src1->ne[0],
        (uint32_t) (is_2D ? src0->ne[2] : 1),
        (uint32_t) src0->ne[1],
        (uint32_t) s0, (uint32_t) (is_2D ? s1 : 1),
        (uint32_t) p0, (uint32_t) (is_2D ? p1 : 0),
        (uint32_t) d0, (uint32_t) (is_2D ? d1 : 1),
        bs.elem_offset, bd.elem_offset, ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_lightning_indexer(d3d11_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * q = dst->src[0];
    ggml_tensor * k = dst->src[1];
    ggml_tensor * w = dst->src[2];
    ggml_tensor * m = dst->src[3];

    std::vector<std::string> defines = { "USE_16BIT" };
    std::string name = "lightning_indexer";
    if (k->type != GGML_TYPE_F32) {
        std::string t = ggml_type_name(k->type);
        for (auto & ch : t) {
            ch = (char) toupper((unsigned char) ch);
        }
        defines.push_back("K_" + t);
        name += "_" + t;
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, name.c_str(), hlsl_lightning_indexer, defines);
    const d3d11_binding bq = ggml_d3d11_bind_tensor(q);
    const d3d11_binding bk = ggml_d3d11_bind_tensor(k);
    const d3d11_binding bw = ggml_d3d11_bind_tensor(w);
    const d3d11_binding bm = ggml_d3d11_bind_tensor(m);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t   kts = ggml_type_size(k->type);
    const uint32_t ne  = (uint32_t) ggml_nelements(dst);
    std::vector<uint32_t> params = {
        bq.elem_offset, bk.elem_offset, bw.elem_offset, bm.elem_offset, bd.elem_offset,
        (uint32_t) (q->nb[1] / 4), (uint32_t) (q->nb[2] / 4), (uint32_t) (q->nb[3] / 4),
        (uint32_t) (k->nb[2] / kts), (uint32_t) (k->nb[3] / kts),
        (uint32_t) (w->nb[1] / 4), (uint32_t) (w->nb[3] / 4),
        (uint32_t) (m->nb[1] / 2), (uint32_t) (m->nb[3] / 2),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) q->ne[0], (uint32_t) q->ne[1], (uint32_t) q->ne[2], (uint32_t) k->ne[2],
        (uint32_t) m->ne[3],
        ne, 0,
    };
    // each element is n_head dot products of n_embd (x8 for the on-the-fly dequant): bounded per command list
    const uint64_t el_work = (uint64_t) q->ne[1] * (uint64_t) q->ne[0] * (k->type == GGML_TYPE_F32 ? 1 : 8);
    const uint32_t chunk   = (uint32_t) std::min<uint64_t>(ne, std::max<uint64_t>(D3D11_WG_SIZE, D3D11_FLASH_ATTN_WORK / el_work));
    const bool     big     = (uint64_t) ne * el_work > D3D11_FLASH_ATTN_WORK;
    for (uint32_t i0 = 0; i0 < ne; i0 += chunk) {
        params.back() = i0;
        if (big && dev.dispatches_in_list > 0) {
            dev.n_flush_batch++;
            ggml_d3d11_submit_and_wait(dev);
            ggml_d3d11_begin(dev, true);
        }
        ggml_d3d11_dispatch(dev, pipeline, params, { bq.va, bk.va, bw.va, bm.va, bd.va },
                            CEIL_DIV(std::min(chunk, ne - i0), (uint32_t) D3D11_WG_SIZE));
    }
}

// RWKV_WKV6 / GATED_LINEAR_ATTN / RWKV_WKV7 all carry a per-sequence state through the tokens and
// lay dst out as C*T outputs followed by that state, so they share these shape helpers.
struct d3d11_wkv_shape {
    uint32_t cc;       // C
    uint32_t hs;       // head size
    uint32_t tps;      // tokens per sequence
    uint32_t s_off;    // C * T
    uint32_t n_jobs;   // n_seqs * C
};

static d3d11_wkv_shape ggml_d3d11_wkv_shape(const ggml_tensor * dst, const ggml_tensor * state) {
    const uint32_t T      = (uint32_t) dst->src[1]->ne[2];
    const uint32_t cc     = (uint32_t) dst->ne[0];
    const uint32_t heads  = (uint32_t) dst->src[1]->ne[1];
    const uint32_t n_seqs = (uint32_t) state->ne[1];
    return { cc, cc / heads, T / n_seqs, cc * T, n_seqs * cc };
}

static void ggml_d3d11_rwkv_wkv6(d3d11_device_ctx & dev, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "rwkv_wkv6", hlsl_rwkv_wkv6, {});
    const d3d11_binding bk = ggml_d3d11_bind_tensor(dst->src[0]);
    const d3d11_binding bv = ggml_d3d11_bind_tensor(dst->src[1]);
    const d3d11_binding br = ggml_d3d11_bind_tensor(dst->src[2]);
    const d3d11_binding bf = ggml_d3d11_bind_tensor(dst->src[3]);
    const d3d11_binding bt = ggml_d3d11_bind_tensor(dst->src[4]);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(dst->src[5]);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const d3d11_wkv_shape sh = ggml_d3d11_wkv_shape(dst, dst->src[5]);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bv.elem_offset, br.elem_offset, bf.elem_offset, bt.elem_offset,
        bs.elem_offset, bd.elem_offset,
        sh.cc, sh.hs, sh.tps, sh.s_off, sh.n_jobs,
    };
    ggml_d3d11_dispatch(dev, pipeline, params,
                        { bk.va, bv.va, br.va, bf.va, bt.va, bs.va, bd.va },
                        CEIL_DIV(sh.n_jobs, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_gated_linear_attn(d3d11_device_ctx & dev, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "gated_linear_attn", hlsl_gated_linear_attn, {});
    const d3d11_binding bk = ggml_d3d11_bind_tensor(dst->src[0]);
    const d3d11_binding bv = ggml_d3d11_bind_tensor(dst->src[1]);
    const d3d11_binding bq = ggml_d3d11_bind_tensor(dst->src[2]);
    const d3d11_binding bg = ggml_d3d11_bind_tensor(dst->src[3]);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(dst->src[4]);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const d3d11_wkv_shape sh = ggml_d3d11_wkv_shape(dst, dst->src[4]);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bv.elem_offset, bq.elem_offset, bg.elem_offset, bs.elem_offset, bd.elem_offset,
        sh.cc, sh.hs, sh.tps, sh.s_off,
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
        sh.n_jobs,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bk.va, bv.va, bq.va, bg.va, bs.va, bd.va },
                        CEIL_DIV(sh.n_jobs, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_rwkv_wkv7(d3d11_device_ctx & dev, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "rwkv_wkv7", hlsl_rwkv_wkv7, {});
    const d3d11_binding br = ggml_d3d11_bind_tensor(dst->src[0]);
    const d3d11_binding bw = ggml_d3d11_bind_tensor(dst->src[1]);
    const d3d11_binding bk = ggml_d3d11_bind_tensor(dst->src[2]);
    const d3d11_binding bv = ggml_d3d11_bind_tensor(dst->src[3]);
    const d3d11_binding ba = ggml_d3d11_bind_tensor(dst->src[4]);
    const d3d11_binding bb = ggml_d3d11_bind_tensor(dst->src[5]);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(dst->src[6]);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const d3d11_wkv_shape sh = ggml_d3d11_wkv_shape(dst, dst->src[6]);
    const std::vector<uint32_t> params = {
        br.elem_offset, bw.elem_offset, bk.elem_offset, bv.elem_offset, ba.elem_offset,
        bb.elem_offset, bs.elem_offset, bd.elem_offset,
        sh.cc, sh.hs, sh.tps, sh.s_off, sh.n_jobs,
    };
    ggml_d3d11_dispatch(dev, pipeline, params,
                        { br.va, bw.va, bk.va, bv.va, ba.va, bb.va, bs.va, bd.va },
                        CEIL_DIV(sh.n_jobs, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_conv_2d(d3d11_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines = { "KNL_F16", "USE_16BIT" };
    }
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, knl->type == GGML_TYPE_F16 ? "conv_2d_f16" : "conv_2d", hlsl_conv_2d, defines);
    const d3d11_binding bk = ggml_d3d11_bind_tensor(knl);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const int32_t * op = (const int32_t *) dst->op_params;
    const uint32_t  ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1], (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) src->ne[2],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4], (uint32_t) op[5],
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bk.va, bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_conv_3d(d3d11_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines = { "KNL_F16", "USE_16BIT" };
    }
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, knl->type == GGML_TYPE_F16 ? "conv_3d_f16" : "conv_3d", hlsl_conv_3d, defines);
    const d3d11_binding bk = ggml_d3d11_bind_tensor(knl);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const int32_t * op = (const int32_t *) dst->op_params;
    const uint32_t  ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1], (uint32_t) knl->ne[2],
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) op[9], (uint32_t) op[11],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) op[0], (uint32_t) op[1], (uint32_t) op[2], (uint32_t) op[3], (uint32_t) op[4],
        (uint32_t) op[5], (uint32_t) op[6], (uint32_t) op[7], (uint32_t) op[8],
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bk.va, bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_conv_transpose_2d(d3d11_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src,
                                         ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines = { "KNL_F16", "USE_16BIT" };
    }
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, knl->type == GGML_TYPE_F16 ? "conv_transpose_2d_f16" : "conv_transpose_2d",
                                hlsl_conv_transpose_2d, defines);
    const d3d11_binding bk = ggml_d3d11_bind_tensor(knl);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t   ts = ggml_type_size(knl->type);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (knl->nb[1] / ts), (uint32_t) (knl->nb[2] / ts), (uint32_t) (knl->nb[3] / ts),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1], (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) knl->ne[3],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) ggml_get_op_params_i32(dst, 0),
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bk.va, bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_col2im_1d(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    const bool f16  = src->type == GGML_TYPE_F16;
    const bool bf16 = src->type == GGML_TYPE_BF16;
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, bf16 ? "col2im_1d_bf16" : f16 ? "col2im_1d_f16" : "col2im_1d", hlsl_col2im_1d,
                                                        bf16 ? std::vector<std::string>{ "COL_BF16" } : f16 ? std::vector<std::string>{ "COL_F16" } : std::vector<std::string>{});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t k_oc = (uint32_t) src->ne[0];
    const uint32_t oc   = (uint32_t) ggml_get_op_params_i32(dst, 1);
    const uint32_t ne   = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        k_oc, (uint32_t) src->ne[1], k_oc / oc, (uint32_t) dst->ne[0],
        (uint32_t) ggml_get_op_params_i32(dst, 0), (uint32_t) ggml_get_op_params_i32(dst, 2),
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_conv_transpose_1d(d3d11_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src,
                                         ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "conv_transpose_1d", hlsl_conv_transpose_1d, {});
    const d3d11_binding bk = ggml_d3d11_bind_tensor(knl);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (knl->nb[1] / 4), (uint32_t) (knl->nb[2] / 4),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (dst->nb[1] / 4),
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[2], (uint32_t) src->ne[0],
        (uint32_t) dst->ne[0], (uint32_t) ggml_get_op_params_i32(dst, 0),
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bk.va, bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_conv_2d_dw(d3d11_device_ctx & dev, ggml_tensor * knl, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (knl->type == GGML_TYPE_F16) {
        defines = { "KNL_F16", "USE_16BIT" };
    }
    // channels-last input (the test and ggml_conv_2d_dw_direct permute it): see the CWHN branch in the shader
    const bool cwhn = !ggml_is_contiguous(src);
    if (cwhn) {
        defines.push_back("CWHN");
    }
    const bool f16 = knl->type == GGML_TYPE_F16;
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, cwhn ? (f16 ? "conv_2d_dw_f16_cwhn" : "conv_2d_dw_cwhn") : (f16 ? "conv_2d_dw_f16" : "conv_2d_dw"),
                                hlsl_conv_2d_dw, defines);
    const d3d11_binding bk = ggml_d3d11_bind_tensor(knl);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const int32_t * opts   = (const int32_t *) dst->op_params;
    const uint32_t  ne     = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bk.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) src->ne[0], (uint32_t) src->ne[1],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1],
        (uint32_t) knl->ne[0], (uint32_t) knl->ne[1],
        (uint32_t) src->ne[2],
        (uint32_t) opts[0], (uint32_t) opts[1], (uint32_t) opts[2],
        (uint32_t) opts[3], (uint32_t) opts[4], (uint32_t) opts[5],
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bk.va, bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// WIN_PART / WIN_UNPART: index remap between an image and its window tiling
static void ggml_d3d11_win_part(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst, bool unpart) {
    std::vector<std::string> defines;
    if (unpart) {
        defines.push_back("UNPART");
    }
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, unpart ? "win_unpart" : "win_part", hlsl_win_part, defines);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    uint32_t w, windows_across;
    if (unpart) {
        w = (uint32_t) ggml_get_op_params_i32(dst, 0);
        // npx: how many windows span a padded row, which is the stride between window rows in src
        const uint32_t pad = (w - (uint32_t) dst->ne[1] % w) % w;
        windows_across = (pad + (uint32_t) dst->ne[1]) / w;
    } else {
        windows_across = (uint32_t) ggml_get_op_params_i32(dst, 0);
        w              = (uint32_t) ggml_get_op_params_i32(dst, 2);
    }
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        ne, windows_across, w,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// GET_REL_POS: f16 relative position lookup
static void ggml_d3d11_get_rel_pos(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, "get_rel_pos", hlsl_get_rel_pos, { "USE_16BIT" });
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset,
        (uint32_t) src->ne[0], (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// ADD_REL_POS: both biases added in one gather, so no copy pass is needed
static void ggml_d3d11_add_rel_pos(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                   ggml_tensor * src2, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "add_rel_pos", hlsl_add_rel_pos, {});
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding b2 = ggml_d3d11_bind_tensor(src2);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, b2.elem_offset, bd.elem_offset,
        (uint32_t) src1->ne[0], ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, b2.va, bd.va },
                        CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// SOLVE_TRI: forward substitution, one right-hand-side column per thread
static void ggml_d3d11_solve_tri(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                 ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "solve_tri", hlsl_solve_tri, {});
    const d3d11_binding ba = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding bb = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t n      = (uint32_t) src0->ne[0];
    const uint32_t k      = (uint32_t) src1->ne[0];
    const uint32_t n_jobs = (uint32_t) (src0->ne[2] * src0->ne[3]) * k;
    const std::vector<uint32_t> params = {
        ba.elem_offset, bb.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        n, k, (uint32_t) src0->ne[2], n_jobs,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { ba.va, bb.va, bd.va },
                        CEIL_DIV(n_jobs, (uint32_t) D3D11_WG_SIZE));
}

// OUT_PROD: contraction over src0's second dimension, one destination element per thread
static void ggml_d3d11_out_prod(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1,
                                ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "out_prod", hlsl_out_prod, {});
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        (uint32_t) (src1->nb[0] / 4), (uint32_t) (src1->nb[1] / 4),
        (uint32_t) (src1->nb[2] / 4), (uint32_t) (src1->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) src0->ne[1],
        (uint32_t) (dst->ne[2] / src0->ne[2]), (uint32_t) (dst->ne[3] / src0->ne[3]),
        ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va },
                        CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// SSM_SCAN: one thread per (sequence, head, dim); the token loop stays inside the thread
static void ggml_d3d11_ssm_scan(d3d11_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * s0  = dst->src[0];
    ggml_tensor * x   = dst->src[1];
    ggml_tensor * dt  = dst->src[2];
    ggml_tensor * A   = dst->src[3];
    ggml_tensor * B   = dst->src[4];
    ggml_tensor * C   = dst->src[5];
    ggml_tensor * ids = dst->src[6];

    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "ssm_scan", hlsl_ssm_scan, {});
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(s0);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(x);
    const d3d11_binding b2 = ggml_d3d11_bind_tensor(dt);
    const d3d11_binding b3 = ggml_d3d11_bind_tensor(A);
    const d3d11_binding b4 = ggml_d3d11_bind_tensor(B);
    const d3d11_binding b5 = ggml_d3d11_bind_tensor(C);
    const d3d11_binding b6 = ggml_d3d11_bind_tensor(ids);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);

    const uint32_t nc = (uint32_t) s0->ne[0];
    const uint32_t nr = (uint32_t) s0->ne[1];
    const uint32_t nh = (uint32_t) x->ne[1];
    const uint32_t ng = (uint32_t) B->ne[1];
    const uint32_t nt = (uint32_t) x->ne[2];
    const uint32_t ns = (uint32_t) x->ne[3];
    const uint32_t n_jobs = ns * nh * nr;

    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, b2.elem_offset, b3.elem_offset,
        b4.elem_offset, b5.elem_offset, b6.elem_offset, bd.elem_offset,
        (uint32_t) (s0->nb[3] / 4),
        (uint32_t) (x->nb[2] / 4), (uint32_t) (x->nb[3] / 4),
        (uint32_t) (dt->nb[1] / 4), (uint32_t) (dt->nb[2] / 4),
        (uint32_t) (B->nb[2] / 4), (uint32_t) (B->nb[3] / 4),
        (uint32_t) (C->nb[2] / 4), (uint32_t) (C->nb[3] / 4),
        nc, nr, nh, ng, nt, ns,
        (uint32_t) ggml_get_op_params_i32(dst, 0),
        (uint32_t) ggml_nelements(x),          // s_off, in elements
        (uint32_t) (A->ne[0] == 1 ? 1 : 0),    // Mamba-2 has a scalar decay per head
        n_jobs,
    };
    ggml_d3d11_dispatch(dev, pipeline, params,
                        { b0.va, b1.va, b2.va, b3.va, b4.va, b5.va, b6.va, bd.va },
                        CEIL_DIV(n_jobs, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_add_id(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * ids,
                              ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "add_id", hlsl_add_id, {});
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bi = ggml_d3d11_bind_tensor(ids);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src1->nb[1] / 4),
        (uint32_t) (ids->nb[1] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, bi.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_norm(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "norm", hlsl_norm, {});
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t n_rows  = (uint32_t) ggml_nrows(dst);
    const std::vector<uint32_t> params = {
        bs.elem_offset, bd.elem_offset, (uint32_t) (src->nb[0] / 4),
        (uint32_t) (src->nb[1] / 4), (uint32_t) (src->nb[2] / 4), (uint32_t) (src->nb[3] / 4),
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2], n_rows,
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, n_rows);
}

// RMS_NORM at node i followed by a MUL with a broadcastable f32 weight: one dispatch; returns nodes consumed
static int ggml_d3d11_encode_rms_norm(d3d11_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * norm = cgraph->nodes[i];
    if (!dev.no_fuse && ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
        ggml_tensor * mul = cgraph->nodes[i + 1];
        ggml_tensor * w   = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        bool ok = w != norm && w->type == GGML_TYPE_F32 && w->nb[0] == sizeof(float) && w->ne[0] == norm->ne[0] &&
                  mul->type == GGML_TYPE_F32 && (mul->src[0] == norm || ggml_are_same_shape(norm, w));
        for (int d = 1; d < 4; d++) {
            ok = ok && (w->ne[d] == 1 || w->ne[d] == norm->ne[d]);
        }
        if (ok) {
            ggml_d3d11_rms_norm(dev, norm->src[0], norm, mul, w);
            return 2;
        }
    }
    ggml_d3d11_rms_norm(dev, norm->src[0], norm, norm, nullptr);
    return 1;
}

static void ggml_d3d11_soft_max(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * src2, ggml_tensor * dst) {
    std::vector<std::string> defines;
    if (src1) {
        defines.push_back("HAS_MASK");
        defines.push_back(src1->type == GGML_TYPE_F16 ? "MASK_F16" : "MASK_F32");
    }
    if (src2) {
        defines.push_back("HAS_SINK");
    }
    static const bool cache_array = [] { const char * e = getenv("GGML_D3D11_SOFTMAX_ARRAY"); return e && atoi(e) != 0; }();   // old form, for comparison
    if (cache_array) {
        defines.push_back("CACHE_ARRAY");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "soft_max", hlsl_soft_max, defines);

    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1 = src1 ? ggml_d3d11_bind_tensor(src1) : d3d11_binding{ 0, 0 };
    const d3d11_binding b2 = src2 ? ggml_d3d11_bind_tensor(src2) : d3d11_binding{ 0, 0 };
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        t1 = src1 ? ggml_type_size(src1->type) : 4;

    const float max_bias    = ggml_get_op_params_f32(dst, 1);
    const float n_head_log2 = (float) (1u << (uint32_t) floor(log2((double) src0->ne[2])));
    const float m0          = powf(2.0f, -(max_bias) / n_head_log2);
    const float m1          = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    const uint32_t n_rows   = (uint32_t) ggml_nrows(dst);

    std::vector<uint32_t> params = {
        b0.elem_offset, src1 ? b1.elem_offset : 0u, src2 ? b2.elem_offset : 0u, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src0->nb[3] / 4),
        src1 ? (uint32_t) (src1->nb[1] / t1) : 0u, src1 ? (uint32_t) (src1->nb[2] / t1) : 0u, src1 ? (uint32_t) (src1->nb[3] / t1) : 0u,
        (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4), (uint32_t) (dst->nb[3] / 4),
        (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        src1 ? (uint32_t) src1->ne[2] : 1u, src1 ? (uint32_t) src1->ne[3] : 1u,
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 0)),
        ggml_d3d11_u32_from_f32(max_bias), ggml_d3d11_u32_from_f32(n_head_log2),
        ggml_d3d11_u32_from_f32(m0), ggml_d3d11_u32_from_f32(m1),
        n_rows,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, b2.va, bd.va }, n_rows);
}

static void ggml_d3d11_concat(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    // element sizes other than 4 bytes use an ELEMn variant: strides and offsets in units of the element size
    const uint32_t esz  = (uint32_t) ggml_type_size(dst->type);
    const int64_t  blck = ggml_blck_size(dst->type);   // > 1: quantised, one element is one block of esz bytes
    std::vector<std::string> defs;
    if (blck > 1) {
        defs.push_back("ELEMBLK=" + std::to_string(esz));
    } else if (esz != 4) {
        defs.push_back("ELEM" + std::to_string(esz * 8));
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, esz == 4 && blck == 1 ? "concat" : ((blck > 1 ? "concat_b" : "concat_e") + std::to_string(blck > 1 ? esz : esz * 8)).c_str(),
                                                        hlsl_concat, defs);

    const d3d11_binding b0  = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1  = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bd  = ggml_d3d11_bind_tensor(dst);
    const int32_t       dim = ggml_get_op_params_i32(dst, 0);
    const uint32_t      ne  = (uint32_t) (ggml_nelements(dst) / blck);

    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,   // already in elements of the tensor type
        (uint32_t) (src0->nb[0] / esz), (uint32_t) (src0->nb[1] / esz), (uint32_t) (src0->nb[2] / esz), (uint32_t) (src0->nb[3] / esz),
        (uint32_t) (src1->nb[0] / esz), (uint32_t) (src1->nb[1] / esz), (uint32_t) (src1->nb[2] / esz), (uint32_t) (src1->nb[3] / esz),
        (uint32_t) (dst->nb[0] / esz), (uint32_t) (dst->nb[1] / esz), (uint32_t) (dst->nb[2] / esz), (uint32_t) (dst->nb[3] / esz),
        ne, (uint32_t) (dst->ne[0] / blck), (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) dim, (uint32_t) (src0->ne[dim] / (dim == 0 ? blck : 1)),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_ssm_conv(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "ssm_conv", hlsl_ssm_conv, {});

    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);

    const std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, bd.elem_offset,
        (uint32_t) (src0->nb[1] / 4), (uint32_t) (src0->nb[2] / 4), (uint32_t) (src1->nb[1] / 4),
        (uint32_t) (dst->nb[0] / 4), (uint32_t) (dst->nb[1] / 4), (uint32_t) (dst->nb[2] / 4),
        (uint32_t) src1->ne[0], (uint32_t) src0->ne[1], (uint32_t) dst->ne[1], ne,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}


// flash attention K/V types that are read as 32-element blocks (the name part of the K_/V_ define)
static const char * ggml_d3d11_fa_block_name(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0:   return "Q8_0";
        case GGML_TYPE_Q4_0:   return "Q4_0";
        case GGML_TYPE_Q4_1:   return "Q4_1";
        case GGML_TYPE_Q5_0:   return "Q5_0";
        case GGML_TYPE_Q5_1:   return "Q5_1";
        case GGML_TYPE_IQ4_NL: return "IQ4_NL";
        default:               return nullptr;
    }
}

static std::string ggml_d3d11_fa_kv_define(const char * prefix, ggml_type t) {
    if (const char * n = ggml_d3d11_fa_block_name(t)) {
        return std::string(prefix) + n;
    }
    return std::string(prefix) + (t == GGML_TYPE_F16 ? "F16" : t == GGML_TYPE_BF16 ? "BF16" : "F32");
}

static void ggml_d3d11_flash_attn_ext(d3d11_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * q     = dst->src[0];
    ggml_tensor * k     = dst->src[1];
    ggml_tensor * v     = dst->src[2];
    ggml_tensor * mask  = dst->src[3];
    ggml_tensor * sinks = dst->src[4];
    ggml_tensor * rows  = dst->src[5];   // ggml_flash_attn_ext_rows: K/V row list per q slice

    float       scale         = ggml_get_op_params_f32(dst, 0);
    const float max_bias      = ggml_get_op_params_f32(dst, 1);
    const float logit_softcap = ggml_get_op_params_f32(dst, 2);
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    std::vector<std::string> defines = {
        "DK=" + std::to_string(k->ne[0]), "DV=" + std::to_string(v->ne[0]),
        ggml_d3d11_fa_kv_define("K_", k->type), ggml_d3d11_fa_kv_define("V_", v->type),
    };
    if (mask) {
        defines.push_back("HAS_MASK");
    }
    if (sinks) {
        defines.push_back("HAS_SINKS");
    }
    if (logit_softcap != 0.0f) {
        defines.push_back("SOFTCAP");
    }
    if (rows) {
        defines.push_back("KV_ROWS");
    }
    const d3d11_binding bq = ggml_d3d11_bind_tensor(q);
    const d3d11_binding bk = ggml_d3d11_bind_tensor(k);
    const d3d11_binding bv = ggml_d3d11_bind_tensor(v);
    const d3d11_binding bm = mask ? ggml_d3d11_bind_tensor(mask) : d3d11_binding{ 0, 0 };
    const d3d11_binding bs = sinks ? ggml_d3d11_bind_tensor(sinks) : d3d11_binding{ 0, 0 };
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const d3d11_binding br = rows ? ggml_d3d11_bind_tensor(rows) : d3d11_binding{ 0, 0 };
    const size_t        tk = ggml_type_size(k->type);
    const size_t        tv = ggml_type_size(v->type);

    // f16 rows start on 4-byte boundaries when the element offset and every stride are even
    auto f16_aligned = [](const d3d11_binding & b, const ggml_tensor * t) {
        return b.elem_offset % 2 == 0 && (t->nb[1] / 2) % 2 == 0 && (t->nb[2] / 2) % 2 == 0 && (t->nb[3] / 2) % 2 == 0;
    };
    if (k->type == GGML_TYPE_F16 && f16_aligned(bk, k)) {
        defines.push_back("K_ALIGNED");
    }
    if (v->type == GGML_TYPE_F16 && f16_aligned(bv, v)) {
        defines.push_back("V_ALIGNED");
    }
    // one query row (decode): a workgroup per (row, KV block) instead of a thread, as in the D3D12 backend; the
    // thread-per-block kernel left most of the GPU idle during generation
    // exp547: prompt rows take the same kernel on Moore Threads (D3D12 exp509/510: the thread-per-block kernel spills at head size 256/512).
    // GGML_D3D11_FA_PROMPT_DECODE=0/1 overrides the vendor default (1 on every vendor).
    static const char * fa_env = getenv("GGML_D3D11_FA_PROMPT_DECODE");
    const bool     prompt_decode = fa_env ? atoi(fa_env) != 0 : true;   // exp567: on for every vendor
    const bool     decode = (q->ne[1] == 1 || prompt_decode) && !dev.no_fuse;
    // GQ query heads that share one KV head (and one mask row) go into one workgroup (D3D12 exp539); GGML_D3D11_FA_GQ=N overrides, 1 = off
    uint32_t gq = 1;
    if (decode && q->ne[1] > 1 && max_bias == 0.0f && (!mask || mask->ne[2] == 1) &&
        k->ne[2] == v->ne[2] && q->ne[3] == k->ne[3] && q->ne[3] == v->ne[3]) {
        static const char * gq_env = getenv("GGML_D3D11_FA_GQ");
        gq = gq_env ? (uint32_t) atoi(gq_env) : 4u;
        const uint32_t rk2_h = (uint32_t) (q->ne[2] / k->ne[2]);
        while (gq > 1 && (rk2_h % gq != 0 || (uint32_t) q->ne[2] % gq != 0)) {
            gq /= 2;
        }
        gq = std::max<uint32_t>(gq, 1u);
    }
    const uint32_t blk    = decode ? D3D11_WG_SIZE : D3D11_FLASH_ATTN_BLK;
    if (decode) {
        defines.push_back("DECODE");
        if (gq > 1) {
            defines.push_back("GQ=" + std::to_string(gq));
        }
    } else {
        // thread-per-block pass 1 keeps q and acc per thread: 256 threads exceed FXC's register budget (X4714)
        defines.push_back("WG_SIZE=" + std::to_string(D3D11_FLASH_ATTN_WG));
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "flash_attn", hlsl_flash_attn, defines);

    const uint32_t n_head      = (uint32_t) q->ne[2];
    const float    n_head_log2 = (float) (1u << (uint32_t) floor(log2((double) n_head)));
    const float    m0          = powf(2.0f, -(max_bias) / n_head_log2);
    const float    m1          = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const uint32_t n_kv_cols = (uint32_t) (rows ? rows->ne[0] : k->ne[1]);   // KV_ROWS: mask columns

    std::vector<uint32_t> params = {
        bq.elem_offset, bk.elem_offset, bv.elem_offset, mask ? bm.elem_offset : 0u, sinks ? bs.elem_offset : 0u, bd.elem_offset,
        (uint32_t) (q->nb[1] / 4), (uint32_t) (q->nb[2] / 4), (uint32_t) (q->nb[3] / 4),
        (uint32_t) (k->nb[1] / tk), (uint32_t) (k->nb[2] / tk), (uint32_t) (k->nb[3] / tk),
        (uint32_t) (v->nb[1] / tv), (uint32_t) (v->nb[2] / tv), (uint32_t) (v->nb[3] / tv),
        mask ? (uint32_t) (mask->nb[1] / 2) : 0u, mask ? (uint32_t) (mask->nb[2] / 2) : 0u, mask ? (uint32_t) (mask->nb[3] / 2) : 0u,
        mask ? (uint32_t) mask->ne[2] : 1u, mask ? (uint32_t) mask->ne[3] : 1u,
        (uint32_t) q->ne[1], n_head, n_kv_cols,
        (uint32_t) (q->ne[2] / k->ne[2]), (uint32_t) (q->ne[3] / k->ne[3]),
        (uint32_t) (q->ne[2] / v->ne[2]), (uint32_t) (q->ne[3] / v->ne[3]),
        ggml_d3d11_u32_from_f32(scale), ggml_d3d11_u32_from_f32(max_bias), ggml_d3d11_u32_from_f32(logit_softcap),
        ggml_d3d11_u32_from_f32(n_head_log2), ggml_d3d11_u32_from_f32(m0), ggml_d3d11_u32_from_f32(m1),
        blk, 0, 0, 0,   // blk_size, n_blocks, row0, n_rows
    };
    if (rows) {   // offset_rows, stride_r1 sit before blk_size (KV_ROWS only)
        params.insert(params.end() - 4, { br.elem_offset, (uint32_t) (rows->nb[1] / sizeof(int32_t)) });
    }
    const size_t row0_idx = params.size() - 2;

    const uint32_t n_kv     = n_kv_cols;
    const uint32_t n_blocks = CEIL_DIV(n_kv, blk);
    params[row0_idx - 1]    = n_blocks;

    const uint64_t n_rows    = (uint64_t) ggml_nrows(dst);   // dst is [DV, n_head, n_q, n_batch]
    const uint64_t row_work  = std::max<uint64_t>(1, (uint64_t) n_kv * (uint64_t) (k->ne[0] + v->ne[0]));
    const uint64_t row_bytes = (uint64_t) n_blocks * (uint64_t) (v->ne[0] + 1) * sizeof(float);
    const uint64_t tmp_rows  = std::max<uint64_t>(1, D3D11_FLASH_ATTN_TMP_MAX / row_bytes);
    const bool     big       = n_rows * row_work > dev.fa_work;

    const size_t tmp_need = (size_t) (std::min(tmp_rows, n_rows) * row_bytes);
    if (dev.fa_tmp_size < tmp_need) {
        // the old buffer may still be referenced by recorded dispatches: run them before releasing it
        if (dev.dispatches_in_list > 0) {
            ggml_d3d11_submit_and_wait(dev);
            ggml_d3d11_begin(dev, true);
        }
        size_t size = 1ull << 20;
        while (size < tmp_need) {
            size *= 2;
        }
        dev.fa_tmp      = ggml_d3d11_create_buffer(dev, size, D3D11_HEAP_TYPE_DEFAULT, L"ggml_d3d11_fa_tmp");
        dev.fa_tmp_size = size;
    }
    const D3D11_GPU_VIRTUAL_ADDRESS tmp_va = dev.fa_tmp->GetGPUVirtualAddress();

    std::vector<std::string> combine_defines = { "DV=" + std::to_string(v->ne[0]), "COMBINE",
                                                 "WG_SIZE=" + std::to_string(D3D11_FLASH_ATTN_WG) };
    if (sinks) {
        combine_defines.push_back("HAS_SINKS");
    }
    if (rows) {
        combine_defines.push_back("KV_ROWS");   // same cbuffer layout as pass 1: offset_rows, stride_r1 sit before blk_size
    }
    d3d11_pipeline & combine = ggml_d3d11_get_pipeline(dev, "flash_attn", hlsl_flash_attn, combine_defines);

    for (uint64_t row0 = 0, n = 0; row0 < n_rows; row0 += n) {
        n = std::min(n_rows - row0, std::max<uint64_t>(1, std::min(dev.fa_work / row_work, tmp_rows)));
        if (gq > 1) {
            n = std::max<uint64_t>(gq, n - n % gq);   // row0 and n stay multiples of gq (n_rows is a multiple of n_head)
        }
        params[row0_idx]     = (uint32_t) row0;
        params[row0_idx + 1] = (uint32_t) n;
        if (big && dev.dispatches_in_list > 0) {
            // one bounded chunk per command list; the budget follows the submit time of the previous chunk
            // (target 15..60 ms, far below the Windows GPU timeout, short enough to keep the desktop responsive)
            dev.n_flush_batch++;
            const double t0 = ggml_d3d11_time_us();
            ggml_d3d11_submit_and_wait(dev);
            const double ms = (ggml_d3d11_time_us() - t0) / 1000.0;
            if (row0 > 0 && !dev.fa_work_fixed) {
                if (ms < 15.0) {
                    dev.fa_work = std::min<uint64_t>(dev.fa_work * 2, 1ull << 34);
                } else if (ms > 60.0) {
                    dev.fa_work = std::max<uint64_t>(dev.fa_work / 2, 1ull << 20);
                }
            }
            ggml_d3d11_begin(dev, true);
        }
        std::vector<D3D11_GPU_VIRTUAL_ADDRESS> uavs = { bq.va, bk.va, bv.va, bm.va, bs.va, bd.va, tmp_va };
        if (rows) {
            uavs.push_back(br.va);
        }
        ggml_d3d11_dispatch(dev, pipeline, params, uavs,
                            decode ? (uint32_t) (n / gq) * n_blocks : CEIL_DIV((uint32_t) n * n_blocks, (uint32_t) D3D11_FLASH_ATTN_WG));
        ggml_d3d11_dispatch(dev, combine, params, uavs, CEIL_DIV((uint32_t) n * (uint32_t) (v->ne[0] / 4), (uint32_t) D3D11_FLASH_ATTN_WG));   // exp1047: a thread per 4 output values
    }
}

static void ggml_d3d11_gated_delta_net(d3d11_device_ctx & dev, ggml_tensor * dst) {
    ggml_tensor * q = dst->src[0];
    ggml_tensor * k = dst->src[1];
    ggml_tensor * v = dst->src[2];
    ggml_tensor * g = dst->src[3];
    ggml_tensor * b = dst->src[4];
    ggml_tensor * s = dst->src[5];

    const uint32_t S_v      = (uint32_t) v->ne[0];
    const uint32_t H        = (uint32_t) v->ne[1];
    const uint32_t n_tokens = (uint32_t) v->ne[2];
    const uint32_t n_seqs   = (uint32_t) v->ne[3];
    const uint32_t K        = (uint32_t) ggml_get_op_params_i32(dst, 0);

    std::vector<std::string> defines = { "S_V=" + std::to_string(S_v) };
    if (g->ne[0] == S_v) {
        defines.push_back("KDA");
    }
    // exp1623: pending words to run before the new ones; with keep the state after them is the state output
    const bool replay = dst->src[6] != nullptr;
    const bool keep   = replay && ggml_get_op_params_i32(dst, 2) != 0;
    if (replay) {
        defines.push_back("REPLAY");
    }
    // LANES threads per state row (one thread per row leaves the GPU idle: Qwen3.5-9B has 32 x 128 rows per sequence);
    // GGML_D3D11_GDN_LANES=1 = one thread per row
    static const char * lanes_env = getenv("GGML_D3D11_GDN_LANES");
    uint32_t lanes = lanes_env ? (uint32_t) std::max(1, atoi(lanes_env)) : 8u;
    while (lanes > 1 && ((lanes & (lanes - 1)) != 0 || S_v % (4 * lanes) != 0 || D3D11_WG_SIZE % lanes != 0)) {
        lanes /= 2;
    }
    // LANES=1 runs the same code with one thread per row (the old separate one-row path failed 2 S=256 cases, exp1260)
    defines.push_back("LANES=" + std::to_string(lanes));
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "gated_delta_net", hlsl_gated_delta_net, defines);

    const d3d11_binding bq = ggml_d3d11_bind_tensor(q);
    const d3d11_binding bk = ggml_d3d11_bind_tensor(k);
    const d3d11_binding bv = ggml_d3d11_bind_tensor(v);
    const d3d11_binding bg = ggml_d3d11_bind_tensor(g);
    const d3d11_binding bb = ggml_d3d11_bind_tensor(b);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(s);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const uint32_t n_rows  = n_seqs * H * S_v;

    std::vector<uint32_t> params = {
        bq.elem_offset, bk.elem_offset, bv.elem_offset, bg.elem_offset, bb.elem_offset, bs.elem_offset, bd.elem_offset,
        (uint32_t) (q->nb[1] / 4), (uint32_t) (q->nb[2] / 4), (uint32_t) (q->nb[3] / 4),
        (uint32_t) (k->nb[1] / 4), (uint32_t) (k->nb[2] / 4), (uint32_t) (k->nb[3] / 4),
        (uint32_t) (v->nb[1] / 4), (uint32_t) (v->nb[2] / 4), (uint32_t) (v->nb[3] / 4),
        (uint32_t) (g->nb[1] / 4), (uint32_t) (g->nb[2] / 4), (uint32_t) (g->nb[3] / 4),
        (uint32_t) (b->nb[1] / 4), (uint32_t) (b->nb[2] / 4), (uint32_t) (b->nb[3] / 4),
        H, n_tokens, (uint32_t) q->ne[1], (uint32_t) k->ne[1],
        (uint32_t) (v->ne[3] / q->ne[3]), (uint32_t) (v->ne[3] / k->ne[3]),
        (uint32_t) (s->nb[3] / 4), K,
        0, 0,   // t0, t1
        n_rows, ggml_d3d11_u32_from_f32(1.0f / sqrtf((float) S_v)),
        bd.elem_offset + S_v * H * n_tokens * n_seqs, S_v * S_v * H * n_seqs,   // offset_st, st_slot_stride
    };
    std::array<d3d11_binding, 4> brep = {};   // pending k, v, gates + betas, number of words to replay per sequence
    if (replay) {
        for (int i = 0; i < 4; i++) {
            brep[i] = ggml_d3d11_bind_tensor(dst->src[6 + i]);
            params.push_back(brep[i].elem_offset);
        }
        for (int i = 6; i < 9; i++) {
            for (int d = 1; d < 4; d++) {
                params.push_back((uint32_t) (dst->src[i]->nb[d] / 4));
            }
        }
        params.push_back((uint32_t) ggml_get_op_params_i32(dst, 1));
        params.push_back(keep ? 1u : 0u);
    }
    const size_t t0_idx = 30;

    // with one snapshot the state carries over between token ranges, so long prompts are split to bound the
    // work per command list (same budget as flash attention)
    const uint64_t tok_work = std::max<uint64_t>(1, (uint64_t) n_rows * 3 * S_v);
    const uint32_t chunk    = K == 1 && !keep ? (uint32_t) std::max<uint64_t>(1, D3D11_FLASH_ATTN_WORK / tok_work) : n_tokens;
    const bool     big      = (uint64_t) n_tokens * tok_work > D3D11_FLASH_ATTN_WORK;
    for (uint32_t t0 = 0; t0 < n_tokens; t0 += chunk) {
        params[t0_idx]     = t0;
        params[t0_idx + 1] = std::min(n_tokens, t0 + chunk);
        if (big && dev.dispatches_in_list > 0) {
            dev.n_flush_batch++;
            ggml_d3d11_submit_and_wait(dev);
            ggml_d3d11_begin(dev, true);
        }
        std::vector<decltype(bq.va)> uavs = { bq.va, bk.va, bv.va, bg.va, bb.va, bs.va, bd.va };
        if (replay) {
            uavs.insert(uavs.end(), { brep[0].va, brep[1].va, brep[2].va, brep[3].va });
        }
        ggml_d3d11_dispatch(dev, pipeline, params, uavs,
                            CEIL_DIV(n_rows * lanes, (uint32_t) D3D11_WG_SIZE));
    }
}

static void ggml_d3d11_rope(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * src2,
                            ggml_tensor * dst, bool backward = false) {
    std::vector<std::string> defines;
    ggml_d3d11_float_type_define(dst->type, defines);
    if (src2) {
        defines.push_back("FF_FUNC");
    }
    if (backward) {
        defines.push_back("BACKWARD");
    }
    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1 = ggml_d3d11_bind_tensor(src1);
    const d3d11_binding b2 = src2 ? ggml_d3d11_bind_tensor(src2) : d3d11_binding{ 0, 0 };
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src0->type);

    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const int n_offs     = ((int32_t *) dst->op_params)[15];
    // exp1105: f16 dst as whole words, two rotation units per thread (see rope.hlsl)
    // exp1105 part 4: vision pairs are (p, p + n_dims), so an even n_dims keeps both words aligned; neox/mrope use n_dims / 2
    const bool words = dst->type == GGML_TYPE_F16 && src0->ne[0] % 4 == 0 && n_offs % 4 == 0 &&
                       (mode == GGML_ROPE_TYPE_VISION ? n_dims % 2 == 0 : n_dims % 4 == 0) &&
                       bd.elem_offset % 2 == 0 && (dst->nb[1] / ts) % 2 == 0 && (dst->nb[2] / ts) % 2 == 0 &&
                       (dst->nb[3] / ts) % 2 == 0 && ggml_d3d11_f16_words(dev);
    if (words) {
        defines.push_back("F16_WORDS");
    }
    if (dst->type == GGML_TYPE_F16 && !words && dev.f16_atomic_unsafe && ggml_d3d11_f16_words(dev)) {
        GGML_ABORT("ggml_d3d11: %s f16 dst would use atomic f16 stores (crash risk on this GPU), offset %u", ggml_op_name(dst->op), bd.elem_offset);
    }
    d3d11_pipeline & pipeline =
        ggml_d3d11_get_pipeline(dev, backward ? "rope_back" : "rope", hlsl_rope, defines);
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   (int32_t *) dst->op_params + 5,  sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params + 6,  sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params + 7,  sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params + 8,  sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params + 9,  sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    int sections[4];
    memcpy(sections, (int32_t *) dst->op_params + 11, 4 * sizeof(int));
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(dst), corr_dims);

    const uint32_t n_threads = (uint32_t) (ggml_nelements(src0) / 2);
    std::vector<uint32_t> params = {
        b0.elem_offset, b1.elem_offset, src2 ? b2.elem_offset : 0u, bd.elem_offset,
        (uint32_t) (src0->nb[1] / ts), (uint32_t) (src0->nb[2] / ts), (uint32_t) (src0->nb[3] / ts),
        (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        n_threads, (uint32_t) src0->ne[0], (uint32_t) src0->ne[1], (uint32_t) src0->ne[2],
        (uint32_t) n_dims, (uint32_t) mode,
        ggml_d3d11_u32_from_f32(theta_scale), ggml_d3d11_u32_from_f32(attn_factor),
        ggml_d3d11_u32_from_f32(freq_scale), ggml_d3d11_u32_from_f32(ext_factor),
        ggml_d3d11_u32_from_f32(corr_dims[0]), ggml_d3d11_u32_from_f32(corr_dims[1]),
        (uint32_t) sections[0], (uint32_t) sections[1], (uint32_t) sections[2], (uint32_t) sections[3],
        (uint32_t) n_offs,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, b2.va, bd.va }, CEIL_DIV(words ? n_threads / 2 : n_threads, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_glu(d3d11_device_ctx & dev, ggml_tensor * src0, ggml_tensor * src1, ggml_tensor * dst) {
    std::vector<std::string> defines;
    ggml_d3d11_float_type_define(dst->type, defines);
    defines.push_back(std::string("OP_") + ggml_glu_op_name(ggml_get_glu_op(dst)));
    if (!src1) {
        defines.push_back("NO_SPLIT");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "glu", hlsl_glu, defines);

    const d3d11_binding b0 = ggml_d3d11_bind_tensor(src0);
    const d3d11_binding b1 = src1 ? ggml_d3d11_bind_tensor(src1) : d3d11_binding{ 0, 0 };
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        ts = ggml_type_size(dst->type);
    const ggml_tensor * s1 = src1 ? src1 : src0;
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);

    std::vector<uint32_t> params = {
        b0.elem_offset, src1 ? b1.elem_offset : 0u, bd.elem_offset,
        (uint32_t) (src0->nb[1] / ts), (uint32_t) (src0->nb[2] / ts), (uint32_t) (src0->nb[3] / ts),
        (uint32_t) (s1->nb[1] / ts), (uint32_t) (s1->nb[2] / ts), (uint32_t) (s1->nb[3] / ts),
        (uint32_t) (dst->nb[1] / ts), (uint32_t) (dst->nb[2] / ts), (uint32_t) (dst->nb[3] / ts),
        ne, (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],
        (uint32_t) ((int32_t *) dst->op_params)[1],
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 2)),
        ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 3)),
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { b0.va, b1.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_unary(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * dst) {
    std::vector<std::string> defines;
    ggml_d3d11_float_type_define(dst->type, defines);
    defines.push_back(dst->op == GGML_OP_UNARY ? ggml_unary_op_name(ggml_get_unary_op(dst)) : ggml_op_name(dst->op));
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "unary", hlsl_unary, defines);

    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const uint32_t      ne = (uint32_t) ggml_nelements(dst);
    const bool          clamp = dst->op == GGML_OP_CLAMP;
    const bool          xielu = dst->op == GGML_OP_UNARY && ggml_get_unary_op(dst) == GGML_UNARY_OP_XIELU;
    const int           po    = xielu ? 1 : 0;   // XIELU keeps its four parameters at op_params 1..4

    std::vector<uint32_t> params = {
        ne, bs.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[0] / ts), (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2],
        clamp || xielu ? ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, po)) : 0u,
        clamp || xielu ? ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, po + 1)) : 0u,
        xielu ? ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 3)) : 0u,
        xielu ? ggml_d3d11_u32_from_f32(ggml_get_op_params_f32(dst, 4)) : 0u,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

// GET_ROWS of a quantized source: the dequant paths of the matrix-vector kernel, TPR threads per row
// GET_ROWS of a quantized source: the dequant paths of the matrix-vector kernel, TPR threads per row
static void ggml_d3d11_get_rows_quant(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst, bool cpyq) {
    const uint32_t tpr = std::min<uint32_t>(32, dev.mm_tpr_max);
    std::string    define = "SRC0_";
    define += ggml_type_name(src->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    std::vector<std::string> defs = { define, "TPR=" + std::to_string(tpr) };
    if (cpyq) {
        defs.push_back("CPYQ");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, cpyq ? "get_rows_q_cpy" : "get_rows_q", hlsl_get_rows_q, defs);
    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bi = ggml_d3d11_bind_tensor(cpyq ? dst : idx);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const size_t        td = ggml_type_size(dst->type);
    const uint32_t      n_rows = (uint32_t) ggml_nrows(dst);

    const std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        cpyq ? 0u : (uint32_t) (idx->nb[0] / 4), cpyq ? 0u : (uint32_t) (idx->nb[1] / 4), cpyq ? 0u : (uint32_t) (idx->nb[2] / 4),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) dst->ne[0], (uint32_t) (cpyq ? src->ne[1] : idx->ne[0]), (uint32_t) (cpyq ? src->ne[2] : idx->ne[1]), n_rows,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bi.va, bd.va }, CEIL_DIV(n_rows * tpr, (uint32_t) D3D11_WG_SIZE));
}

static void ggml_d3d11_get_rows(d3d11_device_ctx & dev, ggml_tensor * src, ggml_tensor * idx, ggml_tensor * dst) {
    if (ggml_is_quantized(src->type)) {
        ggml_d3d11_get_rows_quant(dev, src, idx, dst, false);
        return;
    }
    std::string define = "SRC_";
    define += ggml_type_name(src->type);
    for (auto & ch : define) {
        ch = (char) toupper((unsigned char) ch);
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "get_rows", hlsl_get_rows, { define });

    const d3d11_binding bs = ggml_d3d11_bind_tensor(src);
    const d3d11_binding bi = ggml_d3d11_bind_tensor(idx);
    const d3d11_binding bd = ggml_d3d11_bind_tensor(dst);
    const size_t        ts = ggml_type_size(src->type);
    const size_t        td = ggml_type_size(dst->type);
    const bool          quant   = ggml_is_quantized(src->type);
    const uint32_t      n_units = (uint32_t) (quant ? ggml_nrows(dst) * (dst->ne[0] / 32) : ggml_nelements(dst));

    std::vector<uint32_t> params = {
        bs.elem_offset, bi.elem_offset, bd.elem_offset,
        (uint32_t) (src->nb[1] / ts), (uint32_t) (src->nb[2] / ts), (uint32_t) (src->nb[3] / ts),
        (uint32_t) (idx->nb[0] / 4), (uint32_t) (idx->nb[1] / 4), (uint32_t) (idx->nb[2] / 4),
        (uint32_t) (dst->nb[1] / td), (uint32_t) (dst->nb[2] / td), (uint32_t) (dst->nb[3] / td),
        (uint32_t) dst->ne[0], (uint32_t) idx->ne[0], (uint32_t) idx->ne[1], n_units,
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { bs.va, bi.va, bd.va }, CEIL_DIV(n_units, (uint32_t) D3D11_WG_SIZE));
}

static bool ggml_d3d11_unary_supported(ggml_unary_op op) {
    switch (op) {
        case GGML_UNARY_OP_ABS: case GGML_UNARY_OP_SGN: case GGML_UNARY_OP_NEG: case GGML_UNARY_OP_STEP:
        case GGML_UNARY_OP_TANH: case GGML_UNARY_OP_ELU: case GGML_UNARY_OP_RELU: case GGML_UNARY_OP_SIGMOID:
        case GGML_UNARY_OP_GELU: case GGML_UNARY_OP_GELU_QUICK: case GGML_UNARY_OP_GELU_ERF: case GGML_UNARY_OP_SILU:
        case GGML_UNARY_OP_HARDSWISH: case GGML_UNARY_OP_HARDSIGMOID: case GGML_UNARY_OP_EXP: case GGML_UNARY_OP_SOFTPLUS:
        case GGML_UNARY_OP_EXPM1: case GGML_UNARY_OP_FLOOR: case GGML_UNARY_OP_CEIL: case GGML_UNARY_OP_ROUND:
        case GGML_UNARY_OP_TRUNC: case GGML_UNARY_OP_XIELU:
            return true;
        default:
            return false;
    }
}

static void ggml_d3d11_encode_node(d3d11_device_ctx & dev, ggml_tensor * node);

// encodes the node at index i, fused with following nodes when possible; returns the number of nodes consumed
static int ggml_d3d11_encode_nodes_inner(d3d11_device_ctx & dev, const ggml_cgraph * cgraph, int i);

static int ggml_d3d11_encode_nodes(d3d11_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    for (int k = 0; k < 8; k++) {
        dev.out_nodes[k] = i + k < cgraph->n_nodes ? cgraph->nodes[i + k] : nullptr;
    }
    const int n = ggml_d3d11_encode_nodes_inner(dev, cgraph, i);
    std::fill(std::begin(dev.out_nodes), std::end(dev.out_nodes), nullptr);
    return n;
}

// [SCALE ->] SIGMOID -> SCALE feeding DSV4_HC_POST src[2] (qwen4exp hc_combine; upstream CUDA fusion.cu: 4-op chain, and
// the 3-op chain of a8fd0643e when the inject was already scaled in hc_mix): one dispatch, the weights are computed in the
// kernel. exp1386 (port of exp1383). GGML_D3D11_NO_FUSE=1 encodes every node on its own. Returns the number of nodes consumed, 0 = no match.
static int ggml_d3d11_encode_hc_post_gate(d3d11_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    if (dev.no_fuse) {
        return 0;
    }
    const bool four = cgraph->nodes[i]->op == GGML_OP_SCALE;
    const int  n    = four ? 4 : 3;
    if (four) {
        if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i + 3 }) ||
            !ggml_check_edges(cgraph, i, { { 1, 0, 0 }, { 2, 0, 1 }, { 3, 2, 2 } })) {
            return 0;
        }
    } else {
        if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i + 2 }) ||
            !ggml_check_edges(cgraph, i, { { 1, 0, 0 }, { 2, 2, 1 } })) {
            return 0;
        }
    }
    const ggml_tensor * scale_in  = four ? cgraph->nodes[i] : nullptr;
    const ggml_tensor * sigmoid   = cgraph->nodes[four ? i + 1 : i];
    const ggml_tensor * scale_out = cgraph->nodes[i + n - 2];
    ggml_tensor *       hc_post   = cgraph->nodes[i + n - 1];
    ggml_tensor *       raw       = four ? scale_in->src[0] : sigmoid->src[0];
    if (ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || ggml_get_op_params_f32(scale_out, 1) != 0.0f ||
        (scale_in != nullptr && ggml_get_op_params_f32(scale_in, 1) != 0.0f) || raw->type != GGML_TYPE_F32 ||
        scale_out->type != GGML_TYPE_F32 || !ggml_are_same_shape(raw, scale_out) || hc_post->type != GGML_TYPE_F32) {
        return 0;
    }
    // the allocator may reuse the memory of the dead raw weights for hc_post's output: the fused kernel still reads them
    // while other threads write, so the two byte ranges must not overlap (upstream: ggml_cuda_check_fusion_memory_ranges)
    const char * ra = (const char *) raw->data;
    const char * da = (const char *) hc_post->data;
    if (ra < da + ggml_nbytes(hc_post) && da < ra + ggml_nbytes(raw)) {
        return 0;
    }
    ggml_d3d11_dsv4_hc_post(dev, hc_post, raw, scale_in ? ggml_get_op_params_f32(scale_in, 0) : 1.0f,
                            ggml_get_op_params_f32(scale_out, 0));
    return n;
}

// exp1568: [ADD +] SILU / SIGMOID / SOFTPLUS + MUL as one dispatch: dst = act(a [+ c]) * b (gates of the linear attention, SILU + MUL MLPs).
// GGML_D3D11_FUSE_ACT=0/1; on by default for Moore Threads. Returns the nodes consumed, 0 = not fused.
static int ggml_d3d11_encode_act_mul(d3d11_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    static const char * on_env = getenv("GGML_D3D11_FUSE_ACT");
    const bool on = on_env ? atoi(on_env) != 0 : dev.vendor_id == 0x1ed5;
    if (!on || dev.no_fuse) {
        return 0;
    }
    ggml_tensor * add = cgraph->nodes[i]->op == GGML_OP_ADD ? cgraph->nodes[i] : nullptr;
    const int     n   = add ? 3 : 2;
    if (add ? !ggml_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }) : !ggml_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL })) {
        return 0;
    }
    ggml_tensor *       un  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mul = cgraph->nodes[i + n - 1];
    ggml_tensor *       a   = add ? add->src[0] : un->src[0];
    ggml_tensor *       c   = add ? add->src[1] : nullptr;
    ggml_tensor *       b   = mul->src[0] == un ? mul->src[1] : mul->src[0];
    const ggml_unary_op op  = ggml_get_unary_op(un);
    if ((op != GGML_UNARY_OP_SILU && op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) || b == un || (add && un->src[0] != add) ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || (c && c->type != GGML_TYPE_F32) || un->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, mul) || !ggml_is_contiguous(mul)) {
        return 0;
    }
    // dst may share memory with an input only element by element
    const std::array<ggml_tensor *, 3> in = { a, b, c };
    for (const ggml_tensor * t : in) {
        if (t && ggml_d3d11_ranges_overlap(t, mul) && !(t->data == mul->data && ggml_are_same_shape(t, mul) && ggml_is_contiguous(t))) {
            return 0;
        }
    }
    std::vector<std::string> defines = { op == GGML_UNARY_OP_SILU ? "SILU" : op == GGML_UNARY_OP_SIGMOID ? "SIGMOID" : "SOFTPLUS" };
    if (c) {
        defines.push_back("HAS_ADD");
    }
    d3d11_pipeline &    pipeline = ggml_d3d11_get_pipeline(dev, "act_mul", hlsl_act_mul, defines);
    const d3d11_binding ba = ggml_d3d11_bind_tensor(a);
    const d3d11_binding bb = ggml_d3d11_bind_tensor(b);
    const d3d11_binding bc = c ? ggml_d3d11_bind_tensor(c) : ba;
    const d3d11_binding bd = ggml_d3d11_bind_tensor(mul);
    const ggml_tensor * cc = c ? c : a;
    const uint32_t      ne = (uint32_t) ggml_nelements(mul);
    const std::vector<uint32_t> params = {
        ne, bd.elem_offset, (uint32_t) mul->ne[0], (uint32_t) mul->ne[1], (uint32_t) mul->ne[2],
        ba.elem_offset, (uint32_t) (a->nb[0] / 4), (uint32_t) (a->nb[1] / 4), (uint32_t) (a->nb[2] / 4), (uint32_t) (a->nb[3] / 4),
        bb.elem_offset, (uint32_t) (b->nb[0] / 4), (uint32_t) (b->nb[1] / 4), (uint32_t) (b->nb[2] / 4), (uint32_t) (b->nb[3] / 4),
        (uint32_t) b->ne[0], (uint32_t) b->ne[1], (uint32_t) b->ne[2], (uint32_t) b->ne[3],
        bc.elem_offset, (uint32_t) (cc->nb[0] / 4), (uint32_t) (cc->nb[1] / 4), (uint32_t) (cc->nb[2] / 4), (uint32_t) (cc->nb[3] / 4),
        (uint32_t) cc->ne[0], (uint32_t) cc->ne[1], (uint32_t) cc->ne[2], (uint32_t) cc->ne[3],
    };
    ggml_d3d11_dispatch(dev, pipeline, params, { ba.va, bb.va, bc.va, bd.va }, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
    return n;
}

// MUL_MAT / MUL_MAT_ID with a weight scale (ggml_mul_mat_ext, ggml_mul_mat_id_ext; NVFP4 models): the product on its own, then dst *= scale.
// The scale of src1 only matters to kernels that quantize src1 with it; ours do not, and dividing and multiplying by it cancel out.
static bool ggml_d3d11_has_scale(const ggml_tensor * node) {
    return ggml_get_src_scale(node, 0) != nullptr || ggml_get_src_scale(node, 1) != nullptr;
}

static void ggml_d3d11_encode_scaled_product(d3d11_device_ctx & dev, ggml_tensor * node) {
    const bool    mmid  = node->op == GGML_OP_MUL_MAT_ID;
    ggml_tensor * scale = mmid ? node->src[3] : node->src[2];

    if (!mmid && !ggml_d3d11_seg_spans(node->src[0]) && !ggml_d3d11_mul_mat_scalar_needed(node->src[0]) &&
        (ggml_d3d11_use_tiled(dev, node->src[0], node->src[1], node) || ggml_d3d11_use_tiled_tail(dev, node->src[0], node->src[1], node))) {
        ggml_d3d11_mul_mat_tiled(dev, node->src[0], node->src[1], node);
    } else {
        ggml_d3d11_encode_node(dev, node);
    }
    if (!scale) {
        return;
    }
    std::vector<std::string> defines;
    if (mmid) {
        defines.push_back("MMID");
    }
    d3d11_pipeline & pipeline = ggml_d3d11_get_pipeline(dev, "mul_mat_scale", hlsl_mul_mat_scale, defines);

    const ggml_tensor * ids = mmid ? node->src[2] : scale;
    const d3d11_binding bd  = ggml_d3d11_bind_tensor(node);
    const d3d11_binding bs  = ggml_d3d11_bind_tensor(scale);
    const d3d11_binding bi  = ggml_d3d11_bind_tensor(ids);
    const uint32_t      ne  = (uint32_t) ggml_nelements(node);

    uint32_t s_ne[4], s_st[4];
    for (int d = 0; d < 4; d++) {
        s_ne[d] = (uint32_t) scale->ne[d];
        s_st[d] = (uint32_t) (scale->nb[d] / sizeof(float));
    }
    if (mmid) {
        const int64_t n_as   = node->src[0]->ne[2];
        const bool    per_ch = scale->ne[0] == node->ne[0] && scale->ne[1] == n_as;
        s_ne[0] = per_ch ? 1 : 0;
        s_st[1] = per_ch ? s_st[1] : ggml_nelements(scale) == n_as ? s_st[0] : 0;
    }
    std::vector<uint32_t> params = {
        bd.elem_offset, bs.elem_offset, bi.elem_offset,
        ne, (uint32_t) node->ne[0], (uint32_t) node->ne[1], (uint32_t) node->ne[2],
        (uint32_t) (node->nb[1] / sizeof(float)), (uint32_t) (node->nb[2] / sizeof(float)), (uint32_t) (node->nb[3] / sizeof(float)),
        s_ne[0], s_ne[1], s_ne[2], s_ne[3], s_st[0], s_st[1], s_st[2], s_st[3],
        (uint32_t) (ids->nb[0] / 4), (uint32_t) (ids->nb[1] / 4),
    };
    std::vector<D3D11_GPU_VIRTUAL_ADDRESS> uavs = { bd.va, bs.va };
    if (mmid) {
        uavs.push_back(bi.va);
    }
    ggml_d3d11_dispatch(dev, pipeline, params, uavs, CEIL_DIV(ne, (uint32_t) D3D11_WG_SIZE));
}

static int ggml_d3d11_encode_nodes_inner(d3d11_device_ctx & dev, const ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    // a node that is not marked for compute belongs to a branch ggml_build_forward_select did not pick, or an
    // inactive branch a model leaves for allocation only (Clover delta-net decode/prefill): running it reads unset
    // inputs and can overwrite state (exp1022)
    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 1;
    }
    if (!ggml_is_empty(node)) {
        if (node->op == GGML_OP_SCALE || node->op == GGML_OP_UNARY) {
            const int n = ggml_d3d11_encode_hc_post_gate(dev, cgraph, i);
            if (n > 0) {
                return n;
            }
        }
        if (node->op == GGML_OP_ADD || node->op == GGML_OP_UNARY) {
            const int n = ggml_d3d11_encode_act_mul(dev, cgraph, i);
            if (n > 0) {
                return n;
            }
        }
        if (ggml_d3d11_has_scale(node)) {
            ggml_d3d11_encode_scaled_product(dev, node);
            return 1;
        }
        if (node->op == GGML_OP_MUL_MAT) {
            return ggml_d3d11_encode_mul_mat_group(dev, cgraph, i);
        }
        if (node->op == GGML_OP_RMS_NORM) {
            return ggml_d3d11_encode_rms_norm(dev, cgraph, i);
        }
    }
    ggml_d3d11_encode_node(dev, node);
    return 1;
}

static void ggml_d3d11_encode_node(d3d11_device_ctx & dev, ggml_tensor * node) {
    if (ggml_is_empty(node)) {
        return;
    }
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_RESHAPE:
            return;
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            ggml_d3d11_cpy(dev, node->src[0], node);
            return;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            ggml_d3d11_binary_op(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_SCALE:
            ggml_d3d11_scale(dev, node->src[0], node);
            return;
        case GGML_OP_SET_ROWS:
            ggml_d3d11_set_rows(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_MUL_MAT:
            ggml_d3d11_mul_mat(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_MUL_MAT_ID:
            ggml_d3d11_mul_mat_id(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_RMS_NORM:
            ggml_d3d11_rms_norm(dev, node->src[0], node, node, nullptr);
            return;
        case GGML_OP_SOFT_MAX:
            ggml_d3d11_soft_max(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_d3d11_flash_attn_ext(dev, node);
            return;
        case GGML_OP_CONCAT:
            ggml_d3d11_concat(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_NORM:
            ggml_d3d11_norm(dev, node->src[0], node);
            return;
        case GGML_OP_L2_NORM:
            ggml_d3d11_rms_norm(dev, node->src[0], node, node, nullptr);
            return;
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            ggml_d3d11_argsort(dev, node->src[0], node);
            return;
        case GGML_OP_REPEAT:
            ggml_d3d11_repeat(dev, node->src[0], node);
            return;
        case GGML_OP_IM2COL:
            ggml_d3d11_im2col(dev, node);
            return;
        case GGML_OP_UPSCALE:
            ggml_d3d11_upscale(dev, node->src[0], node);
            return;
        case GGML_OP_POOL_2D:
            ggml_d3d11_pool_2d(dev, node->src[0], node);
            return;
        case GGML_OP_FILL:
            ggml_d3d11_fill(dev, node);
            return;
        case GGML_OP_SUM_ROWS:
            ggml_d3d11_sum_rows(dev, node->src[0], node);
            return;
        case GGML_OP_MEAN:
            ggml_d3d11_sum_rows(dev, node->src[0], node, true);
            return;
        case GGML_OP_SUM:
            ggml_d3d11_sum(dev, node->src[0], node);
            return;
        case GGML_OP_ARGMAX:
            ggml_d3d11_argmax(dev, node->src[0], node);
            return;
        case GGML_OP_ARANGE:
            ggml_d3d11_arange(dev, node);
            return;
        case GGML_OP_ROLL:
            ggml_d3d11_roll(dev, node->src[0], node);
            return;
        case GGML_OP_PAD:
            ggml_d3d11_pad(dev, node->src[0], node);
            return;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_d3d11_pad_reflect_1d(dev, node->src[0], node);
            return;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_d3d11_timestep_embedding(dev, node->src[0], node);
            return;
        case GGML_OP_SET:
            ggml_d3d11_set_acc(dev, node->src[0], node->src[1], node, false);
            return;
        case GGML_OP_ACC:
            ggml_d3d11_set_acc(dev, node->src[0], node->src[1], node, true);
            return;
        case GGML_OP_CUMSUM:
            ggml_d3d11_cumsum(dev, node->src[0], node);
            return;
        case GGML_OP_TRI:
            ggml_d3d11_tri(dev, node->src[0], node);
            return;
        case GGML_OP_COUNT_EQUAL:
            ggml_d3d11_count_equal(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_LEAKY_RELU:
            ggml_d3d11_leaky_relu(dev, node->src[0], node);
            return;
        case GGML_OP_GROUP_NORM:
            ggml_d3d11_group_norm(dev, node->src[0], node);
            return;
        case GGML_OP_DIAG:
            ggml_d3d11_diag(dev, node->src[0], node);
            return;
        case GGML_OP_POOL_1D:
            ggml_d3d11_pool_1d(dev, node->src[0], node);
            return;
        case GGML_OP_WIN_PART:
            ggml_d3d11_win_part(dev, node->src[0], node, false);
            return;
        case GGML_OP_WIN_UNPART:
            ggml_d3d11_win_part(dev, node->src[0], node, true);
            return;
        case GGML_OP_GET_REL_POS:
            ggml_d3d11_get_rel_pos(dev, node->src[0], node);
            return;
        case GGML_OP_ADD_REL_POS:
            ggml_d3d11_add_rel_pos(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_SOLVE_TRI:
            ggml_d3d11_solve_tri(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_OUT_PROD:
            ggml_d3d11_out_prod(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_ADD_ID:
            ggml_d3d11_add_id(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_GATED_DELTA_NET:
            ggml_d3d11_gated_delta_net(dev, node);
            return;
        case GGML_OP_SSM_CONV:
            ggml_d3d11_ssm_conv(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_SSM_SCAN:
            ggml_d3d11_ssm_scan(dev, node);
            return;
        case GGML_OP_CONV_2D_DW:
            ggml_d3d11_conv_2d_dw(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_d3d11_conv_transpose_1d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_COL2IM_1D:
            ggml_d3d11_col2im_1d(dev, node->src[0], node);
            return;
        case GGML_OP_IM2COL_3D:
            ggml_d3d11_im2col_3d(dev, node);
            return;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_d3d11_conv_transpose_2d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CONV_2D:
            ggml_d3d11_conv_2d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CONV_3D:
            ggml_d3d11_conv_3d(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_d3d11_lightning_indexer(dev, node);
            return;
        case GGML_OP_DSV4_HC_PRE:
            ggml_d3d11_dsv4_hc_pre(dev, node);
            return;
        case GGML_OP_DSV4_HC_POST:
            ggml_d3d11_dsv4_hc_post(dev, node);
            return;
        case GGML_OP_TOP_K_MASK:
            ggml_d3d11_top_k_mask(dev, node);
            return;
        case GGML_OP_DSV4_HC_COMB:
            ggml_d3d11_dsv4_hc_comb(dev, node);
            return;
        case GGML_OP_RWKV_WKV6:
            ggml_d3d11_rwkv_wkv6(dev, node);
            return;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_d3d11_gated_linear_attn(dev, node);
            return;
        case GGML_OP_RWKV_WKV7:
            ggml_d3d11_rwkv_wkv7(dev, node);
            return;
        case GGML_OP_ROPE:
            ggml_d3d11_rope(dev, node->src[0], node->src[1], node->src[2], node);
            return;
        case GGML_OP_ROPE_BACK:
            ggml_d3d11_rope(dev, node->src[0], node->src[1], node->src[2], node, true);
            return;
        case GGML_OP_OPT_STEP_SGD:
            ggml_d3d11_opt_step(dev, node, false);
            return;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_d3d11_opt_step(dev, node, true);
            return;
        case GGML_OP_SILU_BACK:
            ggml_d3d11_silu_back(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_REPEAT_BACK:
            ggml_d3d11_repeat_back(dev, node->src[0], node);
            return;
        case GGML_OP_RMS_NORM_BACK:
            ggml_d3d11_rms_norm_back(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_d3d11_soft_max_back(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_d3d11_cross_entropy_loss(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_d3d11_cross_entropy_loss_back(dev, node);
            return;
        case GGML_OP_IM2COL_BACK:
            ggml_d3d11_im2col_back(dev, node);
            return;
        case GGML_OP_GET_ROWS_BACK:
            ggml_d3d11_get_rows_back(dev, node);
            return;
        case GGML_OP_GLU:
            ggml_d3d11_glu(dev, node->src[0], node->src[1], node);
            return;
        case GGML_OP_UNARY:
        case GGML_OP_CLAMP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
            ggml_d3d11_unary(dev, node->src[0], node);
            return;
        case GGML_OP_GET_ROWS:
            ggml_d3d11_get_rows(dev, node->src[0], node->src[1], node);
            return;
        default:
            GGML_ABORT("ggml_d3d11: unsupported op %s", ggml_op_name(node->op));
    }
}

/* GGML Backend Interface */

static const char * ggml_backend_d3d11_name(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_d3d11_context *) backend->context;
    return ctx->name.c_str();
}

static void ggml_d3d11_print_stats(d3d11_device_ctx & dev) {
    fprintf(stderr, "ggml_d3d11 stats [%s]: graphs %llu, nodes %llu, dispatches %llu, submits %llu (mid-graph flushes: "
                    "batch %llu, arena %llu) | graph_compute %.1f ms = encode %.1f (shader compile %.1f in %llu pipelines) + submit calls %.1f + fence wait %.1f | "
                    "set_tensor %llu calls %.1f MB %.1f ms | get_tensor %llu calls %.1f MB %.1f ms, %llu of them copied behind their graph, %llu products with read-only views\n",
            dev.name.c_str(), (unsigned long long) dev.n_graphs, (unsigned long long) dev.n_nodes,
            (unsigned long long) dev.n_dispatches, (unsigned long long) dev.n_submits,
            (unsigned long long) dev.n_flush_batch, (unsigned long long) dev.n_flush_arena,
            dev.t_graph_us / 1000.0, (dev.t_graph_us - dev.t_graph_submit_us - dev.t_graph_wait_us) / 1000.0,
            dev.t_compile_us / 1000.0, (unsigned long long) dev.n_compiles,
            dev.t_graph_submit_us / 1000.0, dev.t_graph_wait_us / 1000.0,
            (unsigned long long) dev.n_set_tensor, dev.bytes_set / 1e6, dev.t_set_us / 1000.0,
            (unsigned long long) dev.n_get_tensor, dev.bytes_get / 1e6, dev.t_get_us / 1000.0, (unsigned long long) dev.n_tail_hit, (unsigned long long) dev.n_srv);
#ifdef GGML_D3D11_FORCE_STATS
    {
        // exp166: CPU use of the whole process (all threads) against its wall time
        FILETIME tc, te, tk, tu, tn;
        GetSystemTimeAsFileTime(&tn);
        if (GetProcessTimes(GetCurrentProcess(), &tc, &te, &tk, &tu)) {
            auto ft = [](const FILETIME & f) { return (double) (((uint64_t) f.dwHighDateTime << 32) | f.dwLowDateTime) / 1e7; };
            const double wall = ft(tn) - ft(tc), user = ft(tu), kern = ft(tk);
            SYSTEM_INFO si;
            GetSystemInfo(&si);
            fprintf(stderr, "ggml_d3d11 cpu: wait=%s | wall %.1f s, user %.1f s, kernel %.1f s = %.2f cores busy of %lu (%.0f%%)\n",
                    dev.fence ? "fence event" : "polling (SwitchToThread)", wall, user, kern, (user + kern) / wall,
                    (unsigned long) si.dwNumberOfProcessors, 100.0 * (user + kern) / wall / si.dwNumberOfProcessors);
        }
    }
#endif
    for (const auto & r : dev.rejected) {
        fprintf(stderr, "ggml_d3d11 rejected [%s]: %6llu x %s\n", dev.name.c_str(), (unsigned long long) r.second, r.first.c_str());
    }
    if (dev.profile && !dev.prof.empty()) {
        std::vector<std::pair<std::string, std::pair<double, uint64_t>>> rows(dev.prof.begin(), dev.prof.end());
        std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) { return a.second.first > b.second.first; });
        double total = 0;
        for (const auto & r : rows) {
            total += r.second.first;
        }
        fprintf(stderr, "ggml_d3d11 gpu time by pipeline (total %.1f ms over %llu graphs):\n", total / 1000.0,
                (unsigned long long) dev.n_graphs);
        for (const auto & r : rows) {
            fprintf(stderr, "  %9.1f ms %5.1f%% %8llu x %7.1f us  %s\n", r.second.first / 1000.0,
                    100.0 * r.second.first / total, (unsigned long long) r.second.second,
                    r.second.first / (double) r.second.second, r.first.c_str());
        }
    }
    fflush(stderr);
}

static void ggml_backend_d3d11_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_d3d11_context *) backend->context;
    delete ctx;
    delete backend;
}

// exp401: shape signature of a graph: everything that can select another pipeline variant (op, types, extents, strides of the
// dst and the first two sources, the first op params); over-inclusion only costs one more collecting pass
static uint64_t ggml_d3d11_graph_signature(const ggml_cgraph * cgraph) {
    uint64_t sig = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { sig = (sig ^ v) * 1099511628211ull; };
    mix((uint64_t) cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        mix((uint64_t) n->op | ((uint64_t) n->type << 16) | ((uint64_t) ggml_is_empty(n) << 32));
        for (int d = 0; d < GGML_MAX_DIMS; d++) {
            mix((uint64_t) n->ne[d]);
        }
        mix((uint64_t) n->nb[1]);
        for (int k = 0; k < 4; k++) {
            mix((uint64_t) (uint32_t) n->op_params[k]);
        }
        for (int s = 0; s < 2; s++) {
            const ggml_tensor * x = n->src[s];
            if (x != nullptr) {
                mix((uint64_t) x->type | ((uint64_t) x->ne[0] << 8) | ((uint64_t) x->ne[1] << 40));
                mix((uint64_t) x->ne[2] * 31 + (uint64_t) x->ne[3]);
                mix((uint64_t) x->nb[0] * 131 + (uint64_t) x->nb[1]);
            }
        }
    }
    return sig;
}

// exp1631: GGML_D3D11_MANY_READBACKS=0 = one copy and one wait per read
static bool ggml_d3d11_many_reads() {
    static const char * e  = getenv("GGML_D3D11_MANY_READBACKS");
    static const bool   on = e ? atoi(e) != 0 : true;
    return on;
}

// graphs of the same shape at the same place read back the same places; a wrong guess costs one copy, never a wrong value
static uint64_t ggml_d3d11_graph_key(const ggml_cgraph * cgraph) {
    if (cgraph->n_nodes == 0) {
        return 0;
    }
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    mix((uint64_t) cgraph->n_nodes);
    for (const ggml_tensor * t : { cgraph->nodes[0], cgraph->nodes[cgraph->n_nodes - 1] }) {
        mix((uint64_t) (uintptr_t) t->buffer);
        mix((uint64_t) (uintptr_t) t->data);
        mix((uint64_t) t->op);
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            mix((uint64_t) t->ne[i]);
        }
    }
    return h ? h : 1;
}

// places copied behind the last graph that nobody read are dropped; then the list for the graph that starts now
static void ggml_d3d11_tail_begin(d3d11_device_ctx & dev, const ggml_cgraph * cgraph) {
    dev.tail_valid = false;
    dev.tail_reads.clear();
    auto it = dev.graph_reads.find(dev.graph_key);
    if (it != dev.graph_reads.end()) {
        auto & v = it->second;
        v.erase(std::remove_if(v.begin(), v.end(), [](const d3d11_device_ctx::host_read & r) { return !r.used; }), v.end());
    }
    if (dev.graph_reads.size() > 1024) {
        dev.graph_reads.clear();
    }
    dev.graph_key = ggml_d3d11_many_reads() ? ggml_d3d11_graph_key(cgraph) : 0;
    it = dev.graph_reads.find(dev.graph_key);
    if (it != dev.graph_reads.end()) {
        dev.tail_reads = it->second;
        for (auto & r : it->second) {
            r.used = false;
        }
    }
}

static ggml_status ggml_backend_d3d11_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto *             ctx = (ggml_backend_d3d11_context *) backend->context;
    d3d11_device_ctx & dev = *ctx->dev;
    D3D11_LOG_DEBUG("graph_compute(%d nodes)\n", cgraph->n_nodes);

    std::lock_guard<std::recursive_mutex> lock(dev.mutex);
    const double t0 = ggml_d3d11_time_us();
    const double submit0 = dev.t_submit_us, wait0 = dev.t_wait_us;
    ggml_d3d11_tail_begin(dev, cgraph);
    ggml_d3d11_begin(dev, true);
    if (dev.compute_sigs.insert(ggml_d3d11_graph_signature(cgraph)).second || dev.n_graphs < 4) {
        // a graph of a new shape (exp401: signature, not node count): find the pipelines it needs first and compile the missing ones in parallel
        dev.collecting = true;
        for (int i = 0; i < cgraph->n_nodes;) {
            i += ggml_d3d11_encode_nodes(dev, cgraph, i);
        }
        dev.collecting = false;
        ggml_d3d11_build_pipeline_jobs(dev);
    }
    dev.last_graph_nodes = cgraph->n_nodes;
    for (int i = 0; i < cgraph->n_nodes;) {
        i += ggml_d3d11_encode_nodes(dev, cgraph, i);
    }
    for (const auto & r : dev.tail_reads) {
        const D3D11_BOX box = { (UINT) r.off, 0, 0, (UINT) (r.off + r.size), 1, 1 };
        dev.ctx->CopySubresourceRegion(dev.tail_buf.get(), 0, (UINT) r.dst, 0, 0, r.res, 0, &box);
    }
    ggml_d3d11_submit_and_wait(dev);
    dev.tail_valid = true;
    dev.n_graphs++;
    dev.n_nodes += cgraph->n_nodes;
    dev.t_graph_us += ggml_d3d11_time_us() - t0;
    dev.t_graph_submit_us += dev.t_submit_us - submit0;
    dev.t_graph_wait_us += dev.t_wait_us - wait0;
    return GGML_STATUS_SUCCESS;
}


/* exp388: load-time shader exploration (user idea 2026-10-13: "during loading the new model start the full graph exploration,
 * mark all missing shaders, compile them N at a time so N threads are used, not 1").
 * llama.cpp's scheduler splits the worst-case pp and tg graphs while the llama_context is created and calls graph_optimize for
 * every split, before any graph_compute. The tensors of such a graph have no d3d11 buffer (intermediates: none; split inputs:
 * another backend's buffer), so for this pass they get a temporary dummy buffer, the collecting pass runs (dispatches are
 * no-ops while collecting), the tensors are restored, and every missing pipeline is built in ONE parallel batch.
 * GGML_D3D11_NO_PREFETCH=1 turns it off. The graph itself is not changed. */
static void ggml_backend_d3d11_buffer_free_buffer(ggml_backend_buffer_t buffer);

struct d3d11_prefetch_saved {
    ggml_tensor *          t;
    ggml_backend_buffer_t  buffer;
    void *                 data;
};

struct d3d11_prefetch_state {
    ggml_backend_buffer_t                 dummy = nullptr;
    std::vector<d3d11_prefetch_saved>     saved;
    std::unordered_set<const ggml_tensor *> seen;
    size_t                                off = 0;
};

static bool ggml_d3d11_is_d3d11_buffer(const ggml_tensor * t) {
    return t->buffer != nullptr && t->buffer->iface.free_buffer == ggml_backend_d3d11_buffer_free_buffer;
}

static void ggml_d3d11_prefetch_patch(d3d11_prefetch_state & st, ggml_tensor * t) {
    if (t == nullptr || !st.seen.insert(t).second) {
        return;
    }
    ggml_tensor * vs = t->view_src;
    if (vs != nullptr) {
        ggml_d3d11_prefetch_patch(st, vs);
    }
    if (ggml_d3d11_is_d3d11_buffer(t)) {
        return;
    }
    st.saved.push_back({ t, t->buffer, t->data });
    if (vs != nullptr) {
        t->buffer = vs->buffer;                                  // real or dummy, as the base tensor has it now
        t->data   = (char *) vs->data + t->view_offs;
    } else {
        t->buffer = st.dummy;
        t->data   = (char *) d3d11_ptr_base + st.off;
        st.off    = (st.off + ((ggml_nbytes(t) + 255) & ~(size_t) 255)) & 0x0FFFFFFF;   // distinct, 256-aligned, inside 256 MiB
    }
}

static void ggml_backend_d3d11_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph,
                                              struct ggml_backend_graph_optimize_params * params) {
    GGML_UNUSED(params);
    // exp1568: products with the same input next to each other, so that they share a dispatch (exp1566)
    static const char * hoist_env = getenv("GGML_D3D11_MV_GROUP");
    const bool hoist = hoist_env ? atoi(hoist_env) != 0 : ((ggml_backend_d3d11_context *) backend->context)->dev->vendor_id == 0x1ed5;
    if (hoist && cgraph != nullptr && !((ggml_backend_d3d11_context *) backend->context)->dev->no_fuse) {
        ggml_d3d11_hoist_mul_mats(cgraph);
    }
    if (cgraph == nullptr || cgraph->n_nodes == 0 || getenv("GGML_D3D11_NO_PREFETCH") != nullptr) {
        return;
    }
    auto *             bctx = (ggml_backend_d3d11_context *) backend->context;
    d3d11_device_ctx & dev  = *bctx->dev;
    std::lock_guard<std::recursive_mutex> lock(dev.mutex);
    if (dev.recording || dev.collecting) {
        return;
    }

    // exp398: the same graph shape cannot need a new pipeline; skip the collecting encode pass (CPU cost per re-split graph)
    {
        uint64_t sig = 1469598103934665603ull;
        auto mix = [&](uint64_t v) { sig = (sig ^ v) * 1099511628211ull; };
        mix((uint64_t) cgraph->n_nodes);
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * n = cgraph->nodes[i];
            mix((uint64_t) n->op | ((uint64_t) n->type << 16) | ((uint64_t) ggml_is_empty(n) << 32));
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                mix((uint64_t) n->ne[d]);
            }
            for (int s = 0; s < 2; s++) {
                const ggml_tensor * x = n->src[s];
                if (x != nullptr) {
                    mix((uint64_t) x->type | ((uint64_t) x->ne[0] << 8) | ((uint64_t) x->ne[1] << 40));
                    mix((uint64_t) x->ne[2] * 31 + (uint64_t) x->ne[3]);
                }
            }
        }
        if (!dev.prefetch_sigs.insert(sig).second) {
            return;
        }
    }

    ggml_backend_d3d11_buffer_context dctx;
    dctx.dev  = bctx->dev;
    dctx.va   = 1ull << 20;
    dctx.size = D3D11_MAX_BUFFER_BYTES;
    ggml_backend_buffer dummy_buffer = {};
    dummy_buffer.context             = &dctx;
    dummy_buffer.size                = dctx.size;

    d3d11_prefetch_state st;
    st.dummy = &dummy_buffer;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_empty(node)) {
            continue;
        }
        ggml_d3d11_prefetch_patch(st, node);
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            ggml_d3d11_prefetch_patch(st, node->src[s]);
        }
    }

    const size_t before = dev.pipelines.size();
    dev.recording  = true;   // ggml_d3d11_begin without the profiler query; nothing is submitted
    dev.collecting = true;
    for (int i = 0; i < cgraph->n_nodes;) {
        i += ggml_d3d11_encode_nodes(dev, cgraph, i);
    }
    dev.collecting = false;
    dev.recording  = false;
    dev.bind_end.clear();
    for (auto it = st.saved.rbegin(); it != st.saved.rend(); ++it) {
        it->t->buffer = it->buffer;
        it->t->data   = it->data;
    }
    const size_t jobs = dev.pipeline_jobs.size();
    ggml_d3d11_build_pipeline_jobs(dev);
    if (getenv("GGML_D3D11_DEBUG") != nullptr || dev.pipelines.size() != before) {
        // straight to stderr like the compile progress line: llama-bench / llama-cli hide log levels below error
        fprintf(stderr, "\nggml_d3d11: prefetch: %d nodes, %zu new pipelines (%zu jobs queued)\n", cgraph->n_nodes,
                dev.pipelines.size() - before, jobs);
        fflush(stderr);
    }
}

static ggml_backend_i ggml_backend_d3d11_i = {
    /* .get_name                = */ ggml_backend_d3d11_name,
    /* .free                    = */ ggml_backend_d3d11_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_d3d11_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ ggml_backend_d3d11_graph_optimize,
};

static ggml_guid_t ggml_backend_d3d11_guid(void) {
    static ggml_guid guid = { 0xd3, 0xd1, 0x2b, 0xac, 0x4e, 0x6d, 0x47, 0x1a,
                              0x9c, 0x0f, 0x8a, 0x21, 0x5b, 0x77, 0xe0, 0x39 };
    return &guid;
}

/* GGML Backend Buffer Interface */

static void ggml_backend_d3d11_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_d3d11_buffer_context *) buffer->context;
    if (ctx->dev) {
        std::lock_guard<std::recursive_mutex> lock(ctx->dev->mutex);
        ctx->dev->graph_reads.clear();   // exp1631: they name the buffer that goes away
        ctx->dev->tail_reads.clear();
        ctx->dev->graph_key  = 0;
        ctx->dev->tail_valid = false;
    }
    delete ctx;
}

static void * ggml_backend_d3d11_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return d3d11_ptr_base;
}

// exp396: the part holding logical byte `abs`, the offset inside it and how many bytes of the request fit before the next part
static void ggml_d3d11_seg_locate(const ggml_backend_d3d11_buffer_context * ctx, size_t abs, size_t want,
                                  d3d11_res *& part, size_t & part_off, size_t & n) {
    if (ctx->parts.empty()) {
        part = ctx->res.get();
        part_off = abs;
        n = want;
        return;
    }
    const size_t pi = abs / ctx->part_stride;
    GGML_ASSERT(pi < ctx->parts.size());
    part     = ctx->parts[pi].get();
    part_off = abs - pi * ctx->part_stride;
    n        = std::min(want, ctx->part_stride - part_off);
}

static void ggml_backend_d3d11_buffer_memset_range(ggml_backend_d3d11_buffer_context * ctx, size_t offset, size_t size, uint8_t value) {
    size_t done = 0;
    while (done < size) {
        d3d11_res * part = nullptr;
        size_t      po = 0, n = 0;
        ggml_d3d11_seg_locate(ctx, offset + done, size - done, part, po, n);
        ggml_d3d11_buffer_memset(*ctx->dev, ctx->parts.empty() ? ctx->va : part->GetGPUVirtualAddress(), po, n, value);
        done += n;
    }
}

static void ggml_backend_d3d11_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_d3d11_buffer_context *) buffer->context;
    ggml_backend_d3d11_buffer_memset_range(ctx, ggml_d3d11_tensor_offset(tensor) + offset, size, value);
}

static void ggml_backend_d3d11_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto *             ctx = (ggml_backend_d3d11_buffer_context *) buffer->context;
    d3d11_device_ctx & dev = *ctx->dev;
    if (size == 0) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(dev.mutex);
    dev.tail_valid = false;   // exp1631
    const double t0         = ggml_d3d11_time_us();
    const size_t dst_offset = ggml_d3d11_tensor_offset(tensor) + offset;
    size_t       done       = 0;
    while (done < size) {
        d3d11_res * part = nullptr;
        size_t      po = 0, pn = 0;
        ggml_d3d11_seg_locate(ctx, dst_offset + done, size - done, part, po, pn);
        const size_t n   = std::min(pn, (size_t) D3D11_STAGING_SIZE);
        D3D11_BOX    box = { (UINT) po, 0, 0, (UINT) (po + n), 1, 1 };
        dev.ctx->UpdateSubresource(part->buf.get(), 0, &box, (const char *) data + done, 0, 0);
        done += n;
        // UpdateSubresource only queues the copy; a whole model queued at once ran as one 2.8 s burst at the first
        // submit on Iris Xe (Ministral 3B), past the 2 s Windows GPU timeout (DEVICE_HUNG). Run it in bounded parts.
        dev.bytes_unflushed += n;
        if (dev.bytes_unflushed >= D3D11_UPLOAD_WAIT_BYTES && !dev.recording) {
            ggml_d3d11_begin(dev, true);
            ggml_d3d11_submit_and_wait(dev);
        }
    }
    dev.n_set_tensor++;
    dev.bytes_set += size;
    dev.t_set_us += ggml_d3d11_time_us() - t0;
}

static void ggml_backend_d3d11_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto *             ctx = (ggml_backend_d3d11_buffer_context *) buffer->context;
    d3d11_device_ctx & dev = *ctx->dev;
    if (size == 0) {
        return;
    }
    std::lock_guard<std::recursive_mutex> lock(dev.mutex);

    if (!dev.readback_buf) {
        D3D11_BUFFER_DESC desc = {};
        desc.ByteWidth         = (UINT) D3D11_STAGING_SIZE;
        desc.Usage             = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags    = D3D11_CPU_ACCESS_READ;
        ggml_d3d11_check(dev.device->CreateBuffer(&desc, nullptr, dev.readback_buf.put()), "CreateBuffer (readback)");
    }

    const double t0         = ggml_d3d11_time_us();
    const size_t src_offset = ggml_d3d11_tensor_offset(tensor) + offset;
    if (dev.graph_key != 0 && ctx->parts.empty()) {   // exp1631
        ID3D11Buffer * res   = ctx->res->buf.get();
        auto &         reads = dev.graph_reads[dev.graph_key];
        size_t         end   = 0;
        bool           known = false;
        for (size_t i = 0; i < reads.size() && !known; i++) {
            auto & r = reads[i];
            end      = std::max(end, r.dst + r.size);
            if (r.res != res || src_offset < r.off || src_offset + size > r.off + r.size) {
                continue;
            }
            r.used = known = true;
            if (dev.tail_valid && i < dev.tail_reads.size()) {
                D3D11_MAPPED_SUBRESOURCE m = {};
                ggml_d3d11_check(dev.ctx->Map(dev.tail_buf.get(), 0, D3D11_MAP_READ, 0, &m), "Map (readback, tail)");
                memcpy(data, (const char *) m.pData + r.dst + (src_offset - r.off), size);
                dev.ctx->Unmap(dev.tail_buf.get(), 0);
                dev.n_get_tensor++;
                dev.n_tail_hit++;
                dev.bytes_get += size;
                dev.t_get_us += ggml_d3d11_time_us() - t0;
                return;
            }
        }
        end = (end + 255) & ~(size_t) 255;
        if (!known && reads.size() < 64 && end + size <= D3D11_TAIL_SIZE) {
            if (!dev.tail_buf) {
                D3D11_BUFFER_DESC desc = {};
                desc.ByteWidth         = (UINT) D3D11_TAIL_SIZE;
                desc.Usage             = D3D11_USAGE_STAGING;
                desc.CPUAccessFlags    = D3D11_CPU_ACCESS_READ;
                ggml_d3d11_check(dev.device->CreateBuffer(&desc, nullptr, dev.tail_buf.put()), "CreateBuffer (readback, tail)");
            }
            reads.push_back({ res, src_offset, size, end, true });
        }
    }
    size_t       done       = 0;
    while (done < size) {
        d3d11_res * part = nullptr;
        size_t      po = 0, pn = 0;
        ggml_d3d11_seg_locate(ctx, src_offset + done, size - done, part, po, pn);
        const size_t n   = std::min(pn, (size_t) D3D11_STAGING_SIZE);
        D3D11_BOX    box = { (UINT) po, 0, 0, (UINT) (po + n), 1, 1 };
        dev.ctx->CopySubresourceRegion(dev.readback_buf.get(), 0, 0, 0, 0, part->buf.get(), 0, &box);
        D3D11_MAPPED_SUBRESOURCE m = {};
        ggml_d3d11_check(dev.ctx->Map(dev.readback_buf.get(), 0, D3D11_MAP_READ, 0, &m), "Map (readback)");
        memcpy((char *) data + done, m.pData, n);
        dev.ctx->Unmap(dev.readback_buf.get(), 0);
        ggml_d3d11_print_debug(dev);
        done += n;
    }
    dev.n_get_tensor++;
    dev.bytes_get += size;
    dev.t_get_us += ggml_d3d11_time_us() - t0;
}
static void ggml_backend_d3d11_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_d3d11_buffer_context *) buffer->context;
    ggml_backend_d3d11_buffer_memset_range(ctx, 0, ctx->size, value);
}

static ggml_backend_buffer_i ggml_backend_d3d11_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_d3d11_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_d3d11_buffer_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ ggml_backend_d3d11_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_d3d11_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_d3d11_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_d3d11_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

/* GGML Backend Buffer Type Interface */

static const char * ggml_backend_d3d11_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    auto * dev = (d3d11_device_ctx *) buft->context;
    return dev->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_d3d11_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * dev = (d3d11_device_ctx *) buft->context;
    std::lock_guard<std::recursive_mutex> lock(dev->mutex);

    // one binding alignment of slack past the end: quant blocks that end mid-word are read as whole words
    const size_t alloc_size = std::max((size_t) D3D11_BINDING_ALIGNMENT,
                                       (size + D3D11_BINDING_ALIGNMENT - 1) & ~((size_t) D3D11_BINDING_ALIGNMENT - 1))
                              + D3D11_BINDING_ALIGNMENT;
    com_ptr<d3d11_res> res = ggml_d3d11_create_buffer(*dev, alloc_size, D3D11_HEAP_TYPE_DEFAULT, nullptr);
    if (!res) {
        return nullptr;
    }
    auto * ctx = new ggml_backend_d3d11_buffer_context();
    ctx->res  = res;
    ctx->va   = res->GetGPUVirtualAddress();
    ctx->size = alloc_size;
    ctx->dev  = ggml_d3d11_shared_dev(dev);
    return ggml_backend_buffer_init(buft, ggml_backend_d3d11_buffer_interface, ctx, size);
}
// exp396: one segmented weight = one ggml buffer of several resources, each holding whole rows (<= D3D11_SEG_PART_BYTES)
static ggml_backend_buffer_t ggml_backend_d3d11_buffer_type_alloc_segmented(ggml_backend_buffer_type_t buft, const ggml_tensor * t) {
    auto * dev = (d3d11_device_ctx *) buft->context;
    std::lock_guard<std::recursive_mutex> lock(dev->mutex);
    const size_t rb   = t->nb[1];
    const size_t rows = (size_t) t->ne[1];
    const size_t rpp  = std::max<size_t>(1, D3D11_SEG_PART_BYTES / rb);
    auto * ctx        = new ggml_backend_d3d11_buffer_context();
    ctx->dev          = ggml_d3d11_shared_dev(dev);
    ctx->part_stride  = rpp * rb;
    for (size_t r0 = 0; r0 < rows; r0 += rpp) {
        const size_t bytes = std::min(rpp, rows - r0) * rb;
        const size_t alloc = std::max((size_t) D3D11_BINDING_ALIGNMENT, (bytes + D3D11_BINDING_ALIGNMENT - 1) & ~((size_t) D3D11_BINDING_ALIGNMENT - 1)) +
                             D3D11_BINDING_ALIGNMENT;
        com_ptr<d3d11_res> res = ggml_d3d11_create_buffer(*dev, alloc, D3D11_HEAP_TYPE_DEFAULT, nullptr);
        if (!res) {
            delete ctx;   // releases the parts made so far
            return nullptr;
        }
        ctx->parts.push_back(res);
    }
    ctx->res  = ctx->parts[0];
    ctx->va   = ctx->res->GetGPUVirtualAddress();
    ctx->size = rows * rb;
    GGML_LOG_INFO("ggml_d3d11: weight %s (%zu MiB, %zu rows) held in %zu parts of up to %zu rows\n", t->name,
                  ggml_nbytes(t) >> 20, rows, ctx->parts.size(), rpp);
    return ggml_backend_buffer_init(buft, ggml_backend_d3d11_buffer_interface, ctx, GGML_PAD(ggml_nbytes(t), D3D11_BINDING_ALIGNMENT));
}

// like the default planner of ggml-backend.cpp (tensors packed into buffers of at most max_size), except that a segmented
// weight gets a buffer of its own
static ggml_backend_buffer_t ggml_backend_d3d11_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n) {
    struct item { size_t size; int first, last; bool seg; };
    std::vector<item> plan;
    const size_t align    = ggml_backend_buft_get_alignment(buft);
    const size_t max_size = ggml_backend_buft_get_max_size(buft);
    size_t       cur      = 0;
    int          first    = 0;
    for (int i = 0; i < n; i++) {
        const ggml_tensor * t = tensors[i];
        size_t this_size = 0;
        bool   seg       = false;
        if (t->data == nullptr && t->view_src == nullptr) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
            seg       = ggml_d3d11_seg_weight(t);
        }
        if (seg) {
            if (cur > 0) {
                plan.push_back({ cur, first, i, false });
            }
            plan.push_back({ this_size, i, i + 1, true });
            cur   = 0;
            first = i + 1;
            continue;
        }
        if (this_size == 0 && cur == 0 && !plan.empty() && first == i) {
            plan.back().last = i + 1;   // a view right after a segmented weight
            first            = i + 1;
            continue;
        }
        if (cur > 0 && cur + this_size > max_size) {
            plan.push_back({ cur, first, i, false });
            cur   = this_size;
            first = i;
        } else {
            cur += this_size;
        }
    }
    if (cur > 0) {
        plan.push_back({ cur, first, n, false });
    }
    std::vector<ggml_backend_buffer_t> buffers;
    for (const item & it : plan) {
        ggml_backend_buffer_t buffer = it.seg ? ggml_backend_d3d11_buffer_type_alloc_segmented(buft, tensors[it.first])
                                              : ggml_backend_buft_alloc_buffer(buft, it.size);
        ggml_tensor * failed = nullptr;
        if (buffer == nullptr) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), it.size);
        } else {
            struct ggml_tallocr ta = ggml_tallocr_new(buffer);
            for (int j = it.first; j < it.last && failed == nullptr; j++) {
                ggml_tensor * t = tensors[j];
                if (t->data == nullptr) {
                    if (t->view_src == nullptr) {
                        if (ggml_tallocr_alloc(&ta, t) != GGML_STATUS_SUCCESS) {
                            failed = t;
                        }
                    } else if (t->buffer == nullptr) {
                        if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                            failed = t;
                        }
                    }
                } else if (t->view_src != nullptr && t->buffer == nullptr) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        failed = t;
                    }
                }
            }
            if (failed != nullptr) {
                GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, failed->name);
            }
        }
        if (buffer == nullptr || failed != nullptr) {
            if (buffer != nullptr) {
                ggml_backend_buffer_free(buffer);
            }
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return nullptr;
        }
        buffers.push_back(buffer);
    }
    if (buffers.empty()) {
        return nullptr;
    }
    return buffers.size() == 1 ? buffers[0] : ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

static size_t ggml_backend_d3d11_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return D3D11_BINDING_ALIGNMENT;
}

static size_t ggml_backend_d3d11_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    auto * dev = (d3d11_device_ctx *) buft->context;
    return dev->max_alloc;
}

/* GGML Backend Device Interface */

static const char * ggml_backend_d3d11_device_get_name(ggml_backend_dev_t dev) {
    auto * ctx = (d3d11_device_ctx *) dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_d3d11_device_get_description(ggml_backend_dev_t dev) {
    auto * ctx = (d3d11_device_ctx *) dev->context;
    return ctx->desc.c_str();
}

static void ggml_backend_d3d11_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    auto * ctx = (d3d11_device_ctx *) dev->context;
    *total     = ctx->caps.uma ? ctx->shared_mem : ctx->dedicated_mem;
    *free      = *total;
    com_ptr<IDXGIAdapter3> adapter3;
    if (SUCCEEDED(ctx->adapter->QueryInterface(IID_PPV_ARGS(adapter3.put())))) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
        // LOCAL is the segment that carries the budget on both kinds of adapter: dedicated VRAM on a
        // discrete card, and the share of system memory the driver grants on a UMA one. NON_LOCAL is
        // the system-memory fallback of a discrete card and reads back as a zero budget on UMA, which
        // made an integrated GPU report no free memory at all.
        const DXGI_MEMORY_SEGMENT_GROUP group = DXGI_MEMORY_SEGMENT_GROUP_LOCAL;
        if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, group, &info))) {
            *free = info.Budget > info.CurrentUsage ? (size_t) (info.Budget - info.CurrentUsage) : 0;
            if (info.Budget > 0) {
                *total = (size_t) info.Budget;
            }
        }
    }
}

static enum ggml_backend_dev_type ggml_backend_d3d11_device_get_type(ggml_backend_dev_t dev) {
    auto * ctx = (d3d11_device_ctx *) dev->context;
    return ctx->caps.uma ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_d3d11_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_d3d11_device_get_name(dev);
    props->description = ggml_backend_d3d11_device_get_description(dev);
    props->type        = ggml_backend_d3d11_device_get_type(dev);
    ggml_backend_d3d11_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
    };
}

static ggml_backend_t ggml_backend_d3d11_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    auto * dev_ctx = (d3d11_device_ctx *) dev->context;

    auto * ctx = new ggml_backend_d3d11_context();
    ctx->dev   = ggml_d3d11_shared_dev(dev_ctx);
    ctx->name  = dev_ctx->name;

    auto * backend = new ggml_backend();
    *backend       = {
        /* .guid      = */ ggml_backend_d3d11_guid(),
        /* .interface = */ ggml_backend_d3d11_i,
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };
    return backend;
}

static ggml_backend_buffer_type_t ggml_backend_d3d11_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto * ctx = (d3d11_device_ctx *) dev->context;
    return &ctx->buft;
}

static bool ggml_backend_d3d11_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_d3d11_buffer_type_get_name && buft->device == dev;
}

// exp1105: true when an op with an f16 dst will take a whole-word (no atomics) store path
static bool ggml_d3d11_f16_word_ok(const ggml_tensor * op) {
    const size_t h = sizeof(uint16_t);
    const bool   strides_even = (op->nb[1] / h) % 2 == 0 && (op->nb[2] / h) % 2 == 0 && (op->nb[3] / h) % 2 == 0;
    if (op->op != GGML_OP_SET_ROWS && op->view_src != nullptr && (op->view_offs / h) % 2 != 0) {
        return false;
    }
    switch (op->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return ggml_nelements(op) % 2 == 0;
        case GGML_OP_SET_ROWS:
            return true;   // part 6: word path or two parity passes
        case GGML_OP_ROPE: {
            const int n_dims = ((const int32_t *) op->op_params)[1];
            const int mode   = ((const int32_t *) op->op_params)[2];
            const int n_offs = ((const int32_t *) op->op_params)[15];
            return op->src[0]->ne[0] % 4 == 0 && n_offs % 4 == 0 &&
                   (mode == GGML_ROPE_TYPE_VISION ? n_dims % 2 == 0 : n_dims % 4 == 0) && strides_even;
        }
        default:
            return false;
    }
}

// weight scale of a product: full precision, f32 result. GGML_D3D11_NO_MM_SCALE=1 leaves such products to the CPU
static bool ggml_d3d11_scale_ok(const ggml_tensor * op) {
    static const bool no_scale = getenv("GGML_D3D11_NO_MM_SCALE") != nullptr;
    const ggml_tensor * scale = ggml_get_src_scale(op, 0);
    if (!scale && !ggml_get_src_scale(op, 1)) {
        return true;
    }
    return !no_scale && op->type == GGML_TYPE_F32 && ggml_nelements(op) <= UINT32_MAX && (!scale || scale->type == GGML_TYPE_F32);
}

static bool ggml_d3d11_supports_op(d3d11_device_ctx * ctx, const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    // exp1105: on a GPU where atomic f16 stores crash the box, every f16 result must be written as whole words
    if (ctx->f16_atomic_unsafe && op->type == GGML_TYPE_F16 && ggml_d3d11_f16_words(*ctx) && op->op != GGML_OP_NONE &&
        op->op != GGML_OP_VIEW && op->op != GGML_OP_RESHAPE && op->op != GGML_OP_PERMUTE &&
        op->op != GGML_OP_TRANSPOSE && !ggml_d3d11_f16_word_ok(op)) {
        return false;
    }

    if (!ctx->disable_ops.empty() && op->op != GGML_OP_NONE && op->op != GGML_OP_VIEW &&
        op->op != GGML_OP_RESHAPE && op->op != GGML_OP_PERMUTE && op->op != GGML_OP_TRANSPOSE) {
        const std::string name = std::string(",") + ggml_op_name(op->op) + ",";
        // ALL keeps SET_ROWS, otherwise the KV cache cannot be allocated on this device at all
        const bool all = ctx->disable_ops == ",ALL," && op->op != GGML_OP_SET_ROWS;
        if (all || ctx->disable_ops.find(name) != std::string::npos) {
            return false;
        }
    }

    auto type_ok = [&](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_I32 || (t == GGML_TYPE_F16 && ctx->caps.native_16bit);
    };

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_RESHAPE:
            return true;
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            return (type_ok(op->type) && type_ok(src0->type)) ||
                   (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_BF16 && ggml_nelements(op) <= UINT32_MAX) ||
                   (op->type == GGML_TYPE_BF16 && src0->type == GGML_TYPE_F32 && ggml_nelements(op) <= UINT32_MAX) ||
                   ggml_d3d11_cpy_dequant_type(src0, op) || ggml_d3d11_cpy_quantize_type(src0, op) ||
                   (ggml_d3d11_cpy_raw_type(ctx->caps, src0, op) && ggml_nelements(op) <= UINT32_MAX);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   src0->type == op->type && src1->type == op->type &&
                   (ggml_is_contiguous(op) || (op->type == GGML_TYPE_F32 && ggml_are_same_stride(src0, op)));
        case GGML_OP_SCALE:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32;
        case GGML_OP_SET_ROWS:
            if (ggml_d3d11_quantize_dst_qk(op->type)) {
                // rows are quantized in place: contiguous dst, contiguous source rows
                return (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) && (src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32) &&
                       ggml_is_contiguous(op) && src0->nb[0] == ggml_type_size(src0->type) && op->ne[0] % ggml_d3d11_quantize_dst_qk(op->type) == 0 &&
                       ggml_nbytes(op) < (1ull << 31);
            }
            // f32 or f16 rows into f32, f16 or bf16; the 16-bit types need native 16-bit shader ops
            return (op->type == GGML_TYPE_F32 || ((op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16) && ctx->caps.native_16bit)) &&
                   (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   (src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);
        case GGML_OP_MUL_MAT:
            {
                // weight / activation scales (ggml_mul_mat_ext: src[2] / src[3]; NVFP4 and F8_E4M3 always have one): exp1634
                if (!ggml_d3d11_scale_ok(op)) {
                    return false;
                }
                // mat-vec kernel, any column count in chunks of 4; contiguous rows required
                const bool quant = ggml_is_quantized(src0->type);
                return ggml_d3d11_mul_mat_vec_type(src0->type) &&
                       (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) && op->type == GGML_TYPE_F32 &&
                       src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == ggml_type_size(src1->type) &&
                       (quant ? src0->ne[0] % 256 == 0 || (src0->ne[0] % 32 == 0 && src0->ne[0] % ggml_blck_size(src0->type) == 0)
                              : (src0->ne[0] % 4 == 0 || (src0->nb[1] % ggml_type_size(src0->type) == 0 && src0->nb[2] % ggml_type_size(src0->type) == 0 &&
                                              src0->nb[3] % ggml_type_size(src0->type) == 0 &&
                                              src1->nb[1] % ggml_type_size(src1->type) == 0 && src1->nb[2] % ggml_type_size(src1->type) == 0 &&
                                              src1->nb[3] % ggml_type_size(src1->type) == 0 && ggml_nelements(op) <= UINT32_MAX)));
            }
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            // rows up to 1024 use the rank kernel, longer rows a bitonic network (TOP_K via a scratch buffer)
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
                   ggml_is_contiguous_rows(src0) && src0->ne[0] <= (1 << 22) &&
                   (op->op == GGML_OP_ARGSORT || (size_t) ggml_nrows(src0) * src0->ne[0] * 4 <= ((size_t) 1 << 30));
        case GGML_OP_REPEAT:
            return src0->type == op->type && !ggml_is_quantized(op->type) && op->type != GGML_TYPE_I64 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_IM2COL:
            return src1->type == GGML_TYPE_F32 && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                   ggml_is_contiguous(op) && ggml_nelements(op) <= UINT32_MAX && ggml_nelements(src1) <= UINT32_MAX;
        case GGML_OP_IM2COL_3D:
            {
                // IC comes from op_params, not from a shape, so it has to be sane before N is derived from it
                const int32_t ic = ggml_get_op_params_i32(op, 9);
                if (ggml_nelements(op) == 0) {
                    return true;   // N = 0 (fewer than IC input channels): an empty result, like Vulkan
                }
                return src1->type == GGML_TYPE_F32 && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                       src1->nb[0] == sizeof(float) && ggml_is_contiguous(op) &&
                       ic > 0 && src1->ne[3] % ic == 0 &&
                       ggml_nelements(op) <= UINT32_MAX && ggml_nelements(src1) <= UINT32_MAX;
            }
        case GGML_OP_POOL_2D: {
            const ggml_op_pool pool = (ggml_op_pool) ggml_get_op_params_i32(op, 0);
            return op->type == GGML_TYPE_F32 && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16) &&
                   (pool == GGML_OP_POOL_AVG || pool == GGML_OP_POOL_MAX) && ggml_is_contiguous(op) &&
                   src0->nb[0] == ggml_type_size(src0->type) && ggml_nelements(op) <= UINT32_MAX;
        }
        case GGML_OP_UPSCALE: {
            const int32_t mode_flags = ggml_get_op_params_i32(op, 0);
            const int32_t mode       = mode_flags & 0xFF;
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   (mode == GGML_SCALE_MODE_NEAREST || mode == GGML_SCALE_MODE_BILINEAR || mode == GGML_SCALE_MODE_BICUBIC) &&
                   ggml_nelements(op) <= UINT32_MAX && ggml_nelements(src0) <= UINT32_MAX;
        }
        case GGML_OP_FILL:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && ggml_is_contiguous(op) &&
                   ggml_nbytes(op) < (1ull << 30);
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(src0);
        case GGML_OP_SUM:
            // one scalar out; the kernel accumulates in f32 where the CPU uses f64
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_scalar(op) &&
                   ggml_is_contiguous_rows(src0) && ggml_nelements(src0) <= UINT32_MAX;
        case GGML_OP_ARGMAX:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous_rows(src0) && ggml_is_contiguous(op);
        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_ROLL:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_are_same_shape(src0, op);
        case GGML_OP_PAD:
            // dst is addressed by a flat index, as the CPU does; src keeps its strides
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_PAD_REFLECT_1D:
            // reflection may not read past the far edge of the source row
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_get_op_params_i32(op, 0) < src0->ne[0] && ggml_get_op_params_i32(op, 1) < src0->ne[0];
        case GGML_OP_TIMESTEP_EMBEDDING:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_SOLVE_TRI:
            // A, B and X are indexed with n and k directly, so their rows must be packed
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(op);
        case GGML_OP_OUT_PROD:
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_GET_REL_POS:
            return src0->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16 && ctx->caps.native_16bit &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_ADD_REL_POS:
            return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
                   ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_GROUP_NORM:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_are_same_shape(src0, op);
        case GGML_OP_DIAG:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_POOL_1D: {
            const ggml_op_pool pool = (ggml_op_pool) ggml_get_op_params_i32(op, 0);
            return op->type == GGML_TYPE_F32 && (src0->type == GGML_TYPE_F32 ||
                   (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   (pool == GGML_OP_POOL_AVG || pool == GGML_OP_POOL_MAX) &&
                   src0->nb[0] == ggml_type_size(src0->type) && op->nb[0] == sizeof(float);
        }
        case GGML_OP_CUMSUM:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_TRI:
            return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
        case GGML_OP_COUNT_EQUAL:
            // the count goes into the low word of the i64 result, so it must fit in 32 bits
            return src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32 &&
                   op->type == GGML_TYPE_I64 && ggml_is_scalar(op) &&
                   ggml_are_same_shape(src0, src1) && ggml_is_contiguous_rows(src0) &&
                   ggml_is_contiguous_rows(src1) && ggml_nelements(src0) <= UINT32_MAX;
        case GGML_OP_LEAKY_RELU:
            return src0->type == op->type &&
                   (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   src0->nb[0] == ggml_type_size(op->type) && op->nb[0] == ggml_type_size(op->type);
        case GGML_OP_SET:
        case GGML_OP_ACC:
            // the CPU asserts the same: src0 and dst are contiguous and the same shape
            return ((src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) ||
                    (op->op == GGML_OP_SET && src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32 &&
                     op->type == GGML_TYPE_I32)) &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) && ggml_are_same_shape(src0, op) &&
                   src1->nb[0] == sizeof(float);
        case GGML_OP_ADD_ID:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_I32 && ggml_is_contiguous(src1) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_MUL_MAT_ID:
            {
                if (!ggml_d3d11_scale_ok(op)) {
                    return false;
                }
                const ggml_tensor * ids = op->src[2];
                const bool quant = ggml_is_quantized(src0->type);
                return ggml_d3d11_mul_mat_vec_type(src0->type) && src1->type == GGML_TYPE_F32 &&
                       op->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
                       src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == sizeof(float) &&
                       (quant ? src0->ne[0] % 256 == 0 || (src0->ne[0] % 32 == 0 && src0->ne[0] % ggml_blck_size(src0->type) == 0)
                              : (src0->ne[0] % 4 == 0 || (src0->nb[1] % ggml_type_size(src0->type) == 0 && src0->nb[2] % ggml_type_size(src0->type) == 0 &&
                                              src1->nb[1] % 4 == 0 && src1->nb[2] % 4 == 0 && ids->nb[1] % 4 == 0 &&
                                              op->nb[1] % 4 == 0 && op->nb[2] % 4 == 0 && ggml_nelements(op) <= UINT32_MAX)));
            }
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   (!src1 || src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) &&
                   (!op->src[2] || op->src[2]->type == GGML_TYPE_F32);
        case GGML_OP_GATED_DELTA_NET:
            {
                // replay of pending words (op param 1 = n_pend, src[6..8] + n_rep, speculative decoding): exp1623
                static const bool no_replay = getenv("GGML_D3D11_NO_GDN_REPLAY") != nullptr;
                if (op->src[6]) {
                    for (int i = 6; i < 9; i++) {
                        if (no_replay || ctx->max_uavs < 11 || op->src[i]->type != GGML_TYPE_F32 || op->src[i]->nb[0] != sizeof(float)) {
                            return false;
                        }
                    }
                    if (op->src[9]->type != GGML_TYPE_I32) {
                        return false;
                    }
                }
                // f32 everywhere, rows of S_v (a multiple of 4, <= 512) elements, q/k head size equal to S_v
                const ggml_tensor * v = op->src[2];
                bool ok = op->type == GGML_TYPE_F32 && v->ne[0] % 4 == 0 && v->ne[0] <= 512 &&
                          op->src[0]->ne[0] == v->ne[0] && op->src[1]->ne[0] == v->ne[0] &&
                          ggml_nelements(op) <= UINT32_MAX;
                for (int i = 0; i < 6; i++) {
                    ok = ok && op->src[i]->type == GGML_TYPE_F32 && op->src[i]->nb[0] == sizeof(float);
                }
                return ok;
            }
        case GGML_OP_SSM_CONV:
            // same layout requirements as the CPU kernel
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) &&
                   src0->nb[1] == src0->ne[0] * sizeof(float) && src1->nb[1] == src1->ne[0] * sizeof(float) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_OPT_STEP_ADAMW:
            {
                // the update is indexed flat, so every operand must be contiguous and the same shape
                const bool adamw = op->op == GGML_OP_OPT_STEP_ADAMW;
                const ggml_tensor * p = adamw ? op->src[4] : op->src[2];
                bool ok = src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                          p && p->type == GGML_TYPE_F32 &&
                          ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(p) &&
                          ggml_are_same_shape(src0, src1) &&
                          ggml_nelements(p) == (adamw ? 7 : 2) && ggml_nelements(src0) <= UINT32_MAX;
                if (ok && adamw) {
                    for (int i = 2; i <= 3; i++) {
                        ok = ok && op->src[i] && op->src[i]->type == GGML_TYPE_F32 &&
                             ggml_is_contiguous(op->src[i]) && ggml_are_same_shape(src0, op->src[i]);
                    }
                }
                return ok;
            }
        case GGML_OP_SILU_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(op) &&
                   ggml_are_same_shape(src1, op) && ggml_are_same_shape(src1, src0) &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_REPEAT_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   // dst is what repeats up to src0, the same direction the CPU asserts
                   ggml_can_repeat(op, src0) && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_RMS_NORM_BACK:
            // rows are addressed by nb[1..3], so only the rows themselves have to be packed
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   ggml_are_same_shape(src0, op) && ggml_are_same_shape(src0, src1);
        case GGML_OP_SOFT_MAX_BACK:
            {
                // the kernel indexes rows flat, and it has no ALiBi slope
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
                return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                       max_bias == 0.0f &&
                       ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(op) &&
                       ggml_are_same_shape(src0, op) && ggml_are_same_shape(src1, op);
            }
        case GGML_OP_CROSS_ENTROPY_LOSS:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_scalar(op) &&
                   ggml_are_same_shape(src0, src1);
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2] && op->src[2]->type == GGML_TYPE_F32 && ggml_is_scalar(src0) &&
                   ggml_is_contiguous(src1) && ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op) &&
                   ggml_are_same_shape(src1, op->src[2]) && ggml_are_same_shape(src1, op);
        case GGML_OP_IM2COL_BACK:
            // src1 is only read for its shape, so its type does not matter here
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_get_op_params_i32(op, 0) > 0 && ggml_get_op_params_i32(op, 1) > 0 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(op) && src0->nb[0] == sizeof(float) &&
                   src0->ne[0] == op->ne[0] && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_DSV4_HC_PRE:
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->ne[0] == src0->ne[0] && op->ne[1] == src0->ne[2] &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_TOP_K_MASK: {
            // exp1385: dst is a fresh f16/f32 tensor like the mask; the f16 cells are written through 32-bit atomics (any n_kv)
            const ggml_tensor * tk = op->src[1];
            const ggml_tensor * sc = op->src[2];
            const ggml_tensor * bl = op->src[3];
            const ggml_tensor * ex = op->src[4];
            return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) && src0->type == op->type &&
                   src0->nb[0] == ggml_type_size(src0->type) && op->nb[0] == ggml_type_size(op->type) &&
                   tk->type == GGML_TYPE_I32 && (!sc || sc->type == GGML_TYPE_F32) && (!bl || bl->type == GGML_TYPE_I32) &&
                   (!ex || ex->type == GGML_TYPE_I32) && ggml_nelements(op) <= UINT32_MAX && ggml_nbytes(op) <= UINT32_MAX &&
                   ggml_nbytes(src0) <= UINT32_MAX && ggml_nbytes(tk) <= UINT32_MAX && (!sc || ggml_nbytes(sc) <= UINT32_MAX) &&
                   (!bl || ggml_nbytes(bl) <= UINT32_MAX) && (!ex || ggml_nbytes(ex) <= UINT32_MAX);
        }
        case GGML_OP_DSV4_HC_POST:
            {
                const ggml_tensor * p = op->src[2];
                const ggml_tensor * c = op->src[3];
                return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                       p->type == GGML_TYPE_F32 && (!c || c->type == GGML_TYPE_F32) &&
                       op->ne[0] == src0->ne[0] && op->ne[1] == src1->ne[1] && op->ne[2] == src0->ne[1] &&
                       ggml_nelements(op) <= UINT32_MAX;
            }
        case GGML_OP_DSV4_HC_COMB:
            // the kernel fixes hc at 4, exactly as the CPU reference does
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 && op->ne[0] == 4 && op->ne[1] == 4 &&
                   op->ne[2] == src0->ne[1] && src1->ne[0] >= 3 && ggml_get_op_params_i32(op, 1) > 0 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                // the mask is f16 whatever K is, so this op always needs 16 bit loads
                const ggml_tensor * w = op->src[2];
                const ggml_tensor * m = op->src[3];
                return ctx->caps.native_16bit && op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                       (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_BF16 ||
                        ((src1->type == GGML_TYPE_Q8_0 || src1->type == GGML_TYPE_Q4_0 || src1->type == GGML_TYPE_Q4_1 ||
                          src1->type == GGML_TYPE_Q5_0 || src1->type == GGML_TYPE_Q5_1 || src1->type == GGML_TYPE_IQ4_NL) &&
                         src1->ne[0] % 32 == 0)) &&
                       w->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F16 &&
                       op->nb[0] == sizeof(float) && src0->nb[0] == sizeof(float) &&
                       src1->nb[0] == ggml_type_size(src1->type) && w->nb[0] == sizeof(float) &&
                       m->nb[0] == sizeof(ggml_fp16_t) &&
                       op->ne[0] == src1->ne[2] && op->ne[1] == src0->ne[2] && op->ne[2] == 1 &&
                       op->ne[3] == src0->ne[3] && m->ne[3] > 0 &&
                       ggml_nelements(op) <= UINT32_MAX;
            }
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                // every tensor is indexed flat, exactly as the CPU kernels do
                const int n_src  = op->op == GGML_OP_RWKV_WKV7 ? 7 : (op->op == GGML_OP_RWKV_WKV6 ? 6 : 5);
                const ggml_tensor * state = op->src[n_src - 1];
                const int64_t T      = op->src[1]->ne[2];
                const int64_t heads  = op->src[1]->ne[1];
                const int64_t n_seqs = state->ne[1];
                bool ok = op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
                for (int i = 0; i < n_src; i++) {
                    ok = ok && op->src[i] && op->src[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[i]);
                }
                ok = ok && heads > 0 && n_seqs > 0 && op->ne[0] % heads == 0 && T % n_seqs == 0 &&
                     ggml_nelements(op) <= UINT32_MAX;
                return ok;
            }
        case GGML_OP_CONV_2D:
            return op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   src0->ne[2] == src1->ne[2] && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_CONV_3D:
            {
                // C and OC come from op_params rather than a shape, so check them against the tensors
                const int32_t c_in  = ggml_get_op_params_i32(op, 9);
                const int32_t c_out = ggml_get_op_params_i32(op, 11);
                return op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                       (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                       ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                       c_in > 0 && c_out > 0 && src0->ne[3] == (int64_t) c_in * c_out &&
                       src1->ne[3] % c_in == 0 && op->ne[3] % c_out == 0 &&
                       ggml_nelements(op) <= UINT32_MAX;
            }
        case GGML_OP_CONV_TRANSPOSE_2D:
            // Cin is walked across both inputs, so the kernel's ne[3] must match src1's ne[2]
            return op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == sizeof(float) &&
                   op->nb[0] == sizeof(float) && src0->ne[3] == src1->ne[2] &&
                   ggml_get_op_params_i32(op, 0) > 0 && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_COL2IM_1D:
            // f32, bf16 (raw word access), or f16 with emulated 16-bit access
            return op->type == src0->type && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
                   ggml_get_op_params_i32(op, 1) > 0 && ggml_get_op_params_i32(op, 0) > 0 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_CONV_TRANSPOSE_1D:
            // the gather walks Cin across both inputs, so the kernel's Cin count must match src1's rows
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   src0->nb[0] == sizeof(float) && src1->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                   src0->ne[2] == src1->ne[1] && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                   ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_CONV_2D_DW:
            {
                // WHCN (all contiguous) or CWHN (channels-last: element stride C, packed rows and batches, kernel [C, KW, KH])
                const bool types_ok = op->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                                      (src0->type == GGML_TYPE_F32 || (src0->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                                      ggml_nelements(op) <= UINT32_MAX;
                if (ggml_is_contiguous(src1)) {
                    return types_ok && ggml_is_contiguous(src0) && ggml_is_contiguous(op);
                }
                auto cwhn_packed = [](const ggml_tensor * t, int64_t c) {
                    const size_t ts = ggml_type_size(t->type);
                    return t->nb[2] == ts && t->nb[0] == c * ts && t->nb[1] == t->ne[0] * t->nb[0] &&
                           (t->ne[3] == 1 || t->nb[3] == t->ne[1] * t->nb[1]);
                };
                const int64_t ch = src1->ne[2];
                const size_t  ks = ggml_type_size(src0->type);
                return types_ok && ggml_is_contiguous_channels(src1) && cwhn_packed(src1, ch) && cwhn_packed(op, ch) &&
                       src0->ne[3] == ch && src0->nb[3] == ks && src0->nb[0] == ch * ks && src0->nb[1] == src0->ne[0] * src0->nb[0];
            }
        case GGML_OP_SSM_SCAN:
            {
                // one thread per (sequence, head, dim); the rows it indexes directly must be packed
                const ggml_tensor * dt  = op->src[2];
                const ggml_tensor * A   = op->src[3];
                const ggml_tensor * B   = op->src[4];
                const ggml_tensor * C   = op->src[5];
                const ggml_tensor * ids = op->src[6];
                const int64_t nc = src0->ne[0];
                const int64_t nr = src0->ne[1];
                const int64_t nh = src1->ne[1];
                const int64_t ng = B->ne[1];
                bool ok = op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                          dt->type == GGML_TYPE_F32 && A->type == GGML_TYPE_F32 && B->type == GGML_TYPE_F32 &&
                          C->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32;
                ok = ok && ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) && dt->nb[0] == sizeof(float) &&
                     src1->nb[1] == nr * sizeof(float) && A->nb[1] == A->ne[0] * sizeof(float) &&
                     B->nb[1] == nc * sizeof(float) && C->nb[1] == nc * sizeof(float);
                // every stride is passed in float units, and the flat job index is 32 bit
                ok = ok && ng != 0 && nh % ng == 0 && ggml_nelements(op) <= UINT32_MAX;
                return ok;
            }
        case GGML_OP_CONCAT:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                    op->type == GGML_TYPE_I8 || op->type == GGML_TYPE_I16 || op->type == GGML_TYPE_I64 ||
                    op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 || op->type == GGML_TYPE_Q5_1 ||
                    op->type == GGML_TYPE_Q8_0) && src0->type == op->type &&
                   src1->type == op->type && ggml_nelements(op) <= UINT32_MAX;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                // K/V row lists (ggml_flash_attn_ext_rows): contiguous I32 [n_cols, n_slices]
                if (op->src[5] != nullptr && (op->src[5]->type != GGML_TYPE_I32 || !ggml_is_contiguous(op->src[5]))) {
                    return false;
                }
                // attention bias, dense or indexed (ggml_flash_attn_ext_set_bias: src[6] bias, src[7] indices) is not implemented
                if (ggml_flash_attn_ext_has_bias(op)) {
                    return false;
                }
                // f32/f16 KV, f16 mask, head sizes up to 576 and multiples of 4; contiguous rows and a contiguous dst
                const ggml_tensor * k = op->src[1];
                const ggml_tensor * v = op->src[2];
                const ggml_tensor * m = op->src[3];
                const ggml_tensor * s = op->src[4];
                auto kv_ok = [](const ggml_tensor * t) {
                    if (ggml_d3d11_fa_block_name(t->type)) {
                        return t->ne[0] <= 576 && t->ne[0] % 32 == 0 && t->nb[1] % ggml_type_size(t->type) == 0 &&
                               t->nb[2] % ggml_type_size(t->type) == 0 && t->nb[3] % ggml_type_size(t->type) == 0;
                    }
                    return (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) && t->nb[0] == ggml_type_size(t->type) &&
                           t->ne[0] <= 576 && t->ne[0] % 4 == 0;
                };
                return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src0->nb[0] == sizeof(float) &&
                       kv_ok(k) && kv_ok(v) && (!m || (m->type == GGML_TYPE_F16 && m->nb[0] == 2)) &&
                       (!s || s->type == GGML_TYPE_F32) && ggml_is_contiguous(op);
            }
        case GGML_OP_ROPE:
        // ROPE_BACK is the same rotation with the sine negated, and DeepSeek-V4-Flash uses it in its
        // forward graph, so it is not a training-only op
        case GGML_OP_ROPE_BACK:
            return (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                   src0->type == op->type && src1->type == GGML_TYPE_I32 && src0->ne[0] % 2 == 0 &&
                   (!op->src[2] || op->src[2]->type == GGML_TYPE_F32);
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU: case GGML_GLU_OP_GEGLU: case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_GEGLU_ERF: case GGML_GLU_OP_GEGLU_QUICK: case GGML_GLU_OP_SWIGLU_CLAMP:
                    return (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_F16 && ctx->caps.native_16bit)) &&
                           src0->type == op->type && (!src1 || src1->type == op->type);
                case GGML_GLU_OP_SWIGLU_OAI:
                    return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && (!src1 || src1->type == GGML_TYPE_F32);
                default:
                    return false;
            }
        case GGML_OP_UNARY:
            // the kernel writes dst densely: refuse in-place on a non-contiguous view
            return ggml_d3d11_unary_supported(ggml_get_unary_op(op)) && src0->type == op->type && ggml_is_contiguous(op) &&
                   (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_F16 && ctx->caps.native_16bit));
        case GGML_OP_CLAMP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
            return src0->type == op->type && ggml_is_contiguous(op) &&
                   (op->type == GGML_TYPE_F32 || (op->type == GGML_TYPE_F16 && ctx->caps.native_16bit));
        case GGML_OP_GET_ROWS:
            if (src1->type != GGML_TYPE_I32) {
                return false;
            }
            switch (src0->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:
                    return op->type == GGML_TYPE_F32;
                case GGML_TYPE_I32:
                    return op->type == GGML_TYPE_I32;
                default:
                    // quantized sources go through the dequant paths of the matrix-vector kernel
                    return ggml_is_quantized(src0->type) && ggml_d3d11_mul_mat_vec_type(src0->type) &&
                           op->type == GGML_TYPE_F32 && op->ne[0] % ggml_blck_size(src0->type) == 0;
            }
        default:
            return false;
    }
}

static bool ggml_backend_d3d11_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    auto *     ctx = (d3d11_device_ctx *) dev->context;
    // AMD (R9700): flash attention with a big V head gave wrong values (the same DXBC was right on Intel and the MTT S80).
    // Cause found in exp1046/exp1047: the COMBINE pass kept float4 acc[DV / 4] per thread; split per 4 output values,
    // every head size passes on the R9700 (V head 512 398/398, whole group 4970/4970), so AMD has no limit any more.
    // GGML_D3D11_FA_AMD=0 restores the old limit (V head >= 192 refused), =2 the v0.4.3 one (V head > 256 refused).
    static const int fa_amd_env = [] { const char * e = getenv("GGML_D3D11_FA_AMD"); return e ? atoi(e) : -1; }();
    const int64_t fa_amd_max_dv = fa_amd_env == 0 ? 191 : fa_amd_env == 2 ? 256 : INT64_MAX;
    const bool amd_fa = ctx->vendor_id == 0x1002 && op->op == GGML_OP_FLASH_ATTN_EXT && op->src[2]->ne[0] > fa_amd_max_dv;
    // a tensor over the raw view limit cannot be bound; the model loader then keeps such a weight in host memory
    // The loader's probe of a weight (zero-size buffer) uses 512 columns, so the result of an output layer with 262144 tokens or more
    // is over the limit there. The weight belongs on the GPU all the same (exp389: 11 -> 71 t/s): generation asks for a few rows only.
    // A graph that really holds such a result (the reserve pass at -ub 512) runs these nodes on the CPU.
    const bool probe = op->op == GGML_OP_MUL_MAT && op->src[0]->buffer != nullptr && op->src[0]->buffer->size == 0;
    bool too_big = !probe && ggml_nbytes(op) > D3D11_MAX_TENSOR_BYTES && !(op->op == GGML_OP_NONE && ggml_d3d11_seg_weight(op) && (op->data == nullptr || ggml_d3d11_seg_ctx(op) != nullptr));   // exp399/403: a segmented weight leaf, or an unplaced one (the no_alloc fit pass of llama-completion)
    const bool seg_mm = ggml_d3d11_seg_mul_mat_ok(op);   // exp396: src0 of this MUL_MAT may be held in segments
    for (int i = 0; i < GGML_MAX_SRC && op->src[i]; i++) {
        if (i == 0 && seg_mm) {
            continue;
        }
        const ggml_tensor * t = op->src[i]->view_src ? op->src[i]->view_src : op->src[i];
        too_big = too_big || ggml_nbytes(t) > D3D11_MAX_TENSOR_BYTES;
    }
    // a device with a smaller single-buffer limit (Zhaoxin, exp1465): no tensor over it, segmented or not
    if (ctx->max_buffer < D3D11_MAX_BUFFER_BYTES + 256) {
        too_big = too_big || (!probe && ggml_nbytes(op) + 2 * D3D11_BINDING_ALIGNMENT > ctx->max_buffer);
        for (int i = 0; i < GGML_MAX_SRC && op->src[i]; i++) {
            const ggml_tensor * t = op->src[i]->view_src ? op->src[i]->view_src : op->src[i];
            too_big = too_big || ggml_nbytes(t) + 2 * D3D11_BINDING_ALIGNMENT > ctx->max_buffer;
        }
    }
    // exp1151: Zhaoxin ZX C-960 (0x1d17): packed types (bf16, f8, quantized) gave NaN / wrong values or crashed in CPY, CONT,
    // GET_ROWS, ADD (exp1147/exp1149/exp1150); only f32/f16/i32/i64 tensors stay on the GPU, plus MUL_MAT weights that passed (exp1150).
    // GGML_D3D11_ZX_MASK=0 turns it off.
    static const bool zx_mask_env = [] { const char * e = getenv("GGML_D3D11_ZX_MASK"); return !e || atoi(e) != 0; }();
    bool zx_bad = false;
    if (ctx->vendor_id == 0x1d17 && zx_mask_env && op->op != GGML_OP_NONE && op->op != GGML_OP_VIEW && op->op != GGML_OP_RESHAPE &&
        op->op != GGML_OP_PERMUTE && op->op != GGML_OP_TRANSPOSE) {
        auto plain = [](ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_I32 || t == GGML_TYPE_I64; };   // I64 = SET_ROWS index (KV cache)
        auto mm_ok = [](ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_BF16; };
        const bool is_mm = op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID;
        zx_bad = !plain(op->type);
        for (int i = 0; i < GGML_MAX_SRC && op->src[i]; i++) {
            zx_bad = zx_bad || !(plain(op->src[i]->type) || (i == 0 && is_mm && mm_ok(op->src[i]->type)));
        }
    }
    const bool ok  = !amd_fa && !too_big && !zx_bad && ggml_d3d11_supports_op(ctx, op);
    if (!ok && ctx->stats) {
        std::string key = ggml_op_desc(op);
        for (int i = 0; i < GGML_MAX_SRC && op->src[i]; i++) {
            key += (i == 0 ? " " : ",");
            key += ggml_type_name(op->src[i]->type);
        }
        key += std::string(" -> ") + ggml_type_name(op->type);
        std::lock_guard<std::mutex> lock(ctx->rejected_mutex);
        ctx->rejected[key]++;
    }
    return ok;
}

static struct ggml_backend_device_i ggml_backend_d3d11_device_i = {
    /* .get_name             = */ ggml_backend_d3d11_device_get_name,
    /* .get_description      = */ ggml_backend_d3d11_device_get_description,
    /* .get_memory           = */ ggml_backend_d3d11_device_get_memory,
    /* .get_type             = */ ggml_backend_d3d11_device_get_type,
    /* .get_props            = */ ggml_backend_d3d11_device_get_props,
    /* .init_backend         = */ ggml_backend_d3d11_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_d3d11_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_d3d11_device_supports_op,
    /* .supports_buft        = */ ggml_backend_d3d11_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

/* Registry: adapter enumeration and device initialization */

struct ggml_backend_d3d11_reg_context {
    std::vector<std::shared_ptr<d3d11_device_ctx>> devs;
    std::vector<ggml_backend_device>               devices;
};

static ggml_backend_d3d11_reg_context * g_reg_ctx = nullptr;

static void ggml_d3d11_atexit() {
    if (!g_reg_ctx) {
        return;
    }
    for (auto & dev : g_reg_ctx->devs) {
        if (dev->stats) {
            ggml_d3d11_print_stats(*dev);
        }
    }
}

static std::shared_ptr<d3d11_device_ctx> ggml_d3d11_shared_dev(d3d11_device_ctx * dev) {
    for (auto & d : g_reg_ctx->devs) {
        if (d.get() == dev) {
            return d;
        }
    }
    GGML_ABORT("ggml_d3d11: unknown device context");
}

// Loads a DLL from the folder this backend DLL sits in, then from the normal search path. An application
// that loads the backend from a folder of its own (LM Studio, for one) does not put that folder on the DLL
// search path, so dxcompiler.dll and dxil.dll next to ggml-d3d11.dll would otherwise not be found.
static bool ggml_d3d11_init_device(d3d11_device_ctx & dev, ggml_backend_dev_t ggml_dev) {
    static std::once_flag prewarm_once;
    std::call_once(prewarm_once, ggml_d3d11_prewarm);
    D3D11_FEATURE_DATA_D3D11_OPTIONS2 o2 = {};
    if (SUCCEEDED(dev.device->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS2, &o2, sizeof(o2)))) {
        dev.caps.uma = o2.UnifiedMemoryArchitecture;
    }
    dev.max_uavs = dev.device->GetFeatureLevel() >= D3D_FEATURE_LEVEL_11_1 ? D3D11_MAX_ROOT_UAVS : 8;
    if (const char * env = getenv("GGML_D3D11_MAX_ALLOC_MB")) {
        dev.max_alloc = std::min((size_t) atoll(env) * 1024 * 1024, (size_t) D3D11_MAX_BUFFER_BYTES);
    }
    if (const char * env = getenv("GGML_D3D11_SUBMIT_BATCH")) {
        dev.submit_batch = std::max(1, atoi(env));
    }
    // the test runner passes only GGML_D3D12_* variables, so these two are read under both names
    // exp1475 (C-960, 8 UAVs): fused mat-vec + bias put weight and bias of one buffer into one dispatch, so the weight
    // was copied first (alias copy, 68 % of GPU time, prompt 25.5 s); unfused: prompt 2.3 s, tg 2.76 -> 2.92 t/s.
    // Default off on Zhaoxin; GGML_D3D11_NO_FUSE=0 turns fusion back on there.
    if (const char * env = getenv("GGML_D3D11_NO_FUSE") ? getenv("GGML_D3D11_NO_FUSE") : getenv("GGML_D3D12_NO_FUSE")) {
        dev.no_fuse = strcmp(env, "0") != 0;
    } else if (dev.vendor_id == 0x1d17) {
        dev.no_fuse = true;
    }
    // fixed flash attention work budget per submission (no adaptation); for tests of the chunked path
    if (const char * env = getenv("GGML_D3D11_FA_WORK")) {
        dev.fa_work       = std::max<uint64_t>(1, strtoull(env, nullptr, 10));
        dev.fa_work_fixed = true;
    }
    // exp1465 (C-960, driver 10.17.19.58): any buffer over 256 MiB reads back wrong (also when written by a shader) and
    // UpdateSubresource into it crashes in ZXEDX10_64.dll; 256 MiB exactly is fine. Weight buffers are max_alloc + slack.
    if (dev.vendor_id == 0x1d17) {
        dev.max_buffer = 256ull << 20;
    }
    if (const char * env = getenv("GGML_D3D11_MAX_BUFFER_MB")) {
        dev.max_buffer = std::min((size_t) std::max(1, atoi(env)) << 20, (size_t) D3D11_MAX_BUFFER_BYTES + 256);
    }
    dev.max_alloc = std::min(dev.max_alloc, dev.max_buffer - 2 * D3D11_BINDING_ALIGNMENT);
    if (dev.vendor_id == 0x1d17) {
        dev.mm_tpr_max = 1;   // exp1105 r12: ZX C-960 mat-vec 1.9-5.7x faster with one thread per row (no groupshared reduction)
    }
    // exp1641, exp1647 (ZX C-960): read-only views and dot products in registers
    if (dev.vendor_id == 0x1d17) {
        dev.srv_mode = 2;
        dev.reg_dot  = 1;
    }
    if (const char * env = getenv("GGML_D3D11_SRV")) {
        dev.srv_mode = atoi(env);
    }
    if (const char * env = getenv("GGML_D3D11_REG_DOT")) {
        dev.reg_dot = atoi(env);
    }
    if (dev.vendor_id == 0x8086) {
        dev.mm_tpr_max = 4;   // exp1672: Iris Xe tg64 +59..+74 % over 256 (qwen2.5-0.5b Q4_0 23.2 -> 40.2 t/s); same value as DX12
    }
    if (dev.vendor_id == 0x1ed5) {
        dev.mm_tpr_max = 8;   // exp1678: MTT S80 LFM2.5-1.2B Q8_0 tg64 60.7 -> 69.0 t/s against 256, others equal; same value as DX12
    }
    if (const char * env = getenv("GGML_D3D11_MM_TPR")) {
        dev.mm_tpr_max = (uint32_t) std::max(1, atoi(env));
    }
    if (const char * env = getenv("GGML_D3D11_TILED")) {
        dev.tiled_min_cols = (uint32_t) std::max(0, atoi(env));
        dev.tiled_mmid_min_cols = dev.tiled_min_cols;   // as before exp358: GGML_D3D11_TILED sets both gates
    }
    if (const char * env = getenv("GGML_D3D11_MV_MULTI")) {
        dev.mv_multi = atoi(env) != 0;
    }
    // exp365: dense tiled gate per device x weight type (exp353/358/360 llama-bench sweeps, n = columns). GGML_D3D11_TILED (any value)
    // switches the table off and sets one gate for every type as before.
    // Intel Iris Xe: tiled wins from 5 columns for Q4_0, Q8_0, Q4_K, Q6_K (exp360: tiled 5-17x faster than the multi-column mat-vec from n=5).
    // AMD (R9700): Q6_K wins from 5 (x3.6-6.9); Q4_0 / Q8_0 are even with the multi-column mat-vec below 16, Q4_K loses below 16: default gate.
    if (getenv("GGML_D3D11_TILED") == nullptr) {
        if (dev.vendor_id == 0x8086) {
            for (ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
                dev.tiled_type_cols[t] = 5;
            }
        } else if (dev.vendor_id == 0x1002) {
            dev.tiled_type_cols[GGML_TYPE_Q6_K] = 5;
            dev.tiled_type_cols[GGML_TYPE_F32] = 0x7FFFFFFF;   // exp683: the AMD driver stalls creating the tiled SRC0_F32 pipeline (ACT / Octo hang)
        }
    }
    if (const char * env = getenv("GGML_D3D11_TILED_MMID")) {
        dev.tiled_mmid_min_cols = (uint32_t) std::max(0, atoi(env));
    }
    const char * disable_ops = getenv("GGML_D3D11_DISABLE_OPS") ? getenv("GGML_D3D11_DISABLE_OPS") : getenv("GGML_D3D12_DISABLE_OPS");
    if (const char * env = disable_ops) {
        dev.disable_ops = std::string(",") + env + ",";
        for (char & c : dev.disable_ops) {
            if (c == '.') { c = ','; }
        }
    }

    if (getenv("GGML_D3D11_DEBUG") != nullptr) {
        dev.device->QueryInterface(IID_PPV_ARGS(dev.info.put()));
    }
    D3D11_BUFFER_DESC cb = {};
    cb.ByteWidth         = D3D11_PARAM_SLOT_SIZE;
    cb.Usage             = D3D11_USAGE_DYNAMIC;
    cb.BindFlags         = D3D11_BIND_CONSTANT_BUFFER;
    cb.CPUAccessFlags    = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(dev.device->CreateBuffer(&cb, nullptr, dev.cbuf.put()))) {
        GGML_LOG_ERROR("ggml_d3d11: CreateBuffer (params) failed\n");
        return false;
    }
    D3D11_QUERY_DESC qd = { D3D11_QUERY_EVENT, 0 };
    if (FAILED(dev.device->CreateQuery(&qd, dev.done_query.put()))) {
        GGML_LOG_ERROR("ggml_d3d11: CreateQuery failed\n");
        return false;
    }
    if (getenv("GGML_D3D11_SPIN_WAIT") == nullptr) {
        com_ptr<ID3D11Device5> dev5;
        if (SUCCEEDED(dev.device->QueryInterface(IID_PPV_ARGS(dev5.put()))) &&
            SUCCEEDED(dev.ctx->QueryInterface(IID_PPV_ARGS(dev.ctx4.put()))) &&
            SUCCEEDED(dev5->CreateFence(0, D3D11_FENCE_FLAG_NONE, IID_PPV_ARGS(dev.fence.put())))) {
            dev.fence_event = CreateEventA(nullptr, FALSE, FALSE, nullptr);
        }
        if (!dev.fence_event) {
            dev.fence.reset();
            GGML_LOG_INFO("ggml_d3d11: no D3D11 fence, waiting by polling\n");
        }
    }

    dev.profile = getenv("GGML_D3D11_PROFILE") != nullptr;
    dev.stats   = getenv("GGML_D3D11_STATS") != nullptr || dev.profile;
#ifdef GGML_D3D11_FORCE_STATS
    dev.stats = true;   // exp166: the box runner passes no env vars
#endif
    if (dev.profile) {
        D3D11_QUERY_DESC dq = { D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
        if (FAILED(dev.device->CreateQuery(&dq, dev.prof_disjoint.put()))) {
            dev.profile = false;
        }
    }
    if (dev.stats) {
        static bool registered = false;
        if (!registered) {
            registered = true;
            atexit(ggml_d3d11_atexit);
        }
    }

    dev.buft = {
        /* .iface = */ {
            /* .get_name       = */ ggml_backend_d3d11_buffer_type_get_name,
            /* .alloc_buffer   = */ ggml_backend_d3d11_buffer_type_alloc_buffer,
            /* .alloc_buffer_n = */ ggml_backend_d3d11_buffer_type_alloc_buffer_n,
            /* .get_alignment  = */ ggml_backend_d3d11_buffer_type_get_alignment,
            /* .get_max_size   = */ ggml_backend_d3d11_buffer_type_get_max_size,
            /* .get_alloc_size = */ NULL,
            /* .get_alloc_size_n = */ NULL,
            /* .is_host        = */ NULL,
        },
        /* .device  = */ ggml_dev,
        /* .context = */ &dev,
    };

    GGML_LOG_WARN("ggml_d3d11: %s = %s | Direct3D 11 | driver %s | feature level %x, cs_5_0 | %u UAVs | %s | %zu MiB | build %s %s\n",
                  dev.name.c_str(), dev.desc.c_str(), ggml_d3d11_driver_version(dev.adapter.get()).c_str(),
                  (unsigned) dev.device->GetFeatureLevel(), dev.max_uavs,
                  dev.caps.uma ? "UMA" : "discrete", (dev.caps.uma ? dev.shared_mem : dev.dedicated_mem) / (1024 * 1024),
                  __DATE__, __TIME__);
    return true;
}

static void ggml_d3d11_enumerate(ggml_backend_d3d11_reg_context & reg_ctx, ggml_backend_reg_t reg) {
    // off unless asked for, so that a box with both backends keeps running D3D12 alone.
    // GGML_D3D12_DISABLE turns it on too: with D3D12 off, D3D11 takes its place.
    // A build without the D3D12 backend has it on by default.
#ifndef GGML_D3D11_DEFAULT_ON
    if (getenv("GGML_D3D11_ENABLE") == nullptr && getenv("GGML_D3D12_DISABLE") == nullptr) {
        return;
    }
#endif
    if (getenv("GGML_D3D11_DISABLE") != nullptr) {
        return;
    }
    const bool debug      = getenv("GGML_D3D11_DEBUG") != nullptr;
    const bool allow_warp = getenv("GGML_D3D11_WARP") != nullptr;

    com_ptr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(factory.put())))) {
        GGML_LOG_WARN("ggml_d3d11: CreateDXGIFactory1 failed\n");
        return;
    }
    com_ptr<IDXGIFactory6> factory6;
    factory->QueryInterface(IID_PPV_ARGS(factory6.put()));

    std::vector<com_ptr<IDXGIAdapter1>> adapters;
    for (UINT i = 0;; i++) {
        com_ptr<IDXGIAdapter1> adapter;
        HRESULT hr;
        if (factory6) {
            hr = factory6->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(adapter.put()));
        } else {
            hr = factory->EnumAdapters1(i, adapter.put());
        }
        if (hr == DXGI_ERROR_NOT_FOUND || FAILED(hr)) {
            break;
        }
        adapters.push_back(adapter);
    }
    if (const char * only = getenv("GGML_D3D11_ONLY")) {
        std::vector<com_ptr<IDXGIAdapter1>> kept;
        for (auto & adapter : adapters) {
            DXGI_ADAPTER_DESC1 desc = {};
            adapter->GetDesc1(&desc);
            if (ggml_d3d11_wide_to_utf8(desc.Description).find(only) != std::string::npos) {
                kept.push_back(adapter);
            }
        }
        adapters = std::move(kept);
    }

    for (auto & adapter : adapters) {
        DXGI_ADAPTER_DESC1 desc = {};
        adapter->GetDesc1(&desc);
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && !allow_warp) {
            continue;
        }
        auto dev = std::make_shared<d3d11_device_ctx>();
        const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
        UINT flags = debug ? D3D11_CREATE_DEVICE_DEBUG : 0;
        HRESULT hr = D3D11CreateDevice(adapter.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags, levels, 2,
                                       D3D11_SDK_VERSION, dev->device.put(), nullptr, dev->ctx.put());
        if (FAILED(hr) && debug) {
            GGML_LOG_WARN("ggml_d3d11: debug layer unavailable (install the Graphics Tools feature)\n");
            flags = 0;
            hr = D3D11CreateDevice(adapter.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags, levels, 2,
                                   D3D11_SDK_VERSION, dev->device.put(), nullptr, dev->ctx.put());
        }
        if (FAILED(hr)) {
            // Windows without the 11.1 runtime rejects the list that names 11_1
            hr = D3D11CreateDevice(adapter.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags, levels + 1, 1,
                                   D3D11_SDK_VERSION, dev->device.put(), nullptr, dev->ctx.put());
        }
        if (FAILED(hr)) {
            GGML_LOG_INFO("ggml_d3d11: skipped %s - no feature level 11_0 device (0x%08x)\n",
                          ggml_d3d11_wide_to_utf8(desc.Description).c_str(), (unsigned) hr);
            continue;
        }
        dev->adapter       = adapter;
        dev->desc          = ggml_d3d11_wide_to_utf8(desc.Description);
        dev->vendor_id     = desc.VendorId;
        {
            const char * e = getenv("GGML_D3D11_F16_ATOMIC_UNSAFE");
            dev->f16_atomic_unsafe = e ? atoi(e) != 0 : desc.VendorId == 0x1d17;   // 0x1d17 = Zhaoxin (exp1100)
        }
        dev->dedicated_mem = desc.DedicatedVideoMemory;
        dev->shared_mem    = desc.SharedSystemMemory;
        dev->name          = GGML_D3D11_NAME + std::to_string(reg_ctx.devs.size());
        reg_ctx.devs.push_back(dev);
    }

    reg_ctx.devices.reserve(reg_ctx.devs.size());
    std::vector<std::shared_ptr<d3d11_device_ctx>> kept;
    for (auto & dev : reg_ctx.devs) {
        ggml_backend_device ggml_dev = {
            /* .iface   = */ ggml_backend_d3d11_device_i,
            /* .reg     = */ reg,
            /* .context = */ dev.get(),
        };
        reg_ctx.devices.push_back(ggml_dev);
        if (!ggml_d3d11_init_device(*dev, &reg_ctx.devices.back())) {
            reg_ctx.devices.pop_back();
            continue;
        }
        kept.push_back(dev);
    }
    reg_ctx.devs = std::move(kept);
    for (size_t i = 0; i < reg_ctx.devs.size(); i++) {
        reg_ctx.devs[i]->name = GGML_D3D11_NAME + std::to_string(i);
    }
}
static const char * ggml_backend_d3d11_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_D3D11_NAME;
}

static size_t ggml_backend_d3d11_reg_get_device_count(ggml_backend_reg_t reg) {
    auto * ctx = (ggml_backend_d3d11_reg_context *) reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_d3d11_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto * ctx = (ggml_backend_d3d11_reg_context *) reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return &ctx->devices[index];
}

static const struct ggml_backend_reg_i ggml_backend_d3d11_reg_i = {
    /* .get_name         = */ ggml_backend_d3d11_reg_get_name,
    /* .get_device_count = */ ggml_backend_d3d11_reg_get_device_count,
    /* .get_device       = */ ggml_backend_d3d11_reg_get_device,
    /* .get_proc_address = */ NULL,
};

ggml_backend_reg_t ggml_backend_d3d11_reg() {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    // leaked on purpose: D3D11 objects must not be torn down during static destruction
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_d3d11_reg_i,
        /* .context     = */ nullptr,
    };
    if (g_reg_ctx == nullptr) {
        g_reg_ctx   = new ggml_backend_d3d11_reg_context();
        reg.context = g_reg_ctx;
        ggml_d3d11_enumerate(*g_reg_ctx, &reg);
    }
    return &reg;
}

ggml_backend_t ggml_backend_d3d11_init(int device) {
    ggml_backend_reg_t reg = ggml_backend_d3d11_reg();
    if (device < 0 || (size_t) device >= ggml_backend_reg_dev_count(reg)) {
        return nullptr;
    }
    return ggml_backend_d3d11_device_init_backend(ggml_backend_reg_dev_get(reg, device), nullptr);
}

GGML_BACKEND_DL_IMPL(ggml_backend_d3d11_reg)
