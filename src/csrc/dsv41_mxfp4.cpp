#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define DSV41_USE_ARM_DOTPROD 1
#include <arm_neon.h>
#else
#define DSV41_USE_ARM_DOTPROD 0
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

// ============================================================================
// DeepSeek-V4.1-Flash Portable Dynamic-NUMA MXFP4 + NVMe O_DIRECT Engine
//   - Dynamic Linux NUMA & cpuset auto-discovery (1 / 2 / 4 / 8+ NUMA nodes)
//   - Strict MPOL_BIND + MADV_HUGEPAGE slab allocator when n_phys_nodes > 1
//   - 2-Level Hierarchical NUMA Tree Barrier (eliminates cross-socket bounces)
//   - Fused NUMA-Local Inter-Activation Quantization (single global barrier)
//   - Three-Zone Logical NUMA Pool (8-strip / 4-strip / 2-strip) with
//     bit-compatible cold_experts.bin (18,841,600 B/expert) across all hosts
//   - Hand-tuned ARMv8.2+dotprod NEON kernels + portable x86_64/scalar path
//   - Exact DeepSeek SwiGLU clamp: up in [-limit, +limit], gate <= +limit
//   - Persistent Dual-Channel PrefillFeeder, ColdPrefetchPool & 32-thread EngramPool
// ============================================================================

static constexpr int HIDDEN_DIM = 5120;
static constexpr int INTER_DIM  = 2304;
static constexpr int BLK_SIZE   = 32;
static constexpr int K_BLKS_H   = HIDDEN_DIM / BLK_SIZE; // 160
static constexpr int K_BLKS_I   = INTER_DIM  / BLK_SIZE; // 72
static constexpr int NNODES     = 8;                     // 8 logical strips (fixed binary layout)
static constexpr int MAX_CPN    = 16;

// Logical Zone A (8-strip symmetric)
static constexpr int W13_ROWS_8   = INTER_DIM  / 8; // 288 (= 9 blocks of 32)
static constexpr int W13_STRIPS_8 = W13_ROWS_8 / 4; // 72
static constexpr int W2_ROWS_8    = HIDDEN_DIM / 8; // 640
static constexpr int W2_STRIPS_8  = W2_ROWS_8  / 4; // 160

// Logical Zone B (4-strip on top-4 richest nodes)
static constexpr int W13_ROWS_4   = INTER_DIM  / 4; // 576 (= 18 blocks of 32)
static constexpr int W13_STRIPS_4 = W13_ROWS_4 / 4; // 144
static constexpr int W2_ROWS_4    = HIDDEN_DIM / 4; // 1280
static constexpr int W2_STRIPS_4  = W2_ROWS_4  / 4; // 320

// Logical Zone C (2-strip on top-2 richest nodes)
static constexpr int W13_ROWS_2   = INTER_DIM  / 2; // 1152 (= 36 blocks of 32)
static constexpr int W13_STRIPS_2 = W13_ROWS_2 / 4; // 288
static constexpr int W2_ROWS_2    = HIDDEN_DIM / 2; // 2560
static constexpr int W2_STRIPS_2  = W2_ROWS_2  / 4; // 640

static constexpr int MPOL_BIND = 2;
static constexpr unsigned MPOL_MF_STRICT = 1;
static constexpr unsigned MPOL_MF_MOVE   = 2;

static inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static inline void pin_thread_to_cpu(int cpu_id) {
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

// ============================================================================
// Dynamic Linux NUMA & Cpuset Topology Auto-Discovery
// ============================================================================
struct HostTopology {
    bool discovered = false;
    int max_cpn_cfg = MAX_CPN;
    int reserve_cores_per_node = 0;

    int n_phys = 1;
    int total_avail_cpus = 1;
    int cpn = 1;
    int n_workers = NNODES;
    bool oversubscribed = false;

    std::vector<int> phys_node_ids;
    std::vector<std::vector<int>> phys_cpus;
    int logical_to_phys_idx[NNODES]  = {0, 0, 0, 0, 0, 0, 0, 0};
    int logical_to_phys_node[NNODES] = {0, 0, 0, 0, 0, 0, 0, 0};
    int worker_cpus[NNODES][MAX_CPN];
    int io_cpus[NNODES][4];

    static std::vector<int> parse_id_list(const std::string& text) {
        std::vector<int> out;
        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            while (i < n && (text[i] == ' ' || text[i] == ',' || text[i] == '\n' || text[i] == '\r' || text[i] == '\t')) ++i;
            if (i >= n) break;
            if (text[i] < '0' || text[i] > '9') break;
            int a = 0;
            while (i < n && text[i] >= '0' && text[i] <= '9') { a = a * 10 + (text[i++] - '0'); }
            int b = a;
            if (i < n && text[i] == '-') {
                ++i;
                b = 0;
                while (i < n && text[i] >= '0' && text[i] <= '9') { b = b * 10 + (text[i++] - '0'); }
            }
            for (int v = a; v <= b; ++v) out.push_back(v);
        }
        return out;
    }

    static std::string read_sysfs_line(const std::string& path) {
        std::ifstream f(path);
        if (!f.is_open()) return "";
        std::string line;
        std::getline(f, line);
        return line;
    }

    void discover(bool force = false) {
        if (discovered && !force) return;

        // Honor environment overrides if caller did not explicitly call dsv41_set_cpu_config()
        if (!force) {
            if (const char* env_max = std::getenv("DSV41_MAX_CPN")) {
                int v = std::atoi(env_max);
                if (v >= 1 && v <= MAX_CPN) max_cpn_cfg = v;
            }
            if (const char* env_res = std::getenv("DSV41_RESERVE_CORES_PER_NODE")) {
                int v = std::atoi(env_res);
                if (v >= 0) reserve_cores_per_node = v;
            }
        }

        // Respect container/process CPU affinity mask
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        bool have_mask = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);

        phys_node_ids.clear();
        phys_cpus.clear();
        total_avail_cpus = 0;

        std::string online_nodes_str = read_sysfs_line("/sys/devices/system/node/online");
        std::vector<int> online_nodes = parse_id_list(online_nodes_str);
        for (int nid : online_nodes) {
            std::string cpulist = read_sysfs_line(
                "/sys/devices/system/node/node" + std::to_string(nid) + "/cpulist"
            );
            std::vector<int> cpus = parse_id_list(cpulist);
            std::vector<int> filtered;
            for (int c : cpus) {
                if (!have_mask || (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &allowed))) {
                    filtered.push_back(c);
                }
            }
            if (!filtered.empty()) {
                phys_node_ids.push_back(nid);
                phys_cpus.push_back(std::move(filtered));
                total_avail_cpus += (int)phys_cpus.back().size();
            }
        }

        // Fallback when /sys/devices/system/node is unavailable
        if (phys_node_ids.empty()) {
            std::vector<int> cpus;
            if (have_mask) {
                for (int c = 0; c < CPU_SETSIZE; ++c) {
                    if (CPU_ISSET(c, &allowed)) cpus.push_back(c);
                }
            }
            if (cpus.empty()) {
                long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
                if (ncpu < 1) ncpu = 1;
                for (int c = 0; c < (int)ncpu; ++c) cpus.push_back(c);
            }
            phys_node_ids.push_back(0);
            phys_cpus.push_back(std::move(cpus));
            total_avail_cpus = (int)phys_cpus[0].size();
        }

        n_phys = (int)phys_node_ids.size();

        // Map 8 logical strips across discovered physical NUMA nodes
        std::vector<int> groups_on_p(n_phys, 0);
        std::vector<int> sub_idx_of_logical(NNODES, 0);
        for (int s = 0; s < NNODES; ++s) {
            int p = s % n_phys;
            logical_to_phys_idx[s]  = p;
            logical_to_phys_node[s] = phys_node_ids[p];
            sub_idx_of_logical[s]   = groups_on_p[p]++;
        }

        // Compute uniform CPN across all 8 logical strips without oversubscribing physical cores
        int min_per_group = max_cpn_cfg;
        std::vector<int> compute_cap(n_phys, 1);
        std::vector<int> io_start(n_phys, 0);
        std::vector<int> io_count(n_phys, 1);
        for (int p = 0; p < n_phys; ++p) {
            int avail = (int)phys_cpus[p].size();
            int usable = std::max(1, avail - reserve_cores_per_node);
            int io_rsv = (usable >= 20) ? 4 : ((usable >= 10) ? 2 : 0);
            int comp   = std::max(1, usable - io_rsv);
            compute_cap[p] = comp;
            io_start[p]    = (io_rsv > 0) ? comp : std::max(0, usable - 1);
            io_count[p]    = (io_rsv > 0) ? io_rsv : 1;
            if (groups_on_p[p] > 0) {
                int per_grp = comp / groups_on_p[p];
                if (per_grp < min_per_group) min_per_group = per_grp;
            }
        }

        cpn = std::max(1, std::min(max_cpn_cfg, min_per_group));
        n_workers = NNODES * cpn;
        oversubscribed = (n_workers > total_avail_cpus);

        // Assign exact disjoint CPU IDs to every worker and every IO slot
        for (int s = 0; s < NNODES; ++s) {
            int p = logical_to_phys_idx[s];
            const auto& clist = phys_cpus[p];
            int comp = compute_cap[p];
            int sub  = sub_idx_of_logical[s];
            for (int l = 0; l < MAX_CPN; ++l) {
                int idx = (sub * cpn + l) % comp;
                worker_cpus[s][l] = clist[idx % (int)clist.size()];
            }
            for (int k = 0; k < 4; ++k) {
                int idx = io_start[p] + (k % io_count[p]);
                io_cpus[s][k] = clist[idx % (int)clist.size()];
            }
        }
        discovered = true;
    }

    inline int spin_limit() const {
        return oversubscribed ? 128 : 40000;
    }
    inline int wake_spin_limit() const {
        return oversubscribed ? 256 : 80000;
    }
};

static HostTopology g_topo;

static const int8_t E2M1_X2_LUT[16] __attribute__((aligned(16))) = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

static float FP8_E4M3_LUT[256];
static bool  g_fp8_lut_ready = false;
static void init_fp8_e4m3_lut() {
    if (g_fp8_lut_ready) return;
    for (int i = 0; i < 256; ++i) {
        int sign = (i >> 7) & 1;
        int exp  = (i >> 3) & 0xF;
        int man  = i & 0x7;
        float v;
        if (exp == 15 && man == 7) v = 0.0f;
        else if (exp == 0) v = ldexpf((float)man / 8.0f, -6);
        else v = ldexpf(1.0f + (float)man / 8.0f, exp - 7);
        FP8_E4M3_LUT[i] = sign ? -v : v;
    }
    g_fp8_lut_ready = true;
}

template <int K_BLKS>
struct Strip4 {
    uint8_t w[K_BLKS * 64]; // [blk][row4][16B]
    uint8_t s[K_BLKS * 4];  // [blk][row4]
} __attribute__((aligned(64)));

using Strip4H = Strip4<K_BLKS_H>; // 10,880 B
using Strip4I = Strip4<K_BLKS_I>; //  4,928 B

static constexpr size_t SHARD8_W13_BYTES     = W13_STRIPS_8 * sizeof(Strip4H);
static constexpr size_t SHARD8_W2_BYTES      = W2_STRIPS_8  * sizeof(Strip4I);
static constexpr size_t SHARD8_RAW_BYTES     = 2 * SHARD8_W13_BYTES + SHARD8_W2_BYTES;
static constexpr size_t SHARD8_ALIGNED_BYTES = ((SHARD8_RAW_BYTES + 4095) / 4096) * 4096; // 2,355,200 B
static constexpr size_t EXPERT_COLD_BYTES    = NNODES * SHARD8_ALIGNED_BYTES;             // 18,841,600 B

static constexpr size_t SHARD4_W13_BYTES     = W13_STRIPS_4 * sizeof(Strip4H);
static constexpr size_t SHARD4_W2_BYTES      = W2_STRIPS_4  * sizeof(Strip4I);
static constexpr size_t SHARD4_ALIGNED_BYTES = ((2 * SHARD4_W13_BYTES + SHARD4_W2_BYTES + 4095) / 4096) * 4096;

static constexpr size_t SHARD2_W13_BYTES     = W13_STRIPS_2 * sizeof(Strip4H);
static constexpr size_t SHARD2_W2_BYTES      = W2_STRIPS_2  * sizeof(Strip4I);
static constexpr size_t SHARD2_ALIGNED_BYTES = ((2 * SHARD2_W13_BYTES + SHARD2_W2_BYTES + 4095) / 4096) * 4096;

struct NumaShardPtrs {
    uint8_t* base = nullptr;
    Strip4H* w1   = nullptr;
    Strip4H* w3   = nullptr;
    Strip4I* w2   = nullptr;
};

struct ExpertSlot {
    int32_t layer_id  = -1;
    int32_t expert_id = -1;
    int32_t zone      = 8;
    NumaShardPtrs shards[NNODES];
};

// 2-Level Hierarchical NUMA Barrier (runtime CPN per logical strip)
struct alignas(64) LocalNodeBar {
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<int> phase{0};

    inline bool arrive_local(int& my_phase, int cpn_val) {
        my_phase = phase.load(std::memory_order_relaxed);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == cpn_val - 1) {
            arrived.store(0, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    inline void release_local(int my_phase) {
        phase.store(my_phase + 1, std::memory_order_release);
    }

    inline void wait_local(int my_phase, int spin_lim) {
        int spin = 0;
        while (phase.load(std::memory_order_acquire) == my_phase) {
            if (++spin < spin_lim) cpu_relax();
            else sched_yield();
        }
    }

    inline void barrier_local_only(int cpn_val, int spin_lim) {
        if (cpn_val <= 1) return;
        int p;
        if (arrive_local(p, cpn_val)) release_local(p);
        else wait_local(p, spin_lim);
    }
};

struct HierarchicalBarrier {
    LocalNodeBar nodes[NNODES];
    alignas(64) std::atomic<int> global_arrived{0};
    alignas(64) std::atomic<int> global_phase{0};

    void reset() {
        for (int n = 0; n < NNODES; ++n) {
            nodes[n].arrived.store(0, std::memory_order_relaxed);
            nodes[n].phase.store(0, std::memory_order_relaxed);
        }
        global_arrived.store(0, std::memory_order_relaxed);
        global_phase.store(0, std::memory_order_relaxed);
    }

    inline void wait_all(int node, int cpn_val, int spin_lim) {
        int lp;
        if (nodes[node].arrive_local(lp, cpn_val)) {
            int gp = global_phase.load(std::memory_order_relaxed);
            if (global_arrived.fetch_add(1, std::memory_order_acq_rel) == NNODES - 1) {
                global_arrived.store(0, std::memory_order_relaxed);
                global_phase.store(gp + 1, std::memory_order_release);
            } else {
                int spin = 0;
                while (global_phase.load(std::memory_order_acquire) == gp) {
                    if (++spin < spin_lim) cpu_relax();
                    else sched_yield();
                }
            }
            nodes[node].release_local(lp);
        } else {
            nodes[node].wait_local(lp, spin_lim);
        }
    }
};

// ============================================================================
// Architecture-Specialized & Portable MXFP4 Compute Kernels
// ============================================================================
static inline float ue8m0_weight_scale(uint8_t e) {
    uint32_t bits = (uint32_t)e << 23;
    float v;
    memcpy(&v, &bits, 4);
    return v;
}

#if DSV41_USE_ARM_DOTPROD

static inline void quantize_block32_split(
    const float* __restrict__ xb,
    int8_t* __restrict__ out_eo32,
    float* __restrict__ out_scale
) {
    float32x4_t vmax = vdupq_n_f32(1e-12f);
    for (int j = 0; j < 32; j += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xb + j)));
    }
    float amax = vmaxvq_f32(vmax);
    float s = amax / 127.0f;
    float inv_s = 127.0f / amax;
    *out_scale = s * 0.5f;

    int8_t tmp[32] __attribute__((aligned(16)));
    float32x4_t vinv = vdupq_n_f32(inv_s);
    for (int j = 0; j < 32; j += 16) {
        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 0),  vinv));
        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 4),  vinv));
        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 8),  vinv));
        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 12), vinv));
        int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(tmp + j, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
    }
    int8x16_t t0 = vld1q_s8(tmp);
    int8x16_t t1 = vld1q_s8(tmp + 16);
    vst1q_s8(out_eo32,      vuzp1q_s8(t0, t1));
    vst1q_s8(out_eo32 + 16, vuzp2q_s8(t0, t1));
}

static inline void quantize_act_split_bf16(
    const uint16_t* __restrict__ x_bf16,
    int8_t* __restrict__ x_eo,
    float* __restrict__ x_scale,
    int K_blks
) {
    float tmp[32] __attribute__((aligned(16)));
    for (int b = 0; b < K_blks; ++b) {
        const uint16_t* src = x_bf16 + b * 32;
        for (int j = 0; j < 32; j += 4) {
            uint32x4_t u32 = vshll_n_u16(vld1_u16(src + j), 16);
            vst1q_f32(tmp + j, vreinterpretq_f32_u32(u32));
        }
        quantize_block32_split(tmp, x_eo + b * 32, x_scale + b);
    }
}

static inline void convert_f32_to_bf16_row(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    const uint32x4_t bias = vdupq_n_u32(0x7FFFu);
    const uint32x4_t one  = vdupq_n_u32(1u);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        uint32x4_t u0 = vreinterpretq_u32_f32(vld1q_f32(src + i));
        uint32x4_t u1 = vreinterpretq_u32_f32(vld1q_f32(src + i + 4));
        u0 = vaddq_u32(u0, vaddq_u32(bias, vandq_u32(vshrq_n_u32(u0, 16), one)));
        u1 = vaddq_u32(u1, vaddq_u32(bias, vandq_u32(vshrq_n_u32(u1, 16), one)));
        uint16x4_t h0 = vshrn_n_u32(u0, 16);
        uint16x4_t h1 = vshrn_n_u32(u1, 16);
        vst1q_u16(dst + i, vcombine_u16(h0, h1));
    }
    for (; i < n; ++i) {
        uint32_t u;
        memcpy(&u, src + i, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        dst[i] = (uint16_t)(u >> 16);
    }
}

static inline void mxfp4_dual_w13_b1(
    const Strip4H* __restrict__ st1,
    const Strip4H* __restrict__ st3,
    const int8_t* __restrict__ x_eo,
    const float* __restrict__ x_s,
    float* __restrict__ g_out4,
    float* __restrict__ u_out4
) {
    const int8x16_t vlut = vld1q_s8(E2M1_X2_LUT);
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    const int32x4_t z32 = vdupq_n_s32(0);
    float32x4_t acc_g = vdupq_n_f32(0.0f);
    float32x4_t acc_u = vdupq_n_f32(0.0f);

    const uint8_t* wp1 = st1->w;
    const uint8_t* sp1 = st1->s;
    const uint8_t* wp3 = st3->w;
    const uint8_t* sp3 = st3->s;

    for (int b = 0; b < K_BLKS_H; b += 2) {
        __builtin_prefetch(wp1 + 256, 0, 0);
        __builtin_prefetch(wp3 + 256, 0, 0);
        uint16x8_t s1_16 = vmovl_u8(vld1_u8(sp1));
        uint16x8_t s3_16 = vmovl_u8(vld1_u8(sp3));
        sp1 += 8; sp3 += 8;

        {
            int8x16_t xe = vld1q_s8(x_eo + b * 32);
            int8x16_t xo = vld1q_s8(x_eo + b * 32 + 16);
            float xs = x_s[b];
            uint8x16_t p0 = vld1q_u8(wp1), p1 = vld1q_u8(wp1 + 16), p2 = vld1q_u8(wp1 + 32), p3 = vld1q_u8(wp1 + 48);
            int32x4_t d0 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p0, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(p0, 4)), xo);
            int32x4_t d1 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p1, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(p1, 4)), xo);
            int32x4_t d2 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p2, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(p2, 4)), xo);
            int32x4_t d3 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p3, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(p3, 4)), xo);
            int32x4_t sum4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
            float32x4_t ws4 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(s1_16)), 23));
            acc_g = vfmaq_f32(acc_g, vcvtq_f32_s32(sum4), vmulq_n_f32(ws4, xs));

            uint8x16_t q0 = vld1q_u8(wp3), q1 = vld1q_u8(wp3 + 16), q2 = vld1q_u8(wp3 + 32), q3 = vld1q_u8(wp3 + 48);
            int32x4_t f0 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q0, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(q0, 4)), xo);
            int32x4_t f1 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q1, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(q1, 4)), xo);
            int32x4_t f2 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q2, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(q2, 4)), xo);
            int32x4_t f3 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q3, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(q3, 4)), xo);
            int32x4_t sum4_u = vpaddq_s32(vpaddq_s32(f0, f1), vpaddq_s32(f2, f3));
            float32x4_t ws4_u = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(s3_16)), 23));
            acc_u = vfmaq_f32(acc_u, vcvtq_f32_s32(sum4_u), vmulq_n_f32(ws4_u, xs));
        }
        {
            int8x16_t xe = vld1q_s8(x_eo + (b + 1) * 32);
            int8x16_t xo = vld1q_s8(x_eo + (b + 1) * 32 + 16);
            float xs = x_s[b + 1];
            uint8x16_t p0 = vld1q_u8(wp1 + 64), p1 = vld1q_u8(wp1 + 80), p2 = vld1q_u8(wp1 + 96), p3 = vld1q_u8(wp1 + 112);
            wp1 += 128;
            int32x4_t d0 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p0, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(p0, 4)), xo);
            int32x4_t d1 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p1, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(p1, 4)), xo);
            int32x4_t d2 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p2, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(p2, 4)), xo);
            int32x4_t d3 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p3, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(p3, 4)), xo);
            int32x4_t sum4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
            float32x4_t ws4 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(s1_16)), 23));
            acc_g = vfmaq_f32(acc_g, vcvtq_f32_s32(sum4), vmulq_n_f32(ws4, xs));

            uint8x16_t q0 = vld1q_u8(wp3 + 64), q1 = vld1q_u8(wp3 + 80), q2 = vld1q_u8(wp3 + 96), q3 = vld1q_u8(wp3 + 112);
            wp3 += 128;
            int32x4_t f0 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q0, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(q0, 4)), xo);
            int32x4_t f1 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q1, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(q1, 4)), xo);
            int32x4_t f2 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q2, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(q2, 4)), xo);
            int32x4_t f3 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q3, vmask)), xe), vqtbl1q_s8(vlut, vshrq_n_u8(q3, 4)), xo);
            int32x4_t sum4_u = vpaddq_s32(vpaddq_s32(f0, f1), vpaddq_s32(f2, f3));
            float32x4_t ws4_u = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(s3_16)), 23));
            acc_u = vfmaq_f32(acc_u, vcvtq_f32_s32(sum4_u), vmulq_n_f32(ws4_u, xs));
        }
    }
    vst1q_f32(g_out4, acc_g);
    vst1q_f32(u_out4, acc_u);
}

template <int K_BLKS>
static inline void mxfp4_strip4_b1(
    const Strip4<K_BLKS>* __restrict__ st,
    const int8_t* __restrict__ x_eo,
    const float* __restrict__ x_s,
    float* __restrict__ out4
) {
    const int8x16_t vlut = vld1q_s8(E2M1_X2_LUT);
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    const int32x4_t z32 = vdupq_n_s32(0);
    float32x4_t acc = vdupq_n_f32(0.0f);
    const uint8_t* wp = st->w;
    const uint8_t* sp = st->s;

    for (int b = 0; b < K_BLKS; b += 2) {
        __builtin_prefetch(wp + 256, 0, 0);
        uint16x8_t s16 = vmovl_u8(vld1_u8(sp));
        sp += 8;

        int8x16_t xe0 = vld1q_s8(x_eo + b * 32), xo0 = vld1q_s8(x_eo + b * 32 + 16);
        uint8x16_t p0 = vld1q_u8(wp), p1 = vld1q_u8(wp + 16), p2 = vld1q_u8(wp + 32), p3 = vld1q_u8(wp + 48);
        int32x4_t d0 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p0, vmask)), xe0), vqtbl1q_s8(vlut, vshrq_n_u8(p0, 4)), xo0);
        int32x4_t d1 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p1, vmask)), xe0), vqtbl1q_s8(vlut, vshrq_n_u8(p1, 4)), xo0);
        int32x4_t d2 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p2, vmask)), xe0), vqtbl1q_s8(vlut, vshrq_n_u8(p2, 4)), xo0);
        int32x4_t d3 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(p3, vmask)), xe0), vqtbl1q_s8(vlut, vshrq_n_u8(p3, 4)), xo0);
        int32x4_t sum4_0 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
        float32x4_t ws4_0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(s16)), 23));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4_0), vmulq_n_f32(ws4_0, x_s[b]));

        int8x16_t xe1 = vld1q_s8(x_eo + (b + 1) * 32), xo1 = vld1q_s8(x_eo + (b + 1) * 32 + 16);
        uint8x16_t q0 = vld1q_u8(wp + 64), q1 = vld1q_u8(wp + 80), q2 = vld1q_u8(wp + 96), q3 = vld1q_u8(wp + 112);
        wp += 128;
        int32x4_t f0 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q0, vmask)), xe1), vqtbl1q_s8(vlut, vshrq_n_u8(q0, 4)), xo1);
        int32x4_t f1 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q1, vmask)), xe1), vqtbl1q_s8(vlut, vshrq_n_u8(q1, 4)), xo1);
        int32x4_t f2 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q2, vmask)), xe1), vqtbl1q_s8(vlut, vshrq_n_u8(q2, 4)), xo1);
        int32x4_t f3 = vdotq_s32(vdotq_s32(z32, vqtbl1q_s8(vlut, vandq_u8(q3, vmask)), xe1), vqtbl1q_s8(vlut, vshrq_n_u8(q3, 4)), xo1);
        int32x4_t sum4_1 = vpaddq_s32(vpaddq_s32(f0, f1), vpaddq_s32(f2, f3));
        float32x4_t ws4_1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(s16)), 23));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4_1), vmulq_n_f32(ws4_1, x_s[b + 1]));
    }
    vst1q_f32(out4, acc);
}

template <int K_BLKS, int MB>
static inline void mxfp4_strip4_bm(
    const Strip4<K_BLKS>* __restrict__ st,
    const int8_t* const* __restrict__ x_eo_ptrs,
    const float* const* __restrict__ x_s_ptrs,
    float out_mb4[MB][4]
) {
    const int8x16_t vlut = vld1q_s8(E2M1_X2_LUT);
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    const int32x4_t z32 = vdupq_n_s32(0);
    float32x4_t acc[MB];
    for (int m = 0; m < MB; ++m) acc[m] = vdupq_n_f32(0.0f);
    const uint8_t* wp = st->w;
    const uint8_t* sp = st->s;

    for (int b = 0; b < K_BLKS; b += 2) {
        __builtin_prefetch(wp + 256, 0, 0);
        uint16x8_t s16 = vmovl_u8(vld1_u8(sp));
        sp += 8;
        float32x4_t ws4[2] = {
            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(s16)), 23)),
            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(s16)), 23))
        };
        for (int u = 0; u < 2; ++u) {
            uint8x16_t p0 = vld1q_u8(wp), p1 = vld1q_u8(wp + 16), p2 = vld1q_u8(wp + 32), p3 = vld1q_u8(wp + 48);
            wp += 64;
            int8x16_t w0e = vqtbl1q_s8(vlut, vandq_u8(p0, vmask)), w0o = vqtbl1q_s8(vlut, vshrq_n_u8(p0, 4));
            int8x16_t w1e = vqtbl1q_s8(vlut, vandq_u8(p1, vmask)), w1o = vqtbl1q_s8(vlut, vshrq_n_u8(p1, 4));
            int8x16_t w2e = vqtbl1q_s8(vlut, vandq_u8(p2, vmask)), w2o = vqtbl1q_s8(vlut, vshrq_n_u8(p2, 4));
            int8x16_t w3e = vqtbl1q_s8(vlut, vandq_u8(p3, vmask)), w3o = vqtbl1q_s8(vlut, vshrq_n_u8(p3, 4));
            int blk = b + u;
            for (int m = 0; m < MB; ++m) {
                int8x16_t xe = vld1q_s8(x_eo_ptrs[m] + blk * 32);
                int8x16_t xo = vld1q_s8(x_eo_ptrs[m] + blk * 32 + 16);
                int32x4_t d0 = vdotq_s32(vdotq_s32(z32, w0e, xe), w0o, xo);
                int32x4_t d1 = vdotq_s32(vdotq_s32(z32, w1e, xe), w1o, xo);
                int32x4_t d2 = vdotq_s32(vdotq_s32(z32, w2e, xe), w2o, xo);
                int32x4_t d3 = vdotq_s32(vdotq_s32(z32, w3e, xe), w3o, xo);
                int32x4_t sum4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(sum4), vmulq_n_f32(ws4[u], x_s_ptrs[m][blk]));
            }
        }
    }
    for (int m = 0; m < MB; ++m) vst1q_f32(out_mb4[m], acc[m]);
}

template <int K_BLKS, int MB>
static inline void mxfp4_dual_w13_bm(
    const Strip4<K_BLKS>* __restrict__ st1,
    const Strip4<K_BLKS>* __restrict__ st3,
    const int8_t* const* __restrict__ x_eo_ptrs,
    const float* const* __restrict__ x_s_ptrs,
    float g_out[MB][4],
    float u_out[MB][4]
) {
    const int8x16_t vlut = vld1q_s8(E2M1_X2_LUT);
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    const int32x4_t z32 = vdupq_n_s32(0);
    float32x4_t acc_g[MB], acc_u[MB];
    for (int m = 0; m < MB; ++m) {
        acc_g[m] = vdupq_n_f32(0.0f);
        acc_u[m] = vdupq_n_f32(0.0f);
    }
    const uint8_t* wp1 = st1->w;
    const uint8_t* sp1 = st1->s;
    const uint8_t* wp3 = st3->w;
    const uint8_t* sp3 = st3->s;

    for (int b = 0; b < K_BLKS; b += 2) {
        __builtin_prefetch(wp1 + 256, 0, 0);
        __builtin_prefetch(wp3 + 256, 0, 0);
        uint16x8_t s1_16 = vmovl_u8(vld1_u8(sp1)); sp1 += 8;
        uint16x8_t s3_16 = vmovl_u8(vld1_u8(sp3)); sp3 += 8;
        float32x4_t ws1[2] = {
            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(s1_16)), 23)),
            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(s1_16)), 23))
        };
        float32x4_t ws3[2] = {
            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(s3_16)), 23)),
            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(s3_16)), 23))
        };
        for (int u = 0; u < 2; ++u) {
            int blk = b + u;
            {
                uint8x16_t p0 = vld1q_u8(wp1), p1 = vld1q_u8(wp1 + 16), p2 = vld1q_u8(wp1 + 32), p3 = vld1q_u8(wp1 + 48);
                wp1 += 64;
                int8x16_t w10e = vqtbl1q_s8(vlut, vandq_u8(p0, vmask)), w10o = vqtbl1q_s8(vlut, vshrq_n_u8(p0, 4));
                int8x16_t w11e = vqtbl1q_s8(vlut, vandq_u8(p1, vmask)), w11o = vqtbl1q_s8(vlut, vshrq_n_u8(p1, 4));
                int8x16_t w12e = vqtbl1q_s8(vlut, vandq_u8(p2, vmask)), w12o = vqtbl1q_s8(vlut, vshrq_n_u8(p2, 4));
                int8x16_t w13e = vqtbl1q_s8(vlut, vandq_u8(p3, vmask)), w13o = vqtbl1q_s8(vlut, vshrq_n_u8(p3, 4));
                for (int m = 0; m < MB; ++m) {
                    int8x16_t xe = vld1q_s8(x_eo_ptrs[m] + blk * 32);
                    int8x16_t xo = vld1q_s8(x_eo_ptrs[m] + blk * 32 + 16);
                    float xs = x_s_ptrs[m][blk];
                    int32x4_t d0 = vdotq_s32(vdotq_s32(z32, w10e, xe), w10o, xo);
                    int32x4_t d1 = vdotq_s32(vdotq_s32(z32, w11e, xe), w11o, xo);
                    int32x4_t d2 = vdotq_s32(vdotq_s32(z32, w12e, xe), w12o, xo);
                    int32x4_t d3 = vdotq_s32(vdotq_s32(z32, w13e, xe), w13o, xo);
                    int32x4_t sg = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                    acc_g[m] = vfmaq_f32(acc_g[m], vcvtq_f32_s32(sg), vmulq_n_f32(ws1[u], xs));
                }
            }
            {
                uint8x16_t q0 = vld1q_u8(wp3), q1 = vld1q_u8(wp3 + 16), q2 = vld1q_u8(wp3 + 32), q3 = vld1q_u8(wp3 + 48);
                wp3 += 64;
                int8x16_t w30e = vqtbl1q_s8(vlut, vandq_u8(q0, vmask)), w30o = vqtbl1q_s8(vlut, vshrq_n_u8(q0, 4));
                int8x16_t w31e = vqtbl1q_s8(vlut, vandq_u8(q1, vmask)), w31o = vqtbl1q_s8(vlut, vshrq_n_u8(q1, 4));
                int8x16_t w32e = vqtbl1q_s8(vlut, vandq_u8(q2, vmask)), w32o = vqtbl1q_s8(vlut, vshrq_n_u8(q2, 4));
                int8x16_t w33e = vqtbl1q_s8(vlut, vandq_u8(q3, vmask)), w33o = vqtbl1q_s8(vlut, vshrq_n_u8(q3, 4));
                for (int m = 0; m < MB; ++m) {
                    int8x16_t xe = vld1q_s8(x_eo_ptrs[m] + blk * 32);
                    int8x16_t xo = vld1q_s8(x_eo_ptrs[m] + blk * 32 + 16);
                    float xs = x_s_ptrs[m][blk];
                    int32x4_t f0 = vdotq_s32(vdotq_s32(z32, w30e, xe), w30o, xo);
                    int32x4_t f1 = vdotq_s32(vdotq_s32(z32, w31e, xe), w31o, xo);
                    int32x4_t f2 = vdotq_s32(vdotq_s32(z32, w32e, xe), w32o, xo);
                    int32x4_t f3 = vdotq_s32(vdotq_s32(z32, w33e, xe), w33o, xo);
                    int32x4_t su = vpaddq_s32(vpaddq_s32(f0, f1), vpaddq_s32(f2, f3));
                    acc_u[m] = vfmaq_f32(acc_u[m], vcvtq_f32_s32(su), vmulq_n_f32(ws3[u], xs));
                }
            }
        }
    }
    for (int m = 0; m < MB; ++m) {
        vst1q_f32(g_out[m], acc_g[m]);
        vst1q_f32(u_out[m], acc_u[m]);
    }
}

static inline void unpack_16bytes_e2m1_x2(const uint8_t* __restrict__ src16, int8_t* __restrict__ dst32) {
    const int8x16_t vlut = vld1q_s8(E2M1_X2_LUT);
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    uint8x16_t p = vld1q_u8(src16);
    int8x16x2_t z = { vqtbl1q_s8(vlut, vandq_u8(p, vmask)), vqtbl1q_s8(vlut, vshrq_n_u8(p, 4)) };
    vst2q_s8(dst32, z);
}

#else // Portable x86_64 / generic C++ fallback (bit-exact with ARMv8.2+dotprod path)

static inline void quantize_block32_split(
    const float* __restrict__ xb,
    int8_t* __restrict__ out_eo32,
    float* __restrict__ out_scale
) {
    float amax = 1e-12f;
    for (int j = 0; j < 32; ++j) {
        float a = std::fabs(xb[j]);
        if (a > amax) amax = a;
    }
    float s = amax / 127.0f;
    float inv_s = 127.0f / amax;
    *out_scale = s * 0.5f;

    for (int j = 0; j < 16; ++j) {
        int qe = (int)std::nearbyintf(xb[2 * j] * inv_s);
        int qo = (int)std::nearbyintf(xb[2 * j + 1] * inv_s);
        if (qe > 127) qe = 127; else if (qe < -128) qe = -128;
        if (qo > 127) qo = 127; else if (qo < -128) qo = -128;
        out_eo32[j]      = (int8_t)qe;
        out_eo32[16 + j] = (int8_t)qo;
    }
}

static inline void quantize_act_split_bf16(
    const uint16_t* __restrict__ x_bf16,
    int8_t* __restrict__ x_eo,
    float* __restrict__ x_scale,
    int K_blks
) {
    float tmp[32];
    for (int b = 0; b < K_blks; ++b) {
        const uint16_t* src = x_bf16 + b * 32;
        for (int j = 0; j < 32; ++j) {
            uint32_t u = (uint32_t)src[j] << 16;
            memcpy(&tmp[j], &u, 4);
        }
        quantize_block32_split(tmp, x_eo + b * 32, x_scale + b);
    }
}

static inline void convert_f32_to_bf16_row(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t u;
        memcpy(&u, src + i, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        dst[i] = (uint16_t)(u >> 16);
    }
}

template <int K_BLKS>
static inline void mxfp4_strip4_b1(
    const Strip4<K_BLKS>* __restrict__ st,
    const int8_t* __restrict__ x_eo,
    const float* __restrict__ x_s,
    float* __restrict__ out4
) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* wp = st->w;
    const uint8_t* sp = st->s;
    for (int b = 0; b < K_BLKS; ++b) {
        const int8_t* xe = x_eo + b * 32;
        const int8_t* xo = xe + 16;
        const float xs = x_s[b];
        for (int r = 0; r < 4; ++r) {
            const uint8_t* p = wp + r * 16;
            int32_t sum = 0;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = p[j];
                sum += (int32_t)E2M1_X2_LUT[byte & 0x0F] * (int32_t)xe[j]
                     + (int32_t)E2M1_X2_LUT[byte >> 4]   * (int32_t)xo[j];
            }
            acc[r] += (float)sum * (ue8m0_weight_scale(sp[r]) * xs);
        }
        wp += 64;
        sp += 4;
    }
    memcpy(out4, acc, 4 * sizeof(float));
}

static inline void mxfp4_dual_w13_b1(
    const Strip4H* __restrict__ st1,
    const Strip4H* __restrict__ st3,
    const int8_t* __restrict__ x_eo,
    const float* __restrict__ x_s,
    float* __restrict__ g_out4,
    float* __restrict__ u_out4
) {
    mxfp4_strip4_b1<K_BLKS_H>(st1, x_eo, x_s, g_out4);
    mxfp4_strip4_b1<K_BLKS_H>(st3, x_eo, x_s, u_out4);
}

template <int K_BLKS, int MB>
static inline void mxfp4_strip4_bm(
    const Strip4<K_BLKS>* __restrict__ st,
    const int8_t* const* __restrict__ x_eo_ptrs,
    const float* const* __restrict__ x_s_ptrs,
    float out_mb4[MB][4]
) {
    for (int m = 0; m < MB; ++m) {
        out_mb4[m][0] = out_mb4[m][1] = out_mb4[m][2] = out_mb4[m][3] = 0.0f;
    }
    const uint8_t* wp = st->w;
    const uint8_t* sp = st->s;
    int8_t we[4][16], wo[4][16];
    float ws[4];
    for (int b = 0; b < K_BLKS; ++b) {
        for (int r = 0; r < 4; ++r) {
            const uint8_t* p = wp + r * 16;
            for (int j = 0; j < 16; ++j) {
                we[r][j] = E2M1_X2_LUT[p[j] & 0x0F];
                wo[r][j] = E2M1_X2_LUT[p[j] >> 4];
            }
            ws[r] = ue8m0_weight_scale(sp[r]);
        }
        for (int m = 0; m < MB; ++m) {
            const int8_t* xe = x_eo_ptrs[m] + b * 32;
            const int8_t* xo = xe + 16;
            const float xs = x_s_ptrs[m][b];
            for (int r = 0; r < 4; ++r) {
                int32_t sum = 0;
                for (int j = 0; j < 16; ++j) {
                    sum += (int32_t)we[r][j] * (int32_t)xe[j] + (int32_t)wo[r][j] * (int32_t)xo[j];
                }
                out_mb4[m][r] += (float)sum * (ws[r] * xs);
            }
        }
        wp += 64;
        sp += 4;
    }
}

template <int K_BLKS, int MB>
static inline void mxfp4_dual_w13_bm(
    const Strip4<K_BLKS>* __restrict__ st1,
    const Strip4<K_BLKS>* __restrict__ st3,
    const int8_t* const* __restrict__ x_eo_ptrs,
    const float* const* __restrict__ x_s_ptrs,
    float g_out[MB][4],
    float u_out[MB][4]
) {
    mxfp4_strip4_bm<K_BLKS, MB>(st1, x_eo_ptrs, x_s_ptrs, g_out);
    mxfp4_strip4_bm<K_BLKS, MB>(st3, x_eo_ptrs, x_s_ptrs, u_out);
}

static inline void unpack_16bytes_e2m1_x2(const uint8_t* __restrict__ src16, int8_t* __restrict__ dst32) {
    for (int j = 0; j < 16; ++j) {
        uint8_t p = src16[j];
        dst32[2 * j]     = E2M1_X2_LUT[p & 0x0F];
        dst32[2 * j + 1] = E2M1_X2_LUT[p >> 4];
    }
}

#endif // DSV41_USE_ARM_DOTPROD

static inline void quantize_act_split(
    const float* __restrict__ x,
    int8_t* __restrict__ x_eo,
    float* __restrict__ x_scale,
    int K_blks
) {
    for (int b = 0; b < K_blks; ++b) {
        quantize_block32_split(x + b * 32, x_eo + b * 32, x_scale + b);
    }
}

template <int K_BLKS>
static void pack_strips_from_raw(
    const uint8_t* raw_w,
    const uint8_t* raw_s,
    int row_start,
    int nstrips,
    Strip4<K_BLKS>* dst
) {
    const int row_bytes = K_BLKS * 16;
    for (int st = 0; st < nstrips; ++st) {
        int rbase = row_start + st * 4;
        for (int b = 0; b < K_BLKS; ++b) {
            for (int r = 0; r < 4; ++r) {
                memcpy(dst[st].w + b * 64 + r * 16,
                       raw_w + (size_t)(rbase + r) * row_bytes + b * 16,
                       16);
                dst[st].s[b * 4 + r] = raw_s[(size_t)(rbase + r) * K_BLKS + b];
            }
        }
    }
}

enum class JobKind : int {
    NONE = 0, LOAD_RAW = 1, FORWARD_B1 = 2, FORWARD_BATCH = 3,
    FETCH_COLD = 4, UNPACK_W8A16 = 5, FORWARD_SPARSE_PREFILL = 6,
    FETCH_COLD_BATCH = 7, SHUTDOWN = 8
};

static constexpr size_t EXPERT_RAW_W13_BYTES = (size_t)(2 * INTER_DIM) * (HIDDEN_DIM / 2); // 11,796,480
static constexpr size_t EXPERT_RAW_W2_BYTES  = (size_t)HIDDEN_DIM * (INTER_DIM / 2);       //  5,898,240
static constexpr size_t EXPERT_RAW_W_BYTES   = EXPERT_RAW_W13_BYTES + EXPERT_RAW_W2_BYTES; // 17,694,720
static constexpr size_t EXPERT_RAW_S13_BYTES = (size_t)(2 * INTER_DIM) * K_BLKS_H;         //    737,280
static constexpr size_t EXPERT_RAW_S2_BYTES  = (size_t)HIDDEN_DIM * K_BLKS_I;              //    368,640
static constexpr size_t EXPERT_RAW_S_BYTES   = EXPERT_RAW_S13_BYTES + EXPERT_RAW_S2_BYTES; //  1,105,920

struct TokRef { int b; int k; float rw; };
struct ExpertJob { int slot_id; std::vector<TokRef> refs; };

struct PersistentEngine {
    bool started = false;
    int cpn = 1;
    int n_threads = NNODES;
    int cap8 = 0, cap4 = 0, cap2 = 0, max_slots = 0;
    int z4_nodes[4] = {4, 5, 6, 7};
    int z4_rank[NNODES] = {-1, -1, -1, -1, 0, 1, 2, 3};
    int z2_nodes[2] = {5, 6};
    int z2_rank[NNODES] = {-1, -1, -1, -1, -1, 0, 1, -1};
    uint8_t* slab8[NNODES] = {};
    size_t   slab8_bytes = 0;
    uint8_t* slab4[4] = {};
    size_t   slab4_bytes = 0;
    uint8_t* slab2[2] = {};
    size_t   slab2_bytes = 0;

    std::vector<ExpertSlot> slots;
    std::vector<std::thread> workers;

    int cold_fd = -1;
    int cold_idx_arg = 0;
    int cold_dst_slot = 0;
    int cold_batch_n = 0;
    const int32_t* cold_batch_cidxs = nullptr;
    const int32_t* cold_batch_dslots = nullptr;
    bool steal_z42 = false;

    struct alignas(64) NodeWake {
        std::atomic<uint64_t> gen{0};
        std::atomic<int> local_done{0};
    };
    NodeWake node_wake[NNODES];
    alignas(64) std::atomic<int> done_nodes{NNODES};
    HierarchicalBarrier bar1;
    HierarchicalBarrier bar2;

    JobKind cur_kind = JobKind::NONE;
    int load_slot = 0;
    const uint8_t *lw1 = nullptr, *ls1 = nullptr, *lw3 = nullptr, *ls3 = nullptr, *lw2 = nullptr, *ls2 = nullptr;

    int unpack_slot = 0;
    int8_t*   up_w13 = nullptr;
    uint16_t* up_s13 = nullptr;
    int8_t*   up_w2  = nullptr;
    uint16_t* up_s2  = nullptr;

    int fwd_B = 1, fwd_topk = 6;
    float fwd_limit = 10.0f;
    const float* fwd_x = nullptr;
    const int32_t* fwd_sids = nullptr;
    const float* fwd_rw = nullptr;
    float* fwd_y = nullptr;
    std::vector<ExpertJob> batch_jobs;

    static constexpr int MAX_BATCH = 512;
    static constexpr int MAX_TOPK  = 6;
    int8_t  x_eo_buf[MAX_BATCH][HIDDEN_DIM] __attribute__((aligned(64)));
    float   x_s_buf[MAX_BATCH][K_BLKS_H]    __attribute__((aligned(64)));
    float   inter_buf[MAX_BATCH][MAX_TOPK][INTER_DIM] __attribute__((aligned(64)));
    int8_t  h_eo_buf[MAX_BATCH][MAX_TOPK][INTER_DIM]  __attribute__((aligned(64)));
    float   h_s_buf[MAX_BATCH][MAX_TOPK][K_BLKS_I]    __attribute__((aligned(64)));
    float   y_z4_buf[MAX_BATCH][HIDDEN_DIM]           __attribute__((aligned(64)));
    float   y_z2_buf[MAX_BATCH][HIDDEN_DIM]           __attribute__((aligned(64)));

    // Sparse-Prefill (unbounded N up to 65536, L3-cache-resident per-expert scratch)
    int sp_n_toks = 0;
    const float* sp_x = nullptr;
    const uint16_t* sp_x_bf16 = nullptr;
    float* sp_y = nullptr;
    uint16_t* sp_y_bf16 = nullptr;
    bool sp_use_bf16 = false;
    float sp_limit = 10.0f;
    struct SpJob { int slot_id; int off; int cnt; };
    std::vector<SpJob> sp_jobs_z8;
    std::vector<SpJob> sp_jobs_z4;
    std::vector<SpJob> sp_jobs_z2;
    std::vector<int32_t> sp_tok_ids;
    std::vector<float> sp_tok_rws;
    std::vector<int8_t> sp_x_eo;
    std::vector<float>  sp_x_s;
    std::vector<float>  sp_y_scratch;
    int sp_max_cnt = 0;
    std::vector<float>  sp_inter[2];
    std::vector<int8_t> sp_h_eo[2];
    std::vector<float>  sp_h_s[2];

    ~PersistentEngine() { shutdown(); }

    void shutdown() {
        if (started) {
            launch(JobKind::SHUTDOWN);
            for (auto& t : workers) {
                if (t.joinable()) t.join();
            }
            workers.clear();
            started = false;
        }
        for (int n = 0; n < NNODES; ++n) {
            if (slab8[n]) { munmap(slab8[n], slab8_bytes); slab8[n] = nullptr; }
        }
        for (int i = 0; i < 4; ++i) {
            if (slab4[i]) { munmap(slab4[i], slab4_bytes); slab4[i] = nullptr; }
        }
        for (int i = 0; i < 2; ++i) {
            if (slab2[i]) { munmap(slab2[i], slab2_bytes); slab2[i] = nullptr; }
        }
        if (cold_fd >= 0) { close(cold_fd); cold_fd = -1; }
    }

    static uint8_t* alloc_numa_slab(int logical_strip, size_t bytes) {
        if (bytes == 0) return nullptr;
        size_t alloc_sz = ((bytes + 2 * 1024 * 1024 - 1) / (2 * 1024 * 1024)) * (2 * 1024 * 1024);
        uint8_t* p = (uint8_t*)mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return nullptr;
        madvise(p, alloc_sz, MADV_HUGEPAGE);
        if (g_topo.n_phys > 1) {
            int phys_node = g_topo.logical_to_phys_node[logical_strip % NNODES];
            if (phys_node >= 0 && phys_node < 64) {
                unsigned long mask = 1UL << phys_node;
                syscall(SYS_mbind, p, alloc_sz, MPOL_BIND, &mask, 64, MPOL_MF_STRICT | MPOL_MF_MOVE);
            }
        }
        return p;
    }

    int init(int n_slots_8numa, int n_slots_4numa, int n_slots_2numa = 0,
             const int32_t* z4_in = nullptr, const int32_t* z2_in = nullptr) {
        shutdown();
        init_fp8_e4m3_lut();
        g_topo.discover();
        cpn = g_topo.cpn;
        n_threads = g_topo.n_workers;
        bar1.reset();
        bar2.reset();

        cap8 = n_slots_8numa;
        cap4 = n_slots_4numa;
        cap2 = n_slots_2numa;
        max_slots = cap8 + cap4 + cap2;
        for (int n = 0; n < NNODES; ++n) { z4_rank[n] = -1; z2_rank[n] = -1; }
        for (int i = 0; i < 4; ++i) {
            z4_nodes[i] = (z4_in && z4_in[i] >= 0 && z4_in[i] < NNODES) ? z4_in[i] : (4 + i);
            z4_rank[z4_nodes[i]] = i;
        }
        for (int i = 0; i < 2; ++i) {
            z2_nodes[i] = (z2_in && z2_in[i] >= 0 && z2_in[i] < NNODES) ? z2_in[i] : (5 + i);
            z2_rank[z2_nodes[i]] = i;
        }
        slots.assign(max_slots, ExpertSlot{});
        for (int n = 0; n < NNODES; ++n) {
            node_wake[n].gen.store(0, std::memory_order_relaxed);
            node_wake[n].local_done.store(0, std::memory_order_relaxed);
        }

        slab8_bytes = ((size_t)cap8 * SHARD8_ALIGNED_BYTES + 2 * 1024 * 1024 - 1) & ~(size_t)(2 * 1024 * 1024 - 1);
        slab4_bytes = ((size_t)cap4 * SHARD4_ALIGNED_BYTES + 2 * 1024 * 1024 - 1) & ~(size_t)(2 * 1024 * 1024 - 1);
        slab2_bytes = ((size_t)cap2 * SHARD2_ALIGNED_BYTES + 2 * 1024 * 1024 - 1) & ~(size_t)(2 * 1024 * 1024 - 1);

        if (cap8 > 0) {
            for (int n = 0; n < NNODES; ++n) {
                slab8[n] = alloc_numa_slab(n, slab8_bytes);
                if (!slab8[n]) return -1;
            }
            for (int s = 0; s < cap8; ++s) {
                slots[s].zone = 8;
                for (int n = 0; n < NNODES; ++n) {
                    uint8_t* base = slab8[n] + (size_t)s * SHARD8_ALIGNED_BYTES;
                    slots[s].shards[n].base = base;
                    slots[s].shards[n].w1 = (Strip4H*)base;
                    slots[s].shards[n].w3 = (Strip4H*)(base + SHARD8_W13_BYTES);
                    slots[s].shards[n].w2 = (Strip4I*)(base + 2 * SHARD8_W13_BYTES);
                }
            }
        }
        if (cap4 > 0) {
            for (int i = 0; i < 4; ++i) {
                slab4[i] = alloc_numa_slab(z4_nodes[i], slab4_bytes);
                if (!slab4[i]) return -2;
            }
            for (int s = 0; s < cap4; ++s) {
                int sid = cap8 + s;
                slots[sid].zone = 4;
                for (int i = 0; i < 4; ++i) {
                    int nd = z4_nodes[i];
                    uint8_t* base = slab4[i] + (size_t)s * SHARD4_ALIGNED_BYTES;
                    slots[sid].shards[nd].base = base;
                    slots[sid].shards[nd].w1 = (Strip4H*)base;
                    slots[sid].shards[nd].w3 = (Strip4H*)(base + SHARD4_W13_BYTES);
                    slots[sid].shards[nd].w2 = (Strip4I*)(base + 2 * SHARD4_W13_BYTES);
                }
            }
        }
        if (cap2 > 0) {
            for (int i = 0; i < 2; ++i) {
                slab2[i] = alloc_numa_slab(z2_nodes[i], slab2_bytes);
                if (!slab2[i]) return -3;
            }
            for (int s = 0; s < cap2; ++s) {
                int sid = cap8 + cap4 + s;
                slots[sid].zone = 2;
                for (int i = 0; i < 2; ++i) {
                    int nd = z2_nodes[i];
                    uint8_t* base = slab2[i] + (size_t)s * SHARD2_ALIGNED_BYTES;
                    slots[sid].shards[nd].base = base;
                    slots[sid].shards[nd].w1 = (Strip4H*)base;
                    slots[sid].shards[nd].w3 = (Strip4H*)(base + SHARD2_W13_BYTES);
                    slots[sid].shards[nd].w2 = (Strip4I*)(base + 2 * SHARD2_W13_BYTES);
                }
            }
        }

        workers.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back(&PersistentEngine::worker_loop, this, t);
        }
        started = true;
        return 0;
    }

    inline NumaShardPtrs get_steal_shard(const ExpertSlot& es, int node) const {
        if (es.zone == 8) return es.shards[node];
        if (es.zone == 4) {
            const NumaShardPtrs& base = es.shards[z4_nodes[node >> 1]];
            int sub = node & 1;
            return { base.base, base.w1 + sub * W13_STRIPS_8, base.w3 + sub * W13_STRIPS_8, base.w2 + sub * W2_STRIPS_8 };
        }
        const NumaShardPtrs& base = es.shards[z2_nodes[node >> 2]];
        int sub = node & 3;
        return { base.base, base.w1 + sub * W13_STRIPS_8, base.w3 + sub * W13_STRIPS_8, base.w2 + sub * W2_STRIPS_8 };
    }

    inline void get_ranges(int zone, int node, int ltid,
                           bool& active, int& s13_beg, int& s13_end, int& w13_base,
                           int& s2_beg, int& s2_end, int& w2_base) const {
        if (zone == 8) {
            active = true;
            s13_beg = (ltid * W13_STRIPS_8) / cpn;
            s13_end = ((ltid + 1) * W13_STRIPS_8) / cpn;
            w13_base = node * W13_ROWS_8;
            s2_beg = (ltid * W2_STRIPS_8) / cpn;
            s2_end = ((ltid + 1) * W2_STRIPS_8) / cpn;
            w2_base = node * W2_ROWS_8;
        } else if (zone == 4) {
            int r4 = z4_rank[node];
            active = (r4 >= 0);
            s13_beg = (ltid * W13_STRIPS_4) / cpn;
            s13_end = ((ltid + 1) * W13_STRIPS_4) / cpn;
            w13_base = r4 * W13_ROWS_4;
            s2_beg = (ltid * W2_STRIPS_4) / cpn;
            s2_end = ((ltid + 1) * W2_STRIPS_4) / cpn;
            w2_base = r4 * W2_ROWS_4;
        } else {
            int r2 = z2_rank[node];
            active = (r2 >= 0);
            s13_beg = (ltid * W13_STRIPS_2) / cpn;
            s13_end = ((ltid + 1) * W13_STRIPS_2) / cpn;
            w13_base = r2 * W13_ROWS_2;
            s2_beg = (ltid * W2_STRIPS_2) / cpn;
            s2_end = ((ltid + 1) * W2_STRIPS_2) / cpn;
            w2_base = r2 * W2_ROWS_2;
        }
    }

    void worker_loop(int tid) {
        const int node = tid / cpn;
        const int ltid = tid % cpn;
        const int spin_lim = g_topo.spin_limit();
        const int wake_spin = g_topo.wake_spin_limit();
        pin_thread_to_cpu(g_topo.worker_cpus[node][ltid]);

        uint64_t seen_gen = 0;
        while (true) {
            uint64_t g;
            int spin = 0;
            while ((g = node_wake[node].gen.load(std::memory_order_acquire)) == seen_gen) {
                if (++spin < wake_spin) cpu_relax();
                else if (spin < wake_spin * 2) sched_yield();
                else usleep(50);
            }
            seen_gen = g;
            JobKind k = cur_kind;
            if (k == JobKind::SHUTDOWN) break;

            if (k == JobKind::LOAD_RAW) {
                const ExpertSlot& es = slots[load_slot];
                bool act; int s13b, s13e, w13b, s2b, s2e, w2b;
                get_ranges(es.zone, node, ltid, act, s13b, s13e, w13b, s2b, s2e, w2b);
                if (act) {
                    pack_strips_from_raw<K_BLKS_H>(lw1, ls1, w13b + s13b * 4, s13e - s13b, es.shards[node].w1 + s13b);
                    pack_strips_from_raw<K_BLKS_H>(lw3, ls3, w13b + s13b * 4, s13e - s13b, es.shards[node].w3 + s13b);
                    pack_strips_from_raw<K_BLKS_I>(lw2, ls2, w2b  + s2b  * 4, s2e  - s2b,  es.shards[node].w2 + s2b);
                }
            } else if (k == JobKind::UNPACK_W8A16) {
                // Contiguous row-major [N, K] unpack into W8A16-exact buffers
                const ExpertSlot& es = slots[unpack_slot];
                bool act; int s13b, s13e, w13b, s2b, s2e, w2b;
                get_ranges(es.zone, node, ltid, act, s13b, s13e, w13b, s2b, s2e, w2b);
                if (act) {
                    const NumaShardPtrs& sh = es.shards[node];
                    for (int s = s13b; s < s13e; ++s) {
                        int row_base1 = w13b + s * 4;
                        int row_base3 = INTER_DIM + row_base1;
                        const uint8_t* wp1 = sh.w1[s].w;
                        const uint8_t* sp1 = sh.w1[s].s;
                        const uint8_t* wp3 = sh.w3[s].w;
                        const uint8_t* sp3 = sh.w3[s].s;
                        for (int b = 0; b < K_BLKS_H; ++b) {
                            for (int r = 0; r < 4; ++r) {
                                uint8_t e1 = sp1[b * 4 + r];
                                uint8_t e3 = sp3[b * 4 + r];
                                up_s13[(size_t)(row_base1 + r) * K_BLKS_H + b] = (e1 > 0) ? (uint16_t)((uint32_t)(e1 - 1) << 7) : 0;
                                up_s13[(size_t)(row_base3 + r) * K_BLKS_H + b] = (e3 > 0) ? (uint16_t)((uint32_t)(e3 - 1) << 7) : 0;
                                unpack_16bytes_e2m1_x2(wp1 + b * 64 + r * 16, up_w13 + (size_t)(row_base1 + r) * HIDDEN_DIM + b * 32);
                                unpack_16bytes_e2m1_x2(wp3 + b * 64 + r * 16, up_w13 + (size_t)(row_base3 + r) * HIDDEN_DIM + b * 32);
                            }
                        }
                    }
                    for (int s = s2b; s < s2e; ++s) {
                        int row_base2 = w2b + s * 4;
                        const uint8_t* wp2 = sh.w2[s].w;
                        const uint8_t* sp2 = sh.w2[s].s;
                        for (int b = 0; b < K_BLKS_I; ++b) {
                            for (int r = 0; r < 4; ++r) {
                                uint8_t e2 = sp2[b * 4 + r];
                                up_s2[(size_t)(row_base2 + r) * K_BLKS_I + b] = (e2 > 0) ? (uint16_t)((uint32_t)(e2 - 1) << 7) : 0;
                                unpack_16bytes_e2m1_x2(wp2 + b * 64 + r * 16, up_w2 + (size_t)(row_base2 + r) * INTER_DIM + b * 32);
                            }
                        }
                    }
                }
            } else if (k == JobKind::FETCH_COLD) {
                if (ltid == 0 && cold_fd >= 0) {
                    const ExpertSlot& es = slots[cold_dst_slot];
                    off_t off = (off_t)cold_idx_arg * (off_t)EXPERT_COLD_BYTES + (off_t)node * (off_t)SHARD8_ALIGNED_BYTES;
                    uint8_t* dst = es.shards[node].base;
                    size_t done = 0;
                    while (done < SHARD8_ALIGNED_BYTES) {
                        ssize_t r = pread(cold_fd, dst + done, SHARD8_ALIGNED_BYTES - done, off + (off_t)done);
                        if (r <= 0) break;
                        done += (size_t)r;
                    }
                }
            } else if (k == JobKind::FETCH_COLD_BATCH) {
                const int n_io = (cpn >= 2) ? 2 : 1;
                if (ltid < n_io && cold_fd >= 0) {
                    constexpr size_t HALF_BYTES = ((SHARD8_ALIGNED_BYTES / 2) + 4095) & ~(size_t)4095;
                    const size_t seg_off = (n_io == 2 && ltid == 1) ? HALF_BYTES : 0;
                    const size_t seg_len = (n_io == 1) ? SHARD8_ALIGNED_BYTES
                                         : ((ltid == 0) ? HALF_BYTES : (SHARD8_ALIGNED_BYTES - HALF_BYTES));
                    for (int i = 0; i < cold_batch_n; ++i) {
                        int cidx = cold_batch_cidxs[i], dslot = cold_batch_dslots[i];
                        if (cidx < 0 || dslot < 0 || dslot >= cap8) continue;
                        const ExpertSlot& es = slots[dslot];
                        off_t off = (off_t)cidx * (off_t)EXPERT_COLD_BYTES + (off_t)node * (off_t)SHARD8_ALIGNED_BYTES + (off_t)seg_off;
                        uint8_t* dst = es.shards[node].base + seg_off;
                        size_t done = 0;
                        while (done < seg_len) {
                            ssize_t r = pread(cold_fd, dst + done, seg_len - done, off + (off_t)done);
                            if (r <= 0) break;
                            done += (size_t)r;
                        }
                    }
                }
            } else if (k == JobKind::FORWARD_B1) {
                const int n_act = fwd_topk;
                const float lim = fwd_limit;

                if (steal_z42) {
                    const int s13b = (ltid * W13_STRIPS_8) / cpn;
                    const int s13e = ((ltid + 1) * W13_STRIPS_8) / cpn;
                    const int w13b = node * W13_ROWS_8;
                    for (int e = 0; e < n_act; ++e) {
                        int sid = fwd_sids[e];
                        if (sid < 0 || sid >= max_slots) continue;
                        NumaShardPtrs sh = get_steal_shard(slots[sid], node);
                        float* dst_h = inter_buf[0][e] + w13b;
                        for (int s = s13b; s < s13e; ++s) {
                            float g4[4], u4[4];
                            mxfp4_dual_w13_b1(&sh.w1[s], &sh.w3[s], x_eo_buf[0], x_s_buf[0], g4, u4);
                            for (int r = 0; r < 4; ++r) {
                                float gv = g4[r], uv = u4[r];
                                if (lim > 0.0f) {
                                    if (gv > lim) gv = lim;
                                    if (uv > lim) uv = lim;
                                    else if (uv < -lim) uv = -lim;
                                }
                                dst_h[s * 4 + r] = (gv / (1.0f + expf(-gv))) * uv;
                            }
                        }
                    }
                    bar2.nodes[node].barrier_local_only(cpn, spin_lim);
                    for (int b = ltid; b < 9; b += cpn) {
                        int blk = node * 9 + b;
                        for (int e = 0; e < n_act; ++e) {
                            int sid = fwd_sids[e];
                            if (sid < 0 || sid >= max_slots) continue;
                            quantize_block32_split(inter_buf[0][e] + blk * 32, h_eo_buf[0][e] + blk * 32, &h_s_buf[0][e][blk]);
                        }
                    }
                    bar1.wait_all(node, cpn, spin_lim);

                    const int s2b = (ltid * W2_STRIPS_8) / cpn;
                    const int s2e = ((ltid + 1) * W2_STRIPS_8) / cpn;
                    float* dst_base = fwd_y + node * W2_ROWS_8;
                    for (int s = s2b; s < s2e; ++s) {
                        float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int e = 0; e < n_act; ++e) {
                            int sid = fwd_sids[e];
                            if (sid < 0 || sid >= max_slots) continue;
                            NumaShardPtrs sh = get_steal_shard(slots[sid], node);
                            float o4[4];
                            mxfp4_strip4_b1<K_BLKS_I>(&sh.w2[s], h_eo_buf[0][e], h_s_buf[0][e], o4);
                            float rw = fwd_rw[e];
                            acc4[0] += rw * o4[0]; acc4[1] += rw * o4[1];
                            acc4[2] += rw * o4[2]; acc4[3] += rw * o4[3];
                        }
                        memcpy(dst_base + s * 4, acc4, 4 * sizeof(float));
                    }
                } else {
                    bool has_z4 = false, has_z2 = false;
                    for (int e = 0; e < n_act; ++e) {
                        int sid = fwd_sids[e];
                        if (sid < 0 || sid >= max_slots) continue;
                        const ExpertSlot& es = slots[sid];
                        if (es.zone == 4) has_z4 = true;
                        else if (es.zone == 2) has_z2 = true;
                        bool act; int s13b, s13e, w13b, s2b, s2e, w2b;
                        get_ranges(es.zone, node, ltid, act, s13b, s13e, w13b, s2b, s2e, w2b);
                        if (!act) continue;
                        const NumaShardPtrs& sh = es.shards[node];
                        float* dst_h = inter_buf[0][e] + w13b;
                        for (int s = s13b; s < s13e; ++s) {
                            float g4[4], u4[4];
                            mxfp4_dual_w13_b1(&sh.w1[s], &sh.w3[s], x_eo_buf[0], x_s_buf[0], g4, u4);
                            for (int r = 0; r < 4; ++r) {
                                float gv = g4[r], uv = u4[r];
                                if (lim > 0.0f) {
                                    if (gv > lim) gv = lim;
                                    if (uv > lim) uv = lim;
                                    else if (uv < -lim) uv = -lim;
                                }
                                dst_h[s * 4 + r] = (gv / (1.0f + expf(-gv))) * uv;
                            }
                        }
                    }

                    bar2.nodes[node].barrier_local_only(cpn, spin_lim);

                    for (int e = 0; e < n_act; ++e) {
                        int sid = fwd_sids[e];
                        if (sid < 0 || sid >= max_slots) continue;
                        const ExpertSlot& es = slots[sid];
                        if (es.zone == 8) {
                            for (int b = ltid; b < 9; b += cpn) {
                                int blk = node * 9 + b;
                                quantize_block32_split(inter_buf[0][e] + blk * 32, h_eo_buf[0][e] + blk * 32, &h_s_buf[0][e][blk]);
                            }
                        } else if (es.zone == 4 && z4_rank[node] >= 0) {
                            int base_blk = z4_rank[node] * 18;
                            for (int b = ltid; b < 18; b += cpn) {
                                int blk = base_blk + b;
                                quantize_block32_split(inter_buf[0][e] + blk * 32, h_eo_buf[0][e] + blk * 32, &h_s_buf[0][e][blk]);
                            }
                        } else if (es.zone == 2 && z2_rank[node] >= 0) {
                            int base_blk = z2_rank[node] * 36;
                            for (int b = ltid; b < 36; b += cpn) {
                                int blk = base_blk + b;
                                quantize_block32_split(inter_buf[0][e] + blk * 32, h_eo_buf[0][e] + blk * 32, &h_s_buf[0][e][blk]);
                            }
                        }
                    }

                    bar1.wait_all(node, cpn, spin_lim);

                    int s2b8 = (ltid * W2_STRIPS_8) / cpn;
                    int s2e8 = ((ltid + 1) * W2_STRIPS_8) / cpn;
                    float* dst_base8 = fwd_y + node * W2_ROWS_8;
                    for (int s = s2b8; s < s2e8; ++s) {
                        float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int e = 0; e < n_act; ++e) {
                            int sid = fwd_sids[e];
                            if (sid < 0 || sid >= max_slots) continue;
                            const ExpertSlot& es = slots[sid];
                            if (es.zone != 8) continue;
                            float o4[4];
                            mxfp4_strip4_b1<K_BLKS_I>(&es.shards[node].w2[s], h_eo_buf[0][e], h_s_buf[0][e], o4);
                            float rw = fwd_rw[e];
                            acc4[0] += rw * o4[0]; acc4[1] += rw * o4[1];
                            acc4[2] += rw * o4[2]; acc4[3] += rw * o4[3];
                        }
                        memcpy(dst_base8 + s * 4, acc4, 4 * sizeof(float));
                    }
                    if (has_z4) {
                        bar2.wait_all(node, cpn, spin_lim);
                        int r4 = z4_rank[node];
                        if (r4 >= 0) {
                            int s2b4 = (ltid * W2_STRIPS_4) / cpn;
                            int s2e4 = ((ltid + 1) * W2_STRIPS_4) / cpn;
                            float* dst_base4 = fwd_y + r4 * W2_ROWS_4;
                            for (int s = s2b4; s < s2e4; ++s) {
                                float* dst = dst_base4 + s * 4;
                                for (int e = 0; e < n_act; ++e) {
                                    int sid = fwd_sids[e];
                                    if (sid < 0 || sid >= max_slots) continue;
                                    const ExpertSlot& es = slots[sid];
                                    if (es.zone != 4) continue;
                                    float o4[4];
                                    mxfp4_strip4_b1<K_BLKS_I>(&es.shards[node].w2[s], h_eo_buf[0][e], h_s_buf[0][e], o4);
                                    float rw = fwd_rw[e];
                                    dst[0] += rw * o4[0]; dst[1] += rw * o4[1];
                                    dst[2] += rw * o4[2]; dst[3] += rw * o4[3];
                                }
                            }
                        }
                    }
                    if (has_z2) {
                        bar1.wait_all(node, cpn, spin_lim);
                        int r2 = z2_rank[node];
                        if (r2 >= 0) {
                            int s2b2 = (ltid * W2_STRIPS_2) / cpn;
                            int s2e2 = ((ltid + 1) * W2_STRIPS_2) / cpn;
                            float* dst_base2 = fwd_y + r2 * W2_ROWS_2;
                            for (int s = s2b2; s < s2e2; ++s) {
                                float* dst = dst_base2 + s * 4;
                                for (int e = 0; e < n_act; ++e) {
                                    int sid = fwd_sids[e];
                                    if (sid < 0 || sid >= max_slots) continue;
                                    const ExpertSlot& es = slots[sid];
                                    if (es.zone != 2) continue;
                                    float o4[4];
                                    mxfp4_strip4_b1<K_BLKS_I>(&es.shards[node].w2[s], h_eo_buf[0][e], h_s_buf[0][e], o4);
                                    float rw = fwd_rw[e];
                                    dst[0] += rw * o4[0]; dst[1] += rw * o4[1];
                                    dst[2] += rw * o4[2]; dst[3] += rw * o4[3];
                                }
                            }
                        }
                    }
                }
            } else if (k == JobKind::FORWARD_BATCH) {
                const int B = fwd_B, topk = fwd_topk;
                const float lim = fwd_limit;
                for (int b = tid; b < B; b += n_threads) {
                    quantize_act_split(fwd_x + (size_t)b * HIDDEN_DIM, x_eo_buf[b], x_s_buf[b], K_BLKS_H);
                }
                bar1.wait_all(node, cpn, spin_lim);

                auto run_w13_chunk = [&](const NumaShardPtrs& sh, const ExpertJob& job, int off, int mb, int s13b, int s13e, int w13b) {
                    auto exec_mb = [&](auto tag) {
                        constexpr int MB = decltype(tag)::value;
                        const int8_t* xps[MB];
                        const float* sps[MB];
                        for (int m = 0; m < MB; ++m) {
                            xps[m] = x_eo_buf[job.refs[off + m].b];
                            sps[m] = x_s_buf[job.refs[off + m].b];
                        }
                        for (int s = s13b; s < s13e; ++s) {
                            float g4[MB][4], u4[MB][4];
                            if constexpr (MB <= 4) {
                                mxfp4_dual_w13_bm<K_BLKS_H, MB>(&sh.w1[s], &sh.w3[s], xps, sps, g4, u4);
                            } else {
                                mxfp4_strip4_bm<K_BLKS_H, MB>(&sh.w1[s], xps, sps, g4);
                                mxfp4_strip4_bm<K_BLKS_H, MB>(&sh.w3[s], xps, sps, u4);
                            }
                            for (int m = 0; m < MB; ++m) {
                                float* dst = inter_buf[job.refs[off + m].b][job.refs[off + m].k] + w13b + s * 4;
                                for (int r = 0; r < 4; ++r) {
                                    float gv = g4[m][r], uv = u4[m][r];
                                    if (lim > 0.0f) {
                                        if (gv > lim) gv = lim;
                                        if (uv > lim) uv = lim;
                                        else if (uv < -lim) uv = -lim;
                                    }
                                    dst[r] = (gv / (1.0f + expf(-gv))) * uv;
                                }
                            }
                        }
                    };
                    if (mb == 8) exec_mb(std::integral_constant<int, 8>{});
                    else if (mb == 4) exec_mb(std::integral_constant<int, 4>{});
                    else if (mb == 3) exec_mb(std::integral_constant<int, 3>{});
                    else if (mb == 2) exec_mb(std::integral_constant<int, 2>{});
                    else {
                        int tb = job.refs[off].b, tk = job.refs[off].k;
                        float* dst = inter_buf[tb][tk] + w13b;
                        for (int s = s13b; s < s13e; ++s) {
                            float g4[4], u4[4];
                            mxfp4_dual_w13_b1(&sh.w1[s], &sh.w3[s], x_eo_buf[tb], x_s_buf[tb], g4, u4);
                            for (int r = 0; r < 4; ++r) {
                                float gv = g4[r], uv = u4[r];
                                if (lim > 0.0f) {
                                    if (gv > lim) gv = lim;
                                    if (uv > lim) uv = lim;
                                    else if (uv < -lim) uv = -lim;
                                }
                                dst[s * 4 + r] = (gv / (1.0f + expf(-gv))) * uv;
                            }
                        }
                    }
                };

                auto run_w2_chunk_dst = [&](const NumaShardPtrs& sh, const ExpertJob& job, int off, int mb, int s2b, int s2e, int w2b, float* y_dst) {
                    auto exec_mb = [&](auto tag) {
                        constexpr int MB = decltype(tag)::value;
                        const int8_t* hps[MB];
                        const float* sps[MB];
                        for (int m = 0; m < MB; ++m) {
                            hps[m] = h_eo_buf[job.refs[off + m].b][job.refs[off + m].k];
                            sps[m] = h_s_buf[job.refs[off + m].b][job.refs[off + m].k];
                        }
                        for (int s = s2b; s < s2e; ++s) {
                            float o4[MB][4];
                            mxfp4_strip4_bm<K_BLKS_I, MB>(&sh.w2[s], hps, sps, o4);
                            for (int m = 0; m < MB; ++m) {
                                float* dst = y_dst + (size_t)job.refs[off + m].b * HIDDEN_DIM + w2b + s * 4;
                                float rw = job.refs[off + m].rw;
                                dst[0] += rw * o4[m][0]; dst[1] += rw * o4[m][1];
                                dst[2] += rw * o4[m][2]; dst[3] += rw * o4[m][3];
                            }
                        }
                    };
                    if (mb == 8) exec_mb(std::integral_constant<int, 8>{});
                    else if (mb == 4) exec_mb(std::integral_constant<int, 4>{});
                    else if (mb == 3) exec_mb(std::integral_constant<int, 3>{});
                    else if (mb == 2) exec_mb(std::integral_constant<int, 2>{});
                    else {
                        int tb = job.refs[off].b, tk = job.refs[off].k;
                        float rw = job.refs[off].rw;
                        float* dst_base = y_dst + (size_t)tb * HIDDEN_DIM + w2b;
                        for (int s = s2b; s < s2e; ++s) {
                            float o4[4];
                            mxfp4_strip4_b1<K_BLKS_I>(&sh.w2[s], h_eo_buf[tb][tk], h_s_buf[tb][tk], o4);
                            float* dst = dst_base + s * 4;
                            dst[0] += rw * o4[0]; dst[1] += rw * o4[1];
                            dst[2] += rw * o4[2]; dst[3] += rw * o4[3];
                        }
                    }
                };
                auto run_w2_chunk = [&](const NumaShardPtrs& sh, const ExpertJob& job, int off, int mb, int s2b, int s2e, int w2b) {
                    run_w2_chunk_dst(sh, job, off, mb, s2b, s2e, w2b, fwd_y);
                };

                if (steal_z42) {
                    const int s13b = (ltid * W13_STRIPS_8) / cpn;
                    const int s13e = ((ltid + 1) * W13_STRIPS_8) / cpn;
                    const int w13b = node * W13_ROWS_8;
                    for (size_t ji = 0; ji < batch_jobs.size(); ++ji) {
                        const ExpertJob& job = batch_jobs[ji];
                        NumaShardPtrs sh = get_steal_shard(slots[job.slot_id], node);
                        int nref = (int)job.refs.size();
                        for (int off = 0; off < nref; ) {
                            int rem = nref - off;
                            int step = (rem >= 8) ? 8 : (rem >= 4 ? 4 : (rem == 3 ? 3 : (rem == 2 ? 2 : 1)));
                            run_w13_chunk(sh, job, off, step, s13b, s13e, w13b);
                            off += step;
                        }
                    }
                    bar2.nodes[node].barrier_local_only(cpn, spin_lim);
                    int total_bk = B * topk;
                    int tot_q = total_bk * 9;
                    for (int q = ltid; q < tot_q; q += cpn) {
                        int idx = q / 9;
                        if (fwd_sids[idx] < 0) continue;
                        int b = idx / topk, tk = idx % topk;
                        int blk = node * 9 + (q % 9);
                        quantize_block32_split(inter_buf[b][tk] + blk * 32, h_eo_buf[b][tk] + blk * 32, &h_s_buf[b][tk][blk]);
                    }
                    bar1.wait_all(node, cpn, spin_lim);

                    const int s2b = (ltid * W2_STRIPS_8) / cpn;
                    const int s2e = ((ltid + 1) * W2_STRIPS_8) / cpn;
                    const int w2b = node * W2_ROWS_8;
                    for (size_t ji = 0; ji < batch_jobs.size(); ++ji) {
                        const ExpertJob& job = batch_jobs[ji];
                        NumaShardPtrs sh = get_steal_shard(slots[job.slot_id], node);
                        int nref = (int)job.refs.size();
                        for (int off = 0; off < nref; ) {
                            int rem = nref - off;
                            int step = (rem >= 8) ? 8 : (rem >= 4 ? 4 : (rem == 3 ? 3 : (rem == 2 ? 2 : 1)));
                            run_w2_chunk(sh, job, off, step, s2b, s2e, w2b);
                            off += step;
                        }
                    }
                } else {
                    bool has_z4 = false, has_z2 = false;
                    for (size_t ji = 0; ji < batch_jobs.size(); ++ji) {
                        const ExpertJob& job = batch_jobs[ji];
                        const ExpertSlot& es = slots[job.slot_id];
                        if (es.zone == 4) has_z4 = true;
                        else if (es.zone == 2) has_z2 = true;
                        bool act; int s13b, s13e, w13b, s2b, s2e, w2b;
                        get_ranges(es.zone, node, ltid, act, s13b, s13e, w13b, s2b, s2e, w2b);
                        if (!act) continue;
                        const NumaShardPtrs& sh = es.shards[node];
                        int nref = (int)job.refs.size();
                        for (int off = 0; off < nref; ) {
                            int rem = nref - off;
                            int step = (rem >= 8) ? 8 : (rem >= 4 ? 4 : (rem == 3 ? 3 : (rem == 2 ? 2 : 1)));
                            run_w13_chunk(sh, job, off, step, s13b, s13e, w13b);
                            off += step;
                        }
                    }

                    bar2.nodes[node].barrier_local_only(cpn, spin_lim);
                    for (size_t ji = 0; ji < batch_jobs.size(); ++ji) {
                        const ExpertJob& job = batch_jobs[ji];
                        const ExpertSlot& es = slots[job.slot_id];
                        int blk_base = -1, n_blks = 0;
                        if (es.zone == 8) { blk_base = node * 9; n_blks = 9; }
                        else if (es.zone == 4 && z4_rank[node] >= 0) { blk_base = z4_rank[node] * 18; n_blks = 18; }
                        else if (es.zone == 2 && z2_rank[node] >= 0) { blk_base = z2_rank[node] * 36; n_blks = 36; }
                        if (blk_base < 0) continue;
                        int nref = (int)job.refs.size();
                        int tot_q = nref * n_blks;
                        for (int q = ltid; q < tot_q; q += cpn) {
                            int ri = q / n_blks;
                            int blk = blk_base + (q % n_blks);
                            int tb = job.refs[ri].b, tk = job.refs[ri].k;
                            quantize_block32_split(inter_buf[tb][tk] + blk * 32, h_eo_buf[tb][tk] + blk * 32, &h_s_buf[tb][tk][blk]);
                        }
                    }
                    bar1.wait_all(node, cpn, spin_lim);

                    for (size_t ji = 0; ji < batch_jobs.size(); ++ji) {
                        const ExpertJob& job = batch_jobs[ji];
                        const ExpertSlot& es = slots[job.slot_id];
                        if (es.zone != 8) continue;
                        int s2b = (ltid * W2_STRIPS_8) / cpn;
                        int s2e = ((ltid + 1) * W2_STRIPS_8) / cpn;
                        int w2b = node * W2_ROWS_8;
                        const NumaShardPtrs& sh = es.shards[node];
                        int nref = (int)job.refs.size();
                        for (int off = 0; off < nref; ) {
                            int rem = nref - off;
                            int step = (rem >= 8) ? 8 : (rem >= 4 ? 4 : (rem == 3 ? 3 : (rem == 2 ? 2 : 1)));
                            run_w2_chunk_dst(sh, job, off, step, s2b, s2e, w2b, fwd_y);
                            off += step;
                        }
                    }
                    if (has_z4) {
                        int r4 = z4_rank[node];
                        if (r4 >= 0) {
                            int s2b = (ltid * W2_STRIPS_4) / cpn;
                            int s2e = ((ltid + 1) * W2_STRIPS_4) / cpn;
                            int w2b = r4 * W2_ROWS_4;
                            for (int b = 0; b < B; ++b) {
                                memset(y_z4_buf[b] + w2b + s2b * 4, 0, (size_t)(s2e - s2b) * 4 * sizeof(float));
                            }
                            for (size_t ji = 0; ji < batch_jobs.size(); ++ji) {
                                const ExpertJob& job = batch_jobs[ji];
                                const ExpertSlot& es = slots[job.slot_id];
                                if (es.zone != 4) continue;
                                const NumaShardPtrs& sh = es.shards[node];
                                int nref = (int)job.refs.size();
                                for (int off = 0; off < nref; ) {
                                    int rem = nref - off;
                                    int step = (rem >= 8) ? 8 : (rem >= 4 ? 4 : (rem == 3 ? 3 : (rem == 2 ? 2 : 1)));
                                    run_w2_chunk_dst(sh, job, off, step, s2b, s2e, w2b, &y_z4_buf[0][0]);
                                    off += step;
                                }
                            }
                        }
                    }
                    if (has_z2) {
                        int r2 = z2_rank[node];
                        if (r2 >= 0) {
                            int s2b = (ltid * W2_STRIPS_2) / cpn;
                            int s2e = ((ltid + 1) * W2_STRIPS_2) / cpn;
                            int w2b = r2 * W2_ROWS_2;
                            for (int b = 0; b < B; ++b) {
                                memset(y_z2_buf[b] + w2b + s2b * 4, 0, (size_t)(s2e - s2b) * 4 * sizeof(float));
                            }
                            for (size_t ji = 0; ji < batch_jobs.size(); ++ji) {
                                const ExpertJob& job = batch_jobs[ji];
                                const ExpertSlot& es = slots[job.slot_id];
                                if (es.zone != 2) continue;
                                const NumaShardPtrs& sh = es.shards[node];
                                int nref = (int)job.refs.size();
                                for (int off = 0; off < nref; ) {
                                    int rem = nref - off;
                                    int step = (rem >= 8) ? 8 : (rem >= 4 ? 4 : (rem == 3 ? 3 : (rem == 2 ? 2 : 1)));
                                    run_w2_chunk_dst(sh, job, off, step, s2b, s2e, w2b, &y_z2_buf[0][0]);
                                    off += step;
                                }
                            }
                        }
                    }
                    if (has_z4 || has_z2) {
                        bar2.wait_all(node, cpn, spin_lim);
                        const int s2b = (ltid * W2_STRIPS_8) / cpn;
                        const int s2e = ((ltid + 1) * W2_STRIPS_8) / cpn;
                        const int r_beg = node * W2_ROWS_8 + s2b * 4;
                        const int r_end = node * W2_ROWS_8 + s2e * 4;
                        for (int b = 0; b < B; ++b) {
                            float* dst = fwd_y + (size_t)b * HIDDEN_DIM;
                            if (has_z4 && has_z2) {
                                for (int i = r_beg; i < r_end; ++i) dst[i] += y_z4_buf[b][i] + y_z2_buf[b][i];
                            } else if (has_z4) {
                                for (int i = r_beg; i < r_end; ++i) dst[i] += y_z4_buf[b][i];
                            } else {
                                for (int i = r_beg; i < r_end; ++i) dst[i] += y_z2_buf[b][i];
                            }
                        }
                    }
                }
            } else if (k == JobKind::FORWARD_SPARSE_PREFILL) {
                const int U = sp_n_toks;
                const float lim = sp_limit;
                float* const y_acc = sp_use_bf16 ? sp_y_scratch.data() : sp_y;
                for (int u = tid; u < U; u += n_threads) {
                    if (sp_use_bf16) {
                        quantize_act_split_bf16(
                            sp_x_bf16 + (size_t)u * HIDDEN_DIM,
                            sp_x_eo.data() + (size_t)u * HIDDEN_DIM,
                            sp_x_s.data()  + (size_t)u * K_BLKS_H,
                            K_BLKS_H
                        );
                    } else {
                        quantize_act_split(
                            sp_x + (size_t)u * HIDDEN_DIM,
                            sp_x_eo.data() + (size_t)u * HIDDEN_DIM,
                            sp_x_s.data()  + (size_t)u * K_BLKS_H,
                            K_BLKS_H
                        );
                    }
                    memset(y_acc + (size_t)u * HIDDEN_DIM, 0, HIDDEN_DIM * sizeof(float));
                }
                bar1.wait_all(node, cpn, spin_lim);

                auto run_zone_jobs = [&](const std::vector<SpJob>& jobs, int zone) {
                    bool act; int s13b, s13e, w13b, s2b, s2e, w2b;
                    if (steal_z42) {
                        act = true;
                        s13b = (ltid * W13_STRIPS_8) / cpn;
                        s13e = ((ltid + 1) * W13_STRIPS_8) / cpn;
                        w13b = node * W13_ROWS_8;
                        s2b  = (ltid * W2_STRIPS_8) / cpn;
                        s2e  = ((ltid + 1) * W2_STRIPS_8) / cpn;
                        w2b  = node * W2_ROWS_8;
                    } else {
                        get_ranges(zone, node, ltid, act, s13b, s13e, w13b, s2b, s2e, w2b);
                    }
                    for (size_t ji = 0; ji < jobs.size(); ++ji) {
                        const SpJob& jb = jobs[ji];
                        const int buf_i = (int)(ji & 1);
                        const int cnt = jb.cnt;
                        const int32_t* tids = sp_tok_ids.data() + jb.off;
                        const float*   trws = sp_tok_rws.data() + jb.off;
                        float*  ibuf = sp_inter[buf_i].data();
                        int8_t* heo  = sp_h_eo[buf_i].data();
                        float*  hs   = sp_h_s[buf_i].data();
                        const ExpertSlot& es = slots[jb.slot_id];

                        if (act) {
                            const NumaShardPtrs sh = steal_z42 ? get_steal_shard(es, node) : es.shards[node];
                            for (int off = 0; off < cnt; ) {
                                int rem = cnt - off;
                                int mb = (rem >= 8) ? 8 : (rem >= 4 ? 4 : (rem == 3 ? 3 : (rem == 2 ? 2 : 1)));
                                auto exec_w13 = [&](auto tag) {
                                    constexpr int MB = decltype(tag)::value;
                                    const int8_t* xps[MB];
                                    const float*  sps[MB];
                                    for (int m = 0; m < MB; ++m) {
                                        int u = tids[off + m];
                                        xps[m] = sp_x_eo.data() + (size_t)u * HIDDEN_DIM;
                                        sps[m] = sp_x_s.data()  + (size_t)u * K_BLKS_H;
                                    }
                                    for (int s = s13b; s < s13e; ++s) {
                                        float g4[MB][4], u4[MB][4];
                                        mxfp4_dual_w13_bm<K_BLKS_H, MB>(&sh.w1[s], &sh.w3[s], xps, sps, g4, u4);
                                        for (int m = 0; m < MB; ++m) {
                                            float* dst = ibuf + (size_t)(off + m) * INTER_DIM + w13b + s * 4;
                                            for (int r = 0; r < 4; ++r) {
                                                float gv = g4[m][r], uv = u4[m][r];
                                                if (lim > 0.0f) {
                                                    if (gv > lim) gv = lim;
                                                    if (uv > lim) uv = lim;
                                                    else if (uv < -lim) uv = -lim;
                                                }
                                                dst[r] = (gv / (1.0f + expf(-gv))) * uv;
                                            }
                                        }
                                    }
                                };
                                if (mb == 8) {
                                    const int8_t* xps[8];
                                    const float*  sps[8];
                                    for (int m = 0; m < 8; ++m) {
                                        int u = tids[off + m];
                                        xps[m] = sp_x_eo.data() + (size_t)u * HIDDEN_DIM;
                                        sps[m] = sp_x_s.data()  + (size_t)u * K_BLKS_H;
                                    }
                                    for (int s = s13b; s < s13e; ++s) {
                                        float g4[8][4], u4[8][4];
                                        mxfp4_strip4_bm<K_BLKS_H, 8>(&sh.w1[s], xps, sps, g4);
                                        mxfp4_strip4_bm<K_BLKS_H, 8>(&sh.w3[s], xps, sps, u4);
                                        for (int m = 0; m < 8; ++m) {
                                            float* dst = ibuf + (size_t)(off + m) * INTER_DIM + w13b + s * 4;
                                            for (int r = 0; r < 4; ++r) {
                                                float gv = g4[m][r], uv = u4[m][r];
                                                if (lim > 0.0f) {
                                                    if (gv > lim) gv = lim;
                                                    if (uv > lim) uv = lim;
                                                    else if (uv < -lim) uv = -lim;
                                                }
                                                dst[r] = (gv / (1.0f + expf(-gv))) * uv;
                                            }
                                        }
                                    }
                                }
                                else if (mb == 4) exec_w13(std::integral_constant<int, 4>{});
                                else if (mb == 3) exec_w13(std::integral_constant<int, 3>{});
                                else if (mb == 2) exec_w13(std::integral_constant<int, 2>{});
                                else {
                                    int u = tids[off];
                                    const int8_t* xp = sp_x_eo.data() + (size_t)u * HIDDEN_DIM;
                                    const float*  sp = sp_x_s.data()  + (size_t)u * K_BLKS_H;
                                    float* dst = ibuf + (size_t)off * INTER_DIM + w13b;
                                    for (int s = s13b; s < s13e; ++s) {
                                        float g4[4], u4[4];
                                        mxfp4_dual_w13_b1(&sh.w1[s], &sh.w3[s], xp, sp, g4, u4);
                                        for (int r = 0; r < 4; ++r) {
                                            float gv = g4[r], uv = u4[r];
                                            if (lim > 0.0f) {
                                                if (gv > lim) gv = lim;
                                                if (uv > lim) uv = lim;
                                                else if (uv < -lim) uv = -lim;
                                            }
                                            dst[s * 4 + r] = (gv / (1.0f + expf(-gv))) * uv;
                                        }
                                    }
                                }
                                off += mb;
                            }
                            bar2.nodes[node].barrier_local_only(cpn, spin_lim);
                            int blk_base = (steal_z42 || zone == 8) ? (node * 9) : ((zone == 4) ? (z4_rank[node] * 18) : (z2_rank[node] * 36));
                            int n_blks   = (steal_z42 || zone == 8) ? 9 : ((zone == 4) ? 18 : 36);
                            int tot_q    = cnt * n_blks;
                            for (int q = ltid; q < tot_q; q += cpn) {
                                int m = q / n_blks;
                                int b = blk_base + (q % n_blks);
                                quantize_block32_split(
                                    ibuf + (size_t)m * INTER_DIM + b * 32,
                                    heo  + (size_t)m * INTER_DIM + b * 32,
                                    hs   + (size_t)m * K_BLKS_I  + b
                                );
                            }
                        }
                        bar1.wait_all(node, cpn, spin_lim);

                        if (act) {
                            const NumaShardPtrs sh = steal_z42 ? get_steal_shard(es, node) : es.shards[node];
                            for (int off = 0; off < cnt; ) {
                                int rem = cnt - off;
                                int mb = (rem >= 8) ? 8 : (rem >= 4 ? 4 : (rem == 3 ? 3 : (rem == 2 ? 2 : 1)));
                                auto exec_w2 = [&](auto tag) {
                                    constexpr int MB = decltype(tag)::value;
                                    const int8_t* hps[MB];
                                    const float*  sps[MB];
                                    for (int m = 0; m < MB; ++m) {
                                        hps[m] = heo + (size_t)(off + m) * INTER_DIM;
                                        sps[m] = hs  + (size_t)(off + m) * K_BLKS_I;
                                    }
                                    for (int s = s2b; s < s2e; ++s) {
                                        float o4[MB][4];
                                        mxfp4_strip4_bm<K_BLKS_I, MB>(&sh.w2[s], hps, sps, o4);
                                        for (int m = 0; m < MB; ++m) {
                                            float* dst = y_acc + (size_t)tids[off + m] * HIDDEN_DIM + w2b + s * 4;
                                            float rw = trws[off + m];
                                            dst[0] += rw * o4[m][0]; dst[1] += rw * o4[m][1];
                                            dst[2] += rw * o4[m][2]; dst[3] += rw * o4[m][3];
                                        }
                                    }
                                };
                                if (mb == 8) exec_w2(std::integral_constant<int, 8>{});
                                else if (mb == 4) exec_w2(std::integral_constant<int, 4>{});
                                else if (mb == 3) exec_w2(std::integral_constant<int, 3>{});
                                else if (mb == 2) exec_w2(std::integral_constant<int, 2>{});
                                else {
                                    float* dst_base = y_acc + (size_t)tids[off] * HIDDEN_DIM + w2b;
                                    float rw = trws[off];
                                    for (int s = s2b; s < s2e; ++s) {
                                        float o4[4];
                                        mxfp4_strip4_b1<K_BLKS_I>(&sh.w2[s], heo + (size_t)off * INTER_DIM, hs + (size_t)off * K_BLKS_I, o4);
                                        float* dst = dst_base + s * 4;
                                        dst[0] += rw * o4[0]; dst[1] += rw * o4[1];
                                        dst[2] += rw * o4[2]; dst[3] += rw * o4[3];
                                    }
                                }
                                off += mb;
                            }
                        }
                    }
                };

                if (!sp_jobs_z8.empty()) run_zone_jobs(sp_jobs_z8, 8);
                if (!sp_jobs_z4.empty()) {
                    if (!steal_z42) bar2.wait_all(node, cpn, spin_lim);
                    run_zone_jobs(sp_jobs_z4, 4);
                }
                if (!sp_jobs_z2.empty()) {
                    if (!steal_z42) bar2.wait_all(node, cpn, spin_lim);
                    run_zone_jobs(sp_jobs_z2, 2);
                }
                if (sp_use_bf16) {
                    bar1.wait_all(node, cpn, spin_lim);
                    for (int u = tid; u < U; u += n_threads) {
                        convert_f32_to_bf16_row(y_acc + (size_t)u * HIDDEN_DIM, sp_y_bf16 + (size_t)u * HIDDEN_DIM, HIDDEN_DIM);
                    }
                }
            }

            if (node_wake[node].local_done.fetch_add(1, std::memory_order_acq_rel) == cpn - 1) {
                node_wake[node].local_done.store(0, std::memory_order_relaxed);
                done_nodes.fetch_add(1, std::memory_order_release);
            }
        }
    }

    void launch(JobKind kind) {
        cur_kind = kind;
        done_nodes.store(0, std::memory_order_relaxed);
        for (int n = 0; n < NNODES; ++n) {
            node_wake[n].gen.fetch_add(1, std::memory_order_release);
        }
    }

    void wait_done() {
        const int wake_spin = g_topo.wake_spin_limit();
        int spin = 0;
        while (done_nodes.load(std::memory_order_acquire) < NNODES) {
            if (++spin < wake_spin) cpu_relax();
            else sched_yield();
        }
    }
};

static PersistentEngine g_eng;

// ============================================================================
// Dedicated Dual-Channel PrefillFeeder (pinned to per-node IO cores)
// ============================================================================
struct FeederChannel {
    static constexpr int CPN_F = 2;
    static constexpr int NT_F  = NNODES * CPN_F;
    bool started = false;
    int ch_id = 0;
    std::vector<std::thread> workers;

    struct alignas(64) NodeGen { std::atomic<uint64_t> gen{0}; };
    NodeGen node_gen[NNODES];
    alignas(64) std::atomic<int> done_cnt{0};
    alignas(64) std::atomic<int> sleeping_cnt{0};
    std::mutex sleep_mtx;
    std::condition_variable sleep_cv;
    bool stop_flag = false;

    int n_experts = 0;
    const int32_t* sids = nullptr;
    uint8_t* dst_w = nullptr;
    uint8_t* dst_s = nullptr;

    ~FeederChannel() { shutdown(); }

    void start(int channel_id) {
        if (started) return;
        g_topo.discover();
        ch_id = channel_id;
        stop_flag = false;
        for (int n = 0; n < NNODES; ++n) node_gen[n].gen.store(0, std::memory_order_relaxed);
        done_cnt.store(0, std::memory_order_relaxed);
        sleeping_cnt.store(0, std::memory_order_relaxed);
        workers.reserve(NT_F);
        for (int t = 0; t < NT_F; ++t) {
            workers.emplace_back(&FeederChannel::loop, this, t);
        }
        started = true;
    }

    void shutdown() {
        if (!started) return;
        {
            std::lock_guard<std::mutex> lk(sleep_mtx);
            stop_flag = true;
            for (int n = 0; n < NNODES; ++n) node_gen[n].gen.fetch_add(1, std::memory_order_release);
        }
        sleep_cv.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
        workers.clear();
        started = false;
    }

    void loop(int tid) {
        int node = tid / CPN_F;
        int ltid = tid % CPN_F;
        int io_slot = (ch_id * CPN_F + ltid) & 3;
        pin_thread_to_cpu(g_topo.io_cpus[node][io_slot]);
        const int spin_lim = g_topo.oversubscribed ? 256 : 350000;

        uint64_t seen = 0;
        while (true) {
            uint64_t g;
            int spin = 0;
            while ((g = node_gen[node].gen.load(std::memory_order_acquire)) == seen) {
                if (++spin < spin_lim) {
                    cpu_relax();
                } else {
                    std::unique_lock<std::mutex> lk(sleep_mtx);
                    sleeping_cnt.fetch_add(1, std::memory_order_acq_rel);
                    sleep_cv.wait(lk, [&]() {
                        return node_gen[node].gen.load(std::memory_order_acquire) != seen;
                    });
                    sleeping_cnt.fetch_sub(1, std::memory_order_relaxed);
                    spin = 0;
                }
            }
            seen = g;
            if (stop_flag) break;

            for (int ei = 0; ei < n_experts; ++ei) {
                int sid = sids[ei];
                if (sid < 0 || sid >= g_eng.max_slots) continue;
                const ExpertSlot& es = g_eng.slots[sid];
                bool act = (es.zone == 8) || (es.zone == 4 && g_eng.z4_rank[node] >= 0) || (es.zone == 2 && g_eng.z2_rank[node] >= 0);
                if (!act) continue;
                int s13b, s13e, w13b, s2b, s2e, w2b;
                if (es.zone == 8) {
                    s13b = (ltid * W13_STRIPS_8) / CPN_F;
                    s13e = ((ltid + 1) * W13_STRIPS_8) / CPN_F;
                    w13b = node * W13_ROWS_8;
                    s2b  = (ltid * W2_STRIPS_8) / CPN_F;
                    s2e  = ((ltid + 1) * W2_STRIPS_8) / CPN_F;
                    w2b  = node * W2_ROWS_8;
                } else if (es.zone == 4) {
                    int r4 = g_eng.z4_rank[node];
                    s13b = (ltid * W13_STRIPS_4) / CPN_F;
                    s13e = ((ltid + 1) * W13_STRIPS_4) / CPN_F;
                    w13b = r4 * W13_ROWS_4;
                    s2b  = (ltid * W2_STRIPS_4) / CPN_F;
                    s2e  = ((ltid + 1) * W2_STRIPS_4) / CPN_F;
                    w2b  = r4 * W2_ROWS_4;
                } else {
                    int r2 = g_eng.z2_rank[node];
                    s13b = (ltid * W13_STRIPS_2) / CPN_F;
                    s13e = ((ltid + 1) * W13_STRIPS_2) / CPN_F;
                    w13b = r2 * W13_ROWS_2;
                    s2b  = (ltid * W2_STRIPS_2) / CPN_F;
                    s2e  = ((ltid + 1) * W2_STRIPS_2) / CPN_F;
                    w2b  = r2 * W2_ROWS_2;
                }
                const NumaShardPtrs& sh = es.shards[node];
                uint8_t* ew13 = dst_w + (size_t)ei * EXPERT_RAW_W_BYTES;
                uint8_t* ew2  = ew13  + EXPERT_RAW_W13_BYTES;
                uint8_t* es13 = dst_s + (size_t)ei * EXPERT_RAW_S_BYTES;
                uint8_t* es2  = es13  + EXPERT_RAW_S13_BYTES;

                constexpr size_t ROW_W13 = HIDDEN_DIM / 2; // 2560
                constexpr size_t ROW_W2  = INTER_DIM  / 2; // 1152
                for (int s = s13b; s < s13e; ++s) {
                    int rb1 = w13b + s * 4;
                    int rb3 = INTER_DIM + rb1;
                    const uint8_t* wp1 = sh.w1[s].w;
                    const uint8_t* sp1 = sh.w1[s].s;
                    const uint8_t* wp3 = sh.w3[s].w;
                    const uint8_t* sp3 = sh.w3[s].s;
                    for (int r = 0; r < 4; ++r) {
                        uint8_t* dw1 = ew13 + (size_t)(rb1 + r) * ROW_W13;
                        uint8_t* ds1 = es13 + (size_t)(rb1 + r) * K_BLKS_H;
                        for (int b = 0; b < K_BLKS_H; ++b) {
                            memcpy(dw1 + b * 16, wp1 + b * 64 + r * 16, 16);
                            ds1[b] = sp1[b * 4 + r];
                        }
                    }
                    for (int r = 0; r < 4; ++r) {
                        uint8_t* dw3 = ew13 + (size_t)(rb3 + r) * ROW_W13;
                        uint8_t* ds3 = es13 + (size_t)(rb3 + r) * K_BLKS_H;
                        for (int b = 0; b < K_BLKS_H; ++b) {
                            memcpy(dw3 + b * 16, wp3 + b * 64 + r * 16, 16);
                            ds3[b] = sp3[b * 4 + r];
                        }
                    }
                }
                for (int s = s2b; s < s2e; ++s) {
                    int rb2 = w2b + s * 4;
                    const uint8_t* wp2 = sh.w2[s].w;
                    const uint8_t* sp2 = sh.w2[s].s;
                    for (int r = 0; r < 4; ++r) {
                        uint8_t* dw2 = ew2 + (size_t)(rb2 + r) * ROW_W2;
                        uint8_t* ds2 = es2 + (size_t)(rb2 + r) * K_BLKS_I;
                        for (int b = 0; b < K_BLKS_I; ++b) {
                            memcpy(dw2 + b * 16, wp2 + b * 64 + r * 16, 16);
                            ds2[b] = sp2[b * 4 + r];
                        }
                    }
                }
            }
            done_cnt.fetch_add(1, std::memory_order_release);
        }
    }

    void gather(int n_ex, const int32_t* slot_ids, uint8_t* out_w, uint8_t* out_s) {
        if (!started) start(ch_id);
        n_experts = n_ex;
        sids = slot_ids;
        dst_w = out_w;
        dst_s = out_s;
        done_cnt.store(0, std::memory_order_relaxed);
        for (int n = 0; n < NNODES; ++n) node_gen[n].gen.fetch_add(1, std::memory_order_release);
        if (sleeping_cnt.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx);
            sleep_cv.notify_all();
        }
        const int wake_spin = g_topo.wake_spin_limit();
        int spin = 0;
        while (done_cnt.load(std::memory_order_acquire) < NT_F) {
            if (++spin < wake_spin) cpu_relax();
            else sched_yield();
        }
    }
};

static FeederChannel g_feeders[2];

// ============================================================================
// Persistent 8-Thread O_DIRECT NVMe Cold-Expert Prefetch Pool
// ============================================================================
struct ColdPrefetchPool {
    std::thread workers[NNODES];
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    bool started = false;
    bool stop = false;
    uint64_t gen = 0;
    int done_cnt = 0;
    std::vector<int32_t> cidxs;
    std::vector<int32_t> dslots;

    ~ColdPrefetchPool() { shutdown(); }

    void start() {
        if (started) return;
        g_topo.discover();
        stop = false;
        gen = 0;
        done_cnt = NNODES;
        for (int n = 0; n < NNODES; ++n) {
            workers[n] = std::thread([this, n]() {
                pin_thread_to_cpu(g_topo.io_cpus[n][3]);
                uint64_t my_gen = 0;
                while (true) {
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) break;
                        my_gen = gen;
                    }
                    int n_ex = (int)cidxs.size();
                    for (int i = 0; i < n_ex; ++i) {
                        int cidx = cidxs[i], dslot = dslots[i];
                        if (cidx < 0 || dslot < 0 || dslot >= g_eng.cap8) continue;
                        const ExpertSlot& es = g_eng.slots[dslot];
                        off_t off = (off_t)cidx * (off_t)EXPERT_COLD_BYTES + (off_t)n * (off_t)SHARD8_ALIGNED_BYTES;
                        uint8_t* dst = es.shards[n].base;
                        size_t done = 0;
                        while (done < SHARD8_ALIGNED_BYTES) {
                            ssize_t r = pread(g_eng.cold_fd, dst + done, SHARD8_ALIGNED_BYTES - done, off + (off_t)done);
                            if (r <= 0) break;
                            done += (size_t)r;
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (++done_cnt == NNODES) cv_done.notify_all();
                    }
                }
            });
        }
        started = true;
    }

    void wait() {
        if (!started) return;
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return done_cnt == NNODES; });
    }

    void launch(int n_experts, const int32_t* cold_idxs, const int32_t* dst_slots) {
        if (n_experts <= 0 || g_eng.cold_fd < 0) return;
        if (!started) start();
        wait();
        {
            std::lock_guard<std::mutex> lk(mtx);
            cidxs.assign(cold_idxs, cold_idxs + n_experts);
            dslots.assign(dst_slots, dst_slots + n_experts);
            done_cnt = 0;
            ++gen;
        }
        cv_work.notify_all();
    }

    void shutdown() {
        if (!started) return;
        wait();
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (int n = 0; n < NNODES; ++n) {
            if (workers[n].joinable()) workers[n].join();
        }
        started = false;
    }
};

static ColdPrefetchPool g_cold_pf_pool;

// ============================================================================
// Direct NVMe Engram Reader + Persistent 32-Thread Parallel I/O Pool (QD=32)
// ============================================================================
struct EngramTableHandle {
    int fd = -1;
    uint64_t weight_file_offset = 0;
    uint64_t scale_file_offset  = 0;
    int head_dim = 256;
    int scale_cols = 8;
};
static EngramTableHandle g_engram[2];

static inline float ue8m0_to_fp32(uint8_t e) {
    if (e == 255) return 0.0f;
    if (e == 0) return ldexpf(1.0f, -127);
    uint32_t eb = (uint32_t)e << 23;
    float sf;
    memcpy(&sf, &eb, 4);
    return sf;
}

static void do_engram_lookup_slice(
    int table_idx, const int64_t* row_ids, int i0, int i1, float* out_fp32
) {
    const EngramTableHandle& h = g_engram[table_idx];
    const int hd = h.head_dim;
    const int sc = h.scale_cols;
    uint8_t wbuf[256];
    uint8_t sbuf[8];
    for (int i = i0; i < i1; ++i) {
        int64_t rid = row_ids[i];
        float* dst = out_fp32 + (size_t)i * hd;
        if (rid < 0) {
            memset(dst, 0, hd * sizeof(float));
            continue;
        }
        ssize_t r1 = pread(h.fd, wbuf, hd, (off_t)(h.weight_file_offset + (uint64_t)rid * hd));
        ssize_t r2 = pread(h.fd, sbuf, sc, (off_t)(h.scale_file_offset  + (uint64_t)rid * sc));
        if (r1 != hd || r2 != sc) {
            memset(dst, 0, hd * sizeof(float));
            continue;
        }
        for (int b = 0; b < sc; ++b) {
            float sf = ue8m0_to_fp32(sbuf[b]);
            for (int j = 0; j < 32; ++j) {
                dst[b * 32 + j] = FP8_E4M3_LUT[wbuf[b * 32 + j]] * sf;
            }
        }
    }
}

struct EngramPool {
    static constexpr int NTHREADS = 32;
    std::thread workers[NTHREADS];
    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    bool started = false;
    bool stop = false;
    uint64_t gen = 0;
    int done_cnt = NTHREADS;
    int cur_table = 0;
    const int64_t* cur_rids = nullptr;
    int cur_nrows = 0;
    int cur_active = NTHREADS;
    float* cur_out = nullptr;

    ~EngramPool() { shutdown(); }

    void start() {
        if (started) return;
        g_topo.discover();
        stop = false;
        done_cnt = NTHREADS;
        for (int tid = 0; tid < NTHREADS; ++tid) {
            workers[tid] = std::thread([this, tid]() {
                int node = tid % NNODES;
                int io_slot = (tid / NNODES) & 3;
                pin_thread_to_cpu(g_topo.io_cpus[node][io_slot]);
                uint64_t my_gen = 0;
                while (true) {
                    int t_idx = 0, nrows = 0, act = 1;
                    const int64_t* rids = nullptr;
                    float* out = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) break;
                        my_gen = gen;
                        t_idx = cur_table;
                        rids = cur_rids;
                        nrows = cur_nrows;
                        act = cur_active;
                        out = cur_out;
                    }
                    if (tid < act && nrows > 0 && rids && out) {
                        int i0 = (int)(((int64_t)nrows * tid) / act);
                        int i1 = (int)(((int64_t)nrows * (tid + 1)) / act);
                        if (i0 < i1) {
                            do_engram_lookup_slice(t_idx, rids, i0, i1, out);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (++done_cnt == NTHREADS) cv_done.notify_all();
                    }
                }
            });
        }
        started = true;
    }

    void wait() {
        if (!started) return;
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return done_cnt == NTHREADS; });
    }

    void launch(int table_idx, const int64_t* row_ids, int n_rows, float* out_fp32) {
        if (n_rows <= 0 || !row_ids || !out_fp32) return;
        if (!started) start();
        wait();
        {
            std::lock_guard<std::mutex> lk(mtx);
            cur_table = table_idx;
            cur_rids = row_ids;
            cur_nrows = n_rows;
            int act = (n_rows + 7) / 8;
            if (act < 1) act = 1;
            if (act > NTHREADS) act = NTHREADS;
            cur_active = act;
            cur_out = out_fp32;
            done_cnt = 0;
            ++gen;
        }
        cv_work.notify_all();
    }

    void shutdown() {
        if (!started) return;
        wait();
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (int tid = 0; tid < NTHREADS; ++tid) {
            if (workers[tid].joinable()) workers[tid].join();
        }
        started = false;
    }
};

static EngramPool g_engram_pool;

extern "C" {

void dsv41_set_cpu_config(int max_cpn, int reserve_cores_per_node) {
    if (max_cpn >= 1 && max_cpn <= MAX_CPN) g_topo.max_cpn_cfg = max_cpn;
    if (reserve_cores_per_node >= 0) g_topo.reserve_cores_per_node = reserve_cores_per_node;
    g_topo.discover(true);
}

int dsv41_get_topology_info(
    int* out_n_phys, int* out_cpn, int* out_total_workers, int* out_total_cpus
) {
    g_topo.discover();
    if (out_n_phys)        *out_n_phys        = g_topo.n_phys;
    if (out_cpn)           *out_cpn           = g_topo.cpn;
    if (out_total_workers) *out_total_workers = g_topo.n_workers;
    if (out_total_cpus)    *out_total_cpus    = g_topo.total_avail_cpus;
    return DSV41_USE_ARM_DOTPROD;
}

int dsv41_pool_init_v4(
    int max_slots_8numa, int max_slots_4numa, int max_slots_2numa,
    const int32_t* z4_nodes_in, const int32_t* z2_nodes_in
) {
    return g_eng.init(max_slots_8numa, max_slots_4numa, max_slots_2numa, z4_nodes_in, z2_nodes_in);
}

int dsv41_pool_init_v3(int max_slots_8numa, int max_slots_4numa) {
    return g_eng.init(max_slots_8numa, max_slots_4numa, 0, nullptr, nullptr);
}

int dsv41_pool_init(int num_layers, int num_experts_per_layer, int max_ram_slots) {
    (void)num_layers; (void)num_experts_per_layer;
    return g_eng.init(max_ram_slots, 0);
}

void dsv41_pool_shutdown() {
    g_engram_pool.shutdown();
    g_cold_pf_pool.shutdown();
    g_feeders[0].shutdown();
    g_feeders[1].shutdown();
    g_eng.shutdown();
}

void dsv41_set_thread_numa_bind(int node) {
    g_topo.discover();
    if (g_topo.n_phys <= 1) return;
    if (node < 0) {
        syscall(SYS_set_mempolicy, 0 /* MPOL_DEFAULT */, nullptr, 0);
    } else if (node < 64) {
        unsigned long mask = 1UL << node;
        syscall(SYS_set_mempolicy, MPOL_BIND, &mask, 64);
    }
}

int dsv41_feeder_gather_raw_batch(
    int channel_id, int n_experts, const int32_t* slot_ids,
    uint8_t* dst_w_slab, uint8_t* dst_s_slab
) {
    if (channel_id < 0 || channel_id > 1 || n_experts <= 0) return -1;
    if (!g_feeders[channel_id].started) g_feeders[channel_id].start(channel_id);
    g_feeders[channel_id].gather(n_experts, slot_ids, dst_w_slab, dst_s_slab);
    return 0;
}

int dsv41_cold_prefetch_batch_async(int n_experts, const int32_t* cold_idxs, const int32_t* dst_slots) {
    g_cold_pf_pool.launch(n_experts, cold_idxs, dst_slots);
    return 0;
}

int dsv41_cold_prefetch_wait() {
    g_cold_pf_pool.wait();
    return 0;
}

static int launch_sparse_prefill_impl(
    int n_unique_toks, const float* x_f32, const uint16_t* x_bf16,
    int n_jobs, const int32_t* job_sids, const int32_t* job_offs,
    const int32_t* tok_ids, const float* tok_rws,
    float swiglu_limit, float* y_f32, uint16_t* y_bf16, bool use_bf16
) {
    if (n_unique_toks <= 0 || n_jobs <= 0) return 0;
    int nnz = job_offs[n_jobs];
    g_eng.sp_n_toks = n_unique_toks;
    g_eng.sp_x = x_f32;
    g_eng.sp_x_bf16 = x_bf16;
    g_eng.sp_y = y_f32;
    g_eng.sp_y_bf16 = y_bf16;
    g_eng.sp_use_bf16 = use_bf16;
    g_eng.sp_limit = swiglu_limit;
    g_eng.sp_jobs_z8.clear();
    g_eng.sp_jobs_z4.clear();
    g_eng.sp_jobs_z2.clear();
    int max_cnt = 0;
    for (int j = 0; j < n_jobs; ++j) {
        int sid = job_sids[j];
        int off = job_offs[j];
        int cnt = job_offs[j + 1] - off;
        if (cnt <= 0 || sid < 0 || sid >= g_eng.max_slots) continue;
        if (cnt > max_cnt) max_cnt = cnt;
        if (g_eng.slots[sid].zone == 8) g_eng.sp_jobs_z8.push_back({sid, off, cnt});
        else if (g_eng.slots[sid].zone == 4) g_eng.sp_jobs_z4.push_back({sid, off, cnt});
        else g_eng.sp_jobs_z2.push_back({sid, off, cnt});
    }
    if (g_eng.sp_jobs_z8.empty() && g_eng.sp_jobs_z4.empty() && g_eng.sp_jobs_z2.empty()) {
        if (use_bf16) memset(y_bf16, 0, (size_t)n_unique_toks * HIDDEN_DIM * sizeof(uint16_t));
        else memset(y_f32, 0, (size_t)n_unique_toks * HIDDEN_DIM * sizeof(float));
        return 0;
    }
    g_eng.sp_tok_ids.assign(tok_ids, tok_ids + nnz);
    g_eng.sp_tok_rws.assign(tok_rws, tok_rws + nnz);

    if ((int)g_eng.sp_x_eo.size() < n_unique_toks * HIDDEN_DIM) {
        g_eng.sp_x_eo.resize((size_t)n_unique_toks * HIDDEN_DIM);
        g_eng.sp_x_s.resize((size_t)n_unique_toks * K_BLKS_H);
    }
    if (use_bf16 && (int)g_eng.sp_y_scratch.size() < n_unique_toks * HIDDEN_DIM) {
        g_eng.sp_y_scratch.resize((size_t)n_unique_toks * HIDDEN_DIM);
    }
    if (max_cnt > g_eng.sp_max_cnt) {
        g_eng.sp_max_cnt = max_cnt;
        for (int b = 0; b < 2; ++b) {
            g_eng.sp_inter[b].resize((size_t)max_cnt * INTER_DIM);
            g_eng.sp_h_eo[b].resize((size_t)max_cnt * INTER_DIM);
            g_eng.sp_h_s[b].resize((size_t)max_cnt * K_BLKS_I);
        }
    }
    g_eng.launch(JobKind::FORWARD_SPARSE_PREFILL);
    return 1;
}

int dsv41_moe_launch_sparse_prefill_async(
    int n_unique_toks, const float* x_unique,
    int n_jobs, const int32_t* job_sids, const int32_t* job_offs,
    const int32_t* tok_ids, const float* tok_rws,
    float swiglu_limit, float* y_unique
) {
    return launch_sparse_prefill_impl(
        n_unique_toks, x_unique, nullptr, n_jobs, job_sids, job_offs,
        tok_ids, tok_rws, swiglu_limit, y_unique, nullptr, false
    );
}

int dsv41_moe_launch_sparse_prefill_bf16_async(
    int n_unique_toks, const uint16_t* x_unique_bf16,
    int n_jobs, const int32_t* job_sids, const int32_t* job_offs,
    const int32_t* tok_ids, const float* tok_rws,
    float swiglu_limit, uint16_t* y_unique_bf16
) {
    return launch_sparse_prefill_impl(
        n_unique_toks, nullptr, x_unique_bf16, n_jobs, job_sids, job_offs,
        tok_ids, tok_rws, swiglu_limit, nullptr, y_unique_bf16, true
    );
}

int dsv41_pool_load_expert(
    int slot_idx, int layer_id, int expert_id,
    const uint8_t* w1_raw, const uint8_t* s1_raw,
    const uint8_t* w3_raw, const uint8_t* s3_raw,
    const uint8_t* w2_raw, const uint8_t* s2_raw
) {
    if (slot_idx < 0 || slot_idx >= g_eng.max_slots) return -1;
    g_eng.slots[slot_idx].layer_id = layer_id;
    g_eng.slots[slot_idx].expert_id = expert_id;
    g_eng.load_slot = slot_idx;
    g_eng.lw1 = w1_raw; g_eng.ls1 = s1_raw;
    g_eng.lw3 = w3_raw; g_eng.ls3 = s3_raw;
    g_eng.lw2 = w2_raw; g_eng.ls2 = s2_raw;
    g_eng.launch(JobKind::LOAD_RAW);
    g_eng.wait_done();
    return 0;
}

int dsv41_cold_open(const char* path, int write_mode) {
    if (g_eng.cold_fd >= 0) close(g_eng.cold_fd);
    int flags = write_mode ? (O_RDWR | O_CREAT) : (O_RDONLY | O_DIRECT);
    g_eng.cold_fd = open(path, flags, 0644);
    if (g_eng.cold_fd < 0 && !write_mode && errno == EINVAL) {
        // Fallback when filesystem (e.g., tmpfs/overlayfs) does not support O_DIRECT
        g_eng.cold_fd = open(path, O_RDONLY, 0644);
    }
    return g_eng.cold_fd >= 0 ? 0 : -1;
}

int dsv41_cold_sync() {
    if (g_eng.cold_fd >= 0) return fsync(g_eng.cold_fd);
    return 0;
}

int dsv41_cold_dump_slot(int src_slot_idx, int cold_idx) {
    if (g_eng.cold_fd < 0 || src_slot_idx < 0 || src_slot_idx >= g_eng.cap8) return -1;
    const ExpertSlot& es = g_eng.slots[src_slot_idx];
    for (int n = 0; n < NNODES; ++n) {
        off_t off = (off_t)cold_idx * (off_t)EXPERT_COLD_BYTES + (off_t)n * (off_t)SHARD8_ALIGNED_BYTES;
        size_t done = 0;
        while (done < SHARD8_ALIGNED_BYTES) {
            ssize_t w = pwrite(g_eng.cold_fd, es.shards[n].base + done, SHARD8_ALIGNED_BYTES - done, off + (off_t)done);
            if (w <= 0) return -2;
            done += (size_t)w;
        }
    }
    return 0;
}

int dsv41_cold_fetch_to_slot(int cold_idx, int dst_slot_idx) {
    if (g_eng.cold_fd < 0 || dst_slot_idx < 0 || dst_slot_idx >= g_eng.cap8) return -1;
    g_eng.cold_idx_arg = cold_idx;
    g_eng.cold_dst_slot = dst_slot_idx;
    g_eng.launch(JobKind::FETCH_COLD);
    g_eng.wait_done();
    return 0;
}

int dsv41_cold_fetch_batch(int n_experts, const int32_t* cold_idxs, const int32_t* dst_slots) {
    if (g_eng.cold_fd < 0 || n_experts <= 0) return -1;
    g_eng.cold_batch_n = n_experts;
    g_eng.cold_batch_cidxs = cold_idxs;
    g_eng.cold_batch_dslots = dst_slots;
    g_eng.launch(JobKind::FETCH_COLD_BATCH);
    g_eng.wait_done();
    return 0;
}

void dsv41_set_work_stealing(int enable) {
    g_eng.steal_z42 = (enable != 0);
}

int dsv41_unpack_slot_w8a16(
    int slot_idx,
    int8_t* out_w13_kn,
    uint16_t* out_s13_gn,
    int8_t* out_w2_kn,
    uint16_t* out_s2_gn
) {
    if (slot_idx < 0 || slot_idx >= g_eng.max_slots) return -1;
    g_eng.unpack_slot = slot_idx;
    g_eng.up_w13 = out_w13_kn;
    g_eng.up_s13 = out_s13_gn;
    g_eng.up_w2  = out_w2_kn;
    g_eng.up_s2  = out_s2_gn;
    g_eng.launch(JobKind::UNPACK_W8A16);
    g_eng.wait_done();
    return 0;
}

int dsv41_moe_launch_b1_async(
    const float* x_in, const int32_t* slot_ids, const float* router_w,
    int n_active, float swiglu_limit, float* y_out
) {
    if (n_active <= 0 || n_active > PersistentEngine::MAX_TOPK) return -1;
    quantize_act_split(x_in, g_eng.x_eo_buf[0], g_eng.x_s_buf[0], K_BLKS_H);
    g_eng.fwd_B = 1;
    g_eng.fwd_topk = n_active;
    g_eng.fwd_limit = swiglu_limit;
    g_eng.fwd_x = x_in;
    g_eng.fwd_sids = slot_ids;
    g_eng.fwd_rw = router_w;
    g_eng.fwd_y = y_out;
    g_eng.launch(JobKind::FORWARD_B1);
    return 0;
}

int dsv41_moe_wait() {
    g_eng.wait_done();
    return 0;
}

int dsv41_moe_forward_b1(
    const float* x_in, const int32_t* slot_ids, const float* router_w,
    int n_active, float swiglu_limit, float* y_out
) {
    int rc = dsv41_moe_launch_b1_async(x_in, slot_ids, router_w, n_active, swiglu_limit, y_out);
    if (rc != 0) return rc;
    g_eng.wait_done();
    return 0;
}

int dsv41_moe_launch_batch_async(
    int B, const float* x_in, const int32_t* slot_ids, const float* router_w,
    int topk, float swiglu_limit, float* y_out
) {
    if (B <= 0 || B > PersistentEngine::MAX_BATCH || topk <= 0 || topk > PersistentEngine::MAX_TOPK) return -1;
    if (B == 1) return dsv41_moe_launch_b1_async(x_in, slot_ids, router_w, topk, swiglu_limit, y_out);

    g_eng.batch_jobs.clear();
    g_eng.batch_jobs.reserve(B * topk);
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < topk; ++k) {
            int sid = slot_ids[b * topk + k];
            if (sid < 0 || sid >= g_eng.max_slots) continue;
            float rw = router_w[b * topk + k];
            bool found = false;
            for (auto& j : g_eng.batch_jobs) {
                if (j.slot_id == sid) { j.refs.push_back({b, k, rw}); found = true; break; }
            }
            if (!found) g_eng.batch_jobs.push_back({sid, {{b, k, rw}}});
        }
    }
    memset(y_out, 0, (size_t)B * HIDDEN_DIM * sizeof(float));
    g_eng.fwd_B = B;
    g_eng.fwd_topk = topk;
    g_eng.fwd_limit = swiglu_limit;
    g_eng.fwd_x = x_in;
    g_eng.fwd_sids = slot_ids;
    g_eng.fwd_rw = router_w;
    g_eng.fwd_y = y_out;
    g_eng.launch(JobKind::FORWARD_BATCH);
    return 0;
}

int dsv41_moe_forward_batch(
    int B, const float* x_in, const int32_t* slot_ids, const float* router_w,
    int topk, float swiglu_limit, float* y_out
) {
    int rc = dsv41_moe_launch_batch_async(B, x_in, slot_ids, router_w, topk, swiglu_limit, y_out);
    if (rc != 0) return rc;
    g_eng.wait_done();
    return 0;
}

int dsv41_engram_open(int table_idx, const char* path, uint64_t weight_off, uint64_t scale_off, int head_dim) {
    init_fp8_e4m3_lut();
    if (table_idx < 0 || table_idx >= 2) return -1;
    if (g_engram[table_idx].fd >= 0) close(g_engram[table_idx].fd);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -2;
    g_engram[table_idx].fd = fd;
    g_engram[table_idx].weight_file_offset = weight_off;
    g_engram[table_idx].scale_file_offset = scale_off;
    g_engram[table_idx].head_dim = head_dim;
    g_engram[table_idx].scale_cols = head_dim / 32;
    return 0;
}

int dsv41_engram_lookup(int table_idx, const int64_t* row_ids, int n_rows, float* out_fp32) {
    if (table_idx < 0 || table_idx >= 2 || g_engram[table_idx].fd < 0) return -1;
    g_engram_pool.launch(table_idx, row_ids, n_rows, out_fp32);
    g_engram_pool.wait();
    return 0;
}

int dsv41_engram_launch_async(int table_idx, const int64_t* row_ids, int n_rows, float* out_fp32) {
    if (table_idx < 0 || table_idx >= 2 || g_engram[table_idx].fd < 0) return -1;
    g_engram_pool.launch(table_idx, row_ids, n_rows, out_fp32);
    return 0;
}

int dsv41_engram_wait() {
    g_engram_pool.wait();
    return 0;
}

// Exact 20-iter mHC Sinkhorn-Knopp on CPU (~200 ns/token)
void dsv41_hc_sinkhorn(
    int N,
    const float* __restrict__ mixes,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    int sinkhorn_iters,
    float eps,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out
) {
    const float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2];
    for (int i = 0; i < N; ++i) {
        const float* m = mixes + i * 24;
        float* pre  = pre_out  + i * 4;
        float* post = post_out + i * 4;
        float* c    = comb_out + i * 16;

        for (int j = 0; j < 4; ++j) {
            float v0 = m[j] * s0 + hc_base[j];
            pre[j] = 1.0f / (1.0f + expf(-v0)) + eps;
            float v1 = m[j + 4] * s1 + hc_base[j + 4];
            post[j] = 2.0f / (1.0f + expf(-v1));
        }

        for (int r = 0; r < 4; ++r) {
            float rmax = -1e30f;
            float tmp[4];
            for (int k = 0; k < 4; ++k) {
                tmp[k] = m[8 + r * 4 + k] * s2 + hc_base[8 + r * 4 + k];
                if (tmp[k] > rmax) rmax = tmp[k];
            }
            float rsum = 0.0f;
            for (int k = 0; k < 4; ++k) { tmp[k] = expf(tmp[k] - rmax); rsum += tmp[k]; }
            float inv = 1.0f / rsum;
            for (int k = 0; k < 4; ++k) c[r * 4 + k] = tmp[k] * inv + eps;
        }
        for (int k = 0; k < 4; ++k) {
            float csum = c[k] + c[4 + k] + c[8 + k] + c[12 + k] + eps;
            float inv = 1.0f / csum;
            c[k] *= inv; c[4 + k] *= inv; c[8 + k] *= inv; c[12 + k] *= inv;
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int r = 0; r < 4; ++r) {
                float rsum = c[r*4] + c[r*4+1] + c[r*4+2] + c[r*4+3] + eps;
                float inv = 1.0f / rsum;
                c[r*4] *= inv; c[r*4+1] *= inv; c[r*4+2] *= inv; c[r*4+3] *= inv;
            }
            for (int k = 0; k < 4; ++k) {
                float csum = c[k] + c[4 + k] + c[8 + k] + c[12 + k] + eps;
                float inv = 1.0f / csum;
                c[k] *= inv; c[4 + k] *= inv; c[8 + k] *= inv; c[12 + k] *= inv;
            }
        }
    }
}

} // extern "C"
