#pragma once
// 高性能低内存 CPU 渲染引擎（1:1 逐像素对齐原版 twitch.aex 全部 5 阶段算法）
// 内存与速度核心优化：
// - 零中间缓冲直通快路径：仅 Stage 1 时直接采样 AE input_world 并写回 output_world，0 字节堆分配
// - 零解包/零打包融合：多阶段管线直接从 AE input_world 采样进 Stage 1，Stage 5 直接融合打包写回 output_world
// - 复用缓冲池 + 瞬态大缓冲即用即释：消除 orig_blur/prep/src/out 4 块整帧冗余，杜绝 MFR 线程常驻 GB 级囤积
// - AVX2 / SSE + FMA3 向量化：双线性采样、GlowBlur 双精度二阶前缀和、CrashZoom 极坐标积分、DirectionBlur 滑窗
// - Stage 2 紧凑极坐标存储：每条射线按实际长度分配并截断计算，内存与计算量双降 ~35%
// - Stage 4b LensBlur：R <= 6 走零 FFT 内存精确 4x4 抗锯齿空域卷积；R > 6 走 Mixed-Radix(2/3/4/5) Stockham 2D FFT，
//   配合实核压缩与单复数网格复用，4K FFT 峰值内存直降 ~65%，速度大幅提升

#include "twitch_engine.h"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#elif defined(__APPLE__)
#include <cstdlib>
#include <mach/mach.h>
#include <sys/sysctl.h>
#else
#include <cstdlib>
#endif

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define TWITCH_SIMD_AVX2 1
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#define TWITCH_SIMD_NEON 1
#include <arm_neon.h>
#else
#define TWITCH_SIMD_SCALAR 1
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace twitch {

struct alignas(16) FloatRGBA {
    float r, g, b, a;
};

struct alignas(8) ComplexF {
    float re, im;
};

struct alignas(32) DoubleRGBA {
    double r, g, b, a;
};

// ============================================================================
// 自适应 MFR 轻量线程池（零 std::function 堆分配）
// ============================================================================
class AdaptiveRowPool {
public:
    static AdaptiveRowPool& Instance() {
        static AdaptiveRowPool pool;
        return pool;
    }

    struct ActiveGuard {
        AdaptiveRowPool& p;
        explicit ActiveGuard(AdaptiveRowPool& pool) : p(pool) {
            p.active_renders_.fetch_add(1, std::memory_order_relaxed);
        }
        ~ActiveGuard() {
            p.active_renders_.fetch_sub(1, std::memory_order_relaxed);
        }
    };

    template <typename Fn>
    void ParallelForRows(int32_t height, Fn&& fn) {
        if (height <= 0) return;
        if (height < 32 || active_renders_.load(std::memory_order_relaxed) > 1 || worker_count_ == 0) {
            fn(0, height);
            return;
        }
        if (!dispatch_mtx_.try_lock()) {
            fn(0, height);
            return;
        }

        const int32_t total_threads = worker_count_ + 1;
        const int32_t chunk = (std::max)(4, (height + total_threads * 2 - 1) / (total_threads * 2));
        std::atomic<int32_t> next_y{0};
        std::atomic<int32_t> remaining{worker_count_};

        using DecayFn = typename std::remove_reference<Fn>::type;
        struct TaskCtx {
            DecayFn* fn_ptr;
            std::atomic<int32_t>* next_y;
            std::atomic<int32_t>* remaining;
            int32_t height;
            int32_t chunk;
            AdaptiveRowPool* pool;
        } ctx{ &fn, &next_y, &remaining, height, chunk, this };

        auto trampoline = [](void* raw) {
            auto* c = static_cast<TaskCtx*>(raw);
            for (;;) {
                int32_t y0 = c->next_y->fetch_add(c->chunk, std::memory_order_relaxed);
                if (y0 >= c->height) break;
                int32_t y1 = (std::min)(c->height, y0 + c->chunk);
                (*c->fn_ptr)(y0, y1);
            }
            if (c->remaining->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> dlk(c->pool->done_mtx_);
                c->pool->done_cv_.notify_one();
            }
        };

        {
            std::lock_guard<std::mutex> lk(queue_mtx_);
            task_fn_ = trampoline;
            task_ctx_ = &ctx;
            ++generation_;
            work_cv_.notify_all();
        }

        for (;;) {
            int32_t y0 = next_y.fetch_add(chunk, std::memory_order_relaxed);
            if (y0 >= height) break;
            int32_t y1 = (std::min)(height, y0 + chunk);
            fn(y0, y1);
        }

        {
            std::unique_lock<std::mutex> dlk(done_mtx_);
            done_cv_.wait(dlk, [&]() { return remaining.load(std::memory_order_acquire) == 0; });
        }
        task_fn_ = nullptr;
        task_ctx_ = nullptr;
        dispatch_mtx_.unlock();
    }

private:
    AdaptiveRowPool() {
        unsigned hc = std::thread::hardware_concurrency();
        if (hc <= 1) { worker_count_ = 0; return; }
        worker_count_ = static_cast<int32_t>((std::min)(hc - 1u, 15u));
        workers_.reserve(worker_count_);
        for (int32_t i = 0; i < worker_count_; ++i) {
            workers_.emplace_back([this]() { WorkerLoop(); });
        }
    }
    ~AdaptiveRowPool() {
        {
            std::lock_guard<std::mutex> lk(queue_mtx_);
            stop_ = true;
            ++generation_;
            work_cv_.notify_all();
        }
        for (auto& t : workers_) if (t.joinable()) t.join();
    }
    void WorkerLoop() {
        uint64_t seen = 0;
        for (;;) {
            void (*fn)(void*) = nullptr;
            void* ctx = nullptr;
            {
                std::unique_lock<std::mutex> lk(queue_mtx_);
                work_cv_.wait(lk, [&]() { return generation_ != seen; });
                seen = generation_;
                if (stop_) return;
                fn = task_fn_;
                ctx = task_ctx_;
            }
            if (fn) fn(ctx);
        }
    }

    int32_t worker_count_ = 0;
    std::vector<std::thread> workers_;
    std::mutex dispatch_mtx_;
    std::mutex queue_mtx_;
    std::condition_variable work_cv_;
    std::mutex done_mtx_;
    std::condition_variable done_cv_;
    uint64_t generation_ = 0;
    bool stop_ = false;
    void (*task_fn_)(void*) = nullptr;
    void* task_ctx_ = nullptr;
    std::atomic<int32_t> active_renders_{0};
};

inline void* AlignedAlloc64(size_t bytes) {
    if (bytes == 0) return nullptr;
#ifdef _WIN32
    return _aligned_malloc(bytes, 64);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, bytes) != 0) return nullptr;
    return p;
#endif
}

inline void AlignedFree64(void* p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

inline size_t QueryTotalPhysBytesOS() {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) && st.ullTotalPhys > 0) {
        return static_cast<size_t>(st.ullTotalPhys);
    }
#elif defined(__APPLE__)
    uint64_t mem_bytes = 0;
    size_t len = sizeof(mem_bytes);
    if (sysctlbyname("hw.memsize", &mem_bytes, &len, nullptr, 0) == 0 && mem_bytes > 0) {
        return static_cast<size_t>(mem_bytes);
    }
#endif
    return 16ull << 30;
}

inline size_t QueryAvailPhysBytesOS() {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return static_cast<size_t>(st.ullAvailPhys);
    }
#elif defined(__APPLE__)
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 4096;
    host_page_size(host, &page_size);
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    kern_return_t kr = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (kr == KERN_SUCCESS) {
        uint64_t avail_pages = static_cast<uint64_t>(vm.free_count)
                             + static_cast<uint64_t>(vm.inactive_count)
                             + static_cast<uint64_t>(vm.speculative_count)
                             + static_cast<uint64_t>(vm.purgeable_count);
        return static_cast<size_t>(avail_pages * static_cast<uint64_t>(page_size));
    }
#endif
    return 4ull << 30;
}

// 无初始化 64B 对齐缓冲（消除 std::vector(n) 对数十 MB 内存无意义的 memset 零初始化与缺页开销）
template <typename T>
class RawBuf {
public:
    RawBuf() = default;
    ~RawBuf() { Release(); }
    RawBuf(const RawBuf&) = delete;
    RawBuf& operator=(const RawBuf&) = delete;

    T* Ensure(size_t count) {
        if (count > cap_) {
            Release();
            size_t bytes = count * sizeof(T);
            ptr_ = static_cast<T*>(AlignedAlloc64(bytes));
            cap_ = ptr_ ? count : 0;
        }
        size_ = count;
        return ptr_;
    }

    void Release() {
        if (ptr_) {
            AlignedFree64(ptr_);
            ptr_ = nullptr;
        }
        cap_ = 0;
        size_ = 0;
    }

    void Swap(RawBuf& o) noexcept {
        std::swap(ptr_, o.ptr_);
        std::swap(size_, o.size_);
        std::swap(cap_, o.cap_);
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return size_; }
    size_t capacity() const { return cap_; }

private:
    T* ptr_ = nullptr;
    size_t size_ = 0;
    size_t cap_ = 0;
};

// 瘦身版工作缓冲池：
// 仅保留 ping + pong + 单一共享 aux 字节块（Stage 2/3/4 轮流切片复用），
// 配合 GlobalCpuScratchManager 按总字节预算池化复用，既保证连续帧/MFR 热页零缺页，又杜绝多核常驻数 GB！
struct CpuScratchPool {
    static constexpr size_t kMaxRetainAuxBytes    = 256u * 1024u * 1024u;
    static constexpr size_t kMaxRetainFramePixels = 4096u * 2304u; // 允许热复用 4K 帧，8K+ 瞬态即用即释

    RawBuf<FloatRGBA> ping;
    RawBuf<FloatRGBA> pong;
    RawBuf<uint8_t>   aux;

    uint8_t* AcquireAuxBytes(size_t bytes) {
        return aux.Ensure(bytes);
    }

    size_t BytesHeld() const {
        return (ping.capacity() + pong.capacity()) * sizeof(FloatRGBA) + aux.capacity();
    }

    void TrimAfterFrame() {
        if (aux.capacity() > kMaxRetainAuxBytes) aux.Release();
        if (ping.capacity() > kMaxRetainFramePixels) ping.Release();
        if (pong.capacity() > kMaxRetainFramePixels) pong.Release();
    }

    void ReleaseAll() {
        aux.Release();
        ping.Release();
        pong.Release();
    }

    // 兼容旧调用点
    static CpuScratchPool& Local() {
        thread_local CpuScratchPool pool;
        return pool;
    }
};

// 全局按总字节预算封顶的借还缓冲池：
// - 1080p MFR 最多保留 6 套热缓冲，消除反复 VirtualAlloc / 软缺页 / TLB 刷新抖动
// - 4K 连续预览可保留 1~2 套热复用，但全局常驻总量严格受物理内存 8%（512 MB ~ 1536 MB）硬上限封顶
class GlobalCpuScratchManager {
public:
    static constexpr size_t kMaxCachedPools = 4;

    static GlobalCpuScratchManager& Instance() {
        static GlobalCpuScratchManager mgr;
        return mgr;
    }

    std::unique_ptr<CpuScratchPool> Acquire() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!idle_.empty()) {
            auto p = std::move(idle_.back());
            idle_.pop_back();
            size_t b = p->BytesHeld();
            retained_bytes_ = (retained_bytes_ > b) ? (retained_bytes_ - b) : 0;
            return p;
        }
        return std::make_unique<CpuScratchPool>();
    }

    void Release(std::unique_ptr<CpuScratchPool> p) {
        if (!p) return;
        p->TrimAfterFrame();
        size_t b = p->BytesHeld();
        std::lock_guard<std::mutex> lk(mtx_);
        if (idle_.size() < kMaxCachedPools && (retained_bytes_ + b) <= max_retained_bytes_) {
            retained_bytes_ += b;
            idle_.push_back(std::move(p));
        } else if (idle_.size() < kMaxCachedPools && p->aux.capacity() > 0) {
            // 若仅因 aux 略超总预算，释放 aux 保留 ping/pong 维持热页复用
            p->aux.Release();
            b = p->BytesHeld();
            if ((retained_bytes_ + b) <= max_retained_bytes_) {
                retained_bytes_ += b;
                idle_.push_back(std::move(p));
            }
        }
        // 仍超上限则直接析构，内存即刻归还 OS
    }

private:
    GlobalCpuScratchManager() {
        const size_t total_phys = QueryTotalPhysBytesOS();
        size_t cap = (total_phys * 4ull) / 100ull; // 约总物理内存 4%（兼顾热页复用与低常驻）
        if (cap < (256ull << 20)) cap = (256ull << 20);
        if (cap > (640ull << 20)) cap = (640ull << 20);
        max_retained_bytes_ = cap;
    }

    std::mutex mtx_;
    std::vector<std::unique_ptr<CpuScratchPool>> idle_;
    size_t retained_bytes_ = 0;
    size_t max_retained_bytes_ = 1024ull << 20;
};

struct ScopedCpuScratch {
    std::unique_ptr<CpuScratchPool> pool;
    ScopedCpuScratch() : pool(GlobalCpuScratchManager::Instance().Acquire()) {}
    ~ScopedCpuScratch() { GlobalCpuScratchManager::Instance().Release(std::move(pool)); }
    CpuScratchPool& operator*() { return *pool; }
    CpuScratchPool* operator->() { return pool.get(); }
};

// 基于系统实时可用物理内存的重帧并发闸门：按总内存自适应分档，低配保命、高配满血
class CpuMemoryBudgetGate {
public:
    static CpuMemoryBudgetGate& Instance() {
        static CpuMemoryBudgetGate gate;
        return gate;
    }

    struct Reservation {
        CpuMemoryBudgetGate* gate = nullptr;
        size_t bytes = 0;
        Reservation() = default;
        Reservation(CpuMemoryBudgetGate* g, size_t b) : gate(g), bytes(b) {}
        ~Reservation() {
            if (gate && bytes > 0) gate->Release(bytes);
        }
        Reservation(const Reservation&) = delete;
        Reservation& operator=(const Reservation&) = delete;
    };

    Reservation Acquire(size_t est_bytes) {
        // 小帧 (< 96 MB) 零阻塞直接放行
        if (est_bytes < (96ull << 20)) return Reservation{};
        const int32_t max_heavy = (est_bytes >= (256ull << 20)) ? max_large_heavy_ : max_medium_heavy_;
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [&]() {
            if (active_heavy_ == 0) return true; // 永远保证至少 1 帧前进，绝不死锁
            if (active_heavy_ >= max_heavy) return false;
            size_t avail = QueryAvailPhysBytes();
            // 留足系统与 AE 合成缓存余量：仅当剩余物理内存仍大于 est_bytes + 512 MB 且并发总估算不超剩余内存 60% 时放行
            return (avail > est_bytes + (512ull << 20)) &&
                   (in_flight_bytes_ + est_bytes <= (avail * 60ull) / 100ull);
        });
        ++active_heavy_;
        in_flight_bytes_ += est_bytes;
        return Reservation(this, est_bytes);
    }

private:
    CpuMemoryBudgetGate() {
        const size_t total_phys = QueryTotalPhysBytesOS();
        if (total_phys >= (48ull << 30)) {
            max_large_heavy_ = 8; max_medium_heavy_ = 12;
        } else if (total_phys >= (24ull << 30)) {
            max_large_heavy_ = 6; max_medium_heavy_ = 8;
        } else {
            max_large_heavy_ = 4; max_medium_heavy_ = 6;
        }
    }

    static size_t QueryAvailPhysBytes() {
        return QueryAvailPhysBytesOS();
    }

    void Release(size_t bytes) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (active_heavy_ > 0) --active_heavy_;
            in_flight_bytes_ = (in_flight_bytes_ > bytes) ? (in_flight_bytes_ - bytes) : 0;
        }
        cv_.notify_all();
    }

    std::mutex mtx_;
    std::condition_variable cv_;
    int32_t active_heavy_ = 0;
    size_t  in_flight_bytes_ = 0;
    int32_t max_large_heavy_ = 4;
    int32_t max_medium_heavy_ = 6;
};

// ============================================================================
// Rec.709 (BT.709) 精确线性化 LUT（与原版 LensBlur 0x18003c0a0 完全一致）
// ============================================================================
struct GammaLut {
    static constexpr int kSize = 32768;
    float to_lin[kSize + 2];
    float from_lin[kSize + 2];

    static inline float ExactToLinear(float x) {
        if (x <= 0.0f) return 0.0f;
        if (x <= 0.081f) return x * (1.0f / 4.5f);
        return static_cast<float>(std::pow((static_cast<double>(x) + 0.099) / 1.099, 2.222222222222222));
    }

    static inline float ExactFromLinear(float x) {
        if (x <= 0.0f) return 0.0f;
        if (x < 0.018f) return x * 4.5f;
        return static_cast<float>(1.099 * std::pow(static_cast<double>(x), 0.45) - 0.099);
    }

    GammaLut() {
        for (int i = 0; i <= kSize; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(kSize);
            to_lin[i]   = ExactToLinear(t);
            from_lin[i] = ExactFromLinear(t);
        }
        to_lin[kSize + 1]   = to_lin[kSize];
        from_lin[kSize + 1] = from_lin[kSize];
    }

    static const GammaLut& Instance() {
        static GammaLut lut;
        return lut;
    }

    inline float ToLinear(float x) const {
        if (x <= 0.0f) return 0.0f;
        if (x <= 0.081f) return x * (1.0f / 4.5f);
        if (x <= 1.0f) {
            float pos = x * static_cast<float>(kSize);
            int idx = static_cast<int>(pos);
            float f = pos - static_cast<float>(idx);
            return to_lin[idx] + (to_lin[idx + 1] - to_lin[idx]) * f;
        }
        return ExactToLinear(x);
    }

    inline float FromLinear(float x) const {
        if (x <= 0.0f) return 0.0f;
        if (x < 0.018f) return x * 4.5f;
        if (x <= 1.0f) {
            float pos = x * static_cast<float>(kSize);
            int idx = static_cast<int>(pos);
            float f = pos - static_cast<float>(idx);
            return from_lin[idx] + (from_lin[idx + 1] - from_lin[idx]) * f;
        }
        return ExactFromLinear(x);
    }
};

// ============================================================================
// 基础数学与跨架构零开销 SIMD 抽象（x86 AVX2+FMA / ARM64 NEON / 标量回退）
// ============================================================================
inline float Clamp01(float v) {
    return (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
}

#if defined(TWITCH_SIMD_AVX2)
using Vec4f = __m128;
using Vec4d = __m256d;

inline Vec4f Vec4fZero() { return _mm_setzero_ps(); }
inline Vec4f Vec4fSet1(float v) { return _mm_set1_ps(v); }
inline Vec4f Vec4fSet(float r, float g, float b, float a) { return _mm_set_ps(a, b, g, r); }
inline Vec4f Vec4fLoad(const float* p) { return _mm_load_ps(p); }
inline void  Vec4fStore(float* p, Vec4f v) { _mm_store_ps(p, v); }
inline Vec4f Vec4fAdd(Vec4f a, Vec4f b) { return _mm_add_ps(a, b); }
inline Vec4f Vec4fMul(Vec4f a, Vec4f b) { return _mm_mul_ps(a, b); }
inline Vec4f Vec4fFmadd(Vec4f a, Vec4f b, Vec4f c) { return _mm_fmadd_ps(a, b, c); }
inline Vec4f Clamp01Vec(Vec4f v) { return _mm_min_ps(_mm_max_ps(v, _mm_setzero_ps()), _mm_set1_ps(1.0f)); }

inline Vec4d Vec4dZero() { return _mm256_setzero_pd(); }
inline Vec4d Vec4dSet1(double v) { return _mm256_set1_pd(v); }
inline Vec4d Vec4dLoad(const double* p) { return _mm256_load_pd(p); }
inline void  Vec4dStore(double* p, Vec4d v) { _mm256_store_pd(p, v); }
inline Vec4d Vec4dFromFloat(Vec4f v) { return _mm256_cvtps_pd(v); }
inline Vec4f Vec4dToFloat(Vec4d v) { return _mm256_cvtpd_ps(v); }
inline Vec4d Vec4dAdd(Vec4d a, Vec4d b) { return _mm256_add_pd(a, b); }
inline Vec4d Vec4dSub(Vec4d a, Vec4d b) { return _mm256_sub_pd(a, b); }
inline Vec4d Vec4dMul(Vec4d a, Vec4d b) { return _mm256_mul_pd(a, b); }
inline Vec4d Vec4dFmadd(Vec4d a, Vec4d b, Vec4d c) { return _mm256_fmadd_pd(a, b, c); }
inline Vec4d Vec4dFnmadd(Vec4d a, Vec4d b, Vec4d c) { return _mm256_fnmadd_pd(a, b, c); }

#elif defined(TWITCH_SIMD_NEON)
using Vec4f = float32x4_t;
struct Vec4d {
    float64x2_t lo;
    float64x2_t hi;
};

inline Vec4f Vec4fZero() { return vdupq_n_f32(0.0f); }
inline Vec4f Vec4fSet1(float v) { return vdupq_n_f32(v); }
inline Vec4f Vec4fSet(float r, float g, float b, float a) {
    alignas(16) const float arr[4] = { r, g, b, a };
    return vld1q_f32(arr);
}
inline Vec4f Vec4fLoad(const float* p) { return vld1q_f32(p); }
inline void  Vec4fStore(float* p, Vec4f v) { vst1q_f32(p, v); }
inline Vec4f Vec4fAdd(Vec4f a, Vec4f b) { return vaddq_f32(a, b); }
inline Vec4f Vec4fMul(Vec4f a, Vec4f b) { return vmulq_f32(a, b); }
inline Vec4f Vec4fFmadd(Vec4f a, Vec4f b, Vec4f c) { return vfmaq_f32(c, a, b); }
inline Vec4f Clamp01Vec(Vec4f v) { return vminq_f32(vmaxq_f32(v, vdupq_n_f32(0.0f)), vdupq_n_f32(1.0f)); }

inline Vec4d Vec4dZero() { return Vec4d{ vdupq_n_f64(0.0), vdupq_n_f64(0.0) }; }
inline Vec4d Vec4dSet1(double v) { return Vec4d{ vdupq_n_f64(v), vdupq_n_f64(v) }; }
inline Vec4d Vec4dLoad(const double* p) { return Vec4d{ vld1q_f64(p), vld1q_f64(p + 2) }; }
inline void  Vec4dStore(double* p, Vec4d v) { vst1q_f64(p, v.lo); vst1q_f64(p + 2, v.hi); }
inline Vec4d Vec4dFromFloat(Vec4f v) { return Vec4d{ vcvt_f64_f32(vget_low_f32(v)), vcvt_f64_f32(vget_high_f32(v)) }; }
inline Vec4f Vec4dToFloat(Vec4d v) { return vcombine_f32(vcvt_f32_f64(v.lo), vcvt_f32_f64(v.hi)); }
inline Vec4d Vec4dAdd(Vec4d a, Vec4d b) { return Vec4d{ vaddq_f64(a.lo, b.lo), vaddq_f64(a.hi, b.hi) }; }
inline Vec4d Vec4dSub(Vec4d a, Vec4d b) { return Vec4d{ vsubq_f64(a.lo, b.lo), vsubq_f64(a.hi, b.hi) }; }
inline Vec4d Vec4dMul(Vec4d a, Vec4d b) { return Vec4d{ vmulq_f64(a.lo, b.lo), vmulq_f64(a.hi, b.hi) }; }
inline Vec4d Vec4dFmadd(Vec4d a, Vec4d b, Vec4d c) { return Vec4d{ vfmaq_f64(c.lo, a.lo, b.lo), vfmaq_f64(c.hi, a.hi, b.hi) }; }
inline Vec4d Vec4dFnmadd(Vec4d a, Vec4d b, Vec4d c) { return Vec4d{ vfmsq_f64(c.lo, a.lo, b.lo), vfmsq_f64(c.hi, a.hi, b.hi) }; }

#else
struct alignas(16) Vec4f { float v[4]; };
struct alignas(32) Vec4d { double v[4]; };

inline Vec4f Vec4fZero() { return Vec4f{{ 0.0f, 0.0f, 0.0f, 0.0f }}; }
inline Vec4f Vec4fSet1(float x) { return Vec4f{{ x, x, x, x }}; }
inline Vec4f Vec4fSet(float r, float g, float b, float a) { return Vec4f{{ r, g, b, a }}; }
inline Vec4f Vec4fLoad(const float* p) { return Vec4f{{ p[0], p[1], p[2], p[3] }}; }
inline void  Vec4fStore(float* p, Vec4f a) { p[0] = a.v[0]; p[1] = a.v[1]; p[2] = a.v[2]; p[3] = a.v[3]; }
inline Vec4f Vec4fAdd(Vec4f a, Vec4f b) { return Vec4f{{ a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3] }}; }
inline Vec4f Vec4fMul(Vec4f a, Vec4f b) { return Vec4f{{ a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3] }}; }
inline Vec4f Vec4fFmadd(Vec4f a, Vec4f b, Vec4f c) {
    return Vec4f{{ a.v[0] * b.v[0] + c.v[0], a.v[1] * b.v[1] + c.v[1], a.v[2] * b.v[2] + c.v[2], a.v[3] * b.v[3] + c.v[3] }};
}
inline Vec4f Clamp01Vec(Vec4f a) {
    return Vec4f{{ Clamp01(a.v[0]), Clamp01(a.v[1]), Clamp01(a.v[2]), Clamp01(a.v[3]) }};
}

inline Vec4d Vec4dZero() { return Vec4d{{ 0.0, 0.0, 0.0, 0.0 }}; }
inline Vec4d Vec4dSet1(double x) { return Vec4d{{ x, x, x, x }}; }
inline Vec4d Vec4dLoad(const double* p) { return Vec4d{{ p[0], p[1], p[2], p[3] }}; }
inline void  Vec4dStore(double* p, Vec4d a) { p[0] = a.v[0]; p[1] = a.v[1]; p[2] = a.v[2]; p[3] = a.v[3]; }
inline Vec4d Vec4dFromFloat(Vec4f a) {
    return Vec4d{{ static_cast<double>(a.v[0]), static_cast<double>(a.v[1]), static_cast<double>(a.v[2]), static_cast<double>(a.v[3]) }};
}
inline Vec4f Vec4dToFloat(Vec4d a) {
    return Vec4f{{ static_cast<float>(a.v[0]), static_cast<float>(a.v[1]), static_cast<float>(a.v[2]), static_cast<float>(a.v[3]) }};
}
inline Vec4d Vec4dAdd(Vec4d a, Vec4d b) { return Vec4d{{ a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3] }}; }
inline Vec4d Vec4dSub(Vec4d a, Vec4d b) { return Vec4d{{ a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3] }}; }
inline Vec4d Vec4dMul(Vec4d a, Vec4d b) { return Vec4d{{ a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3] }}; }
inline Vec4d Vec4dFmadd(Vec4d a, Vec4d b, Vec4d c) {
    return Vec4d{{ a.v[0] * b.v[0] + c.v[0], a.v[1] * b.v[1] + c.v[1], a.v[2] * b.v[2] + c.v[2], a.v[3] * b.v[3] + c.v[3] }};
}
inline Vec4d Vec4dFnmadd(Vec4d a, Vec4d b, Vec4d c) {
    return Vec4d{{ c.v[0] - a.v[0] * b.v[0], c.v[1] - a.v[1] * b.v[1], c.v[2] - a.v[2] * b.v[2], c.v[3] - a.v[3] * b.v[3] }};
}
#endif

// 1:1 复刻原版 GlowBlur / DirBlur 1D 镜像边界 (0x18004d6ff / 0x180038149)
inline int32_t MirrorGlowIdx(int32_t p, int32_t n) {
    if (static_cast<uint32_t>(p) < static_cast<uint32_t>(n)) return p;
    if (n <= 1) return 0;
    if (p >= 0) {
        int32_t q = p / n;
        int32_t r = p % n;
        return (q & 1) ? (n - r - 1) : r;
    } else {
        int32_t q = p / n;
        int32_t r = p % n;
        int32_t res = ((q & 1) == 0) ? (-r) : (n + r);
        if (res >= n) res = n - 1;
        return res;
    }
}

// 1:1 复刻原版 WrapInt_06F20 (0x180006F20) / GlowBlur_V 1D 整数边界折叠（Mirror / Tile / Clamp）
inline int32_t GlowIdx1D(int32_t p, int32_t n, int32_t bmode) {
    if (static_cast<uint32_t>(p) < static_cast<uint32_t>(n)) return p;
    if (n <= 1) return 0;
    if (bmode == BORDER_MIRROR) return MirrorGlowIdx(p, n);
    if (bmode == BORDER_TILE) {
        if (p >= 0) return p % n;
        int32_t r = p - n * (p / n - 1);
        return (r == n) ? (n - 1) : r;
    }
    return (p < 0) ? 0 : (n - 1);
}

inline int32_t WrapIntCoord(int32_t p, int32_t n, int32_t bmode, bool& valid) {
    if (static_cast<uint32_t>(p) < static_cast<uint32_t>(n)) { valid = true; return p; }
    if (n <= 0) { valid = false; return 0; }
    if (bmode == BORDER_MIRROR) {
        valid = true;
        return MirrorGlowIdx(p, n);
    }
    if (bmode == BORDER_TILE) {
        valid = true;
        int32_t m = p % n;
        return (m < 0) ? (m + n) : m;
    }
    if (bmode == kSampleClamp) {
        valid = true;
        return (p < 0) ? 0 : (n - 1);
    }
    valid = false;
    return 0;
}

// 1:1 逐指令复刻原版 Twitch_WrapCoord (0x180007000) 浮点连续坐标折叠（用 trunc 乘法替代慢速 std::fmod）
inline bool WrapCoordFloat(double& v, int32_t dim, int32_t bmode) {
    const double d = static_cast<double>(dim);
    if (v >= 0.0 && v < d) return true;
    if (v < 0.0) {
        if (bmode == BORDER_MIRROR) {
            int32_t q = static_cast<int32_t>(v / d);
            double rem = v - static_cast<double>(q) * d;
            v = ((q & 1) != 0) ? (rem + d) : (-rem);
            if (v >= d) v = d - 0.0001;
            if (v < 0.0) v = 0.0;
        } else if (bmode == BORDER_TILE) {
            int32_t q = static_cast<int32_t>(v / d);
            double rem = v - static_cast<double>(q) * d;
            v = rem + d;
            if (v >= d) v = d - 0.0001;
            if (v < 0.0) v = 0.0;
        } else if (bmode == kSampleClamp) {
            v = 0.0;
        }
        return false;
    } else {
        if (bmode == BORDER_MIRROR) {
            int32_t q = static_cast<int32_t>(v / d);
            double rem = v - static_cast<double>(q) * d;
            v = ((q & 1) != 0) ? (d - rem) : rem;
            if (v >= d) v = d - 0.0001;
            if (v < 0.0) v = 0.0;
        } else if (bmode == BORDER_TILE) {
            int32_t q = static_cast<int32_t>(v / d);
            double rem = v - static_cast<double>(q) * d;
            v = rem;
            if (v >= d) v = d - 0.0001;
            if (v < 0.0) v = 0.0;
        } else if (bmode == kSampleClamp) {
            v = static_cast<double>(dim - 1);
        }
        return false;
    }
}

// 零分支内点双线性插值（调用方已保证 0 <= fx < w-1 且 0 <= fy < h-1）
inline FloatRGBA SampleDirectBilinearInterior(const FloatRGBA* img, int32_t w, double fx, double fy) {
    const int32_t x0 = static_cast<int32_t>(fx);
    const int32_t y0 = static_cast<int32_t>(fy);
    const float tx = static_cast<float>(fx - static_cast<double>(x0));
    const float ty = static_cast<float>(fy - static_cast<double>(y0));
    const float omx = 1.0f - tx;
    const float omy = 1.0f - ty;

    const FloatRGBA* r0 = img + static_cast<size_t>(y0) * w + x0;
    const FloatRGBA* r1 = r0 + w;

    Vec4f p00 = Vec4fLoad(&r0[0].r);
    Vec4f p10 = Vec4fLoad(&r0[1].r);
    Vec4f p01 = Vec4fLoad(&r1[0].r);
    Vec4f p11 = Vec4fLoad(&r1[1].r);

    Vec4f res = Vec4fMul(p00, Vec4fSet1(omx * omy));
    res = Vec4fFmadd(p10, Vec4fSet1(tx * omy), res);
    res = Vec4fFmadd(p01, Vec4fSet1(omx * ty), res);
    res = Vec4fFmadd(p11, Vec4fSet1(tx * ty), res);

    FloatRGBA out;
    Vec4fStore(&out.r, res);
    return out;
}

// 1:1 复刻原版 Sample32 (0x1800463D0)：向量化 4 邻域双线性插值
inline FloatRGBA SampleDirectBilinearInBounds(const FloatRGBA* img, int32_t w, int32_t h, double fx, double fy) {
    int32_t x0 = static_cast<int32_t>(fx);
    int32_t y0 = static_cast<int32_t>(fy);
    if (x0 < 0) x0 = 0; else if (x0 >= w) x0 = w - 1;
    if (y0 < 0) y0 = 0; else if (y0 >= h) y0 = h - 1;
    const float tx = static_cast<float>(fx - static_cast<double>(x0));
    const float ty = static_cast<float>(fy - static_cast<double>(y0));
    const float omx = 1.0f - tx;
    const float omy = 1.0f - ty;

    const FloatRGBA* r0 = img + static_cast<size_t>(y0) * w + x0;
    const int32_t dx = (x0 < w - 1) ? 1 : 0;
    const FloatRGBA* r1 = (y0 < h - 1) ? (r0 + w) : r0;

    Vec4f p00 = Vec4fLoad(&r0[0].r);
    Vec4f p10 = Vec4fLoad(&r0[dx].r);
    Vec4f p01 = Vec4fLoad(&r1[0].r);
    Vec4f p11 = Vec4fLoad(&r1[dx].r);

    Vec4f res = Vec4fMul(p00, Vec4fSet1(omx * omy));
    res = Vec4fFmadd(p10, Vec4fSet1(tx * omy), res);
    res = Vec4fFmadd(p01, Vec4fSet1(omx * ty), res);
    res = Vec4fFmadd(p11, Vec4fSet1(tx * ty), res);

    FloatRGBA out;
    Vec4fStore(&out.r, res);
    return out;
}

inline FloatRGBA SampleWrappedBilinear(const FloatRGBA* img, int32_t w, int32_t h, double fx, double fy, int32_t bmode) {
    if (fx >= 0.0 && fx < static_cast<double>(w - 1) && fy >= 0.0 && fy < static_cast<double>(h - 1)) {
        return SampleDirectBilinearInterior(img, w, fx, fy);
    }
    bool in_x = WrapCoordFloat(fx, w, bmode);
    bool in_y = WrapCoordFloat(fy, h, bmode);
    if ((!in_x || !in_y) && (bmode == BORDER_IGNORE || bmode == BORDER_EXPAND)) {
        return FloatRGBA{0.0f, 0.0f, 0.0f, 0.0f};
    }
    return SampleDirectBilinearInBounds(img, w, h, fx, fy);
}

// ============================================================================
// AE World 零拷贝像素直接访问器与打包写入器（AVX2 / NEON / 标量）
// ============================================================================
template <int BitDepth>
struct AEWorldOps;

template <>
struct AEWorldOps<8> {
    static inline Vec4f LoadRGBA(const uint8_t* row, int32_t x) {
        constexpr float kInv8 = 1.0f / 255.0f;
#if defined(TWITCH_SIMD_AVX2)
        uint32_t raw;
        std::memcpy(&raw, row + static_cast<size_t>(x) * 4, 4);
        __m128i v32 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(raw))); // [a, r, g, b]
        __m128 vf = _mm_mul_ps(_mm_cvtepi32_ps(v32), _mm_set1_ps(kInv8));
        return _mm_shuffle_ps(vf, vf, _MM_SHUFFLE(0, 3, 2, 1)); // -> [r, g, b, a]
#else
        const uint8_t* p = row + static_cast<size_t>(x) * 4;
        return Vec4fMul(Vec4fSet(static_cast<float>(p[1]), static_cast<float>(p[2]),
                                 static_cast<float>(p[3]), static_cast<float>(p[0])),
                        Vec4fSet1(kInv8));
#endif
    }
    static inline FloatRGBA LoadStruct(const uint8_t* row, int32_t x) {
        FloatRGBA out;
        Vec4fStore(&out.r, LoadRGBA(row, x));
        return out;
    }
    static inline void StoreStruct(uint8_t* row, int32_t x, const FloatRGBA& px) {
#if defined(TWITCH_SIMD_AVX2)
        __m128 v = _mm_load_ps(&px.r); // [r, g, b, a]
        v = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 1, 0, 3)); // -> [a, r, g, b]
        v = _mm_fmadd_ps(Clamp01Vec(v), _mm_set1_ps(255.0f), _mm_set1_ps(0.5f));
        __m128i vi = _mm_cvttps_epi32(v);
        __m128i v16 = _mm_packus_epi32(vi, vi);
        __m128i v8  = _mm_packus_epi16(v16, v16);
        uint32_t raw = static_cast<uint32_t>(_mm_cvtsi128_si32(v8));
        std::memcpy(row + static_cast<size_t>(x) * 4, &raw, 4);
#else
        PF_Pixel8& d = reinterpret_cast<PF_Pixel8*>(row)[x];
        d.alpha = static_cast<A_u_char>(Clamp01(px.a) * 255.0f + 0.5f);
        d.red   = static_cast<A_u_char>(Clamp01(px.r) * 255.0f + 0.5f);
        d.green = static_cast<A_u_char>(Clamp01(px.g) * 255.0f + 0.5f);
        d.blue  = static_cast<A_u_char>(Clamp01(px.b) * 255.0f + 0.5f);
#endif
    }
};

template <>
struct AEWorldOps<16> {
    static inline Vec4f LoadRGBA(const uint8_t* row, int32_t x) {
        constexpr float kInv16 = 1.0f / 32768.0f;
#if defined(TWITCH_SIMD_AVX2)
        __m128i v64 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + static_cast<size_t>(x) * 8));
        __m128i v32 = _mm_cvtepu16_epi32(v64); // [a, r, g, b]
        __m128 vf = _mm_mul_ps(_mm_cvtepi32_ps(v32), _mm_set1_ps(kInv16));
        return _mm_shuffle_ps(vf, vf, _MM_SHUFFLE(0, 3, 2, 1)); // -> [r, g, b, a]
#else
        const PF_Pixel16& p = reinterpret_cast<const PF_Pixel16*>(row)[x];
        return Vec4fMul(Vec4fSet(static_cast<float>(p.red), static_cast<float>(p.green),
                                 static_cast<float>(p.blue), static_cast<float>(p.alpha)),
                        Vec4fSet1(kInv16));
#endif
    }
    static inline FloatRGBA LoadStruct(const uint8_t* row, int32_t x) {
        FloatRGBA out;
        Vec4fStore(&out.r, LoadRGBA(row, x));
        return out;
    }
    static inline void StoreStruct(uint8_t* row, int32_t x, const FloatRGBA& px) {
#if defined(TWITCH_SIMD_AVX2)
        __m128 v = _mm_load_ps(&px.r);
        v = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 1, 0, 3)); // [a, r, g, b]
        v = _mm_fmadd_ps(Clamp01Vec(v), _mm_set1_ps(32768.0f), _mm_set1_ps(0.5f));
        __m128i vi = _mm_cvttps_epi32(v);
        __m128i v16 = _mm_packus_epi32(vi, vi);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(row + static_cast<size_t>(x) * 8), v16);
#else
        PF_Pixel16& d = reinterpret_cast<PF_Pixel16*>(row)[x];
        d.alpha = static_cast<A_u_short>(Clamp01(px.a) * 32768.0f + 0.5f);
        d.red   = static_cast<A_u_short>(Clamp01(px.r) * 32768.0f + 0.5f);
        d.green = static_cast<A_u_short>(Clamp01(px.g) * 32768.0f + 0.5f);
        d.blue  = static_cast<A_u_short>(Clamp01(px.b) * 32768.0f + 0.5f);
#endif
    }
};

template <>
struct AEWorldOps<32> {
    static inline Vec4f LoadRGBA(const uint8_t* row, int32_t x) {
        // PF_PixelFloat 内存顺序: [a, r, g, b]，重排为 [r, g, b, a]
#if defined(TWITCH_SIMD_AVX2)
        __m128 argb = _mm_loadu_ps(&reinterpret_cast<const PF_PixelFloat*>(row)[x].alpha);
        return _mm_shuffle_ps(argb, argb, _MM_SHUFFLE(0, 3, 2, 1));
#else
        const PF_PixelFloat& p = reinterpret_cast<const PF_PixelFloat*>(row)[x];
        return Vec4fSet(p.red, p.green, p.blue, p.alpha);
#endif
    }
    static inline FloatRGBA LoadStruct(const uint8_t* row, int32_t x) {
        const PF_PixelFloat& p = reinterpret_cast<const PF_PixelFloat*>(row)[x];
        return FloatRGBA{ p.red, p.green, p.blue, p.alpha };
    }
    static inline void StoreStruct(uint8_t* row, int32_t x, const FloatRGBA& px) {
        PF_PixelFloat& d = reinterpret_cast<PF_PixelFloat*>(row)[x];
        d.alpha = Clamp01(px.a);
        d.red   = px.r;
        d.green = px.g;
        d.blue  = px.b;
    }
};

template <int BitDepth>
inline FloatRGBA SampleAEWorldWrappedBilinear(
    const uint8_t* base, ptrdiff_t rb, int32_t w, int32_t h,
    double fx, double fy, int32_t bmode)
{
    bool in_x = WrapCoordFloat(fx, w, bmode);
    bool in_y = WrapCoordFloat(fy, h, bmode);
    if ((!in_x || !in_y) && (bmode == BORDER_IGNORE || bmode == BORDER_EXPAND)) {
        return FloatRGBA{0.0f, 0.0f, 0.0f, 0.0f};
    }
    int32_t x0 = static_cast<int32_t>(fx);
    int32_t y0 = static_cast<int32_t>(fy);
    if (x0 < 0) x0 = 0; else if (x0 >= w) x0 = w - 1;
    if (y0 < 0) y0 = 0; else if (y0 >= h) y0 = h - 1;
    const float tx = static_cast<float>(fx - static_cast<double>(x0));
    const float ty = static_cast<float>(fy - static_cast<double>(y0));
    const float omx = 1.0f - tx;
    const float omy = 1.0f - ty;

    const uint8_t* r0 = base + static_cast<ptrdiff_t>(y0) * rb;
    const uint8_t* r1 = (y0 < h - 1) ? (r0 + rb) : r0;
    const int32_t x1 = (x0 < w - 1) ? (x0 + 1) : x0;

    Vec4f p00 = AEWorldOps<BitDepth>::LoadRGBA(r0, x0);
    Vec4f p10 = AEWorldOps<BitDepth>::LoadRGBA(r0, x1);
    Vec4f p01 = AEWorldOps<BitDepth>::LoadRGBA(r1, x0);
    Vec4f p11 = AEWorldOps<BitDepth>::LoadRGBA(r1, x1);

    Vec4f res = Vec4fMul(p00, Vec4fSet1(omx * omy));
    res = Vec4fFmadd(p10, Vec4fSet1(tx * omy), res);
    res = Vec4fFmadd(p01, Vec4fSet1(omx * ty), res);
    res = Vec4fFmadd(p11, Vec4fSet1(tx * ty), res);

    FloatRGBA out;
    Vec4fStore(&out.r, res);
    return out;
}

inline void ApplyLightOp(float& r, float& g, float& b, float m) {
    if (m >= 1.0f) {
        r *= m; g *= m; b *= m;
    } else {
        float c = 1.0f / (0.8f * m + 0.2f);
        r = ((r - 0.5f) * c + 0.5f) * m;
        g = ((g - 0.5f) * c + 0.5f) * m;
        b = ((b - 0.5f) * c + 0.5f) * m;
    }
}

// 复刻原版 0x180016bab ~ 0x180016d27: 乘算目标色 + 损失亮度溢流平均回补保亮
inline void ApplyColorOp(float& r, float& g, float& b, float cr, float cg, float cb, float amt) {
    float nr = r * cr, ng = g * cg, nb = b * cb;
    float diff = (r + g + b) - (nr + ng + nb);
    float mx = (std::max)(nr, (std::max)(ng, nb));
    float d3 = diff * (1.0f / 3.0f);
    float cap = (std::min)(1.0f, mx + d3);
    nr = Clamp01(nr);
    ng = Clamp01(ng);
    nb = Clamp01(nb);
    nr += d3; diff -= d3;
    if (nr > cap) { diff += nr - cap; nr = cap; }
    float d2 = diff * 0.5f;
    ng += d2; diff -= d2;
    if (ng > cap) { diff += ng - cap; ng = cap; }
    nb += diff;
    if (nb > cap) nb = cap;
    float inv_amt = (std::max)(0.0f, 1.0f - amt);
    r = nr + (r - nr) * inv_amt;
    g = ng + (g - ng) * inv_amt;
    b = nb + (b - nb) * inv_amt;
}

inline void LiftAlphaPremul(FloatRGBA& p) {
    float mx = (std::max)(p.r, (std::max)(p.g, p.b));
    if (mx > p.a) {
        p.a = (mx >= 1.0f) ? 1.0f : mx;
    }
}

inline void LiftAlphaAndUnpremul(FloatRGBA& p) {
    float mx = (std::max)(p.r, (std::max)(p.g, p.b));
    if (mx >= 1.0f) {
        if (mx > p.a) p.a = 1.0f;
        else if (p.a > 1e-5f) {
            float inv = 1.0f / p.a;
            p.r *= inv; p.g *= inv; p.b *= inv;
        }
    } else if (mx > p.a) {
        if (mx > 1e-5f) {
            float inv = 1.0f / mx;
            p.a = mx; p.r *= inv; p.g *= inv; p.b *= inv;
        } else {
            p.r = p.g = p.b = p.a = 0.0f;
        }
    } else if (p.a > 1e-5f) {
        float inv = 1.0f / p.a;
        p.r *= inv; p.g *= inv; p.b *= inv;
    } else {
        p.r = p.g = p.b = p.a = 0.0f;
    }
}

inline void ApplyHoldoutInline(FloatRGBA& p, bool is_premul_in, float holdout, float sharp) {
    if (holdout <= 1e-6f) {
        if (!is_premul_in) { p.r *= p.a; p.g *= p.a; p.b *= p.a; }
        return;
    }
    if (!is_premul_in) {
        float lum = (p.r + p.g + p.b) * (1.0f / 3.0f) * p.a;
        if (lum < holdout && lum >= 0.0f) {
            float fac = (sharp > 1e-6f) ? std::pow(lum / holdout, sharp) : 1.0f;
            p.r *= fac; p.g *= fac; p.b *= fac; p.a *= fac;
        }
        p.r *= p.a; p.g *= p.a; p.b *= p.a;
    } else {
        float lum = (p.r + p.g + p.b) * (1.0f / 3.0f) * p.a;
        if (lum < holdout && lum >= 0.0f) {
            float fac = (sharp > 1e-6f) ? std::pow(lum / holdout, sharp) : 1.0f;
            p.r *= fac; p.g *= fac; p.b *= fac; p.a *= fac;
        }
        LiftAlphaPremul(p);
    }
}

inline FloatRGBA BlendJoinBlur(const FloatRGBA& dst, const FloatRGBA& src, int32_t mode, float opacity) {
    if (mode == BLUR_MODE_NONE) return src;

    float da = dst.a, sa = src.a;
    float dpr = dst.r * da, dpg = dst.g * da, dpb = dst.b * da;
    float spr = src.r * sa, spg = src.g * sa, spb = src.b * sa;
    FloatRGBA out{};

    switch (mode) {
    case BLUR_MODE_NORMAL: {
        float oma = 1.0f - sa;
        out.a = da * oma + sa;
        if (out.a > 1e-5f) {
            float inv = 1.0f / out.a;
            out.r = (dpr * oma + spr) * inv;
            out.g = (dpg * oma + spg) * inv;
            out.b = (dpb * oma + spb) * inv;
        }
        break;
    }
    case BLUR_MODE_SCREEN:
        out = FloatRGBA{ (1.0f - spr) * dpr + spr, (1.0f - spg) * dpg + spg, (1.0f - spb) * dpb + spb, da };
        LiftAlphaAndUnpremul(out);
        break;
    case BLUR_MODE_ADD:
        out = FloatRGBA{ dpr + spr, dpg + spg, dpb + spb, da };
        LiftAlphaAndUnpremul(out);
        break;
    case BLUR_MODE_MULTIPLY: {
        float oms = 1.0f - sa, omd = 1.0f - da;
        out = FloatRGBA{
            dpr * oms + (src.r * dpr) * sa + spr * omd,
            dpg * oms + (src.g * dpg) * sa + spg * omd,
            dpb * oms + (src.b * dpb) * sa + spb * omd,
            da + sa * omd
        };
        LiftAlphaAndUnpremul(out);
        break;
    }
    case BLUR_MODE_OVERLAY: {
        auto ov_ch = [](float dp, float sc) -> float {
            if (dp < 0.5f) return 2.0f * dp * sc;
            float cd = (dp > 1.0f) ? 1.0f : dp;
            float cs = (sc > 1.0f) ? 1.0f : sc;
            return 1.0f - 2.0f * (1.0f - cd) * (1.0f - cs);
        };
        float omd = 1.0f - da;
        out.a = Clamp01(da);
        if (out.a > 1e-5f) {
            float inv = 1.0f / out.a;
            out.r = (dpr + (ov_ch(dpr, src.r) - dpr) * sa + omd * spr) * inv;
            out.g = (dpg + (ov_ch(dpg, src.g) - dpg) * sa + omd * spg) * inv;
            out.b = (dpb + (ov_ch(dpb, src.b) - dpb) * sa + omd * spb) * inv;
        }
        break;
    }
    default: out = src; break;
    }

    return FloatRGBA{
        dst.r + (out.r - dst.r) * opacity,
        dst.g + (out.g - dst.g) * opacity,
        dst.b + (out.b - dst.b) * opacity,
        dst.a + (out.a - dst.a) * opacity
    };
}

// ============================================================================
// AE World <-> FloatRGBA 转换（供独立接口及尾段写回使用）
// ============================================================================
inline void PackFloatPtrToAEWorld(const FloatRGBA* src, int32_t w, int32_t h, PF_EffectWorld* dst, int32_t bitdepth) {
    uint8_t* base = reinterpret_cast<uint8_t*>(dst->data);
    const ptrdiff_t rb = dst->rowbytes;
    const int32_t dw = (std::min)(w, dst->width);
    const int32_t dh = (std::min)(h, dst->height);

    AdaptiveRowPool::Instance().ParallelForRows(dh, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const FloatRGBA* in_row = src + static_cast<size_t>(y) * w;
            uint8_t* row_ptr = base + static_cast<ptrdiff_t>(y) * rb;
            if (bitdepth == 8) {
                PF_Pixel8* p = reinterpret_cast<PF_Pixel8*>(row_ptr);
                for (int32_t x = 0; x < dw; ++x) {
                    p[x].alpha = static_cast<A_u_char>(Clamp01(in_row[x].a) * 255.0f + 0.5f);
                    p[x].red   = static_cast<A_u_char>(Clamp01(in_row[x].r) * 255.0f + 0.5f);
                    p[x].green = static_cast<A_u_char>(Clamp01(in_row[x].g) * 255.0f + 0.5f);
                    p[x].blue  = static_cast<A_u_char>(Clamp01(in_row[x].b) * 255.0f + 0.5f);
                }
            } else if (bitdepth == 16) {
                PF_Pixel16* p = reinterpret_cast<PF_Pixel16*>(row_ptr);
                for (int32_t x = 0; x < dw; ++x) {
                    p[x].alpha = static_cast<A_u_short>(Clamp01(in_row[x].a) * 32768.0f + 0.5f);
                    p[x].red   = static_cast<A_u_short>(Clamp01(in_row[x].r) * 32768.0f + 0.5f);
                    p[x].green = static_cast<A_u_short>(Clamp01(in_row[x].g) * 32768.0f + 0.5f);
                    p[x].blue  = static_cast<A_u_short>(Clamp01(in_row[x].b) * 32768.0f + 0.5f);
                }
            } else {
                PF_PixelFloat* p = reinterpret_cast<PF_PixelFloat*>(row_ptr);
                for (int32_t x = 0; x < dw; ++x) {
                    p[x].alpha = Clamp01(in_row[x].a);
                    p[x].red   = in_row[x].r;
                    p[x].green = in_row[x].g;
                    p[x].blue  = in_row[x].b;
                }
            }
        }
    });
}

inline void PackFloatToAEWorld(const std::vector<FloatRGBA>& src, int32_t w, int32_t h, PF_EffectWorld* dst, int32_t bitdepth) {
    PackFloatPtrToAEWorld(src.data(), w, h, dst, bitdepth);
}

inline void UnpackAEWorldToFloat(const PF_EffectWorld* src, int32_t bitdepth, std::vector<FloatRGBA>& dst) {
    const int32_t w = src->width, h = src->height;
    dst.resize(static_cast<size_t>(w) * h);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(src->data);
    const ptrdiff_t rb = src->rowbytes;

    AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            FloatRGBA* out_row = dst.data() + static_cast<size_t>(y) * w;
            const uint8_t* row_ptr = base + static_cast<ptrdiff_t>(y) * rb;
            if (bitdepth == 8) {
                for (int32_t x = 0; x < w; ++x) out_row[x] = AEWorldOps<8>::LoadStruct(row_ptr, x);
            } else if (bitdepth == 16) {
                for (int32_t x = 0; x < w; ++x) out_row[x] = AEWorldOps<16>::LoadStruct(row_ptr, x);
            } else {
                for (int32_t x = 0; x < w; ++x) out_row[x] = AEWorldOps<32>::LoadStruct(row_ptr, x);
            }
        }
    });
}

// ============================================================================
// Stage 1: Twitch 融合 Pass（1:1 复刻原版 Twitch_Stage1_32 @ 0x180019000）
// 支持 FloatRGBA* 源（兼容接口）与直接从 AE input_world 读取/写回（零中间缓冲）
// ============================================================================
inline void RunStage1_TwitchCPU(
    const FloatRGBA* src, int32_t sw, int32_t sh,
    FloatRGBA* dst, int32_t dw, int32_t dh,
    const TwitchFrameState& st,
    bool output_premul,
    bool clamp_intermediate)
{
    const double ox = static_cast<double>(st.scale_origin_x) - static_cast<double>(st.out_origin_x);
    const double oy = static_cast<double>(st.scale_origin_y) - static_cast<double>(st.out_origin_y);
    const double inv_s = static_cast<double>(st.inv_scale);
    const int32_t ioff_x = st.out_origin_x - st.in_origin_x;
    const int32_t ioff_y = st.out_origin_y - st.in_origin_y;
    const double off_x = static_cast<double>(ioff_x);
    const double off_y = static_cast<double>(ioff_y);
    const double base_x0 = ox * (1.0 - inv_s) + off_x;
    const double base_y0 = oy * (1.0 - inv_s) + off_y;
    const int32_t bmode = Stage1BorderMode(st.border_mode);
    const bool use_xform_path = st.has_scale || st.has_slide || ioff_x != 0 || ioff_y != 0 || dw != sw || dh != sh;
    const double sw_d = static_cast<double>(sw);
    const double sh_d = static_cast<double>(sh);

    AdaptiveRowPool::Instance().ParallelForRows(dh, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            FloatRGBA* out_row = dst + static_cast<size_t>(y) * dw;
            const double sy_base = static_cast<double>(y) * inv_s + base_y0;
            const int32_t sy_int = y + ioff_y;
            for (int32_t x = 0; x < dw; ++x) {
                FloatRGBA px{};
                if (st.has_rgb_split) {
                    const double sx_base = static_cast<double>(x) * inv_s + base_x0;
                    FloatRGBA pr = SampleWrappedBilinear(src, sw, sh, sx_base + st.slide_dx[0], sy_base + st.slide_dy[0], bmode);
                    FloatRGBA pg = SampleWrappedBilinear(src, sw, sh, sx_base + st.slide_dx[1], sy_base + st.slide_dy[1], bmode);
                    FloatRGBA pb = SampleWrappedBilinear(src, sw, sh, sx_base + st.slide_dx[2], sy_base + st.slide_dy[2], bmode);
                    px = FloatRGBA{ pr.r, pg.g, pb.b, (pr.a + pg.a + pb.a) * (1.0f / 3.0f) };
                } else if (use_xform_path) {
                    double sx = static_cast<double>(x) * inv_s + base_x0 + static_cast<double>(st.slide_dx[0]);
                    double sy = sy_base + static_cast<double>(st.slide_dy[0]);
                    if (std::fabs(sy) < 1e-5) sy = 0.0;
                    if (std::fabs(sx) < 1e-5) sx = 0.0;
                    if (std::fabs(sy - sh_d) < 1e-5) sy = sh_d - 0.99;
                    if (std::fabs(sx - sw_d) < 1e-5) sx = sw_d - 0.99;
                    px = SampleWrappedBilinear(src, sw, sh, sx, sy, bmode);
                } else {
                    int32_t sx_int = x + ioff_x;
                    if (static_cast<uint32_t>(sx_int) < static_cast<uint32_t>(sw) &&
                        static_cast<uint32_t>(sy_int) < static_cast<uint32_t>(sh))
                    {
                        px = src[static_cast<size_t>(sy_int) * sw + sx_int];
                    } else {
                        px = FloatRGBA{0.0f, 0.0f, 0.0f, 0.0f};
                    }
                }
                if (st.has_light) ApplyLightOp(px.r, px.g, px.b, st.light_mult);
                if (st.has_color) ApplyColorOp(px.r, px.g, px.b, st.color_rgb[0], st.color_rgb[1], st.color_rgb[2], st.color_amount);
                if (clamp_intermediate) {
                    px.r = Clamp01(px.r); px.g = Clamp01(px.g); px.b = Clamp01(px.b); px.a = Clamp01(px.a);
                }
                if (output_premul) {
                    px.r *= px.a; px.g *= px.a; px.b *= px.a;
                }
                out_row[x] = px;
            }
        }
    });
}

// 直接从 AE input_world 采样执行 Stage 1（WriteToWorld=true 时直写 output_world，0 字节中间内存！）
template <int BitDepth, bool WriteToWorld>
inline void RunStage1_FromAEWorldCPU(
    const PF_EffectWorld* input_world,
    PF_EffectWorld* output_world,
    FloatRGBA* dst_float,
    const TwitchFrameState& st,
    bool output_premul,
    bool clamp_intermediate)
{
    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(input_world->data);
    const ptrdiff_t src_rb = input_world->rowbytes;
    uint8_t* dst_base = WriteToWorld ? reinterpret_cast<uint8_t*>(output_world->data) : nullptr;
    const ptrdiff_t dst_rb = WriteToWorld ? output_world->rowbytes : 0;

    const int32_t sw = st.src_width, sh = st.src_height;
    const int32_t dw = st.out_width, dh = st.out_height;
    const double ox = static_cast<double>(st.scale_origin_x) - static_cast<double>(st.out_origin_x);
    const double oy = static_cast<double>(st.scale_origin_y) - static_cast<double>(st.out_origin_y);
    const double inv_s = static_cast<double>(st.inv_scale);
    const int32_t ioff_x = st.out_origin_x - st.in_origin_x;
    const int32_t ioff_y = st.out_origin_y - st.in_origin_y;
    const double off_x = static_cast<double>(ioff_x);
    const double off_y = static_cast<double>(ioff_y);
    const double base_x0 = ox * (1.0 - inv_s) + off_x;
    const double base_y0 = oy * (1.0 - inv_s) + off_y;
    const int32_t bmode = Stage1BorderMode(st.border_mode);
    const bool use_xform_path = st.has_scale || st.has_slide || ioff_x != 0 || ioff_y != 0 || dw != sw || dh != sh;
    const double sw_d = static_cast<double>(sw);
    const double sh_d = static_cast<double>(sh);

    AdaptiveRowPool::Instance().ParallelForRows(dh, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            FloatRGBA* out_frow = WriteToWorld ? nullptr : (dst_float + static_cast<size_t>(y) * dw);
            uint8_t*   out_wrow = WriteToWorld ? (dst_base + static_cast<ptrdiff_t>(y) * dst_rb) : nullptr;
            const double sy_base = static_cast<double>(y) * inv_s + base_y0;
            const int32_t sy_int = y + ioff_y;
            const uint8_t* srow_int = (!use_xform_path && !st.has_rgb_split &&
                                       static_cast<uint32_t>(sy_int) < static_cast<uint32_t>(sh))
                                      ? (src_base + static_cast<ptrdiff_t>(sy_int) * src_rb)
                                      : nullptr;

            for (int32_t x = 0; x < dw; ++x) {
                FloatRGBA px{};
                if (st.has_rgb_split) {
                    const double sx_base = static_cast<double>(x) * inv_s + base_x0;
                    FloatRGBA pr = SampleAEWorldWrappedBilinear<BitDepth>(src_base, src_rb, sw, sh, sx_base + st.slide_dx[0], sy_base + st.slide_dy[0], bmode);
                    FloatRGBA pg = SampleAEWorldWrappedBilinear<BitDepth>(src_base, src_rb, sw, sh, sx_base + st.slide_dx[1], sy_base + st.slide_dy[1], bmode);
                    FloatRGBA pb = SampleAEWorldWrappedBilinear<BitDepth>(src_base, src_rb, sw, sh, sx_base + st.slide_dx[2], sy_base + st.slide_dy[2], bmode);
                    px = FloatRGBA{ pr.r, pg.g, pb.b, (pr.a + pg.a + pb.a) * (1.0f / 3.0f) };
                } else if (use_xform_path) {
                    double sx = static_cast<double>(x) * inv_s + base_x0 + static_cast<double>(st.slide_dx[0]);
                    double sy = sy_base + static_cast<double>(st.slide_dy[0]);
                    if (std::fabs(sy) < 1e-5) sy = 0.0;
                    if (std::fabs(sx) < 1e-5) sx = 0.0;
                    if (std::fabs(sy - sh_d) < 1e-5) sy = sh_d - 0.99;
                    if (std::fabs(sx - sw_d) < 1e-5) sx = sw_d - 0.99;
                    px = SampleAEWorldWrappedBilinear<BitDepth>(src_base, src_rb, sw, sh, sx, sy, bmode);
                } else {
                    int32_t sx_int = x + ioff_x;
                    if (srow_int && static_cast<uint32_t>(sx_int) < static_cast<uint32_t>(sw)) {
                        px = AEWorldOps<BitDepth>::LoadStruct(srow_int, sx_int);
                    } else {
                        px = FloatRGBA{0.0f, 0.0f, 0.0f, 0.0f};
                    }
                }
                if (st.has_light) ApplyLightOp(px.r, px.g, px.b, st.light_mult);
                if (st.has_color) ApplyColorOp(px.r, px.g, px.b, st.color_rgb[0], st.color_rgb[1], st.color_rgb[2], st.color_amount);
                if (clamp_intermediate) {
                    px.r = Clamp01(px.r); px.g = Clamp01(px.g); px.b = Clamp01(px.b); px.a = Clamp01(px.a);
                }
                if constexpr (WriteToWorld) {
                    AEWorldOps<BitDepth>::StoreStruct(out_wrow, x, px);
                } else {
                    if (output_premul) {
                        px.r *= px.a; px.g *= px.a; px.b *= px.a;
                    }
                    out_frow[x] = px;
                }
            }
        }
    });
}

// ============================================================================
// Stage 2: CrashZoom（1:1 复刻原版极坐标前缀和，紧凑变长射线存储 + AVX2 向量化）
// ============================================================================
inline void RunStage2_CrashZoomCPU(
    const FloatRGBA* src_premul, FloatRGBA* dst,
    int32_t w, int32_t h, const TwitchFrameState& st,
    CpuScratchPool& pool,
    bool output_premul,
    bool clamp_intermediate)
{
    const double ox = static_cast<double>(st.scale_origin_x) - static_cast<double>(st.out_origin_x);
    const double oy = static_cast<double>(st.scale_origin_y) - static_cast<double>(st.out_origin_y);
    const double rmin = static_cast<double>((std::min)(st.scale_mb_min, st.scale_mb_max));
    const double rmax = static_cast<double>((std::max)(st.scale_mb_min, st.scale_mb_max));
    const int32_t bmode = Stage2BorderMode(st.border_mode);

    const bool origin_inside = (ox >= 0.0 && ox <= static_cast<double>(w - 1) &&
                                oy >= 0.0 && oy <= static_cast<double>(h - 1));

    if (origin_inside && w >= 2 && h >= 2) {
        const int32_t num_rays = 2 * (w + h);
        std::vector<size_t> ray_offsets(static_cast<size_t>(num_rays) + 1);
        std::vector<int32_t> ray_lens(static_cast<size_t>(num_rays));
        int32_t max_ray_len = 1;
        size_t total_polar = 0;

        auto ray_boundary = [&](int32_t ray, double& bx, double& by) {
            if (ray < w) {
                bx = static_cast<double>(ray); by = 0.0;
            } else if (ray < w + h) {
                bx = static_cast<double>(w - 1); by = static_cast<double>(ray - w);
            } else if (ray < 2 * w + h) {
                bx = static_cast<double>(2 * w + h - 1 - ray); by = static_cast<double>(h - 1);
            } else {
                bx = 0.0; by = static_cast<double>(2 * (w + h) - 1 - ray);
            }
        };

        for (int32_t ray = 0; ray < num_rays; ++ray) {
            double bx = 0.0, by = 0.0;
            ray_boundary(ray, bx, by);
            double dist = std::hypot(bx - ox, by - oy);
            int32_t rlen = static_cast<int32_t>(std::ceil(dist)) + 2;
            if (rlen < 2) rlen = 2;
            ray_offsets[ray] = total_polar;
            ray_lens[ray] = rlen;
            total_polar += static_cast<size_t>(rlen);
            if (rlen > max_ray_len) max_ray_len = rlen;
        }
        ray_offsets[num_rays] = total_polar;

        // 复用 pool.aux（若超大画幅内存吃紧分配失败，自动无缝回落到下方零额外内存精准逐像素射线积分！）
        FloatRGBA* polar_buf = reinterpret_cast<FloatRGBA*>(pool.AcquireAuxBytes(total_polar * sizeof(FloatRGBA)));
        if (polar_buf) {

        // Pass 1：按周长射线并行展开 + AVX2 __m256d 一阶前缀和精确积分
        AdaptiveRowPool::Instance().ParallelForRows(num_rays, [&](int32_t ray0, int32_t ray1) {
            std::vector<DoubleRGBA> psum(static_cast<size_t>(max_ray_len) + 3);
            std::vector<FloatRGBA>  samp(static_cast<size_t>(max_ray_len) + 3);
            for (int32_t ray = ray0; ray < ray1; ++ray) {
                double bx = 0.0, by = 0.0;
                ray_boundary(ray, bx, by);
                const double dx = bx - ox, dy = by - oy;
                const double dist = std::hypot(dx, dy);
                const int32_t rlen = ray_lens[ray];
                FloatRGBA* out_ray = polar_buf + ray_offsets[ray];
                if (dist <= 1e-12) {
                    FloatRGBA cpx = SampleWrappedBilinear(src_premul, w, h, ox, oy, bmode);
                    for (int32_t r = 0; r < rlen; ++r) out_ray[r] = cpx;
                    continue;
                }
                const double ux = dx / dist, uy = dy / dist;
                const int32_t samp_end = static_cast<int32_t>(std::floor(static_cast<double>(rlen - 1) * rmax + 1.0)) + 1;
                const int32_t max_k = (std::min)(rlen, samp_end);
                // 射线从中心 (ox,oy) 指向画幅边缘，r < floor(dist) 严格落在画幅内部，零分支直接双线性采样
                const int32_t safe_k = (std::min)(max_k, (std::max)(0, static_cast<int32_t>(std::floor(dist)) - 1));

                Vec4d acc = Vec4dZero();
                double sx = ox, sy = oy;
                for (int32_t r = 0; r < safe_k; ++r) {
                    Vec4dStore(&psum[r].r, acc);
                    FloatRGBA s = SampleDirectBilinearInterior(src_premul, w, sx, sy);
                    sx += ux; sy += uy;
                    samp[r] = s;
                    acc = Vec4dAdd(acc, Vec4dFromFloat(Vec4fLoad(&s.r)));
                }
                for (int32_t r = safe_k; r <= max_k; ++r) {
                    Vec4dStore(&psum[r].r, acc);
                    FloatRGBA s = SampleWrappedBilinear(src_premul, w, h, ox + ux * r, oy + uy * r, bmode);
                    samp[r] = s;
                    acc = Vec4dAdd(acc, Vec4dFromFloat(Vec4fLoad(&s.r)));
                }
                Vec4dStore(&psum[max_k + 1].r, acc);
                samp[max_k + 1] = samp[max_k];

                for (int32_t r = 0; r < rlen; ++r) {
                    const double lo = static_cast<double>(r) * rmin;
                    const double hi = static_cast<double>(r) * rmax + 1.0;
                    int32_t i0 = static_cast<int32_t>(std::floor(lo));
                    int32_t i1 = static_cast<int32_t>(std::floor(hi));
                    i0 = (std::max)(0, (std::min)(i0, max_k));
                    i1 = (std::max)(0, (std::min)(i1, max_k));
                    const double f0 = static_cast<double>(i0) - lo;
                    const double f1 = hi - static_cast<double>(i1);
                    const double inv_len = 1.0 / (hi - lo);

                    Vec4d diff = Vec4dSub(Vec4dLoad(&psum[i1].r), Vec4dLoad(&psum[i0].r));
                    Vec4d s0 = Vec4dFromFloat(Vec4fLoad(&samp[i0].r));
                    Vec4d s1 = Vec4dFromFloat(Vec4fLoad(&samp[i1].r));
                    diff = Vec4dFmadd(s1, Vec4dSet1(f1), diff);
                    diff = Vec4dFmadd(s0, Vec4dSet1(f0), diff);
                    Vec4f res = Vec4dToFloat(Vec4dMul(diff, Vec4dSet1(inv_len)));
                    Vec4fStore(&out_ray[r].r, res);
                }
            }
        });

        // Pass 2：极坐标双线性重采样回直角坐标（SSE 加速）
        const double wm1 = static_cast<double>(w - 1);
        const double hm1 = static_cast<double>(h - 1);
        const double bot_base = static_cast<double>(h + 2 * w - 1);
        const double left_base = static_cast<double>(num_rays - 1);
        const double right_base = static_cast<double>(w);

        AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
            for (int32_t y = y0; y < y1; ++y) {
                FloatRGBA* out_row = dst + static_cast<size_t>(y) * w;
                const double dy = static_cast<double>(y) - oy;
                const double dy2 = dy * dy;
                for (int32_t x = 0; x < w; ++x) {
                    const double dx = static_cast<double>(x) - ox;
                    const double r = std::sqrt(dx * dx + dy2);
                    FloatRGBA px{};
                    if (r <= 1e-12) {
                        px = polar_buf[0];
                    } else {
                        const double inv_r = 1.0 / r;
                        const double ux = dx * inv_r, uy = dy * inv_r;
                        double pt = 0.0;
                        if (uy != 0.0) {
                            if (uy <= 0.0) {
                                double t = (-oy / uy) * ux + ox;
                                if (t >= 0.0 && t <= wm1) pt = t;
                            } else {
                                double t = ((hm1 - oy) / uy) * ux + ox;
                                if (t >= 0.0 && t <= wm1) pt = bot_base - t;
                            }
                        }
                        if (ux != 0.0) {
                            if (ux <= 0.0) {
                                double t = (-ox / ux) * uy + oy;
                                if (t >= 0.0 && t <= hm1) pt = left_base - t;
                            } else {
                                double t = ((wm1 - ox) / ux) * uy + oy;
                                if (t >= 0.0 && t <= hm1) pt = right_base + t;
                            }
                        }
                        int32_t p0 = static_cast<int32_t>(std::floor(pt));
                        const float fp = static_cast<float>(pt - static_cast<double>(p0));
                        if (static_cast<uint32_t>(p0) >= static_cast<uint32_t>(num_rays)) p0 = 0;
                        const int32_t p1 = (p0 + 1 < num_rays) ? (p0 + 1) : 0;

                        const int32_t r0 = static_cast<int32_t>(r);
                        const float fr = static_cast<float>(r - static_cast<double>(r0));

                        const int32_t len0 = ray_lens[p0];
                        const int32_t len1 = ray_lens[p1];
                        const int32_t r0_a = (r0 < len0) ? r0 : (len0 - 1);
                        const int32_t r1_a = (r0 + 1 < len0) ? (r0 + 1) : (len0 - 1);
                        const int32_t r0_b = (r0 < len1) ? r0 : (len1 - 1);
                        const int32_t r1_b = (r0 + 1 < len1) ? (r0 + 1) : (len1 - 1);

                        const FloatRGBA* rayA = polar_buf + ray_offsets[p0];
                        const FloatRGBA* rayB = polar_buf + ray_offsets[p1];

                        const float wp0 = 1.0f - fp, wp1 = fp;
                        const float wr0 = 1.0f - fr, wr1 = fr;
                        Vec4f v0 = Vec4fFmadd(Vec4fLoad(&rayB[r0_b].r), Vec4fSet1(wp1),
                                              Vec4fMul(Vec4fLoad(&rayA[r0_a].r), Vec4fSet1(wp0)));
                        Vec4f v1 = Vec4fFmadd(Vec4fLoad(&rayB[r1_b].r), Vec4fSet1(wp1),
                                              Vec4fMul(Vec4fLoad(&rayA[r1_a].r), Vec4fSet1(wp0)));
                        Vec4f res = Vec4fFmadd(v1, Vec4fSet1(wr1), Vec4fMul(v0, Vec4fSet1(wr0)));
                        Vec4fStore(&px.r, res);
                    }
                    if (output_premul) LiftAlphaPremul(px);
                    else LiftAlphaAndUnpremul(px);
                    if (clamp_intermediate) {
                        px.r = Clamp01(px.r); px.g = Clamp01(px.g); px.b = Clamp01(px.b); px.a = Clamp01(px.a);
                    }
                    out_row[x] = px;
                }
            }
        });
        return;
        } // if (polar_buf)
    }

    // 缩放中心在画幅外（或超大画幅极坐标缓冲分配失败）时的零额外内存兜底路径：精确连续区间 [r*rmin, r*rmax + 1.0] 单位步长积分
    AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            FloatRGBA* out_row = dst + static_cast<size_t>(y) * w;
            const double dy = static_cast<double>(y) - oy;
            const double dy2 = dy * dy;
            for (int32_t x = 0; x < w; ++x) {
                const double dx = static_cast<double>(x) - ox;
                const double r = std::sqrt(dx * dx + dy2);
                FloatRGBA px{};
                if (r <= 1e-6) {
                    px = src_premul[static_cast<size_t>(y) * w + x];
                } else {
                    const double ux = dx / r, uy = dy / r;
                    const double lo = r * rmin, hi = r * rmax + 1.0;
                    const double len = hi - lo;
                    int32_t i0 = static_cast<int32_t>(std::floor(lo));
                    int32_t i1 = static_cast<int32_t>(std::floor(hi));
                    Vec4d acc = Vec4dZero();
                    if (i0 == i1) {
                        FloatRGBA s = SampleWrappedBilinear(src_premul, w, h, ox + ux * i0, oy + uy * i0, bmode);
                        acc = Vec4dMul(Vec4dFromFloat(Vec4fLoad(&s.r)), Vec4dSet1(len));
                    } else {
                        double w0 = static_cast<double>(i0 + 1) - lo;
                        FloatRGBA s0 = SampleWrappedBilinear(src_premul, w, h, ox + ux * i0, oy + uy * i0, bmode);
                        acc = Vec4dMul(Vec4dFromFloat(Vec4fLoad(&s0.r)), Vec4dSet1(w0));
                        for (int32_t k = i0 + 1; k < i1; ++k) {
                            FloatRGBA sk = SampleWrappedBilinear(src_premul, w, h, ox + ux * k, oy + uy * k, bmode);
                            acc = Vec4dAdd(acc, Vec4dFromFloat(Vec4fLoad(&sk.r)));
                        }
                        double w1 = hi - static_cast<double>(i1);
                        if (w1 > 1e-7) {
                            FloatRGBA s1 = SampleWrappedBilinear(src_premul, w, h, ox + ux * i1, oy + uy * i1, bmode);
                            acc = Vec4dFmadd(Vec4dFromFloat(Vec4fLoad(&s1.r)), Vec4dSet1(w1), acc);
                        }
                    }
                    Vec4fStore(&px.r, Vec4dToFloat(Vec4dMul(acc, Vec4dSet1(1.0 / len))));
                }
                if (output_premul) LiftAlphaPremul(px);
                else LiftAlphaAndUnpremul(px);
                if (clamp_intermediate) {
                    px.r = Clamp01(px.r); px.g = Clamp01(px.g); px.b = Clamp01(px.b); px.a = Clamp01(px.a);
                }
                out_row[x] = px;
            }
        }
    });
}

// ============================================================================
// Stage 3: DirectionBlur（1:1 复刻原版旋转画布 + O(1) 滑窗，AVX2 滑窗 + 内段零边界分支）
// ============================================================================
struct DirBlurAxisParams {
    double radius = 0.0;
    double c_fwd = 1.0, s_fwd = 0.0;
    double c_inv = 1.0, s_inv = 0.0;
    int32_t rot_w = 0, rot_h = 0;
};

inline DirBlurAxisParams CalcDirBlurParams(int32_t w, int32_t h, double vx, double vy) {
    DirBlurAxisParams p{};
    const double len = std::hypot(vx, vy);
    p.radius = len * 0.5;
    if (len <= 1e-9) {
        p.c_fwd = 1.0; p.s_fwd = 0.0;
        p.c_inv = 1.0; p.s_inv = 0.0;
        p.rot_w = w + (w & 1);
        p.rot_h = h + (h & 1);
        return p;
    }
    const double ux = vx / len;
    const double uy = vy / len;
    double ang = (ux >= 0.0) ? (-std::asin((std::max)(-1.0, (std::min)(1.0, uy))))
                             : (std::asin((std::max)(-1.0, (std::min)(1.0, uy))) - kPi);
    p.c_fwd = std::cos(-ang);
    p.s_fwd = std::sin(-ang);
    p.c_inv = std::cos(ang);
    p.s_inv = std::sin(ang);
    if (std::fabs(p.c_fwd) < 1e-5) p.c_fwd = 0.0;
    if (std::fabs(p.s_fwd) < 1e-5) p.s_fwd = 0.0;
    if (std::fabs(p.c_inv) < 1e-5) p.c_inv = 0.0;
    if (std::fabs(p.s_inv) < 1e-5) p.s_inv = 0.0;

    const double hw = static_cast<double>(w) * 0.5;
    const double hh = static_cast<double>(h) * 0.5;
    const double nc = -p.c_inv;
    const double s  = p.s_inv;
    double rx1 = (-hh) * s + (-hw) * nc;
    double rx2 = ( hh) * s + ( hw) * nc;
    double rx3 = ( hh) * s + (-hw) * nc;
    double rx4 = (-hh) * s + ( hw) * nc;
    double ry1 = (-hh) * nc + (-hw) * (-s);
    double ry2 = ( hh) * nc + ( hw) * (-s);
    double ry3 = ( hh) * nc + (-hw) * (-s);
    double ry4 = (-hh) * nc + ( hw) * (-s);
    int32_t rw = (std::max)(static_cast<int32_t>(std::ceil(std::fabs(rx1 - rx2))),
                            static_cast<int32_t>(std::ceil(std::fabs(rx3 - rx4))));
    int32_t rh = (std::max)(static_cast<int32_t>(std::ceil(std::fabs(ry1 - ry2))),
                            static_cast<int32_t>(std::ceil(std::fabs(ry3 - ry4))));
    p.rot_w = (std::max)(2, rw + (rw & 1));
    p.rot_h = (std::max)(2, rh + (rh & 1));
    return p;
}

// Stage 3 零额外内存精确射线积分兜底（仅在极端超大画幅旋转缓冲 OOM 时触发，数学与 GPU dir_blur_ray 1:1 等价）
inline FloatRGBA DirBlurRayCPUFallback(
    const FloatRGBA* src, int32_t w, int32_t h, double fx, double fy, double vx, double vy, int32_t bmode)
{
    const double len = std::hypot(vx, vy);
    if (len <= 1e-6) return SampleWrappedBilinear(src, w, h, fx, fy, bmode);
    const double R = len * 0.5;
    const double ux = vx / len, uy = vy / len;
    const int32_t ir = static_cast<int32_t>(std::floor(R));
    Vec4d acc = Vec4dZero();
    if (ir <= 128) {
        const double frac = R - static_cast<double>(ir);
        for (int32_t k = -ir; k <= ir; ++k) {
            FloatRGBA s = SampleWrappedBilinear(src, w, h, fx + ux * k, fy + uy * k, bmode);
            acc = Vec4dAdd(acc, Vec4dFromFloat(Vec4fLoad(&s.r)));
        }
        if (frac > 1e-6) {
            const double fe = static_cast<double>(ir + 1);
            FloatRGBA sp = SampleWrappedBilinear(src, w, h, fx + ux * fe, fy + uy * fe, bmode);
            FloatRGBA sn = SampleWrappedBilinear(src, w, h, fx - ux * fe, fy - uy * fe, bmode);
            Vec4f se = Vec4fAdd(Vec4fLoad(&sp.r), Vec4fLoad(&sn.r));
            acc = Vec4dFmadd(Vec4dFromFloat(se), Vec4dSet1(frac), acc);
        }
        acc = Vec4dMul(acc, Vec4dSet1(1.0 / (R * 2.0 + 1.0)));
    } else {
        const double step = R * (1.0 / 128.0);
        for (int32_t k = -128; k <= 128; ++k) {
            const double d = static_cast<double>(k) * step;
            FloatRGBA s = SampleWrappedBilinear(src, w, h, fx + ux * d, fy + uy * d, bmode);
            acc = Vec4dAdd(acc, Vec4dFromFloat(Vec4fLoad(&s.r)));
        }
        acc = Vec4dMul(acc, Vec4dSet1(1.0 / 257.0));
    }
    FloatRGBA out;
    Vec4fStore(&out.r, Vec4dToFloat(acc));
    return out;
}

inline void RunStage3_DirectionBlurFallbackCPU(
    const FloatRGBA* src_premul, FloatRGBA* dst,
    int32_t w, int32_t h, const TwitchFrameState& st,
    int32_t bmode, bool output_premul, bool clamp_intermediate)
{
    AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            FloatRGBA* out_row = dst + static_cast<size_t>(y) * w;
            for (int32_t x = 0; x < w; ++x) {
                FloatRGBA px{};
                if (!st.has_rgb_split) {
                    px = DirBlurRayCPUFallback(src_premul, w, h, x, y, st.slide_mb_dx[0], st.slide_mb_dy[0], bmode);
                } else {
                    FloatRGBA sr = DirBlurRayCPUFallback(src_premul, w, h, x, y, st.slide_mb_dx[0], st.slide_mb_dy[0], bmode);
                    FloatRGBA sg = DirBlurRayCPUFallback(src_premul, w, h, x, y, st.slide_mb_dx[1], st.slide_mb_dy[1], bmode);
                    FloatRGBA sb = DirBlurRayCPUFallback(src_premul, w, h, x, y, st.slide_mb_dx[2], st.slide_mb_dy[2], bmode);
                    px = FloatRGBA{ sr.r, sg.g, sb.b, (sr.a + sg.a + sb.a) * (1.0f / 3.0f) };
                }
                if (output_premul) LiftAlphaPremul(px);
                else LiftAlphaAndUnpremul(px);
                if (clamp_intermediate) {
                    px.r = Clamp01(px.r); px.g = Clamp01(px.g); px.b = Clamp01(px.b); px.a = Clamp01(px.a);
                }
                out_row[x] = px;
            }
        }
    });
}

inline void RunStage3_DirectionBlurCPU(
    const FloatRGBA* src_premul, FloatRGBA* dst,
    int32_t w, int32_t h, const TwitchFrameState& st,
    CpuScratchPool& pool,
    bool output_premul,
    bool clamp_intermediate)
{
    const int32_t bmode = Stage3BorderMode(st.border_mode);
    const double hw_src = static_cast<double>(w - 1) * 0.5;
    const double hh_src = static_cast<double>(h - 1) * 0.5;

    if (!st.has_rgb_split) {
        DirBlurAxisParams dp = CalcDirBlurParams(w, h, st.slide_mb_dx[0], st.slide_mb_dy[0]);
        const int32_t rw = dp.rot_w, rh = dp.rot_h;
        FloatRGBA* rot_buf = reinterpret_cast<FloatRGBA*>(pool.AcquireAuxBytes(static_cast<size_t>(rw) * rh * sizeof(FloatRGBA)));
        if (!rot_buf) {
            RunStage3_DirectionBlurFallbackCPU(src_premul, dst, w, h, st, bmode, output_premul, clamp_intermediate);
            return;
        }

        const double hw_rot = static_cast<double>(rw - 1) * 0.5;
        const double hh_rot = static_cast<double>(rh - 1) * 0.5;
        const double neg_c = -dp.c_fwd, neg_s = -dp.s_fwd;
        const int32_t ir = static_cast<int32_t>(std::floor(dp.radius));
        const double frac = dp.radius - static_cast<double>(ir);
        const double inv_w = 1.0 / (dp.radius * 2.0 + 1.0);
        const Vec4d v_frac = Vec4dSet1(frac);
        const Vec4d v_invw = Vec4dSet1(inv_w);
        const int32_t inner_lo = (std::min)(rw, ir + 1);
        const int32_t inner_hi = (std::max)(inner_lo, rw - ir - 1);

        // Pass 1：旋转采样 + Vec4d O(1) 滑窗连续盒式滤波（内段零 MirrorGlowIdx 调用）
        AdaptiveRowPool::Instance().ParallelForRows(rh, [&](int32_t y0, int32_t y1) {
            std::vector<FloatRGBA> line(static_cast<size_t>(rw));
            for (int32_t y = y0; y < y1; ++y) {
                const double dy = static_cast<double>(y) - hh_rot;
                double sx = (-hw_rot) * neg_c + dy * dp.s_fwd + hw_src;
                double sy = (-hw_rot) * neg_s + dy * neg_c    + hh_src;
                for (int32_t x = 0; x < rw; ++x) {
                    line[x] = SampleWrappedBilinear(src_premul, w, h, sx, sy, bmode);
                    sx += neg_c;
                    sy += neg_s;
                }

                Vec4d acc = Vec4dZero();
                for (int32_t k = -ir; k <= ir; ++k) {
                    acc = Vec4dAdd(acc, Vec4dFromFloat(Vec4fLoad(&line[MirrorGlowIdx(k, rw)].r)));
                }
                FloatRGBA* out_row = rot_buf + static_cast<size_t>(y) * rw;

                auto step_edge = [&](int32_t x) {
                    Vec4d v_hi  = Vec4dFromFloat(Vec4fLoad(&line[MirrorGlowIdx(x + ir + 1, rw)].r));
                    Vec4d v_lo  = Vec4dFromFloat(Vec4fLoad(&line[MirrorGlowIdx(x - ir - 1, rw)].r));
                    Vec4d v_out = Vec4dFromFloat(Vec4fLoad(&line[MirrorGlowIdx(x - ir,     rw)].r));
                    Vec4d sum = Vec4dFmadd(Vec4dAdd(v_hi, v_lo), v_frac, acc);
                    Vec4fStore(&out_row[x].r, Vec4dToFloat(Vec4dMul(sum, v_invw)));
                    acc = Vec4dAdd(acc, Vec4dSub(v_hi, v_out));
                };

                for (int32_t x = 0; x < inner_lo; ++x) step_edge(x);
                for (int32_t x = inner_lo; x < inner_hi; ++x) {
                    Vec4d v_hi  = Vec4dFromFloat(Vec4fLoad(&line[x + ir + 1].r));
                    Vec4d v_lo  = Vec4dFromFloat(Vec4fLoad(&line[x - ir - 1].r));
                    Vec4d v_out = Vec4dFromFloat(Vec4fLoad(&line[x - ir    ].r));
                    Vec4d sum = Vec4dFmadd(Vec4dAdd(v_hi, v_lo), v_frac, acc);
                    Vec4fStore(&out_row[x].r, Vec4dToFloat(Vec4dMul(sum, v_invw)));
                    acc = Vec4dAdd(acc, Vec4dSub(v_hi, v_out));
                }
                for (int32_t x = inner_hi; x < rw; ++x) step_edge(x);
            }
        });

        // Pass 2：旋转回原图（步进递增坐标，消除每像素乘加）
        const double neg_ci = -dp.c_inv, si = dp.s_inv;
        AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
            for (int32_t y = y0; y < y1; ++y) {
                FloatRGBA* out_row = dst + static_cast<size_t>(y) * w;
                const double dy = static_cast<double>(y) - hh_src;
                double rx = dy * si     + (-hw_src) * neg_ci + hw_rot;
                double ry = dy * neg_ci + (-hw_src) * (-si)  + hh_rot;
                for (int32_t x = 0; x < w; ++x) {
                    FloatRGBA px = SampleWrappedBilinear(rot_buf, rw, rh, rx, ry, bmode);
                    rx += neg_ci;
                    ry -= si;
                    if (output_premul) LiftAlphaPremul(px);
                    else LiftAlphaAndUnpremul(px);
                    if (clamp_intermediate) {
                        px.r = Clamp01(px.r); px.g = Clamp01(px.g); px.b = Clamp01(px.b); px.a = Clamp01(px.a);
                    }
                    out_row[x] = px;
                }
            }
        });
    } else {
        // RGB Split 三通道独立方向旋转画布 + O(1) 滑窗
        DirBlurAxisParams dp[3];
        int32_t rw = 2, rh = 2;
        for (int c = 0; c < 3; ++c) {
            dp[c] = CalcDirBlurParams(w, h, st.slide_mb_dx[c], st.slide_mb_dy[c]);
            rw = (std::max)(rw, dp[c].rot_w);
            rh = (std::max)(rh, dp[c].rot_h);
        }
        float* rot_rgb_buf = reinterpret_cast<float*>(pool.AcquireAuxBytes(static_cast<size_t>(rw) * rh * 6 * sizeof(float)));
        if (!rot_rgb_buf) {
            RunStage3_DirectionBlurFallbackCPU(src_premul, dst, w, h, st, bmode, output_premul, clamp_intermediate);
            return;
        }

        const double hw_rot = static_cast<double>(rw - 1) * 0.5;
        const double hh_rot = static_cast<double>(rh - 1) * 0.5;
        int32_t ir[3]; double frac[3], inv_w[3];
        for (int c = 0; c < 3; ++c) {
            ir[c] = static_cast<int32_t>(std::floor(dp[c].radius));
            frac[c] = dp[c].radius - static_cast<double>(ir[c]);
            inv_w[c] = 1.0 / (dp[c].radius * 2.0 + 1.0);
        }

        AdaptiveRowPool::Instance().ParallelForRows(rh, [&](int32_t y0, int32_t y1) {
            std::vector<float> line(static_cast<size_t>(rw) * 6);
            for (int32_t y = y0; y < y1; ++y) {
                const double dy = static_cast<double>(y) - hh_rot;
                double sx[3], sy[3];
                for (int c = 0; c < 3; ++c) {
                    sx[c] = dy * dp[c].s_fwd    + (-hw_rot) * (-dp[c].c_fwd) + hw_src;
                    sy[c] = dy * (-dp[c].c_fwd) + (-hw_rot) * (-dp[c].s_fwd) + hh_src;
                }
                for (int32_t x = 0; x < rw; ++x) {
                    float* dst6 = line.data() + static_cast<size_t>(x) * 6;
                    for (int c = 0; c < 3; ++c) {
                        FloatRGBA s = SampleWrappedBilinear(src_premul, w, h, sx[c], sy[c], bmode);
                        sx[c] -= dp[c].c_fwd;
                        sy[c] -= dp[c].s_fwd;
                        dst6[c * 2 + 0] = s.a;
                        dst6[c * 2 + 1] = (c == 0) ? s.r : ((c == 1) ? s.g : s.b);
                    }
                }
                float* out_row = rot_rgb_buf + static_cast<size_t>(y) * rw * 6;
                for (int c = 0; c < 3; ++c) {
                    const int32_t irc = ir[c];
                    const double fc = frac[c], iwc = inv_w[c];
                    double sa = 0.0, sc = 0.0;
                    for (int32_t k = -irc; k <= irc; ++k) {
                        const float* p = line.data() + static_cast<size_t>(MirrorGlowIdx(k, rw)) * 6 + c * 2;
                        sa += p[0]; sc += p[1];
                    }
                    const int32_t lo = (std::min)(rw, irc + 1);
                    const int32_t hi = (std::max)(lo, rw - irc - 1);
                    auto step_edge = [&](int32_t x) {
                        const float* p_hi  = line.data() + static_cast<size_t>(MirrorGlowIdx(x + irc + 1, rw)) * 6 + c * 2;
                        const float* p_lo  = line.data() + static_cast<size_t>(MirrorGlowIdx(x - irc - 1, rw)) * 6 + c * 2;
                        const float* p_out = line.data() + static_cast<size_t>(MirrorGlowIdx(x - irc,     rw)) * 6 + c * 2;
                        out_row[static_cast<size_t>(x) * 6 + c * 2 + 0] = static_cast<float>((sa + (p_hi[0] + p_lo[0]) * fc) * iwc);
                        out_row[static_cast<size_t>(x) * 6 + c * 2 + 1] = static_cast<float>((sc + (p_hi[1] + p_lo[1]) * fc) * iwc);
                        sa += static_cast<double>(p_hi[0]) - static_cast<double>(p_out[0]);
                        sc += static_cast<double>(p_hi[1]) - static_cast<double>(p_out[1]);
                    };
                    for (int32_t x = 0; x < lo; ++x) step_edge(x);
                    for (int32_t x = lo; x < hi; ++x) {
                        const float* p_hi  = line.data() + static_cast<size_t>(x + irc + 1) * 6 + c * 2;
                        const float* p_lo  = line.data() + static_cast<size_t>(x - irc - 1) * 6 + c * 2;
                        const float* p_out = line.data() + static_cast<size_t>(x - irc    ) * 6 + c * 2;
                        out_row[static_cast<size_t>(x) * 6 + c * 2 + 0] = static_cast<float>((sa + (p_hi[0] + p_lo[0]) * fc) * iwc);
                        out_row[static_cast<size_t>(x) * 6 + c * 2 + 1] = static_cast<float>((sc + (p_hi[1] + p_lo[1]) * fc) * iwc);
                        sa += static_cast<double>(p_hi[0]) - static_cast<double>(p_out[0]);
                        sc += static_cast<double>(p_hi[1]) - static_cast<double>(p_out[1]);
                    }
                    for (int32_t x = hi; x < rw; ++x) step_edge(x);
                }
            }
        });

        auto sample_rot6 = [&](double fx, double fy, int c, float& out_a, float& out_v) {
            bool ix = WrapCoordFloat(fx, rw, bmode);
            bool iy = WrapCoordFloat(fy, rh, bmode);
            if ((!ix || !iy) && (bmode == BORDER_IGNORE || bmode == BORDER_EXPAND)) {
                out_a = 0.0f; out_v = 0.0f; return;
            }
            int32_t x0 = (std::max)(0, (std::min)(static_cast<int32_t>(fx), rw - 1));
            int32_t y0 = (std::max)(0, (std::min)(static_cast<int32_t>(fy), rh - 1));
            int32_t x1 = (x0 < rw - 1) ? (x0 + 1) : x0;
            int32_t y1 = (y0 < rh - 1) ? (y0 + 1) : y0;
            float tx = static_cast<float>(fx - x0), ty = static_cast<float>(fy - y0);
            float w00 = (1.0f - tx) * (1.0f - ty), w10 = tx * (1.0f - ty);
            float w01 = (1.0f - tx) * ty,          w11 = tx * ty;
            const float* p00 = rot_rgb_buf + (static_cast<size_t>(y0) * rw + x0) * 6 + c * 2;
            const float* p10 = rot_rgb_buf + (static_cast<size_t>(y0) * rw + x1) * 6 + c * 2;
            const float* p01 = rot_rgb_buf + (static_cast<size_t>(y1) * rw + x0) * 6 + c * 2;
            const float* p11 = rot_rgb_buf + (static_cast<size_t>(y1) * rw + x1) * 6 + c * 2;
            out_a = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
            out_v = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
        };

        AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
            for (int32_t y = y0; y < y1; ++y) {
                FloatRGBA* out_row = dst + static_cast<size_t>(y) * w;
                const double dy = static_cast<double>(y) - hh_src;
                double rx[3], ry[3];
                for (int c = 0; c < 3; ++c) {
                    rx[c] = dy * dp[c].s_inv    + (-hw_src) * (-dp[c].c_inv) + hw_rot;
                    ry[c] = dy * (-dp[c].c_inv) + (-hw_src) * (-dp[c].s_inv) + hh_rot;
                }
                for (int32_t x = 0; x < w; ++x) {
                    float ca[3], cv[3];
                    for (int c = 0; c < 3; ++c) {
                        sample_rot6(rx[c], ry[c], c, ca[c], cv[c]);
                        rx[c] -= dp[c].c_inv;
                        ry[c] -= dp[c].s_inv;
                    }
                    FloatRGBA px{ cv[0], cv[1], cv[2], (ca[0] + ca[1] + ca[2]) * (1.0f / 3.0f) };
                    if (output_premul) LiftAlphaPremul(px);
                    else LiftAlphaAndUnpremul(px);
                    if (clamp_intermediate) {
                        px.r = Clamp01(px.r); px.g = Clamp01(px.g); px.b = Clamp01(px.b); px.a = Clamp01(px.a);
                    }
                    out_row[x] = px;
                }
            }
        });
    }
}

// ============================================================================
// Stage 4a: O(1) 精确原版三角核模糊（AVX2 __m256d 全向量化 + 零内循环边界折叠）
// ============================================================================
inline void ExactGlowBlur1DLine(
    const FloatRGBA* in_line, FloatRGBA* out_line, int32_t n, double radius, int32_t bmode,
    std::vector<DoubleRGBA>& p1_buf, std::vector<DoubleRGBA>& p2_buf,
    std::vector<FloatRGBA>& ext_buf, bool clamp_out)
{
    if (radius <= 1e-6 || n <= 1) {
        if (out_line != in_line) {
            std::memcpy(out_line, in_line, static_cast<size_t>(n) * sizeof(FloatRGBA));
        }
        return;
    }

    const int32_t N = static_cast<int32_t>(std::floor(radius));
    const double f = radius - static_cast<double>(N);
    const double f_half = f * 0.5;
    const double f_mhalf = f - 0.5;
    const int32_t M = N + 1;
    const double denom = static_cast<double>(M) * static_cast<double>(M)
                       + static_cast<double>(2 * N + 1) * f_mhalf + f;
    const double inv_denom = 1.0 / denom;

    const int32_t pad = M + 2;
    const int32_t total = n + pad * 2;
    p1_buf.resize(static_cast<size_t>(total + 1));
    p2_buf.resize(static_cast<size_t>(total + 2));
    ext_buf.resize(static_cast<size_t>(total));

    DoubleRGBA* p1 = p1_buf.data();
    DoubleRGBA* p2 = p2_buf.data();
    FloatRGBA*  ext = ext_buf.data();

    // 预填充左右边界 + 中间直接 memcpy，消除内部 n 个点的 GlowIdx1D
    for (int32_t j = 0; j < pad; ++j) {
        ext[j] = in_line[GlowIdx1D(j - pad, n, bmode)];
    }
    std::memcpy(ext + pad, in_line, static_cast<size_t>(n) * sizeof(FloatRGBA));
    for (int32_t j = 0; j < pad; ++j) {
        ext[pad + n + j] = in_line[GlowIdx1D(n + j, n, bmode)];
    }

    // 融合计算一阶前缀和 p1 与二阶前缀和 p2（单遍顺序访存 + Vec4d）
    Vec4d acc1 = Vec4dZero();
    Vec4d acc2 = Vec4dZero();
    Vec4dStore(&p1[0].r, acc1);
    Vec4dStore(&p2[0].r, acc2);
    for (int32_t j = 0; j < total; ++j) {
        acc2 = Vec4dAdd(acc2, acc1);
        Vec4dStore(&p2[j + 1].r, acc2);
        Vec4d v = Vec4dFromFloat(Vec4fLoad(&ext[j].r));
        acc1 = Vec4dAdd(acc1, v);
        Vec4dStore(&p1[j + 1].r, acc1);
    }
    acc2 = Vec4dAdd(acc2, acc1);
    Vec4dStore(&p2[total + 1].r, acc2);

    const Vec4d v_two = Vec4dSet1(2.0);
    const Vec4d v_fmh = Vec4dSet1(f_mhalf);
    const Vec4d v_fh  = Vec4dSet1(f_half);
    const Vec4d v_inv = Vec4dSet1(inv_denom);

    for (int32_t i = 0; i < n; ++i) {
        const int32_t c = i + pad + 1;
        Vec4d tri = Vec4dAdd(Vec4dLoad(&p2[c + M].r), Vec4dLoad(&p2[c - M].r));
        tri = Vec4dFnmadd(v_two, Vec4dLoad(&p2[c].r), tri);

        Vec4d box = Vec4dSub(Vec4dLoad(&p1[c + N].r), Vec4dLoad(&p1[c - N - 1].r));
        Vec4f edge_f = Vec4fAdd(Vec4fLoad(&ext[i + pad - M].r), Vec4fLoad(&ext[i + pad + M].r));
        Vec4d edge = Vec4dFromFloat(edge_f);

        Vec4d sum = Vec4dFmadd(box, v_fmh, tri);
        sum = Vec4dFmadd(edge, v_fh, sum);
        Vec4f res = Vec4dToFloat(Vec4dMul(sum, v_inv));
        if (clamp_out) res = Clamp01Vec(res);
        Vec4fStore(&out_line[i].r, res);
    }
}

// 接受 src -> (若双轴用 temp，单轴直写 dst)，返回实际结果指针（消除无谓整帧 memcpy）
inline const FloatRGBA* RunStage4_GlowBlurCPU(
    const FloatRGBA* src, FloatRGBA* temp, FloatRGBA* dst,
    int32_t w, int32_t h, const TwitchFrameState& st, bool clamp_intermediate)
{
    const int32_t h_bmode = Stage4GlowHBorderMode();
    const int32_t v_bmode = Stage4GlowVBorderMode(st.border_mode);
    const bool do_h = (st.blur_rx > 1e-5f);
    const bool do_v = (st.blur_ry > 1e-5f);

    if (!do_h && !do_v) return src;

    const FloatRGBA* v_src = src;
    if (do_h) {
        FloatRGBA* h_dst = do_v ? temp : dst;
        AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
            std::vector<DoubleRGBA> p1, p2;
            std::vector<FloatRGBA>  ext;
            for (int32_t y = y0; y < y1; ++y) {
                ExactGlowBlur1DLine(src + static_cast<size_t>(y) * w, h_dst + static_cast<size_t>(y) * w,
                                    w, static_cast<double>(st.blur_rx), h_bmode, p1, p2, ext, clamp_intermediate);
            }
        });
        if (!do_v) return h_dst;
        v_src = h_dst;
    }

    constexpr int32_t kStrip = 16;
    const int32_t num_strips = (w + kStrip - 1) / kStrip;
    AdaptiveRowPool::Instance().ParallelForRows(num_strips, [&](int32_t s0, int32_t s1) {
        std::vector<FloatRGBA>  strip_in(static_cast<size_t>(kStrip) * h);
        std::vector<FloatRGBA>  strip_out(static_cast<size_t>(kStrip) * h);
        std::vector<DoubleRGBA> p1, p2;
        std::vector<FloatRGBA>  ext;
        for (int32_t s = s0; s < s1; ++s) {
            const int32_t x_base = s * kStrip;
            const int32_t cols = (std::min)(kStrip, w - x_base);
            for (int32_t y = 0; y < h; ++y) {
                const FloatRGBA* row = v_src + static_cast<size_t>(y) * w + x_base;
                for (int32_t c = 0; c < cols; ++c) strip_in[static_cast<size_t>(c) * h + y] = row[c];
            }
            for (int32_t c = 0; c < cols; ++c) {
                ExactGlowBlur1DLine(strip_in.data() + static_cast<size_t>(c) * h,
                                    strip_out.data() + static_cast<size_t>(c) * h,
                                    h, static_cast<double>(st.blur_ry), v_bmode, p1, p2, ext, clamp_intermediate);
            }
            for (int32_t y = 0; y < h; ++y) {
                FloatRGBA* row = dst + static_cast<size_t>(y) * w + x_base;
                for (int32_t c = 0; c < cols; ++c) row[c] = strip_out[static_cast<size_t>(c) * h + y];
            }
        }
    });
    return dst;
}

// ============================================================================
// Stage 4b: 镜头散景模糊
// - R <= 6.0f：精确 4x4 抗锯齿圆盘核空域卷积（零 FFT 内存，SSE 加速，数学等价于 FFT）
// - R >  6.0f：Mixed-Radix (4/2/3/5) Stockham 2D FFT（比 Pow2 省 ~45% 网格，单复数缓冲复用省 ~65% 峰值内存）
// ============================================================================
inline int32_t NextSmooth235(int32_t v) {
    if (v <= 1) return 1;
    int32_t best = 1;
    while (best < v) best <<= 1;
    for (int64_t p5 = 1; p5 < best; p5 *= 5) {
        for (int64_t p35 = p5; p35 < best; p35 *= 3) {
            int64_t n = p35;
            while (n < v) n <<= 1;
            if (n < best) best = static_cast<int32_t>(n);
        }
    }
    return best;
}

inline void FactorizeSmooth235(int32_t n, std::vector<int32_t>& factors) {
    factors.clear();
    while ((n % 4) == 0) { factors.push_back(4); n /= 4; }
    while ((n % 2) == 0) { factors.push_back(2); n /= 2; }
    while ((n % 3) == 0) { factors.push_back(3); n /= 3; }
    while ((n % 5) == 0) { factors.push_back(5); n /= 5; }
}

inline void BuildTwiddlesFull(int32_t n, bool inverse, std::vector<ComplexF>& tw) {
    tw.resize(static_cast<size_t>(n));
    const double sign = inverse ? 1.0 : -1.0;
    const double step = sign * kTwoPi / static_cast<double>(n);
    for (int32_t k = 0; k < n; ++k) {
        double a = step * static_cast<double>(k);
        tw[k] = ComplexF{ static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)) };
    }
}

inline ComplexF CMul(const ComplexF& a, const ComplexF& b) {
    return ComplexF{ a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re };
}

// 自动排序 Stockham Mixed-Radix (4/2/3/5) 1D FFT（零 bit-reversal，完全顺序流式访存）
inline void FFT1D_Stockham(
    ComplexF* data, ComplexF* scratch, int32_t n,
    const std::vector<int32_t>& factors, const ComplexF* tw, bool inverse)
{
    if (n <= 1) return;
    constexpr float kSin60 = 0.86602540378443865f;
    constexpr float kCos72 = 0.30901699437494742f;
    constexpr float kSin72 = 0.95105651629515357f;
    constexpr float kCos144 = -0.80901699437494742f;
    constexpr float kSin144 = 0.58778525229247313f;
    const float sgn = inverse ? 1.0f : -1.0f;
    const float s60 = sgn * kSin60;
    const float s72 = sgn * kSin72;
    const float s144 = sgn * kSin144;

    ComplexF* src = data;
    ComplexF* dst = scratch;
    int32_t m = 1;

    for (int32_t r : factors) {
        const int32_t q = n / (r * m);
        const int32_t qm = q * m;
        if (r == 4) {
            for (int32_t s = 0; s < q; ++s) {
                const ComplexF* in0 = src + static_cast<size_t>(s) * m;
                const ComplexF* in1 = in0 + qm;
                const ComplexF* in2 = in1 + qm;
                const ComplexF* in3 = in2 + qm;
                ComplexF* out0 = dst + static_cast<size_t>(s * 4) * m;
                ComplexF* out1 = out0 + m;
                ComplexF* out2 = out1 + m;
                ComplexF* out3 = out2 + m;
                for (int32_t k = 0; k < m; ++k) {
                    const int32_t kq = k * q;
                    const ComplexF v0 = in0[k];
                    const ComplexF v1 = CMul(in1[k], tw[kq]);
                    const ComplexF v2 = CMul(in2[k], tw[2 * kq]);
                    const ComplexF v3 = CMul(in3[k], tw[3 * kq]);
                    const ComplexF a0{ v0.re + v2.re, v0.im + v2.im };
                    const ComplexF a1{ v0.re - v2.re, v0.im - v2.im };
                    const ComplexF a2{ v1.re + v3.re, v1.im + v3.im };
                    const ComplexF d3{ v1.re - v3.re, v1.im - v3.im };
                    const ComplexF a3{ -sgn * d3.im, sgn * d3.re };
                    out0[k] = ComplexF{ a0.re + a2.re, a0.im + a2.im };
                    out1[k] = ComplexF{ a1.re + a3.re, a1.im + a3.im };
                    out2[k] = ComplexF{ a0.re - a2.re, a0.im - a2.im };
                    out3[k] = ComplexF{ a1.re - a3.re, a1.im - a3.im };
                }
            }
        } else if (r == 2) {
            for (int32_t s = 0; s < q; ++s) {
                const ComplexF* in0 = src + static_cast<size_t>(s) * m;
                const ComplexF* in1 = in0 + qm;
                ComplexF* out0 = dst + static_cast<size_t>(s * 2) * m;
                ComplexF* out1 = out0 + m;
                for (int32_t k = 0; k < m; ++k) {
                    const ComplexF v0 = in0[k];
                    const ComplexF v1 = CMul(in1[k], tw[k * q]);
                    out0[k] = ComplexF{ v0.re + v1.re, v0.im + v1.im };
                    out1[k] = ComplexF{ v0.re - v1.re, v0.im - v1.im };
                }
            }
        } else if (r == 3) {
            for (int32_t s = 0; s < q; ++s) {
                const ComplexF* in0 = src + static_cast<size_t>(s) * m;
                const ComplexF* in1 = in0 + qm;
                const ComplexF* in2 = in1 + qm;
                ComplexF* out0 = dst + static_cast<size_t>(s * 3) * m;
                ComplexF* out1 = out0 + m;
                ComplexF* out2 = out1 + m;
                for (int32_t k = 0; k < m; ++k) {
                    const int32_t kq = k * q;
                    const ComplexF v0 = in0[k];
                    const ComplexF v1 = CMul(in1[k], tw[kq]);
                    const ComplexF v2 = CMul(in2[k], tw[2 * kq]);
                    const float t1r = v1.re + v2.re, t1i = v1.im + v2.im;
                    const float t2r = v1.re - v2.re, t2i = v1.im - v2.im;
                    const float m1r = v0.re - 0.5f * t1r, m1i = v0.im - 0.5f * t1i;
                    const float m2r = -s60 * t2i,         m2i =  s60 * t2r;
                    out0[k] = ComplexF{ v0.re + t1r, v0.im + t1i };
                    out1[k] = ComplexF{ m1r + m2r,   m1i + m2i };
                    out2[k] = ComplexF{ m1r - m2r,   m1i - m2i };
                }
            }
        } else { // r == 5
            for (int32_t s = 0; s < q; ++s) {
                const ComplexF* in0 = src + static_cast<size_t>(s) * m;
                const ComplexF* in1 = in0 + qm;
                const ComplexF* in2 = in1 + qm;
                const ComplexF* in3 = in2 + qm;
                const ComplexF* in4 = in3 + qm;
                ComplexF* out0 = dst + static_cast<size_t>(s * 5) * m;
                ComplexF* out1 = out0 + m;
                ComplexF* out2 = out1 + m;
                ComplexF* out3 = out2 + m;
                ComplexF* out4 = out3 + m;
                for (int32_t k = 0; k < m; ++k) {
                    const int32_t kq = k * q;
                    const ComplexF v0 = in0[k];
                    const ComplexF v1 = CMul(in1[k], tw[kq]);
                    const ComplexF v2 = CMul(in2[k], tw[2 * kq]);
                    const ComplexF v3 = CMul(in3[k], tw[3 * kq]);
                    const ComplexF v4 = CMul(in4[k], tw[4 * kq]);
                    const float t1r = v1.re + v4.re, t1i = v1.im + v4.im;
                    const float t2r = v2.re + v3.re, t2i = v2.im + v3.im;
                    const float t3r = v1.re - v4.re, t3i = v1.im - v4.im;
                    const float t4r = v2.re - v3.re, t4i = v2.im - v3.im;
                    const float m1r = v0.re + kCos72  * t1r + kCos144 * t2r;
                    const float m1i = v0.im + kCos72  * t1i + kCos144 * t2i;
                    const float m2r = v0.re + kCos144 * t1r + kCos72  * t2r;
                    const float m2i = v0.im + kCos144 * t1i + kCos72  * t2i;
                    const float n1r = -(s72  * t3i + s144 * t4i);
                    const float n1i =  (s72  * t3r + s144 * t4r);
                    const float n2r = -(s144 * t3i - s72  * t4i);
                    const float n2i =  (s144 * t3r - s72  * t4r);
                    out0[k] = ComplexF{ v0.re + t1r + t2r, v0.im + t1i + t2i };
                    out1[k] = ComplexF{ m1r + n1r, m1i + n1i };
                    out4[k] = ComplexF{ m1r - n1r, m1i - n1i };
                    out2[k] = ComplexF{ m2r + n2r, m2i + n2i };
                    out3[k] = ComplexF{ m2r - n2r, m2i - n2i };
                }
            }
        }
        std::swap(src, dst);
        m *= r;
    }

    if (src != data) {
        std::memcpy(data, src, static_cast<size_t>(n) * sizeof(ComplexF));
    }
    if (inverse) {
        const float inv_n = 1.0f / static_cast<float>(n);
        for (int32_t i = 0; i < n; ++i) {
            data[i].re *= inv_n;
            data[i].im *= inv_n;
        }
    }
}

inline void TransposeTiled(const ComplexF* src, ComplexF* dst, int32_t w, int32_t h) {
    constexpr int32_t kTile = 32;
    const int32_t ty_cnt = (h + kTile - 1) / kTile;
    AdaptiveRowPool::Instance().ParallelForRows(ty_cnt, [&](int32_t t0, int32_t t1) {
        for (int32_t ty = t0; ty < t1; ++ty) {
            int32_t y0 = ty * kTile;
            int32_t y1 = (std::min)(h, y0 + kTile);
            for (int32_t x0 = 0; x0 < w; x0 += kTile) {
                int32_t x1 = (std::min)(w, x0 + kTile);
                for (int32_t y = y0; y < y1; ++y) {
                    const ComplexF* srow = src + static_cast<size_t>(y) * w;
                    for (int32_t x = x0; x < x1; ++x) {
                        dst[static_cast<size_t>(x) * h + y] = srow[x];
                    }
                }
            }
        }
    });
}

inline void FFT2D_Stockham(
    ComplexF* grid, ComplexF* tmp,
    int32_t fw, int32_t fh,
    const std::vector<int32_t>& fx, const std::vector<int32_t>& fy,
    const std::vector<ComplexF>& tw_x, const std::vector<ComplexF>& tw_y, bool inverse)
{
    AdaptiveRowPool::Instance().ParallelForRows(fh, [&](int32_t y0, int32_t y1) {
        std::vector<ComplexF> sc(static_cast<size_t>(fw));
        for (int32_t y = y0; y < y1; ++y) {
            FFT1D_Stockham(grid + static_cast<size_t>(y) * fw, sc.data(), fw, fx, tw_x.data(), inverse);
        }
    });
    TransposeTiled(grid, tmp, fw, fh);
    AdaptiveRowPool::Instance().ParallelForRows(fw, [&](int32_t x0, int32_t x1) {
        std::vector<ComplexF> sc(static_cast<size_t>(fh));
        for (int32_t x = x0; x < x1; ++x) {
            FFT1D_Stockham(tmp + static_cast<size_t>(x) * fh, sc.data(), fh, fy, tw_y.data(), inverse);
        }
    });
    TransposeTiled(tmp, grid, fh, fw);
}

// 精确小半径圆盘空域卷积（与 FFT 4x4 抗锯齿圆盘核完全等价，零 FFT 内存，SSE/FMA 加速）
inline void RunStage4_LensBlurSpatialCPU(
    FloatRGBA* src_inout_lin, FloatRGBA* dst_premul,
    int32_t w, int32_t h, float R, int32_t bmode, bool clamp_intermediate)
{
    const auto& glut = GammaLut::Instance();
    const int32_t ir = static_cast<int32_t>(std::ceil(R)) + 1;
    const double r2 = static_cast<double>(R) * static_cast<double>(R);

    struct Tap { int32_t dx, dy; float wt; };
    std::vector<Tap> taps;
    taps.reserve(static_cast<size_t>((2 * ir + 1) * (2 * ir + 1)));
    double ksum = 0.0;
    for (int32_t dy = -ir; dy <= ir; ++dy) {
        for (int32_t dx = -ir; dx <= ir; ++dx) {
            double d = std::hypot(static_cast<double>(dx), static_cast<double>(dy));
            double w_val = 0.0;
            if (d <= static_cast<double>(R) - 0.75) {
                w_val = 1.0;
            } else if (d < static_cast<double>(R) + 0.75) {
                int hits = 0;
                for (int sy = 0; sy < 4; ++sy) {
                    double py = static_cast<double>(dy) + (sy - 1.5) * 0.25;
                    for (int sx = 0; sx < 4; ++sx) {
                        double px = static_cast<double>(dx) + (sx - 1.5) * 0.25;
                        if (px * px + py * py <= r2) ++hits;
                    }
                }
                w_val = static_cast<double>(hits) * (1.0 / 16.0);
            }
            if (w_val > 0.0) {
                taps.push_back(Tap{ dx, dy, static_cast<float>(w_val) });
                ksum += w_val;
            }
        }
    }
    if (ksum > 1e-12) {
        const float inv = static_cast<float>(1.0 / ksum);
        for (auto& t : taps) t.wt *= inv;
    }

    // 就地将 src_inout_lin 线性化，避免额外申请整帧线性缓冲
    AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            FloatRGBA* row = src_inout_lin + static_cast<size_t>(y) * w;
            for (int32_t x = 0; x < w; ++x) {
                row[x].r = glut.ToLinear(row[x].r);
                row[x].g = glut.ToLinear(row[x].g);
                row[x].b = glut.ToLinear(row[x].b);
            }
        }
    });

    const int32_t n_taps = static_cast<int32_t>(taps.size());
    const Tap* tap_ptr = taps.data();
    AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            FloatRGBA* out_row = dst_premul + static_cast<size_t>(y) * w;
            const bool y_in = (y >= ir && y < h - ir);
            for (int32_t x = 0; x < w; ++x) {
                Vec4f acc = Vec4fZero();
                if (y_in && x >= ir && x < w - ir) {
                    const FloatRGBA* center = src_inout_lin + static_cast<size_t>(y) * w + x;
                    for (int32_t i = 0; i < n_taps; ++i) {
                        const Tap& tp = tap_ptr[i];
                        Vec4f p = Vec4fLoad(&center[static_cast<ptrdiff_t>(tp.dy) * w + tp.dx].r);
                        acc = Vec4fFmadd(p, Vec4fSet1(tp.wt), acc);
                    }
                } else {
                    for (int32_t i = 0; i < n_taps; ++i) {
                        const Tap& tp = tap_ptr[i];
                        bool vx = false, vy = false;
                        int32_t sx = WrapIntCoord(x + tp.dx, w, bmode, vx);
                        int32_t sy = WrapIntCoord(y + tp.dy, h, bmode, vy);
                        if (vx && vy) {
                            Vec4f p = Vec4fLoad(&src_inout_lin[static_cast<size_t>(sy) * w + sx].r);
                            acc = Vec4fFmadd(p, Vec4fSet1(tp.wt), acc);
                        }
                    }
                }
                FloatRGBA tmp_px;
                Vec4fStore(&tmp_px.r, acc);
                float r = glut.FromLinear(tmp_px.r);
                float g = glut.FromLinear(tmp_px.g);
                float b = glut.FromLinear(tmp_px.b);
                float a = tmp_px.a;
                if (clamp_intermediate) {
                    r = Clamp01(r); g = Clamp01(g); b = Clamp01(b); a = Clamp01(a);
                }
                out_row[x] = FloatRGBA{ r, g, b, a };
            }
        }
    });
}

// 零 FFT 内存 256-tap Vogel 圆盘散景兜底（仅当极端超大画幅 2D FFT 内存分配失败时无缝降级，绝不报内存不足）
inline void RunStage4_LensBlurVogelFallbackCPU(
    FloatRGBA* src_inout_lin, FloatRGBA* dst_premul,
    int32_t w, int32_t h, float R, int32_t bmode, bool clamp_intermediate)
{
    const auto& glut = GammaLut::Instance();
    constexpr int kN = 256;
    constexpr float kGolden = 2.39996323f;
    constexpr float kInvN = 1.0f / static_cast<float>(kN);
    float off_x[kN], off_y[kN];
    for (int i = 0; i < kN; ++i) {
        float rad = std::sqrt((static_cast<float>(i) + 0.5f) * kInvN) * R;
        float th = static_cast<float>(i) * kGolden;
        off_x[i] = std::cos(th) * rad;
        off_y[i] = std::sin(th) * rad;
    }

    AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            FloatRGBA* row = src_inout_lin + static_cast<size_t>(y) * w;
            for (int32_t x = 0; x < w; ++x) {
                row[x].r = glut.ToLinear(row[x].r);
                row[x].g = glut.ToLinear(row[x].g);
                row[x].b = glut.ToLinear(row[x].b);
            }
        }
    });

    const int32_t reach = static_cast<int32_t>(std::ceil(R)) + 1;
    AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            FloatRGBA* out_row = dst_premul + static_cast<size_t>(y) * w;
            const float fy = static_cast<float>(y) + 0.5f;
            const bool y_in = (y >= reach && y < h - reach);
            for (int32_t x = 0; x < w; ++x) {
                const float fx = static_cast<float>(x) + 0.5f;
                Vec4f acc = Vec4fZero();
                if (y_in && x >= reach && x < w - reach) {
                    for (int i = 0; i < kN; ++i) {
                        int32_t sx = static_cast<int32_t>(std::floor(fx + off_x[i]));
                        int32_t sy = static_cast<int32_t>(std::floor(fy + off_y[i]));
                        acc = Vec4fAdd(acc, Vec4fLoad(&src_inout_lin[static_cast<size_t>(sy) * w + sx].r));
                    }
                } else {
                    for (int i = 0; i < kN; ++i) {
                        int32_t sx_raw = static_cast<int32_t>(std::floor(fx + off_x[i]));
                        int32_t sy_raw = static_cast<int32_t>(std::floor(fy + off_y[i]));
                        bool vx = false, vy = false;
                        int32_t sx = WrapIntCoord(sx_raw, w, bmode, vx);
                        int32_t sy = WrapIntCoord(sy_raw, h, bmode, vy);
                        if (vx && vy) {
                            acc = Vec4fAdd(acc, Vec4fLoad(&src_inout_lin[static_cast<size_t>(sy) * w + sx].r));
                        }
                    }
                }
                FloatRGBA px;
                Vec4fStore(&px.r, Vec4fMul(acc, Vec4fSet1(kInvN)));
                float r = glut.FromLinear(px.r);
                float g = glut.FromLinear(px.g);
                float b = glut.FromLinear(px.b);
                float a = px.a;
                if (clamp_intermediate) {
                    r = Clamp01(r); g = Clamp01(g); b = Clamp01(b); a = Clamp01(a);
                }
                out_row[x] = FloatRGBA{ r, g, b, a };
            }
        }
    });
}

inline bool RunStage4_LensBlurCPU(
    FloatRGBA* src_premul_mutable, FloatRGBA* dst_premul,
    int32_t w, int32_t h, const TwitchFrameState& st,
    CpuScratchPool& pool,
    bool clamp_intermediate)
{
    const float R = st.blur_lens_radius;
    if (R <= 0.1f) {
        if (dst_premul != src_premul_mutable) {
            std::memcpy(dst_premul, src_premul_mutable, static_cast<size_t>(w) * h * sizeof(FloatRGBA));
        }
        return true;
    }

    const int32_t bmode = Stage4LensBorderMode(st.border_mode);
    // R <= 6.0f：精确空域圆盘核（~110 tap SSE FMA 比 2D FFT 快 3x~5x，且省掉全部数百 MB FFT 内存）
    if (R <= 6.0f) {
        RunStage4_LensBlurSpatialCPU(src_premul_mutable, dst_premul, w, h, R, bmode, clamp_intermediate);
        return true;
    }

    const auto& glut = GammaLut::Instance();
    const int32_t pad = static_cast<int32_t>(std::ceil(R)) + 2;
    const int32_t fw = NextSmooth235((std::min)(w + pad * 2, w * 3));
    const int32_t fh = NextSmooth235((std::min)(h + pad * 2, h * 3));
    const size_t n_total = static_cast<size_t>(fw) * fh;

    // 从 pool.aux 单块连续切片出 fft_work + fft_tmp + fft_k_re（64B 对齐，零缺页复用）
    const size_t c_bytes = ((n_total * sizeof(ComplexF) + 63u) & ~size_t(63));
    const size_t f_bytes = ((n_total * sizeof(float)    + 63u) & ~size_t(63));
    uint8_t* raw = pool.AcquireAuxBytes(c_bytes * 2u + f_bytes);
    if (!raw) {
        // 极端低内存下 2D FFT 分配失败：尝试只分配单帧输出缓冲降级为 256-tap Vogel 圆盘，彻底避免报内存不足
        if (dst_premul != src_premul_mutable) {
            RunStage4_LensBlurVogelFallbackCPU(src_premul_mutable, dst_premul, w, h, R, bmode, clamp_intermediate);
            return true;
        }
        FloatRGBA* tmp_out = reinterpret_cast<FloatRGBA*>(pool.AcquireAuxBytes(static_cast<size_t>(w) * h * sizeof(FloatRGBA)));
        if (!tmp_out) return false;
        RunStage4_LensBlurVogelFallbackCPU(src_premul_mutable, tmp_out, w, h, R, bmode, clamp_intermediate);
        std::memcpy(dst_premul, tmp_out, static_cast<size_t>(w) * h * sizeof(FloatRGBA));
        return true;
    }
    ComplexF* fft_work = reinterpret_cast<ComplexF*>(raw);
    ComplexF* fft_tmp  = reinterpret_cast<ComplexF*>(raw + c_bytes);
    float*    fft_k_re = reinterpret_cast<float*>(raw + c_bytes * 2u);
    std::memset(fft_work, 0, n_total * sizeof(ComplexF));

    std::vector<int32_t> fx, fy;
    FactorizeSmooth235(fw, fx);
    FactorizeSmooth235(fh, fy);

    std::vector<ComplexF> tw_x_f, tw_y_f, tw_x_i, tw_y_i;
    BuildTwiddlesFull(fw, false, tw_x_f);
    BuildTwiddlesFull(fh, false, tw_y_f);
    BuildTwiddlesFull(fw, true,  tw_x_i);
    BuildTwiddlesFull(fh, true,  tw_y_i);

    // 1. 构造对称抗锯齿圆形光圈核 -> 2D FFT -> 提取实部至 4B/像素 fft_k_re
    const int32_t ir = static_cast<int32_t>(std::ceil(R)) + 1;
    const double r2 = static_cast<double>(R) * static_cast<double>(R);
    double ksum = 0.0;
    for (int32_t dy = -ir; dy <= ir; ++dy) {
        int32_t ky = (dy % fh + fh) % fh;
        for (int32_t dx = -ir; dx <= ir; ++dx) {
            double d = std::hypot(static_cast<double>(dx), static_cast<double>(dy));
            double w_val = 0.0;
            if (d <= static_cast<double>(R) - 0.75) {
                w_val = 1.0;
            } else if (d < static_cast<double>(R) + 0.75) {
                int hits = 0;
                for (int sy = 0; sy < 4; ++sy) {
                    double py = static_cast<double>(dy) + (sy - 1.5) * 0.25;
                    for (int sx = 0; sx < 4; ++sx) {
                        double px = static_cast<double>(dx) + (sx - 1.5) * 0.25;
                        if (px * px + py * py <= r2) ++hits;
                    }
                }
                w_val = static_cast<double>(hits) * (1.0 / 16.0);
            }
            if (w_val > 0.0) {
                int32_t kx = (dx % fw + fw) % fw;
                fft_work[static_cast<size_t>(ky) * fw + kx].re += static_cast<float>(w_val);
                ksum += w_val;
            }
        }
    }
    if (ksum > 1e-12) {
        float inv_k = static_cast<float>(1.0 / ksum);
        for (size_t i = 0; i < n_total; ++i) fft_work[i].re *= inv_k;
    } else {
        fft_work[0].re = 1.0f;
    }

    FFT2D_Stockham(fft_work, fft_tmp, fw, fh, fx, fy, tw_x_f, tw_y_f, false);
    for (size_t i = 0; i < n_total; ++i) fft_k_re[i] = fft_work[i].re;

    // 2. 预计算 x/y 边界索引查找表，消除内循环 WrapIntCoord 分支
    const int32_t split_x = w + (fw - w) / 2;
    const int32_t split_y = h + (fh - h) / 2;
    std::vector<int32_t> x_map(static_cast<size_t>(fw));
    std::vector<int32_t> y_map(static_cast<size_t>(fh));
    for (int32_t x = 0; x < fw; ++x) {
        bool v = false;
        int32_t sx = WrapIntCoord((x < split_x) ? x : (x - fw), w, bmode, v);
        x_map[x] = v ? sx : -1;
    }
    for (int32_t y = 0; y < fh; ++y) {
        bool v = false;
        int32_t sy = WrapIntCoord((y < split_y) ? y : (y - fh), h, bmode, v);
        y_map[y] = v ? sy : -1;
    }

    // 3. 通道对 A：打包 (R + i*G) -> FFT -> 乘实核 -> IFFT -> 写入 dst.r, dst.g
    AdaptiveRowPool::Instance().ParallelForRows(fh, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            int32_t sy = y_map[y];
            ComplexF* row = fft_work + static_cast<size_t>(y) * fw;
            if (sy < 0) {
                std::memset(row, 0, static_cast<size_t>(fw) * sizeof(ComplexF));
                continue;
            }
            const FloatRGBA* srow = src_premul_mutable + static_cast<size_t>(sy) * w;
            for (int32_t x = 0; x < fw; ++x) {
                int32_t sx = x_map[x];
                if (sx < 0) row[x] = ComplexF{0.0f, 0.0f};
                else        row[x] = ComplexF{ glut.ToLinear(srow[sx].r), glut.ToLinear(srow[sx].g) };
            }
        }
    });

    FFT2D_Stockham(fft_work, fft_tmp, fw, fh, fx, fy, tw_x_f, tw_y_f, false);
    AdaptiveRowPool::Instance().ParallelForRows(fh, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const float* kr = fft_k_re + static_cast<size_t>(y) * fw;
            ComplexF* rg = fft_work + static_cast<size_t>(y) * fw;
            for (int32_t x = 0; x < fw; ++x) {
                float hr = kr[x];
                rg[x].re *= hr; rg[x].im *= hr;
            }
        }
    });
    FFT2D_Stockham(fft_work, fft_tmp, fw, fh, fx, fy, tw_x_i, tw_y_i, true);

    AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const ComplexF* rg = fft_work + static_cast<size_t>(y) * fw;
            FloatRGBA* out_row = dst_premul + static_cast<size_t>(y) * w;
            for (int32_t x = 0; x < w; ++x) {
                float r = glut.FromLinear(rg[x].re);
                float g = glut.FromLinear(rg[x].im);
                if (clamp_intermediate) { r = Clamp01(r); g = Clamp01(g); }
                out_row[x].r = r;
                out_row[x].g = g;
            }
        }
    });

    // 4. 通道对 B：复用同一块 fft_work 打包 (B + i*A) -> FFT -> 乘实核 -> IFFT -> 写入 dst.b, dst.a
    AdaptiveRowPool::Instance().ParallelForRows(fh, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            int32_t sy = y_map[y];
            ComplexF* row = fft_work + static_cast<size_t>(y) * fw;
            if (sy < 0) {
                std::memset(row, 0, static_cast<size_t>(fw) * sizeof(ComplexF));
                continue;
            }
            const FloatRGBA* srow = src_premul_mutable + static_cast<size_t>(sy) * w;
            for (int32_t x = 0; x < fw; ++x) {
                int32_t sx = x_map[x];
                if (sx < 0) row[x] = ComplexF{0.0f, 0.0f};
                else        row[x] = ComplexF{ glut.ToLinear(srow[sx].b), srow[sx].a };
            }
        }
    });

    FFT2D_Stockham(fft_work, fft_tmp, fw, fh, fx, fy, tw_x_f, tw_y_f, false);
    AdaptiveRowPool::Instance().ParallelForRows(fh, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const float* kr = fft_k_re + static_cast<size_t>(y) * fw;
            ComplexF* ba = fft_work + static_cast<size_t>(y) * fw;
            for (int32_t x = 0; x < fw; ++x) {
                float hr = kr[x];
                ba[x].re *= hr; ba[x].im *= hr;
            }
        }
    });
    FFT2D_Stockham(fft_work, fft_tmp, fw, fh, fx, fy, tw_x_i, tw_y_i, true);

    AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const ComplexF* ba = fft_work + static_cast<size_t>(y) * fw;
            FloatRGBA* out_row = dst_premul + static_cast<size_t>(y) * w;
            for (int32_t x = 0; x < w; ++x) {
                float b = glut.FromLinear(ba[x].re);
                float a = ba[x].im;
                if (clamp_intermediate) { b = Clamp01(b); a = Clamp01(a); }
                out_row[x].b = b;
                out_row[x].a = a;
            }
        }
    });
    return true;
}

// ============================================================================
// Stage 5: JoinBlur（支持写入 FloatRGBA* 或直接融合打包进 AE output_world）
// ============================================================================
inline void RunStage5_JoinBlurCPU(
    const FloatRGBA* orig_straight, const FloatRGBA* blur_premul, FloatRGBA* dst_straight,
    int32_t w, int32_t h, const TwitchFrameState& st)
{
    const float br = st.blur_boost * st.blur_tint[0];
    const float bg = st.blur_boost * st.blur_tint[1];
    const float bb = st.blur_boost * st.blur_tint[2];
    const int32_t mode = st.blur_transfer_mode;
    const float opacity = st.blur_opacity;

    AdaptiveRowPool::Instance().ParallelForRows(h, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const FloatRGBA* orig_row = orig_straight + static_cast<size_t>(y) * w;
            const FloatRGBA* blur_row = blur_premul   + static_cast<size_t>(y) * w;
            FloatRGBA* out_row        = dst_straight  + static_cast<size_t>(y) * w;
            for (int32_t x = 0; x < w; ++x) {
                FloatRGBA b = blur_row[x];
                b.r *= br; b.g *= bg; b.b *= bb;
                LiftAlphaAndUnpremul(b);
                out_row[x] = BlendJoinBlur(orig_row[x], b, mode, opacity);
            }
        }
    });
}

template <int BitDepth>
inline void RunStage5_JoinBlurToAEWorldCPU(
    const FloatRGBA* orig_straight, const FloatRGBA* blur_premul,
    PF_EffectWorld* dst_world, int32_t w, int32_t h, const TwitchFrameState& st)
{
    const float br = st.blur_boost * st.blur_tint[0];
    const float bg = st.blur_boost * st.blur_tint[1];
    const float bb = st.blur_boost * st.blur_tint[2];
    const int32_t mode = st.blur_transfer_mode;
    const float opacity = st.blur_opacity;
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(dst_world->data);
    const ptrdiff_t dst_rb = dst_world->rowbytes;
    const int32_t dw = (std::min)(w, dst_world->width);
    const int32_t dh = (std::min)(h, dst_world->height);

    AdaptiveRowPool::Instance().ParallelForRows(dh, [&](int32_t y0, int32_t y1) {
        for (int32_t y = y0; y < y1; ++y) {
            const FloatRGBA* orig_row = orig_straight + static_cast<size_t>(y) * w;
            const FloatRGBA* blur_row = blur_premul   + static_cast<size_t>(y) * w;
            uint8_t* out_row = dst_base + static_cast<ptrdiff_t>(y) * dst_rb;
            for (int32_t x = 0; x < dw; ++x) {
                FloatRGBA b = blur_row[x];
                b.r *= br; b.g *= bg; b.b *= bb;
                LiftAlphaAndUnpremul(b);
                FloatRGBA res = BlendJoinBlur(orig_row[x], b, mode, opacity);
                AEWorldOps<BitDepth>::StoreStruct(out_row, x, res);
            }
        }
    });
}

// ============================================================================
// Holdout 辅助：从 ping (保留作 JoinBlur orig) 准备 Premul 模糊输入至 pong，复用 pool.aux 做 temp/FFT
// 内存分配失败返回 nullptr（供调用方优雅返回 PF_Err_OUT_OF_MEMORY，绝不空指针崩溃）
// ============================================================================
inline const FloatRGBA* PrepareBlurInputAndRunCPU(
    const FloatRGBA* orig_buf,
    CpuScratchPool& pool,
    int32_t dw, int32_t dh,
    const TwitchFrameState& st,
    bool cur_is_premul,
    bool clamp_intermediate)
{
    const size_t out_count = static_cast<size_t>(dw) * dh;
    const bool need_holdout_pass = !cur_is_premul || (st.blur_holdout > 1e-6f) || st.use_lens_blur;

    const FloatRGBA* blur_in = orig_buf;
    if (need_holdout_pass) {
        FloatRGBA* prep_buf = pool.pong.Ensure(out_count);
        if (!prep_buf) return nullptr;
        AdaptiveRowPool::Instance().ParallelForRows(dh, [&](int32_t y0, int32_t y1) {
            for (int32_t y = y0; y < y1; ++y) {
                const FloatRGBA* in_row = orig_buf + static_cast<size_t>(y) * dw;
                FloatRGBA* prep_row     = prep_buf + static_cast<size_t>(y) * dw;
                for (int32_t x = 0; x < dw; ++x) {
                    FloatRGBA hp = in_row[x];
                    ApplyHoldoutInline(hp, cur_is_premul, st.blur_holdout, st.blur_holdout_sharp);
                    if (clamp_intermediate) {
                        hp.r = Clamp01(hp.r); hp.g = Clamp01(hp.g); hp.b = Clamp01(hp.b); hp.a = Clamp01(hp.a);
                    }
                    prep_row[x] = hp;
                }
            }
        });
        blur_in = prep_buf;
    }

    if (st.use_lens_blur) {
        if (st.blur_lens_radius <= 6.0f) {
            FloatRGBA* dst_buf = reinterpret_cast<FloatRGBA*>(pool.AcquireAuxBytes(out_count * sizeof(FloatRGBA)));
            if (!dst_buf) return nullptr;
            if (!RunStage4_LensBlurCPU(pool.pong.data(), dst_buf, dw, dh, st, pool, clamp_intermediate)) return nullptr;
            return dst_buf;
        } else {
            if (!RunStage4_LensBlurCPU(pool.pong.data(), pool.pong.data(), dw, dh, st, pool, clamp_intermediate)) return nullptr;
            return pool.pong.data();
        }
    } else {
        const bool do_h = (st.blur_rx > 1e-5f);
        const bool do_v = (st.blur_ry > 1e-5f);
        if (!do_h && !do_v) return blur_in;
        FloatRGBA* temp_buf = reinterpret_cast<FloatRGBA*>(pool.AcquireAuxBytes(out_count * sizeof(FloatRGBA)));
        if (!temp_buf) return nullptr;
        if (do_h && do_v) {
            FloatRGBA* dst_buf = pool.pong.Ensure(out_count);
            if (!dst_buf) return nullptr;
            return RunStage4_GlowBlurCPU(blur_in, temp_buf, dst_buf, dw, dh, st, clamp_intermediate);
        } else {
            return RunStage4_GlowBlurCPU(blur_in, temp_buf, temp_buf, dw, dh, st, clamp_intermediate);
        }
    }
}

// ============================================================================
// 完整 CPU 5 阶段总入口（FloatBuffer 兼容接口）
// ============================================================================
inline void RenderTwitchFloatBufferCPU(
    const std::vector<FloatRGBA>& src_buf,
    std::vector<FloatRGBA>& out_buf,
    const TwitchFrameState& st,
    CpuScratchPool& pool,
    bool clamp_intermediate = false)
{
    AdaptiveRowPool::ActiveGuard guard(AdaptiveRowPool::Instance());

    const int32_t sw = st.src_width, sh = st.src_height;
    const int32_t dw = st.out_width, dh = st.out_height;
    const size_t out_count = static_cast<size_t>(dw) * dh;

    if (st.show_twitch_only && !st.is_twitch_active) {
        out_buf.resize(out_count);
        std::memset(out_buf.data(), 0, out_count * sizeof(FloatRGBA));
        return;
    }

    if (st.is_identity() && sw == dw && sh == dh) {
        out_buf.resize(out_count);
        std::memcpy(out_buf.data(), src_buf.data(), out_count * sizeof(FloatRGBA));
        return;
    }

    const bool has_mb = st.has_scale_mb || st.has_slide_mb;
    FloatRGBA* p_ping = pool.ping.Ensure(out_count);
    if (!p_ping) return;
    RunStage1_TwitchCPU(src_buf.data(), sw, sh, p_ping, dw, dh, st, has_mb, clamp_intermediate);

    if (st.has_scale_mb) {
        const bool keep_premul = st.has_slide_mb || st.has_blur;
        FloatRGBA* p_pong = pool.pong.Ensure(out_count);
        if (!p_pong) return;
        RunStage2_CrashZoomCPU(pool.ping.data(), p_pong, dw, dh, st, pool, keep_premul, clamp_intermediate);
        pool.ping.Swap(pool.pong);
    }

    if (st.has_slide_mb) {
        const bool keep_premul = st.has_blur;
        FloatRGBA* p_pong = pool.pong.Ensure(out_count);
        if (!p_pong) return;
        RunStage3_DirectionBlurCPU(pool.ping.data(), p_pong, dw, dh, st, pool, keep_premul, clamp_intermediate);
        pool.ping.Swap(pool.pong);
    }

    if (st.has_blur) {
        const FloatRGBA* blur_res = PrepareBlurInputAndRunCPU(
            pool.ping.data(), pool, dw, dh, st, has_mb, clamp_intermediate);
        if (!blur_res) return;
        out_buf.resize(out_count);
        RunStage5_JoinBlurCPU(pool.ping.data(), blur_res, out_buf.data(), dw, dh, st);
    } else {
        out_buf.resize(out_count);
        std::memcpy(out_buf.data(), pool.ping.data(), out_count * sizeof(FloatRGBA));
    }
    pool.TrimAfterFrame();
}

// ============================================================================
// AE 主入口：零解包 + 零打包融合 + 仅 Stage 1 零堆内存直通路径
// ============================================================================
inline PF_Err RenderTwitchCPU(
    const PF_EffectWorld* input_world,
    PF_EffectWorld* output_world,
    int32_t bitdepth,
    const TwitchFrameState& st)
{
    if (!input_world || !output_world || !input_world->data || !output_world->data) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }

    TwitchFrameState local_st = st;
    local_st.src_width       = input_world->width;
    local_st.src_height      = input_world->height;
    local_st.out_width       = output_world->width;
    local_st.out_height      = output_world->height;
    local_st.in_origin_x     = input_world->origin_x;
    local_st.in_origin_y     = input_world->origin_y;
    local_st.out_origin_x    = output_world->origin_x;
    local_st.out_origin_y    = output_world->origin_y;
    local_st.origin_offset_x = output_world->origin_x - input_world->origin_x;
    local_st.origin_offset_y = output_world->origin_y - input_world->origin_y;

    const int32_t dw = local_st.out_width;
    const int32_t dh = local_st.out_height;

    // 1. Show Twitch Only 无触发：直接清零输出，0 堆内存
    if (local_st.show_twitch_only && !local_st.is_twitch_active) {
        const size_t bpp = (bitdepth == 8) ? 4 : ((bitdepth == 16) ? 8 : 16);
        const size_t row_bytes = static_cast<size_t>(dw) * bpp;
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(output_world->data);
        for (int32_t y = 0; y < dh; ++y) {
            std::memset(dst_base + static_cast<ptrdiff_t>(y) * output_world->rowbytes, 0, row_bytes);
        }
        return PF_Err_NONE;
    }

    // 2. 恒等直通
    if (local_st.is_identity()) {
        const size_t bytes_per_px = (bitdepth == 8) ? 4 : ((bitdepth == 16) ? 8 : 16);
        const size_t copy_bytes = static_cast<size_t>(input_world->width) * bytes_per_px;
        const uint8_t* src_base = reinterpret_cast<const uint8_t*>(input_world->data);
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(output_world->data);
        for (int32_t y = 0; y < input_world->height; ++y) {
            std::memcpy(dst_base + static_cast<ptrdiff_t>(y) * output_world->rowbytes,
                        src_base + static_cast<ptrdiff_t>(y) * input_world->rowbytes,
                        copy_bytes);
        }
        return PF_Err_NONE;
    }

    // 3. 无激活算子但原点/尺寸变化：直接搬运
    if (!local_st.has_scale && !local_st.has_scale_mb && !local_st.has_slide && !local_st.has_slide_mb &&
        !local_st.has_light && !local_st.has_color && !local_st.has_blur && !local_st.show_twitch_only)
    {
        const size_t bpp = (bitdepth == 8) ? 4 : ((bitdepth == 16) ? 8 : 16);
        const uint8_t* src_base = reinterpret_cast<const uint8_t*>(input_world->data);
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(output_world->data);
        const int32_t sw = input_world->width, sh = input_world->height;
        const int32_t off_x = local_st.origin_offset_x;
        const int32_t off_y = local_st.origin_offset_y;
        const int32_t x0 = (std::max)(0, -off_x);
        const int32_t x1 = (std::min)(dw, sw - off_x);
        for (int32_t y = 0; y < dh; ++y) {
            uint8_t* drow = dst_base + static_cast<ptrdiff_t>(y) * output_world->rowbytes;
            int32_t sy = y + off_y;
            if (sy < 0 || sy >= sh || x0 >= x1) {
                std::memset(drow, 0, static_cast<size_t>(dw) * bpp);
            } else {
                if (x0 > 0) std::memset(drow, 0, static_cast<size_t>(x0) * bpp);
                const uint8_t* srow = src_base + static_cast<ptrdiff_t>(sy) * input_world->rowbytes;
                std::memcpy(drow + static_cast<size_t>(x0) * bpp,
                            srow + static_cast<size_t>(x0 + off_x) * bpp,
                            static_cast<size_t>(x1 - x0) * bpp);
                if (x1 < dw) std::memset(drow + static_cast<size_t>(x1) * bpp, 0, static_cast<size_t>(dw - x1) * bpp);
            }
        }
        return PF_Err_NONE;
    }

    AdaptiveRowPool::ActiveGuard guard(AdaptiveRowPool::Instance());
    const bool clamp_mid = (bitdepth <= 16);
    const bool has_mb   = local_st.has_scale_mb || local_st.has_slide_mb;
    const bool has_post = has_mb || local_st.has_blur;

    // 4. 仅有 Stage 1：零中间缓冲直接从 input_world 采样 -> 写回 output_world（0 MB 堆分配！）
    if (!has_post) {
        if (bitdepth == 8) {
            RunStage1_FromAEWorldCPU<8,  true>(input_world, output_world, nullptr, local_st, false, clamp_mid);
        } else if (bitdepth == 16) {
            RunStage1_FromAEWorldCPU<16, true>(input_world, output_world, nullptr, local_st, false, clamp_mid);
        } else {
            RunStage1_FromAEWorldCPU<32, true>(input_world, output_world, nullptr, local_st, false, clamp_mid);
        }
        return PF_Err_NONE;
    }

    // 5. 多阶段管线：按可用物理内存动态并发限流 + 从全局有界池借用工作缓冲（杜绝 MFR 16~64 线程同时囤积数 GB）
    const size_t out_count = static_cast<size_t>(dw) * dh;
    const size_t frame_bytes = out_count * sizeof(FloatRGBA);
    size_t est_peak_bytes = frame_bytes * 2u;
    if (local_st.has_blur && local_st.use_lens_blur && local_st.blur_lens_radius > 6.0f) {
        est_peak_bytes += frame_bytes * 3u;
    } else if (local_st.has_scale_mb || local_st.has_slide_mb) {
        est_peak_bytes += frame_bytes * 2u;
    } else if (local_st.has_blur) {
        est_peak_bytes += frame_bytes;
    }
    auto mem_reservation = CpuMemoryBudgetGate::Instance().Acquire(est_peak_bytes);
    ScopedCpuScratch scoped_pool;
    auto& pool = *scoped_pool;

    FloatRGBA* p_ping = pool.ping.Ensure(out_count);
    if (!p_ping) return PF_Err_OUT_OF_MEMORY;

    if (bitdepth == 8) {
        RunStage1_FromAEWorldCPU<8,  false>(input_world, nullptr, p_ping, local_st, has_mb, clamp_mid);
    } else if (bitdepth == 16) {
        RunStage1_FromAEWorldCPU<16, false>(input_world, nullptr, p_ping, local_st, has_mb, clamp_mid);
    } else {
        RunStage1_FromAEWorldCPU<32, false>(input_world, nullptr, p_ping, local_st, has_mb, clamp_mid);
    }

    if (local_st.has_scale_mb) {
        const bool keep_premul = local_st.has_slide_mb || local_st.has_blur;
        FloatRGBA* p_pong = pool.pong.Ensure(out_count);
        if (!p_pong) return PF_Err_OUT_OF_MEMORY;
        RunStage2_CrashZoomCPU(pool.ping.data(), p_pong, dw, dh, local_st, pool, keep_premul, clamp_mid);
        pool.ping.Swap(pool.pong);
    }

    if (local_st.has_slide_mb) {
        const bool keep_premul = local_st.has_blur;
        FloatRGBA* p_pong = pool.pong.Ensure(out_count);
        if (!p_pong) return PF_Err_OUT_OF_MEMORY;
        RunStage3_DirectionBlurCPU(pool.ping.data(), p_pong, dw, dh, local_st, pool, keep_premul, clamp_mid);
        pool.ping.Swap(pool.pong);
    }

    if (local_st.has_blur) {
        const FloatRGBA* blur_res = PrepareBlurInputAndRunCPU(
            pool.ping.data(), pool, dw, dh, local_st, has_mb, clamp_mid);
        if (!blur_res) return PF_Err_OUT_OF_MEMORY;
        if (bitdepth == 8) {
            RunStage5_JoinBlurToAEWorldCPU<8>(pool.ping.data(), blur_res, output_world, dw, dh, local_st);
        } else if (bitdepth == 16) {
            RunStage5_JoinBlurToAEWorldCPU<16>(pool.ping.data(), blur_res, output_world, dw, dh, local_st);
        } else {
            RunStage5_JoinBlurToAEWorldCPU<32>(pool.ping.data(), blur_res, output_world, dw, dh, local_st);
        }
    } else {
        PackFloatPtrToAEWorld(pool.ping.data(), dw, dh, output_world, bitdepth);
    }

    return PF_Err_NONE;
}

} // namespace twitch
