// 双原生 GPU 渲染实现（显存与速度双优化版）：
// - CUDA 后端：动态加载 nvcuda.dll，通过 Driver API JIT 编译内嵌 PTX 7.0；CUfunction 零锁并发提交。
// - OpenCL 后端：动态加载 OpenCL.dll，编译内嵌 OpenCL C 1.2，池化 cl_kernel（带上限防膨胀）。
// - 显存极致复用：充分利用 output_world 作为中间乒乓缓冲，彻底消除 bufC：
//     * 仅 Stage 1：0 块临时显存
//     * Stage 1 + Stage 2/3（含双开）无 Blur：仅 1 块临时显存（原 2 块，-50% VRAM）
//     * 含 Blur 且 BLUR_MODE_NONE：仅 1 块临时显存（原 3 块，-67% VRAM）
//     * 含 Blur 且 6 算子全开：最多 2 块临时显存（原 3 块，-33% VRAM）
// - Pass 融合与省略：LensBlur 融合 Holdout + BT.709 线性化为单 Pass；无 Holdout 的 Premul GlowBlur 直接跳过 Holdout Pass

#define NOMINMAX
#include <windows.h>
#include "twitch_gpu.h"
#include "twitch_gpu_kernels.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace twitch_gpu {

static void LogGpuMsg(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    OutputDebugStringA(buf);
}

// ============================================================================
// 一、最小化动态加载 CUDA Driver API (nvcuda.dll)
// ============================================================================
typedef int32_t  CUresult;
typedef uint64_t CUdeviceptr;
typedef void*    CUcontext;
typedef void*    CUmodule;
typedef void*    CUfunction;
typedef void*    CUstream;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr int32_t CU_JIT_INFO_LOG_BUFFER             = 3;
constexpr int32_t CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES  = 4;
constexpr int32_t CU_JIT_ERROR_LOG_BUFFER            = 5;
constexpr int32_t CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6;
constexpr int32_t CU_JIT_OPTIMIZATION_LEVEL          = 7;

struct CudaDriverApi {
    HMODULE dll = nullptr;
    CUresult (__stdcall *cuCtxPushCurrent)(CUcontext ctx) = nullptr;
    CUresult (__stdcall *cuCtxPopCurrent)(CUcontext* pctx) = nullptr;
    CUresult (__stdcall *cuModuleLoadDataEx)(CUmodule* mod, const void* image, uint32_t numOpts, int32_t* opts, void** optVals) = nullptr;
    CUresult (__stdcall *cuModuleUnload)(CUmodule mod) = nullptr;
    CUresult (__stdcall *cuModuleGetFunction)(CUfunction* fn, CUmodule mod, const char* name) = nullptr;
    CUresult (__stdcall *cuLaunchKernel)(
        CUfunction f,
        uint32_t gridX, uint32_t gridY, uint32_t gridZ,
        uint32_t blockX, uint32_t blockY, uint32_t blockZ,
        uint32_t sharedMemBytes, CUstream hStream,
        void** kernelParams, void** extra) = nullptr;
    CUresult (__stdcall *cuMemGetInfo)(size_t* freeBytes, size_t* totalBytes) = nullptr;
    CUresult (__stdcall *cuStreamSynchronize)(CUstream hStream) = nullptr;

    bool loaded = false;

    static CudaDriverApi& Instance() {
        static CudaDriverApi api;
        return api;
    }

    bool EnsureLoaded() {
        static std::once_flag flag;
        std::call_once(flag, [this]() {
            dll = LoadLibraryA("nvcuda.dll");
            if (!dll) return;
            auto get_sym = [&](const char* a, const char* b) -> FARPROC {
                FARPROC p = GetProcAddress(dll, a);
                return p ? p : (b ? GetProcAddress(dll, b) : nullptr);
            };
            cuCtxPushCurrent    = reinterpret_cast<decltype(cuCtxPushCurrent)>(get_sym("cuCtxPushCurrent_v2", "cuCtxPushCurrent"));
            cuCtxPopCurrent     = reinterpret_cast<decltype(cuCtxPopCurrent)>(get_sym("cuCtxPopCurrent_v2", "cuCtxPopCurrent"));
            cuModuleLoadDataEx  = reinterpret_cast<decltype(cuModuleLoadDataEx)>(get_sym("cuModuleLoadDataEx", nullptr));
            cuModuleUnload      = reinterpret_cast<decltype(cuModuleUnload)>(get_sym("cuModuleUnload", nullptr));
            cuModuleGetFunction = reinterpret_cast<decltype(cuModuleGetFunction)>(get_sym("cuModuleGetFunction", nullptr));
            cuLaunchKernel      = reinterpret_cast<decltype(cuLaunchKernel)>(get_sym("cuLaunchKernel", nullptr));
            cuMemGetInfo        = reinterpret_cast<decltype(cuMemGetInfo)>(get_sym("cuMemGetInfo_v2", "cuMemGetInfo"));
            cuStreamSynchronize = reinterpret_cast<decltype(cuStreamSynchronize)>(get_sym("cuStreamSynchronize", nullptr));
            loaded = cuCtxPushCurrent && cuCtxPopCurrent && cuModuleLoadDataEx &&
                     cuModuleUnload && cuModuleGetFunction && cuLaunchKernel;
        });
        return loaded;
    }
};

struct CudaCtxGuard {
    bool pushed = false;
    explicit CudaCtxGuard(CUcontext ctx) {
        auto& api = CudaDriverApi::Instance();
        if (ctx && api.loaded) {
            pushed = (api.cuCtxPushCurrent(ctx) == CUDA_SUCCESS);
        }
    }
    ~CudaCtxGuard() {
        if (pushed) {
            CUcontext old = nullptr;
            CudaDriverApi::Instance().cuCtxPopCurrent(&old);
        }
    }
};

// ============================================================================
// 二、最小化动态加载 OpenCL API (OpenCL.dll)
// ============================================================================
typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef void*    cl_context;
typedef void*    cl_device_id;
typedef void*    cl_command_queue;
typedef void*    cl_mem;
typedef void*    cl_program;
typedef void*    cl_kernel;
typedef void*    cl_event;

constexpr cl_int CL_SUCCESS = 0;
constexpr cl_uint CL_PROGRAM_BUILD_LOG = 0x1183;

struct OpenCLApi {
    HMODULE dll = nullptr;
    cl_program (__stdcall *clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int     (__stdcall *clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = nullptr;
    cl_int     (__stdcall *clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_int     (__stdcall *clReleaseProgram)(cl_program) = nullptr;
    cl_kernel  (__stdcall *clCreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int     (__stdcall *clReleaseKernel)(cl_kernel) = nullptr;
    cl_int     (__stdcall *clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int     (__stdcall *clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int     (__stdcall *clFinish)(cl_command_queue) = nullptr;

    bool loaded = false;

    static OpenCLApi& Instance() {
        static OpenCLApi api;
        return api;
    }

    bool EnsureLoaded() {
        static std::once_flag flag;
        std::call_once(flag, [this]() {
            dll = LoadLibraryA("OpenCL.dll");
            if (!dll) return;
            clCreateProgramWithSource = reinterpret_cast<decltype(clCreateProgramWithSource)>(GetProcAddress(dll, "clCreateProgramWithSource"));
            clBuildProgram            = reinterpret_cast<decltype(clBuildProgram)>(GetProcAddress(dll, "clBuildProgram"));
            clGetProgramBuildInfo     = reinterpret_cast<decltype(clGetProgramBuildInfo)>(GetProcAddress(dll, "clGetProgramBuildInfo"));
            clReleaseProgram          = reinterpret_cast<decltype(clReleaseProgram)>(GetProcAddress(dll, "clReleaseProgram"));
            clCreateKernel            = reinterpret_cast<decltype(clCreateKernel)>(GetProcAddress(dll, "clCreateKernel"));
            clReleaseKernel           = reinterpret_cast<decltype(clReleaseKernel)>(GetProcAddress(dll, "clReleaseKernel"));
            clSetKernelArg            = reinterpret_cast<decltype(clSetKernelArg)>(GetProcAddress(dll, "clSetKernelArg"));
            clEnqueueNDRangeKernel    = reinterpret_cast<decltype(clEnqueueNDRangeKernel)>(GetProcAddress(dll, "clEnqueueNDRangeKernel"));
            clFinish                  = reinterpret_cast<decltype(clFinish)>(GetProcAddress(dll, "clFinish"));
            loaded = clCreateProgramWithSource && clBuildProgram && clGetProgramBuildInfo &&
                     clReleaseProgram && clCreateKernel && clReleaseKernel &&
                     clSetKernelArg && clEnqueueNDRangeKernel;
        });
        return loaded;
    }
};

// ============================================================================
// 三、核函数索引与每设备缓存上下文（挂在 gpu_data 上）
// ============================================================================
enum KernelSlot : int {
    K_CLEAR_ZERO = 0,
    K_COPY_BGRA,
    K_STAGE1_TWITCH,
    K_STAGE2_CRASH_ZOOM,
    K_STAGE3_DIR_BLUR,
    K_STAGE4_HOLDOUT_PREP,
    K_STAGE4_TENT_BLUR_H,
    K_STAGE4_TENT_BLUR_V_SMEM,
    K_STAGE4_TENT_BLUR_V_GLOBAL,
    K_STAGE4_LENS_BLUR_DISC,
    K_STAGE4_LENS_BLUR_VOGEL,
    K_STAGE5_JOIN_BLUR,
    K_COUNT
};

static const char* kKernelNames[K_COUNT] = {
    "k_clear_zero",
    "k_copy_bgra",
    "k_stage1_twitch",
    "k_stage2_crash_zoom",
    "k_stage3_dir_blur",
    "k_stage4_holdout_prep",
    "k_stage4_tent_blur_h",
    "k_stage4_tent_blur_v_smem",
    "k_stage4_tent_blur_v_global",
    "k_stage4_lens_blur_disc",
    "k_stage4_lens_blur_vogel",
    "k_stage5_join_blur"
};

struct OpenCLKernelSet {
    cl_kernel k[K_COUNT]{};
};

struct GpuDeviceContext {
    static constexpr size_t kMaxCLPoolSize = 24;

    PF_GPU_Framework framework = PF_GPU_Framework_NONE;
    A_u_long device_index = 0;
    size_t total_vram_bytes = 0;

    // 轻量化显存预算并发闸门：1080p/4K 多流全速并发，仅在多核并发瞬时临时显存超过预算（如 8~16 线程 4K/8K）时平滑限流
    std::mutex              vram_gate_mtx;
    std::condition_variable vram_gate_cv;
    size_t                  in_flight_temp_bytes = 0;
    int32_t                 in_flight_heavy_frames = 0;

    // 真实 OOM 冷却计时器（仅在 CreateGPUWorld 排空重试后仍失败时激活，绝不在 PreRender 误杀正常帧）
    std::atomic<uint64_t> last_oom_tick_ms{0};

    CUcontext  cu_ctx = nullptr;
    CUmodule   cu_mod = nullptr;
    CUfunction cu_fn[K_COUNT]{};

    cl_context   cl_ctx = nullptr;
    cl_device_id cl_dev = nullptr;
    cl_program   cl_prog = nullptr;
    std::mutex   cl_pool_mtx;
    std::vector<OpenCLKernelSet> cl_pool;

    void NoteOOM() {
        last_oom_tick_ms.store(GetTickCount64(), std::memory_order_relaxed);
    }

    bool IsInOOMCooldown() const {
        uint64_t t = last_oom_tick_ms.load(std::memory_order_relaxed);
        if (t == 0) return false;
        uint64_t now = GetTickCount64();
        return (now >= t && (now - t) < 1500u);
    }

    size_t TempVramBudgetBytes() const {
        // 按显卡物理总显存的 25% 设定插件同时在途临时显存预算，范围 [512 MB, 2048 MB]
        size_t b = (total_vram_bytes > 0) ? (total_vram_bytes / 4u) : (1024ull << 20);
        if (b < (512ull << 20))  b = (512ull << 20);
        if (b > (2048ull << 20)) b = (2048ull << 20);
        return b;
    }

    struct VramReservation {
        GpuDeviceContext* ctx = nullptr;
        size_t bytes = 0;
        VramReservation() = default;
        VramReservation(GpuDeviceContext* c, size_t b) : ctx(c), bytes(b) {}
        ~VramReservation() {
            if (ctx && bytes > 0) {
                {
                    std::lock_guard<std::mutex> lk(ctx->vram_gate_mtx);
                    if (ctx->in_flight_heavy_frames > 0) --ctx->in_flight_heavy_frames;
                    ctx->in_flight_temp_bytes = (ctx->in_flight_temp_bytes > bytes)
                        ? (ctx->in_flight_temp_bytes - bytes) : 0;
                }
                ctx->vram_gate_cv.notify_all();
            }
        }
        VramReservation(const VramReservation&) = delete;
        VramReservation& operator=(const VramReservation&) = delete;
    };

    VramReservation AcquireTempBudget(size_t est_temp_bytes) {
        if (est_temp_bytes == 0) return VramReservation{};
        const size_t budget = TempVramBudgetBytes();
        constexpr int32_t kMaxConcurrentMultiPass = 4;
        std::unique_lock<std::mutex> lk(vram_gate_mtx);
        vram_gate_cv.wait(lk, [&]() {
            if (in_flight_heavy_frames == 0) return true; // 永远保证至少 1 帧推进，绝不死锁
            return (in_flight_heavy_frames < kMaxConcurrentMultiPass) &&
                   (in_flight_temp_bytes + est_temp_bytes <= budget);
        });
        ++in_flight_heavy_frames;
        in_flight_temp_bytes += est_temp_bytes;
        return VramReservation(this, est_temp_bytes);
    }

    bool AcquireCLSet(OpenCLKernelSet& out) {
        {
            std::lock_guard<std::mutex> lk(cl_pool_mtx);
            if (!cl_pool.empty()) {
                out = cl_pool.back();
                cl_pool.pop_back();
                return true;
            }
        }
        auto& api = OpenCLApi::Instance();
        std::memset(&out, 0, sizeof(out));
        for (int i = 0; i < K_COUNT; ++i) {
            cl_int err = CL_SUCCESS;
            out.k[i] = api.clCreateKernel(cl_prog, kKernelNames[i], &err);
            if (err != CL_SUCCESS || !out.k[i]) {
                for (int j = 0; j < i; ++j) api.clReleaseKernel(out.k[j]);
                return false;
            }
        }
        return true;
    }

    void ReleaseCLSet(const OpenCLKernelSet& set) {
        {
            std::lock_guard<std::mutex> lk(cl_pool_mtx);
            if (cl_pool.size() < kMaxCLPoolSize) {
                cl_pool.push_back(set);
                return;
            }
        }
        auto& api = OpenCLApi::Instance();
        for (int i = 0; i < K_COUNT; ++i) {
            if (set.k[i]) api.clReleaseKernel(set.k[i]);
        }
    }

    ~GpuDeviceContext() {
        if (framework == PF_GPU_Framework_CUDA && cu_mod) {
            auto& api = CudaDriverApi::Instance();
            if (api.loaded) {
                CudaCtxGuard g(cu_ctx);
                api.cuModuleUnload(cu_mod);
            }
            cu_mod = nullptr;
        }
        if (framework == PF_GPU_Framework_OPENCL) {
            auto& api = OpenCLApi::Instance();
            if (api.loaded) {
                std::lock_guard<std::mutex> lk(cl_pool_mtx);
                for (auto& s : cl_pool) {
                    for (int i = 0; i < K_COUNT; ++i) {
                        if (s.k[i]) api.clReleaseKernel(s.k[i]);
                    }
                }
                cl_pool.clear();
                if (cl_prog) api.clReleaseProgram(cl_prog);
            }
            cl_prog = nullptr;
        }
    }
};

struct GpuTempWorld {
    const PF_GPUDeviceSuite1* suite = nullptr;
    PF_ProgPtr effect_ref = nullptr;
    PF_EffectWorld* world = nullptr;
    void* dev_ptr = nullptr;
    int32_t rowbytes = 0;

    bool Allocate(
        const PF_GPUDeviceSuite1* s, PF_ProgPtr ref, A_u_long dev_idx,
        A_long w, A_long h, PF_RationalScale par,
        GpuDeviceContext* ctx = nullptr, void* queue = nullptr)
    {
        if (world) return true;
        suite = s;
        effect_ref = ref;
        PF_Err err = suite->CreateGPUWorld(
            ref, dev_idx, w, h, par, PF_Field_FRAME,
            PF_PixelFormat_GPU_BGRA128, 0, &world);
        if ((err != PF_Err_NONE || !world) && ctx) {
            // 首次申请显存不足：先同步排空当前 GPU 队列待释放块，再重试一次
            if (ctx->framework == PF_GPU_Framework_CUDA && queue) {
                auto& api = CudaDriverApi::Instance();
                if (api.cuStreamSynchronize) api.cuStreamSynchronize(static_cast<CUstream>(queue));
            } else if (ctx->framework == PF_GPU_Framework_OPENCL && queue) {
                auto& api = OpenCLApi::Instance();
                if (api.clFinish) api.clFinish(static_cast<cl_command_queue>(queue));
            }
            err = suite->CreateGPUWorld(
                ref, dev_idx, w, h, par, PF_Field_FRAME,
                PF_PixelFormat_GPU_BGRA128, 0, &world);
            if (err != PF_Err_NONE || !world) {
                ctx->NoteOOM();
                return false;
            }
        }
        if (err != PF_Err_NONE || !world) return false;
        err = suite->GetGPUWorldData(ref, world, &dev_ptr);
        if (err != PF_Err_NONE || !dev_ptr) {
            suite->DisposeGPUWorld(ref, world);
            world = nullptr;
            return false;
        }
        rowbytes = world->rowbytes;
        return true;
    }

    void Dispose() {
        if (suite && world) {
            suite->DisposeGPUWorld(effect_ref, world);
            world = nullptr;
            dev_ptr = nullptr;
        }
    }

    ~GpuTempWorld() {
        Dispose();
    }
};

struct ExclusiveAccessGuard {
    const PF_GPUDeviceSuite1* suite = nullptr;
    PF_ProgPtr ref = nullptr;
    A_u_long dev_idx = 0;
    bool acquired = false;

    ExclusiveAccessGuard(const PF_GPUDeviceSuite1* s, PF_ProgPtr r, A_u_long idx, bool needed)
        : suite(s), ref(r), dev_idx(idx)
    {
        if (needed && suite && suite->AcquireExclusiveDeviceAccess) {
            acquired = (suite->AcquireExclusiveDeviceAccess(ref, dev_idx) == PF_Err_NONE);
        }
    }
    ~ExclusiveAccessGuard() {
        if (acquired && suite && suite->ReleaseExclusiveDeviceAccess) {
            suite->ReleaseExclusiveDeviceAccess(ref, dev_idx);
        }
    }
};

struct CLSetGuard {
    GpuDeviceContext* ctx = nullptr;
    OpenCLKernelSet set{};
    bool valid = false;
    explicit CLSetGuard(GpuDeviceContext* c) : ctx(c) {
        if (ctx && ctx->framework == PF_GPU_Framework_OPENCL) {
            valid = ctx->AcquireCLSet(set);
        }
    }
    ~CLSetGuard() {
        if (valid && ctx) ctx->ReleaseCLSet(set);
    }
};

// ============================================================================
// 四、GPU Device Setup / Setdown
// ============================================================================
PF_Err SetupGPUDevice(PF_InData* in_data, PF_OutData* out_data, PF_GPUDeviceSetupExtra* extra) {
    if (!in_data || !out_data || !extra || !extra->input || !extra->output || !in_data->pica_basicP) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    extra->output->gpu_data = nullptr;
    out_data->out_flags2 = 0;

    const PF_GPU_Framework fw = extra->input->what_gpu;
    const A_u_long dev_idx = extra->input->device_index;
    if (fw != PF_GPU_Framework_CUDA && fw != PF_GPU_Framework_OPENCL) {
        return PF_Err_NONE;
    }

    const PF_GPUDeviceSuite1* gpu_suite = nullptr;
    if (in_data->pica_basicP->AcquireSuite(kPFGPUDeviceSuite, kPFGPUDeviceSuiteVersion1,
            reinterpret_cast<const void**>(&gpu_suite)) != 0 || !gpu_suite) {
        return PF_Err_NONE;
    }

    PF_GPUDeviceInfo info{};
    PF_Err info_err = gpu_suite->GetDeviceInfo(in_data->effect_ref, dev_idx, &info);
    in_data->pica_basicP->ReleaseSuite(kPFGPUDeviceSuite, kPFGPUDeviceSuiteVersion1);
    if (info_err != PF_Err_NONE) {
        return PF_Err_NONE;
    }

    auto* ctx = new (std::nothrow) GpuDeviceContext();
    if (!ctx) return PF_Err_OUT_OF_MEMORY;
    ctx->framework = fw;
    ctx->device_index = dev_idx;
    ctx->total_vram_bytes = info.out_total_memory;

    if (fw == PF_GPU_Framework_CUDA) {
        auto& api = CudaDriverApi::Instance();
        if (!api.EnsureLoaded()) {
            LogGpuMsg("[Twitch GPU] Failed to load nvcuda.dll\n");
            delete ctx;
            return PF_Err_NONE;
        }
        ctx->cu_ctx = info.contextPV;
        CudaCtxGuard guard(ctx->cu_ctx);
        if (api.cuMemGetInfo) {
            size_t f = 0, t = 0;
            if (api.cuMemGetInfo(&f, &t) == CUDA_SUCCESS && t > 0) {
                ctx->total_vram_bytes = t;
            }
        }

        char err_log[4096]{};
        size_t err_size = sizeof(err_log);
        int32_t opt_keys[3] = {
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_OPTIMIZATION_LEVEL
        };
        void* opt_vals[3] = {
            err_log,
            reinterpret_cast<void*>(err_size),
            reinterpret_cast<void*>(static_cast<uintptr_t>(4))
        };

        std::string ptx_src = GetTwitchCudaPTXSource();
        CUresult cr = api.cuModuleLoadDataEx(&ctx->cu_mod, ptx_src.c_str(), 3, opt_keys, opt_vals);
        if (cr != CUDA_SUCCESS || !ctx->cu_mod) {
            LogGpuMsg("[Twitch GPU] CUDA PTX JIT failed (err=%d): %s\n", cr, err_log);
            delete ctx;
            return PF_Err_NONE;
        }
        for (int i = 0; i < K_COUNT; ++i) {
            cr = api.cuModuleGetFunction(&ctx->cu_fn[i], ctx->cu_mod, kKernelNames[i]);
            if (cr != CUDA_SUCCESS || !ctx->cu_fn[i]) {
                LogGpuMsg("[Twitch GPU] cuModuleGetFunction(%s) failed: %d\n", kKernelNames[i], cr);
                delete ctx;
                return PF_Err_NONE;
            }
        }
    } else if (fw == PF_GPU_Framework_OPENCL) {
        auto& api = OpenCLApi::Instance();
        if (!api.EnsureLoaded()) {
            LogGpuMsg("[Twitch GPU] Failed to load OpenCL.dll\n");
            delete ctx;
            return PF_Err_NONE;
        }
        ctx->cl_ctx = info.contextPV;
        ctx->cl_dev = info.devicePV;

        std::string cl_src = GetTwitchOpenCLSource();
        const char* src = cl_src.c_str();
        size_t len = cl_src.size();
        cl_int cerr = CL_SUCCESS;
        ctx->cl_prog = api.clCreateProgramWithSource(ctx->cl_ctx, 1, &src, &len, &cerr);
        if (cerr != CL_SUCCESS || !ctx->cl_prog) {
            LogGpuMsg("[Twitch GPU] clCreateProgramWithSource failed: %d\n", cerr);
            delete ctx;
            return PF_Err_NONE;
        }
        cerr = api.clBuildProgram(ctx->cl_prog, 1, &ctx->cl_dev, "-cl-fast-relaxed-math", nullptr, nullptr);
        if (cerr != CL_SUCCESS) {
            char blog[4096]{};
            size_t blen = 0;
            api.clGetProgramBuildInfo(ctx->cl_prog, ctx->cl_dev, CL_PROGRAM_BUILD_LOG, sizeof(blog) - 1, blog, &blen);
            LogGpuMsg("[Twitch GPU] OpenCL build failed (err=%d): %s\n", cerr, blog);
            delete ctx;
            return PF_Err_NONE;
        }
        OpenCLKernelSet warmup{};
        if (!ctx->AcquireCLSet(warmup)) {
            LogGpuMsg("[Twitch GPU] OpenCL clCreateKernel failed\n");
            delete ctx;
            return PF_Err_NONE;
        }
        ctx->ReleaseCLSet(warmup);
    }

    extra->output->gpu_data = ctx;
    out_data->out_flags2 = PF_OutFlag2_SUPPORTS_GPU_RENDER_F32;
    return PF_Err_NONE;
}

PF_Err SetdownGPUDevice(PF_InData*, PF_OutData*, PF_GPUDeviceSetdownExtra* extra) {
    if (extra && extra->input && extra->input->gpu_data) {
        auto* ctx = static_cast<GpuDeviceContext*>(extra->input->gpu_data);
        delete ctx;
    }
    return PF_Err_NONE;
}

// ============================================================================
// 四点五、PreRender 阶段零开销 GPU 准入评估（绝不调用驱动 API / 绝不切 CUDA 上下文）
// 注意：AE 自身的 GPUFoundation 显存池会预先占用显卡 80%~95% 显存用于内部复用，
//       不能用 cuMemGetInfo 驱动级 free_vram 拦截正常帧，否则会把正常帧误退回 CPU 导致严重卡顿！
// ============================================================================
bool CanRenderFrameOnGPU(
    void* gpu_data,
    int32_t in_w, int32_t in_h,
    int32_t out_w, int32_t out_h,
    const twitch::TwitchFrameState& st)
{
    auto* ctx = static_cast<GpuDeviceContext*>(gpu_data);
    if (!ctx) return false;
    if (out_w <= 0 || out_h <= 0 || in_w <= 0 || in_h <= 0) return true;

    // 1. 极端 Expand 外扩尺寸保护（超过常规 GPU 单幅安全边界时交由 CPU 稳健处理）
    if (out_w > 16384 || out_h > 16384) return false;
    const uint64_t out_pixels = static_cast<uint64_t>(out_w) * static_cast<uint64_t>(out_h);
    const uint64_t in_pixels  = static_cast<uint64_t>(in_w)  * static_cast<uint64_t>(in_h);
    if (out_pixels > 67108864ull) return false; // > 64 MPixel (约 1 GB/块 BGRA128) 自动切 CPU

    // 估算插件本帧实际会创建的临时 GPU World 数量（0 / 1 / 2）
    const bool has_mb = st.has_scale_mb || st.has_slide_mb;
    uint64_t temp_count = 0;
    if (st.show_twitch_only && !st.is_twitch_active) {
        temp_count = 0;
    } else if (!has_mb && !st.has_blur) {
        temp_count = 0;
    } else if (!st.has_blur) {
        temp_count = 1;
    } else if (st.blur_transfer_mode == BLUR_MODE_NONE) {
        temp_count = 1;
    } else if (!has_mb && !st.has_scale && !st.has_slide && !st.has_light && !st.has_color && in_w == out_w && in_h == out_h) {
        temp_count = 1; // 纯 Blur 直通模式
    } else {
        temp_count = 2;
    }

    // 2. 真实 OOM 冷却保护：仅当 AE CreateGPUWorld 确实发生过分配失败时，短时间内将重帧退回 CPU 缓解压力
    if (temp_count > 0 && ctx->IsInOOMCooldown()) {
        return false;
    }

    // 3. 物理总显存硬门槛：单帧 IO + 临时显存超过整卡物理显存 70% 时主动切 CPU（如 2GB 卡硬跑超大画幅）
    if (ctx->total_vram_bytes > 0) {
        const uint64_t frame_total_bytes = (in_pixels + out_pixels + temp_count * out_pixels) * 16ull;
        if (frame_total_bytes > (static_cast<uint64_t>(ctx->total_vram_bytes) * 70ull) / 100ull) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// 五、统一 Kernel 发射器（支持自定义 Block 维度与动态 Shared/Local Memory）
// ============================================================================
struct GpuDispatcher {
    GpuDeviceContext* ctx = nullptr;
    void* queue = nullptr;
    OpenCLKernelSet* cl_set = nullptr;

    bool DispatchGrid(
        KernelSlot slot,
        uint32_t gx, uint32_t gy,
        uint32_t bx, uint32_t by,
        uint32_t shared_bytes,
        void** cu_args,
        const void* const* cl_ptrs, const size_t* cl_sizes, int cl_arg_count,
        bool cl_append_local_arg = false)
    {
        if (ctx->framework == PF_GPU_Framework_CUDA) {
            CUresult r = CudaDriverApi::Instance().cuLaunchKernel(
                ctx->cu_fn[slot], gx, gy, 1, bx, by, 1, shared_bytes,
                static_cast<CUstream>(queue), cu_args, nullptr);
            if (r != CUDA_SUCCESS) {
                LogGpuMsg("[Twitch GPU] cuLaunchKernel(%s) failed: %d\n", kKernelNames[slot], r);
                return false;
            }
            return true;
        } else {
            auto& api = OpenCLApi::Instance();
            cl_kernel k = cl_set->k[slot];
            for (int i = 0; i < cl_arg_count; ++i) {
                cl_int e = api.clSetKernelArg(k, static_cast<cl_uint>(i), cl_sizes[i], cl_ptrs[i]);
                if (e != CL_SUCCESS) {
                    LogGpuMsg("[Twitch GPU] clSetKernelArg(%s, %d) failed: %d\n", kKernelNames[slot], i, e);
                    return false;
                }
            }
            if (cl_append_local_arg) {
                size_t loc_sz = (shared_bytes > 0) ? static_cast<size_t>(shared_bytes) : 16u;
                cl_int e = api.clSetKernelArg(k, static_cast<cl_uint>(cl_arg_count), loc_sz, nullptr);
                if (e != CL_SUCCESS) {
                    LogGpuMsg("[Twitch GPU] clSetKernelArg(%s, local) failed: %d\n", kKernelNames[slot], e);
                    return false;
                }
            }
            size_t gsz[2] = { static_cast<size_t>(gx) * bx, static_cast<size_t>(gy) * by };
            size_t lsz[2] = { static_cast<size_t>(bx), static_cast<size_t>(by) };
            cl_int e = api.clEnqueueNDRangeKernel(
                static_cast<cl_command_queue>(queue), k, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
            if (e != CL_SUCCESS) {
                LogGpuMsg("[Twitch GPU] clEnqueueNDRangeKernel(%s) failed: %d\n", kKernelNames[slot], e);
                return false;
            }
            return true;
        }
    }

    bool Dispatch2D(KernelSlot slot, int32_t w, int32_t h, uint32_t bx, uint32_t by,
                    void** cu_args, const void* const* cl_ptrs, const size_t* cl_sizes, int arg_count)
    {
        uint32_t gx = (static_cast<uint32_t>(w) + bx - 1u) / bx;
        uint32_t gy = (static_cast<uint32_t>(h) + by - 1u) / by;
        return DispatchGrid(slot, gx, gy, bx, by, 0, cu_args, cl_ptrs, cl_sizes, arg_count, false);
    }

    bool LaunchClearZero(void* dst, int32_t dst_rb, int32_t w, int32_t h) {
        uint64_t cu_dst = reinterpret_cast<uintptr_t>(dst);
        void* cu_a[] = { &cu_dst, &dst_rb, &w, &h };
        const void* cl_p[] = { &dst, &dst_rb, &w, &h };
        const size_t cl_s[] = { sizeof(cl_mem), 4, 4, 4 };
        return Dispatch2D(K_CLEAR_ZERO, w, h, 32, 8, cu_a, cl_p, cl_s, 4);
    }

    bool LaunchCopy(void* src, int32_t src_rb, void* dst, int32_t dst_rb, int32_t w, int32_t h) {
        uint64_t cu_src = reinterpret_cast<uintptr_t>(src);
        uint64_t cu_dst = reinterpret_cast<uintptr_t>(dst);
        void* cu_a[] = { &cu_src, &src_rb, &cu_dst, &dst_rb, &w, &h };
        const void* cl_p[] = { &src, &src_rb, &dst, &dst_rb, &w, &h };
        const size_t cl_s[] = { sizeof(cl_mem), 4, sizeof(cl_mem), 4, 4, 4 };
        return Dispatch2D(K_COPY_BGRA, w, h, 32, 8, cu_a, cl_p, cl_s, 6);
    }

    bool LaunchStage1(
        void* src, int32_t src_rb, int32_t sw, int32_t sh,
        void* dst, int32_t dst_rb, int32_t dw, int32_t dh,
        const twitch::TwitchFrameState& st, bool output_premul)
    {
        uint64_t cu_src = reinterpret_cast<uintptr_t>(src);
        uint64_t cu_dst = reinterpret_cast<uintptr_t>(dst);
        float off_x = static_cast<float>(st.out_origin_x - st.in_origin_x);
        float off_y = static_cast<float>(st.out_origin_y - st.in_origin_y);
        float ox = st.scale_origin_x - static_cast<float>(st.out_origin_x);
        float oy = st.scale_origin_y - static_cast<float>(st.out_origin_y);
        float inv_s = st.inv_scale;
        float dx0 = st.slide_dx[0], dy0 = st.slide_dy[0];
        float dx1 = st.slide_dx[1], dy1 = st.slide_dy[1];
        float dx2 = st.slide_dx[2], dy2 = st.slide_dy[2];
        int32_t flags = 0;
        if (st.has_rgb_split) flags |= 1;
        if (st.has_scale || st.has_slide || st.out_origin_x != st.in_origin_x || st.out_origin_y != st.in_origin_y || dw != sw || dh != sh) flags |= 2;
        if (st.has_light) flags |= 4;
        if (st.has_color) flags |= 8;
        if (output_premul) flags |= 16;
        float lm = st.light_mult;
        float cr = st.color_rgb[0], cg = st.color_rgb[1], cb = st.color_rgb[2], camt = st.color_amount;
        int32_t bmode = twitch::Stage1BorderMode(st.border_mode);

        void* cu_a[] = {
            &cu_src, &src_rb, &sw, &sh, &cu_dst, &dst_rb, &dw, &dh,
            &off_x, &off_y, &ox, &oy, &inv_s,
            &dx0, &dy0, &dx1, &dy1, &dx2, &dy2,
            &flags, &lm, &cr, &cg, &cb, &camt, &bmode
        };
        const void* cl_p[] = {
            &src, &src_rb, &sw, &sh, &dst, &dst_rb, &dw, &dh,
            &off_x, &off_y, &ox, &oy, &inv_s,
            &dx0, &dy0, &dx1, &dy1, &dx2, &dy2,
            &flags, &lm, &cr, &cg, &cb, &camt, &bmode
        };
        const size_t cl_s[] = {
            sizeof(cl_mem), 4, 4, 4, sizeof(cl_mem), 4, 4, 4,
            4, 4, 4, 4, 4,
            4, 4, 4, 4, 4, 4,
            4, 4, 4, 4, 4, 4, 4
        };
        return Dispatch2D(K_STAGE1_TWITCH, dw, dh, 32, 8, cu_a, cl_p, cl_s, 26);
    }

    bool LaunchStage2(
        void* src, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, const twitch::TwitchFrameState& st, bool out_premul)
    {
        uint64_t cu_src = reinterpret_cast<uintptr_t>(src);
        uint64_t cu_dst = reinterpret_cast<uintptr_t>(dst);
        float ox = st.scale_origin_x - static_cast<float>(st.out_origin_x);
        float oy = st.scale_origin_y - static_cast<float>(st.out_origin_y);
        float rmin = (std::min)(st.scale_mb_min, st.scale_mb_max);
        float rmax = (std::max)(st.scale_mb_min, st.scale_mb_max);
        int32_t pm = out_premul ? 1 : 0;
        int32_t bmode = twitch::Stage2BorderMode(st.border_mode);

        void* cu_a[] = { &cu_src, &src_rb, &cu_dst, &dst_rb, &w, &h, &ox, &oy, &rmin, &rmax, &pm, &bmode };
        const void* cl_p[] = { &src, &src_rb, &dst, &dst_rb, &w, &h, &ox, &oy, &rmin, &rmax, &pm, &bmode };
        const size_t cl_s[] = { sizeof(cl_mem), 4, sizeof(cl_mem), 4, 4, 4, 4, 4, 4, 4, 4, 4 };
        return Dispatch2D(K_STAGE2_CRASH_ZOOM, w, h, 16, 16, cu_a, cl_p, cl_s, 12);
    }

    bool LaunchStage3(
        void* src, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, const twitch::TwitchFrameState& st, bool out_premul)
    {
        uint64_t cu_src = reinterpret_cast<uintptr_t>(src);
        uint64_t cu_dst = reinterpret_cast<uintptr_t>(dst);
        float dx0 = st.slide_mb_dx[0], dy0 = st.slide_mb_dy[0];
        float dx1 = st.slide_mb_dx[1], dy1 = st.slide_mb_dy[1];
        float dx2 = st.slide_mb_dx[2], dy2 = st.slide_mb_dy[2];
        int32_t split = st.has_rgb_split ? 1 : 0;
        int32_t pm = out_premul ? 1 : 0;
        int32_t bmode = twitch::Stage3BorderMode(st.border_mode);

        void* cu_a[] = {
            &cu_src, &src_rb, &cu_dst, &dst_rb, &w, &h,
            &dx0, &dy0, &dx1, &dy1, &dx2, &dy2, &split, &pm, &bmode
        };
        const void* cl_p[] = {
            &src, &src_rb, &dst, &dst_rb, &w, &h,
            &dx0, &dy0, &dx1, &dy1, &dx2, &dy2, &split, &pm, &bmode
        };
        const size_t cl_s[] = {
            sizeof(cl_mem), 4, sizeof(cl_mem), 4, 4, 4,
            4, 4, 4, 4, 4, 4, 4, 4, 4
        };
        return Dispatch2D(K_STAGE3_DIR_BLUR, w, h, 16, 16, cu_a, cl_p, cl_s, 15);
    }

    bool LaunchHoldoutPrep(
        void* src, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, float holdout, float sharp, bool in_premul, bool to_linear)
    {
        uint64_t cu_src = reinterpret_cast<uintptr_t>(src);
        uint64_t cu_dst = reinterpret_cast<uintptr_t>(dst);
        int32_t pm = in_premul ? 1 : 0;
        int32_t lin = to_linear ? 1 : 0;
        void* cu_a[] = { &cu_src, &src_rb, &cu_dst, &dst_rb, &w, &h, &holdout, &sharp, &pm, &lin };
        const void* cl_p[] = { &src, &src_rb, &dst, &dst_rb, &w, &h, &holdout, &sharp, &pm, &lin };
        const size_t cl_s[] = { sizeof(cl_mem), 4, sizeof(cl_mem), 4, 4, 4, 4, 4, 4, 4 };
        return Dispatch2D(K_STAGE4_HOLDOUT_PREP, w, h, 32, 8, cu_a, cl_p, cl_s, 10);
    }

    bool LaunchTentBlurH(
        void* src, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, float radius, int32_t bmode)
    {
        uint64_t cu_src = reinterpret_cast<uintptr_t>(src);
        uint64_t cu_dst = reinterpret_cast<uintptr_t>(dst);
        void* cu_a[] = { &cu_src, &src_rb, &cu_dst, &dst_rb, &w, &h, &radius, &bmode };
        const void* cl_p[] = { &src, &src_rb, &dst, &dst_rb, &w, &h, &radius, &bmode };
        const size_t cl_s[] = { sizeof(cl_mem), 4, sizeof(cl_mem), 4, 4, 4, 4, 4 };

        int32_t M = (radius > 1e-5f) ? (static_cast<int32_t>(std::floor(radius)) + 1) : 0;
        uint32_t smem = (M > 0 && M <= 128) ? static_cast<uint32_t>(128 + 2 * M) * 16u : 0u;
        uint32_t gx = (static_cast<uint32_t>(w) + 127u) / 128u;
        uint32_t gy = static_cast<uint32_t>(h);
        return DispatchGrid(K_STAGE4_TENT_BLUR_H, gx, gy, 128, 1, smem, cu_a, cl_p, cl_s, 8, true);
    }

    bool LaunchTentBlurV(
        void* src, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, float radius, int32_t bmode)
    {
        uint64_t cu_src = reinterpret_cast<uintptr_t>(src);
        uint64_t cu_dst = reinterpret_cast<uintptr_t>(dst);
        void* cu_a[] = { &cu_src, &src_rb, &cu_dst, &dst_rb, &w, &h, &radius, &bmode };
        const void* cl_p[] = { &src, &src_rb, &dst, &dst_rb, &w, &h, &radius, &bmode };
        const size_t cl_s[] = { sizeof(cl_mem), 4, sizeof(cl_mem), 4, 4, 4, 4, 4 };

        int32_t M = static_cast<int32_t>(std::floor(radius)) + 1;
        if (M <= 76) {
            uint32_t smem = static_cast<uint32_t>(32 + 2 * M) * 256u; // <= 47,104 bytes < 48 KB
            uint32_t gx = (static_cast<uint32_t>(w) + 15u) / 16u;
            uint32_t gy = (static_cast<uint32_t>(h) + 31u) / 32u;
            return DispatchGrid(K_STAGE4_TENT_BLUR_V_SMEM, gx, gy, 16, 16, smem, cu_a, cl_p, cl_s, 8, true);
        } else {
            return Dispatch2D(K_STAGE4_TENT_BLUR_V_GLOBAL, w, h, 32, 8, cu_a, cl_p, cl_s, 8);
        }
    }

    bool LaunchLensBlur(
        void* src_lin, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, float radius, int32_t bmode)
    {
        uint64_t cu_src = reinterpret_cast<uintptr_t>(src_lin);
        uint64_t cu_dst = reinterpret_cast<uintptr_t>(dst);
        void* cu_a[] = { &cu_src, &src_rb, &cu_dst, &dst_rb, &w, &h, &radius, &bmode };
        const void* cl_p[] = { &src_lin, &src_rb, &dst, &dst_rb, &w, &h, &radius, &bmode };
        const size_t cl_s[] = { sizeof(cl_mem), 4, sizeof(cl_mem), 4, 4, 4, 4, 4 };

        if (radius <= 10.0f) {
            int32_t ir = static_cast<int32_t>(std::ceil(radius)) + 1;
            uint32_t tw = static_cast<uint32_t>(16 + 2 * ir);
            uint32_t smem = tw * tw * 16u;
            uint32_t gx = (static_cast<uint32_t>(w) + 15u) / 16u;
            uint32_t gy = (static_cast<uint32_t>(h) + 15u) / 16u;
            return DispatchGrid(K_STAGE4_LENS_BLUR_DISC, gx, gy, 16, 16, smem, cu_a, cl_p, cl_s, 8, true);
        } else {
            return Dispatch2D(K_STAGE4_LENS_BLUR_VOGEL, w, h, 16, 16, cu_a, cl_p, cl_s, 8);
        }
    }

    bool LaunchJoinBlur(
        void* orig, int32_t orig_rb, void* blur, int32_t blur_rb,
        void* dst, int32_t dst_rb, int32_t w, int32_t h, const twitch::TwitchFrameState& st)
    {
        uint64_t cu_orig = reinterpret_cast<uintptr_t>(orig);
        uint64_t cu_blur = reinterpret_cast<uintptr_t>(blur);
        uint64_t cu_dst  = reinterpret_cast<uintptr_t>(dst);
        float br = st.blur_boost * st.blur_tint[0];
        float bg = st.blur_boost * st.blur_tint[1];
        float bb = st.blur_boost * st.blur_tint[2];
        int32_t mode = st.blur_transfer_mode;
        float opacity = st.blur_opacity;

        void* cu_a[] = { &cu_orig, &orig_rb, &cu_blur, &blur_rb, &cu_dst, &dst_rb, &w, &h, &br, &bg, &bb, &mode, &opacity };
        const void* cl_p[] = { &orig, &orig_rb, &blur, &blur_rb, &dst, &dst_rb, &w, &h, &br, &bg, &bb, &mode, &opacity };
        const size_t cl_s[] = { sizeof(cl_mem), 4, sizeof(cl_mem), 4, sizeof(cl_mem), 4, 4, 4, 4, 4, 4, 4, 4 };
        return Dispatch2D(K_STAGE5_JOIN_BLUR, w, h, 32, 8, cu_a, cl_p, cl_s, 13);
    }
};

// ============================================================================
// 六、全管线驻留显存执行 RenderTwitchGPU（极致显存复用：最多仅 0~2 块临时显存）
// ============================================================================
PF_Err RenderTwitchGPU(
    PF_InData* in_data,
    const PF_SmartRenderExtra* extra,
    PF_EffectWorld* input_world,
    PF_EffectWorld* output_world,
    const twitch::TwitchFrameState& state)
{
    if (!in_data || !extra || !extra->input || !input_world || !output_world || !in_data->pica_basicP) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    auto* ctx = static_cast<GpuDeviceContext*>(extra->input->gpu_data);
    if (!ctx) return PF_Err_INTERNAL_STRUCT_DAMAGED;

    const PF_GPUDeviceSuite1* gpu_suite = nullptr;
    if (in_data->pica_basicP->AcquireSuite(kPFGPUDeviceSuite, kPFGPUDeviceSuiteVersion1,
            reinterpret_cast<const void**>(&gpu_suite)) != 0 || !gpu_suite) {
        return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    struct SuiteReleaser {
        SPBasicSuite* basic;
        ~SuiteReleaser() { basic->ReleaseSuite(kPFGPUDeviceSuite, kPFGPUDeviceSuiteVersion1); }
    } releaser{ in_data->pica_basicP };

    const A_u_long dev_idx = extra->input->device_index;
    PF_GPUDeviceInfo dev_info{};
    PF_Err err = gpu_suite->GetDeviceInfo(in_data->effect_ref, dev_idx, &dev_info);
    if (err != PF_Err_NONE) return err;

    void* in_dev_ptr = nullptr;
    void* out_dev_ptr = nullptr;
    err = gpu_suite->GetGPUWorldData(in_data->effect_ref, input_world, &in_dev_ptr);
    if (err != PF_Err_NONE || !in_dev_ptr) return PF_Err_INTERNAL_STRUCT_DAMAGED;
    err = gpu_suite->GetGPUWorldData(in_data->effect_ref, output_world, &out_dev_ptr);
    if (err != PF_Err_NONE || !out_dev_ptr) return PF_Err_INTERNAL_STRUCT_DAMAGED;

    const bool has_mb   = state.has_scale_mb || state.has_slide_mb;
    const bool has_post = has_mb || state.has_blur;
    size_t est_temp_count = 0;
    if (has_post && !(state.show_twitch_only && !state.is_twitch_active)) {
        if (!state.has_blur || state.blur_transfer_mode == BLUR_MODE_NONE) {
            est_temp_count = 1;
        } else if (!has_mb && !state.has_scale && !state.has_slide && !state.has_light && !state.has_color &&
                   input_world->width == output_world->width && input_world->height == output_world->height &&
                   input_world->origin_x == output_world->origin_x && input_world->origin_y == output_world->origin_y) {
            est_temp_count = 1;
        } else {
            est_temp_count = 2;
        }
    }
    const size_t est_temp_bytes = est_temp_count *
        static_cast<size_t>((std::max)(0, output_world->width)) *
        static_cast<size_t>((std::max)(0, output_world->height)) * 16u;

    // 显存预算并发闸门（必须在 AcquireExclusiveDeviceAccess 之前获取，防止死锁）：
    // 1080p/4K 多流全速并发，仅在多核并发瞬时临时显存超过预算时平滑限流！
    auto vram_res = ctx->AcquireTempBudget(est_temp_bytes);

    ExclusiveAccessGuard excl_guard(gpu_suite, in_data->effect_ref, dev_idx, dev_info.out_flags != 0);
    CudaCtxGuard cu_guard(ctx->framework == PF_GPU_Framework_CUDA ? dev_info.contextPV : nullptr);
    CLSetGuard cl_guard(ctx);
    if (ctx->framework == PF_GPU_Framework_OPENCL && !cl_guard.valid) {
        return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    GpuDispatcher disp{};
    disp.ctx = ctx;
    disp.queue = dev_info.command_queuePV;
    disp.cl_set = &cl_guard.set;

    twitch::TwitchFrameState st = state;
    st.src_width       = input_world->width;
    st.src_height      = input_world->height;
    st.out_width       = output_world->width;
    st.out_height      = output_world->height;
    st.in_origin_x     = input_world->origin_x;
    st.in_origin_y     = input_world->origin_y;
    st.out_origin_x    = output_world->origin_x;
    st.out_origin_y    = output_world->origin_y;
    st.origin_offset_x = output_world->origin_x - input_world->origin_x;
    st.origin_offset_y = output_world->origin_y - input_world->origin_y;

    const int32_t sw = st.src_width, sh = st.src_height;
    const int32_t dw = st.out_width, dh = st.out_height;
    const int32_t in_rb = input_world->rowbytes;
    const int32_t out_rb = output_world->rowbytes;

    // 1. Show Twitch Only 无触发：直接显存清零 (0 临时显存)
    if (st.show_twitch_only && !st.is_twitch_active) {
        return disp.LaunchClearZero(out_dev_ptr, out_rb, dw, dh) ? PF_Err_NONE : PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    // 2. 恒等直通：显存内直接拷贝 (0 临时显存)
    if (st.is_identity()) {
        return disp.LaunchCopy(in_dev_ptr, in_rb, out_dev_ptr, out_rb, dw, dh) ? PF_Err_NONE : PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    // 3. 仅有 Stage 1：直写 output_world (0 临时显存)
    if (!has_post) {
        return disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, out_dev_ptr, out_rb, dw, dh, st, false)
            ? PF_Err_NONE : PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    PF_RationalScale par = output_world->pix_aspect_ratio;
    if (par.num <= 0 || par.den == 0) { par.num = 1; par.den = 1; }

    const bool can_scratch_out = (out_dev_ptr != in_dev_ptr);
    GpuTempWorld bufA, bufB;

    // ========================================================================
    // 4. 无 Blur（仅 Stage 1 + Stage 2 / Stage 3）：利用 out_dev_ptr 乒乓，仅需 1 块临时显存！
    // ========================================================================
    if (!st.has_blur) {
        if (!bufA.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, disp.queue)) {
            return PF_Err_OUT_OF_MEMORY;
        }
        if (st.has_scale_mb && st.has_slide_mb) {
            if (can_scratch_out) {
                if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, out_dev_ptr, out_rb, dw, dh, st, true))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                if (!disp.LaunchStage2(out_dev_ptr, out_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                return disp.LaunchStage3(bufA.dev_ptr, bufA.rowbytes, out_dev_ptr, out_rb, dw, dh, st, false)
                    ? PF_Err_NONE : PF_Err_INTERNAL_STRUCT_DAMAGED;
            } else {
                if (!bufB.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, disp.queue))
                    return PF_Err_OUT_OF_MEMORY;
                if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                if (!disp.LaunchStage2(bufA.dev_ptr, bufA.rowbytes, bufB.dev_ptr, bufB.rowbytes, dw, dh, st, true))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                return disp.LaunchStage3(bufB.dev_ptr, bufB.rowbytes, out_dev_ptr, out_rb, dw, dh, st, false)
                    ? PF_Err_NONE : PF_Err_INTERNAL_STRUCT_DAMAGED;
            }
        }
        if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true))
            return PF_Err_INTERNAL_STRUCT_DAMAGED;
        if (st.has_scale_mb) {
            return disp.LaunchStage2(bufA.dev_ptr, bufA.rowbytes, out_dev_ptr, out_rb, dw, dh, st, false)
                ? PF_Err_NONE : PF_Err_INTERNAL_STRUCT_DAMAGED;
        }
        return disp.LaunchStage3(bufA.dev_ptr, bufA.rowbytes, out_dev_ptr, out_rb, dw, dh, st, false)
            ? PF_Err_NONE : PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    // ========================================================================
    // 5. 含 Blur：
    //    - 仅 Blur 激活且无 Stage1 变换 (stage1_is_passthrough)：in_dev_ptr 直作 orig，全程仅 1 块临时显存！
    //    - BLUR_MODE_NONE (不读 orig)：bufA 与 out_dev_ptr 乒乓，全程仅 1 块临时显存！
    //    - 其余全开场景：orig 稳驻 bufA，bufB 与 out_dev_ptr 乒乓，全程最多 2 块临时显存！
    // ========================================================================
    if (!bufA.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, disp.queue)) {
        return PF_Err_OUT_OF_MEMORY;
    }

    const bool mode_none = (st.blur_transfer_mode == BLUR_MODE_NONE);
    const bool do_lens   = st.use_lens_blur && (st.blur_lens_radius > 0.1f);
    const bool do_glow_h = !st.use_lens_blur && (st.blur_rx > 1e-5f);
    const bool do_glow_v = !st.use_lens_blur && (st.blur_ry > 1e-5f);
    const bool stage1_is_passthrough =
        !has_mb && !st.has_scale && !st.has_slide && !st.has_light && !st.has_color &&
        (sw == dw) && (sh == dh) && (st.in_origin_x == st.out_origin_x) && (st.in_origin_y == st.out_origin_y);

    // 5a. 纯 Blur 触发直通路径（直接用 in_dev_ptr 作为 JoinBlur orig，跳过 Stage 1 且仅需 1 块临时显存 bufA！）
    if (stage1_is_passthrough && can_scratch_out) {
        void* blur_res_p = nullptr;
        int32_t blur_res_rb = 0;
        if (st.use_lens_blur) {
            if (do_lens) {
                if (!disp.LaunchHoldoutPrep(in_dev_ptr, in_rb, out_dev_ptr, out_rb, dw, dh, st.blur_holdout, st.blur_holdout_sharp, false, true))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                if (!disp.LaunchLensBlur(out_dev_ptr, out_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st.blur_lens_radius, twitch::Stage4LensBorderMode(st.border_mode)))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
            } else {
                if (!disp.LaunchHoldoutPrep(in_dev_ptr, in_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st.blur_holdout, st.blur_holdout_sharp, false, false))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
            }
            blur_res_p = bufA.dev_ptr; blur_res_rb = bufA.rowbytes;
        } else {
            const int32_t glow_h_bmode = twitch::Stage4GlowHBorderMode();
            const int32_t glow_v_bmode = twitch::Stage4GlowVBorderMode(st.border_mode);
            if (do_glow_h && do_glow_v) {
                if (!disp.LaunchHoldoutPrep(in_dev_ptr, in_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st.blur_holdout, st.blur_holdout_sharp, false, false))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                if (!disp.LaunchTentBlurH(bufA.dev_ptr, bufA.rowbytes, out_dev_ptr, out_rb, dw, dh, st.blur_rx, glow_h_bmode))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                if (!disp.LaunchTentBlurV(out_dev_ptr, out_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st.blur_ry, glow_v_bmode))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                blur_res_p = bufA.dev_ptr; blur_res_rb = bufA.rowbytes;
            } else if (do_glow_h || do_glow_v) {
                if (!disp.LaunchHoldoutPrep(in_dev_ptr, in_rb, out_dev_ptr, out_rb, dw, dh, st.blur_holdout, st.blur_holdout_sharp, false, false))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                bool ok = do_glow_h
                    ? disp.LaunchTentBlurH(out_dev_ptr, out_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st.blur_rx, glow_h_bmode)
                    : disp.LaunchTentBlurV(out_dev_ptr, out_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st.blur_ry, glow_v_bmode);
                if (!ok) return PF_Err_INTERNAL_STRUCT_DAMAGED;
                blur_res_p = bufA.dev_ptr; blur_res_rb = bufA.rowbytes;
            } else {
                if (!disp.LaunchHoldoutPrep(in_dev_ptr, in_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st.blur_holdout, st.blur_holdout_sharp, false, false))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                blur_res_p = bufA.dev_ptr; blur_res_rb = bufA.rowbytes;
            }
        }
        return disp.LaunchJoinBlur(in_dev_ptr, in_rb, blur_res_p, blur_res_rb, out_dev_ptr, out_rb, dw, dh, st)
            ? PF_Err_NONE : PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    if (mode_none && can_scratch_out) {
        const bool stage1_direct_premul = !has_mb && !do_lens && (st.blur_holdout <= 1e-6f);
        const bool cur_premul = has_mb || stage1_direct_premul;
        const bool need_holdout = do_lens || !cur_premul || (st.blur_holdout > 1e-6f);

        void* cur_p = bufA.dev_ptr;
        int32_t cur_rb = bufA.rowbytes;
        auto alt_buf = [&](void* cur, void*& dst_p, int32_t& dst_rb) {
            if (cur == bufA.dev_ptr) { dst_p = out_dev_ptr;  dst_rb = out_rb; }
            else                     { dst_p = bufA.dev_ptr; dst_rb = bufA.rowbytes; }
        };

        if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, has_mb || stage1_direct_premul))
            return PF_Err_INTERNAL_STRUCT_DAMAGED;

        if (st.has_scale_mb) {
            void* np = nullptr; int32_t nrb = 0; alt_buf(cur_p, np, nrb);
            if (!disp.LaunchStage2(cur_p, cur_rb, np, nrb, dw, dh, st, true))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            cur_p = np; cur_rb = nrb;
        }
        if (st.has_slide_mb) {
            void* np = nullptr; int32_t nrb = 0; alt_buf(cur_p, np, nrb);
            if (!disp.LaunchStage3(cur_p, cur_rb, np, nrb, dw, dh, st, true))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            cur_p = np; cur_rb = nrb;
        }
        if (need_holdout) {
            void* np = nullptr; int32_t nrb = 0; alt_buf(cur_p, np, nrb);
            if (!disp.LaunchHoldoutPrep(cur_p, cur_rb, np, nrb, dw, dh, st.blur_holdout, st.blur_holdout_sharp, cur_premul, do_lens))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            cur_p = np; cur_rb = nrb;
        }
        if (do_lens) {
            void* np = nullptr; int32_t nrb = 0; alt_buf(cur_p, np, nrb);
            if (!disp.LaunchLensBlur(cur_p, cur_rb, np, nrb, dw, dh, st.blur_lens_radius, twitch::Stage4LensBorderMode(st.border_mode)))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            cur_p = np; cur_rb = nrb;
        } else {
            if (do_glow_h) {
                void* np = nullptr; int32_t nrb = 0; alt_buf(cur_p, np, nrb);
                if (!disp.LaunchTentBlurH(cur_p, cur_rb, np, nrb, dw, dh, st.blur_rx, twitch::Stage4GlowHBorderMode()))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                cur_p = np; cur_rb = nrb;
            }
            if (do_glow_v) {
                void* np = nullptr; int32_t nrb = 0; alt_buf(cur_p, np, nrb);
                if (!disp.LaunchTentBlurV(cur_p, cur_rb, np, nrb, dw, dh, st.blur_ry, twitch::Stage4GlowVBorderMode(st.border_mode)))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                cur_p = np; cur_rb = nrb;
            }
        }
        return disp.LaunchJoinBlur(cur_p, cur_rb, cur_p, cur_rb, out_dev_ptr, out_rb, dw, dh, st)
            ? PF_Err_NONE : PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    // 常规混合模式 (mode != NONE)：确保 Stage 1..3 的最终 orig 稳落在 bufA，再以 bufB + out_dev_ptr 做 Stage 4 乒乓（最多 2 块临时显存）
    const int mb_count = (st.has_scale_mb ? 1 : 0) + (st.has_slide_mb ? 1 : 0);
    if (mb_count == 0) {
        if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, false))
            return PF_Err_INTERNAL_STRUCT_DAMAGED;
    } else if (mb_count == 1) {
        if (can_scratch_out) {
            if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, out_dev_ptr, out_rb, dw, dh, st, true))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            bool ok = st.has_scale_mb
                ? disp.LaunchStage2(out_dev_ptr, out_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true)
                : disp.LaunchStage3(out_dev_ptr, out_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true);
            if (!ok) return PF_Err_INTERNAL_STRUCT_DAMAGED;
        } else {
            if (!bufB.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, disp.queue))
                return PF_Err_OUT_OF_MEMORY;
            if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, bufB.dev_ptr, bufB.rowbytes, dw, dh, st, true))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            bool ok = st.has_scale_mb
                ? disp.LaunchStage2(bufB.dev_ptr, bufB.rowbytes, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true)
                : disp.LaunchStage3(bufB.dev_ptr, bufB.rowbytes, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true);
            if (!ok) return PF_Err_INTERNAL_STRUCT_DAMAGED;
        }
    } else {
        void* mid_p = out_dev_ptr;
        int32_t mid_rb = out_rb;
        if (!can_scratch_out) {
            if (!bufB.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, disp.queue))
                return PF_Err_OUT_OF_MEMORY;
            mid_p = bufB.dev_ptr; mid_rb = bufB.rowbytes;
        }
        if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true))
            return PF_Err_INTERNAL_STRUCT_DAMAGED;
        if (!disp.LaunchStage2(bufA.dev_ptr, bufA.rowbytes, mid_p, mid_rb, dw, dh, st, true))
            return PF_Err_INTERNAL_STRUCT_DAMAGED;
        if (!disp.LaunchStage3(mid_p, mid_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true))
            return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }

    if (!bufB.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, disp.queue)) {
        return PF_Err_OUT_OF_MEMORY;
    }

    void* orig_p = bufA.dev_ptr;
    int32_t orig_rb = bufA.rowbytes;
    void* blur_res_p = nullptr;
    int32_t blur_res_rb = 0;

    if (st.use_lens_blur) {
        if (do_lens) {
            // 融合 Holdout + BT.709 线性化: bufA -> out_dev_ptr，然后 LensBlur: out_dev_ptr -> bufB
            if (!disp.LaunchHoldoutPrep(orig_p, orig_rb, out_dev_ptr, out_rb, dw, dh, st.blur_holdout, st.blur_holdout_sharp, has_mb, true))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            if (!disp.LaunchLensBlur(out_dev_ptr, out_rb, bufB.dev_ptr, bufB.rowbytes, dw, dh, st.blur_lens_radius, twitch::Stage4LensBorderMode(st.border_mode)))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            blur_res_p = bufB.dev_ptr; blur_res_rb = bufB.rowbytes;
        } else {
            if (!disp.LaunchHoldoutPrep(orig_p, orig_rb, bufB.dev_ptr, bufB.rowbytes, dw, dh, st.blur_holdout, st.blur_holdout_sharp, has_mb, false))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            blur_res_p = bufB.dev_ptr; blur_res_rb = bufB.rowbytes;
        }
    } else {
        const bool need_holdout = !has_mb || (st.blur_holdout > 1e-6f);
        const int32_t glow_h_bmode = twitch::Stage4GlowHBorderMode();
        const int32_t glow_v_bmode = twitch::Stage4GlowVBorderMode(st.border_mode);

        if (do_glow_h && do_glow_v) {
            void* h_in_p = orig_p; int32_t h_in_rb = orig_rb;
            if (need_holdout) {
                if (!disp.LaunchHoldoutPrep(orig_p, orig_rb, bufB.dev_ptr, bufB.rowbytes, dw, dh, st.blur_holdout, st.blur_holdout_sharp, has_mb, false))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                h_in_p = bufB.dev_ptr; h_in_rb = bufB.rowbytes;
            }
            if (!disp.LaunchTentBlurH(h_in_p, h_in_rb, out_dev_ptr, out_rb, dw, dh, st.blur_rx, glow_h_bmode))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            if (!disp.LaunchTentBlurV(out_dev_ptr, out_rb, bufB.dev_ptr, bufB.rowbytes, dw, dh, st.blur_ry, glow_v_bmode))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            blur_res_p = bufB.dev_ptr; blur_res_rb = bufB.rowbytes;
        } else if (do_glow_h || do_glow_v) {
            void* b_in_p = orig_p; int32_t b_in_rb = orig_rb;
            if (need_holdout) {
                if (!disp.LaunchHoldoutPrep(orig_p, orig_rb, out_dev_ptr, out_rb, dw, dh, st.blur_holdout, st.blur_holdout_sharp, has_mb, false))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                b_in_p = out_dev_ptr; b_in_rb = out_rb;
            }
            bool ok = do_glow_h
                ? disp.LaunchTentBlurH(b_in_p, b_in_rb, bufB.dev_ptr, bufB.rowbytes, dw, dh, st.blur_rx, glow_h_bmode)
                : disp.LaunchTentBlurV(b_in_p, b_in_rb, bufB.dev_ptr, bufB.rowbytes, dw, dh, st.blur_ry, glow_v_bmode);
            if (!ok) return PF_Err_INTERNAL_STRUCT_DAMAGED;
            blur_res_p = bufB.dev_ptr; blur_res_rb = bufB.rowbytes;
        } else {
            if (need_holdout) {
                if (!disp.LaunchHoldoutPrep(orig_p, orig_rb, bufB.dev_ptr, bufB.rowbytes, dw, dh, st.blur_holdout, st.blur_holdout_sharp, has_mb, false))
                    return PF_Err_INTERNAL_STRUCT_DAMAGED;
                blur_res_p = bufB.dev_ptr; blur_res_rb = bufB.rowbytes;
            } else {
                blur_res_p = orig_p; blur_res_rb = orig_rb;
            }
        }
    }

    // Stage 5: JoinBlur: (orig=bufA, blur=blur_res) -> output_world
    if (!disp.LaunchJoinBlur(orig_p, orig_rb, blur_res_p, blur_res_rb, out_dev_ptr, out_rb, dw, dh, st)) {
        return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }
    return PF_Err_NONE;
}

} // namespace twitch_gpu
