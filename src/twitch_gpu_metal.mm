// macOS 原生 Metal GPU 渲染实现（Objective-C++ + ARC，支持 Apple Silicon & Intel Mac）：
// - 运行时通过 [id<MTLDevice> newLibraryWithSource:...] JIT 编译并缓存全部 12 个 MTLComputePipelineState；
//   MTLComputePipelineState 线程安全，MFR 多线程并发零锁复用。
// - 显存复用与并发防爆策略与 Windows CUDA/OpenCL 后端 1:1 对齐：
//     * 充分利用 output_world 乒乓，临时显存严格控制在 0~2 块
//     * 按 [device recommendedMaxWorkingSetSize] 的 25% 设定 MFR 并发临时显存闸门
//     * CreateGPUWorld 失败时排空队列重试，仍 OOM 时触发短暂冷却无缝回退 CPU
// - 动态适配 Metal 32KB Threadgroup Memory 硬件上限（TentBlur V smem 阈值动态校验，超限无缝切 global 核）

#ifdef __APPLE__

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "twitch_gpu.h"
#include "twitch_gpu_metal_kernels.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <string>

namespace twitch_gpu {

static uint64_t NowMonotonicMs() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

static void LogMetalMsg(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    std::fputs(buf, stderr);
}

enum MetalKernelSlot : int {
    MK_CLEAR_ZERO = 0,
    MK_COPY_BGRA,
    MK_STAGE1_TWITCH,
    MK_STAGE2_CRASH_ZOOM,
    MK_STAGE3_DIR_BLUR,
    MK_STAGE4_HOLDOUT_PREP,
    MK_STAGE4_TENT_BLUR_H,
    MK_STAGE4_TENT_BLUR_V_SMEM,
    MK_STAGE4_TENT_BLUR_V_GLOBAL,
    MK_STAGE4_LENS_BLUR_DISC,
    MK_STAGE4_LENS_BLUR_VOGEL,
    MK_STAGE5_JOIN_BLUR,
    MK_COUNT
};

static const char* kMetalKernelNames[MK_COUNT] = {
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

struct MetalDeviceContext {
    A_u_long device_index = 0;
    size_t   total_vram_bytes = 0;
    size_t   max_tg_mem_bytes = 32768;

    std::mutex              vram_gate_mtx;
    std::condition_variable vram_gate_cv;
    size_t                  in_flight_temp_bytes = 0;
    int32_t                 in_flight_heavy_frames = 0;
    std::atomic<uint64_t>   last_oom_tick_ms{0};

    id<MTLComputePipelineState> pso[MK_COUNT]{};

    void NoteOOM() {
        last_oom_tick_ms.store(NowMonotonicMs(), std::memory_order_relaxed);
    }

    bool IsInOOMCooldown() const {
        uint64_t t = last_oom_tick_ms.load(std::memory_order_relaxed);
        if (t == 0) return false;
        uint64_t now = NowMonotonicMs();
        return (now >= t && (now - t) < 1500u);
    }

    size_t TempVramBudgetBytes() const {
        size_t b = (total_vram_bytes > 0) ? (total_vram_bytes / 4u) : (1024ull << 20);
        if (b < (512ull << 20))  b = (512ull << 20);
        if (b > (2048ull << 20)) b = (2048ull << 20);
        return b;
    }

    struct VramReservation {
        MetalDeviceContext* ctx = nullptr;
        size_t bytes = 0;
        VramReservation() = default;
        VramReservation(MetalDeviceContext* c, size_t b) : ctx(c), bytes(b) {}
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
            if (in_flight_heavy_frames == 0) return true;
            return (in_flight_heavy_frames < kMaxConcurrentMultiPass) &&
                   (in_flight_temp_bytes + est_temp_bytes <= budget);
        });
        ++in_flight_heavy_frames;
        in_flight_temp_bytes += est_temp_bytes;
        return VramReservation(this, est_temp_bytes);
    }
};

struct MetalTempWorld {
    const PF_GPUDeviceSuite1* suite = nullptr;
    PF_ProgPtr effect_ref = nullptr;
    PF_EffectWorld* world = nullptr;
    void* dev_ptr = nullptr;
    int32_t rowbytes = 0;

    bool Allocate(
        const PF_GPUDeviceSuite1* s, PF_ProgPtr ref, A_u_long dev_idx,
        A_long w, A_long h, PF_RationalScale par,
        MetalDeviceContext* ctx, id<MTLCommandQueue> queue)
    {
        if (world) return true;
        suite = s;
        effect_ref = ref;
        PF_Err err = suite->CreateGPUWorld(
            ref, dev_idx, w, h, par, PF_Field_FRAME,
            PF_PixelFormat_GPU_BGRA128, 0, &world);
        if ((err != PF_Err_NONE || !world) && ctx) {
            if (queue) {
                id<MTLCommandBuffer> drain = [queue commandBuffer];
                [drain commit];
                [drain waitUntilCompleted];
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

    ~MetalTempWorld() {
        Dispose();
    }
};

// ============================================================================
// Setup / Setdown / PreRender 准入评估
// ============================================================================
PF_Err SetupGPUDevice(PF_InData* in_data, PF_OutData* out_data, PF_GPUDeviceSetupExtra* extra) {
    if (!in_data || !out_data || !extra || !extra->input || !extra->output || !in_data->pica_basicP) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    extra->output->gpu_data = nullptr;
    out_data->out_flags2 = 0;

    if (extra->input->what_gpu != PF_GPU_Framework_METAL) {
        return PF_Err_NONE;
    }

    const PF_GPUDeviceSuite1* gpu_suite = nullptr;
    if (in_data->pica_basicP->AcquireSuite(kPFGPUDeviceSuite, kPFGPUDeviceSuiteVersion1,
            reinterpret_cast<const void**>(&gpu_suite)) != 0 || !gpu_suite) {
        return PF_Err_NONE;
    }

    PF_GPUDeviceInfo info{};
    PF_Err info_err = gpu_suite->GetDeviceInfo(in_data->effect_ref, extra->input->device_index, &info);
    in_data->pica_basicP->ReleaseSuite(kPFGPUDeviceSuite, kPFGPUDeviceSuiteVersion1);
    if (info_err != PF_Err_NONE || !info.devicePV) {
        return PF_Err_NONE;
    }

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)info.devicePV;
        if (!device) return PF_Err_NONE;

        std::string msl_src = GetTwitchMetalSource();
        NSString* ns_src = [[NSString alloc] initWithBytes:msl_src.data()
                                                    length:msl_src.size()
                                                  encoding:NSUTF8StringEncoding];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = YES;
#pragma clang diagnostic pop

        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:ns_src options:opts error:&error];
        if (!library) {
            LogMetalMsg("[Twitch Metal] Shader compilation failed: %s\n",
                        error ? [[error localizedDescription] UTF8String] : "unknown");
            return PF_Err_NONE;
        }

        auto* ctx = new (std::nothrow) MetalDeviceContext();
        if (!ctx) return PF_Err_OUT_OF_MEMORY;
        ctx->device_index = extra->input->device_index;
        ctx->total_vram_bytes = static_cast<size_t>([device recommendedMaxWorkingSetSize]);
        ctx->max_tg_mem_bytes = static_cast<size_t>([device maxThreadgroupMemoryLength]);
        if (ctx->max_tg_mem_bytes < 16384u) ctx->max_tg_mem_bytes = 16384u;

        for (int i = 0; i < MK_COUNT; ++i) {
            NSString* fn_name = [NSString stringWithUTF8String:kMetalKernelNames[i]];
            id<MTLFunction> fn = [library newFunctionWithName:fn_name];
            if (!fn) {
                LogMetalMsg("[Twitch Metal] Missing kernel function: %s\n", kMetalKernelNames[i]);
                delete ctx;
                return PF_Err_NONE;
            }
            NSError* pso_err = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&pso_err];
            if (!pso) {
                LogMetalMsg("[Twitch Metal] Pipeline creation failed (%s): %s\n",
                            kMetalKernelNames[i],
                            pso_err ? [[pso_err localizedDescription] UTF8String] : "unknown");
                delete ctx;
                return PF_Err_NONE;
            }
            ctx->pso[i] = pso;
        }

        extra->output->gpu_data = ctx;
        out_data->out_flags2 = PF_OutFlag2_SUPPORTS_GPU_RENDER_F32;
    }

    return PF_Err_NONE;
}

PF_Err SetdownGPUDevice(PF_InData*, PF_OutData*, PF_GPUDeviceSetdownExtra* extra) {
    if (extra && extra->input && extra->input->gpu_data) {
        @autoreleasepool {
            auto* ctx = static_cast<MetalDeviceContext*>(extra->input->gpu_data);
            delete ctx;
        }
    }
    return PF_Err_NONE;
}

bool CanRenderFrameOnGPU(
    void* gpu_data,
    int32_t in_w, int32_t in_h,
    int32_t out_w, int32_t out_h,
    const twitch::TwitchFrameState& st)
{
    auto* ctx = static_cast<MetalDeviceContext*>(gpu_data);
    if (!ctx) return false;
    if (out_w <= 0 || out_h <= 0 || in_w <= 0 || in_h <= 0) return true;

    if (out_w > 16384 || out_h > 16384) return false;
    const uint64_t out_pixels = static_cast<uint64_t>(out_w) * static_cast<uint64_t>(out_h);
    const uint64_t in_pixels  = static_cast<uint64_t>(in_w)  * static_cast<uint64_t>(in_h);
    if (out_pixels > 67108864ull) return false;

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
        temp_count = 1;
    } else {
        temp_count = 2;
    }

    if (temp_count > 0 && ctx->IsInOOMCooldown()) {
        return false;
    }

    if (ctx->total_vram_bytes > 0) {
        const uint64_t frame_total_bytes = (in_pixels + out_pixels + temp_count * out_pixels) * 16ull;
        if (frame_total_bytes > (static_cast<uint64_t>(ctx->total_vram_bytes) * 70ull) / 100ull) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Metal Kernel 编码调度器（整帧编码进单个 MTLCommandBuffer，Pass 间自动内存屏障）
// ============================================================================
struct MetalDispatcher {
    MetalDeviceContext* ctx = nullptr;
    id<MTLCommandBuffer> cmd_buf = nil;

    bool EncodePass(
        MetalKernelSlot slot,
        id<MTLBuffer> buf0, id<MTLBuffer> buf1, id<MTLBuffer> buf2,
        const void* params_ptr, size_t params_size, int params_idx,
        NSUInteger gx, NSUInteger gy, NSUInteger bx, NSUInteger by,
        size_t tg_mem_bytes = 0, bool bind_tg_mem = false)
    {
        if (!cmd_buf || !ctx->pso[slot]) return false;
        id<MTLComputeCommandEncoder> enc = [cmd_buf computeCommandEncoder];
        if (!enc) return false;

        [enc setComputePipelineState:ctx->pso[slot]];
        if (buf0) [enc setBuffer:buf0 offset:0 atIndex:0];
        if (buf1) [enc setBuffer:buf1 offset:0 atIndex:1];
        if (buf2) [enc setBuffer:buf2 offset:0 atIndex:2];
        [enc setBytes:params_ptr length:params_size atIndex:static_cast<NSUInteger>(params_idx)];
        if (bind_tg_mem) {
            size_t aligned = (tg_mem_bytes > 0) ? ((tg_mem_bytes + 15u) & ~size_t(15)) : 16u;
            [enc setThreadgroupMemoryLength:aligned atIndex:0];
        }
        MTLSize tgs = MTLSizeMake(gx, gy, 1);
        MTLSize tpt = MTLSizeMake(bx, by, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpt];
        [enc endEncoding];
        return true;
    }

    static void Calc2DGrid(int32_t w, int32_t h, NSUInteger bx, NSUInteger by, NSUInteger& gx, NSUInteger& gy) {
        gx = (static_cast<NSUInteger>(w) + bx - 1u) / bx;
        gy = (static_cast<NSUInteger>(h) + by - 1u) / by;
    }

    bool LaunchClearZero(void* dst, int32_t dst_rb, int32_t w, int32_t h) {
        MetalClearCopyParams p{ 0, dst_rb, w, h };
        NSUInteger gx = 0, gy = 0;
        Calc2DGrid(w, h, 16, 16, gx, gy);
        return EncodePass(MK_CLEAR_ZERO, (__bridge id<MTLBuffer>)dst, nil, nil, &p, sizeof(p), 1, gx, gy, 16, 16);
    }

    bool LaunchCopy(void* src, int32_t src_rb, void* dst, int32_t dst_rb, int32_t w, int32_t h) {
        MetalClearCopyParams p{ src_rb, dst_rb, w, h };
        NSUInteger gx = 0, gy = 0;
        Calc2DGrid(w, h, 16, 16, gx, gy);
        return EncodePass(MK_COPY_BGRA, (__bridge id<MTLBuffer>)src, (__bridge id<MTLBuffer>)dst, nil, &p, sizeof(p), 2, gx, gy, 16, 16);
    }

    bool LaunchStage1(
        void* src, int32_t src_rb, int32_t sw, int32_t sh,
        void* dst, int32_t dst_rb, int32_t dw, int32_t dh,
        const twitch::TwitchFrameState& st, bool output_premul)
    {
        MetalStage1Params p{};
        p.src_rb = src_rb; p.sw = sw; p.sh = sh;
        p.dst_rb = dst_rb; p.dw = dw; p.dh = dh;
        p.off_x = static_cast<float>(st.out_origin_x - st.in_origin_x);
        p.off_y = static_cast<float>(st.out_origin_y - st.in_origin_y);
        p.ox = st.scale_origin_x - static_cast<float>(st.out_origin_x);
        p.oy = st.scale_origin_y - static_cast<float>(st.out_origin_y);
        p.inv_s = st.inv_scale;
        p.dx0 = st.slide_dx[0]; p.dy0 = st.slide_dy[0];
        p.dx1 = st.slide_dx[1]; p.dy1 = st.slide_dy[1];
        p.dx2 = st.slide_dx[2]; p.dy2 = st.slide_dy[2];
        int32_t flags = 0;
        if (st.has_rgb_split) flags |= 1;
        if (st.has_scale || st.has_slide || st.out_origin_x != st.in_origin_x || st.out_origin_y != st.in_origin_y || dw != sw || dh != sh) flags |= 2;
        if (st.has_light) flags |= 4;
        if (st.has_color) flags |= 8;
        if (output_premul) flags |= 16;
        p.flags = flags;
        p.light_m = st.light_mult;
        p.cr = st.color_rgb[0]; p.cg = st.color_rgb[1]; p.cb = st.color_rgb[2]; p.camt = st.color_amount;
        p.bmode = twitch::Stage1BorderMode(st.border_mode);

        NSUInteger gx = 0, gy = 0;
        Calc2DGrid(dw, dh, 16, 16, gx, gy);
        return EncodePass(MK_STAGE1_TWITCH, (__bridge id<MTLBuffer>)src, (__bridge id<MTLBuffer>)dst, nil, &p, sizeof(p), 2, gx, gy, 16, 16);
    }

    bool LaunchStage2(
        void* src, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, const twitch::TwitchFrameState& st, bool out_premul)
    {
        MetalStage2Params p{};
        p.src_rb = src_rb; p.dst_rb = dst_rb; p.w = w; p.h = h;
        p.ox = st.scale_origin_x - static_cast<float>(st.out_origin_x);
        p.oy = st.scale_origin_y - static_cast<float>(st.out_origin_y);
        p.rmin = (std::min)(st.scale_mb_min, st.scale_mb_max);
        p.rmax = (std::max)(st.scale_mb_min, st.scale_mb_max);
        p.out_premul = out_premul ? 1 : 0;
        p.bmode = twitch::Stage2BorderMode(st.border_mode);

        NSUInteger gx = 0, gy = 0;
        Calc2DGrid(w, h, 16, 16, gx, gy);
        return EncodePass(MK_STAGE2_CRASH_ZOOM, (__bridge id<MTLBuffer>)src, (__bridge id<MTLBuffer>)dst, nil, &p, sizeof(p), 2, gx, gy, 16, 16);
    }

    bool LaunchStage3(
        void* src, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, const twitch::TwitchFrameState& st, bool out_premul)
    {
        MetalStage3Params p{};
        p.src_rb = src_rb; p.dst_rb = dst_rb; p.w = w; p.h = h;
        p.dx0 = st.slide_mb_dx[0]; p.dy0 = st.slide_mb_dy[0];
        p.dx1 = st.slide_mb_dx[1]; p.dy1 = st.slide_mb_dy[1];
        p.dx2 = st.slide_mb_dx[2]; p.dy2 = st.slide_mb_dy[2];
        p.split = st.has_rgb_split ? 1 : 0;
        p.out_premul = out_premul ? 1 : 0;
        p.bmode = twitch::Stage3BorderMode(st.border_mode);

        NSUInteger gx = 0, gy = 0;
        Calc2DGrid(w, h, 16, 16, gx, gy);
        return EncodePass(MK_STAGE3_DIR_BLUR, (__bridge id<MTLBuffer>)src, (__bridge id<MTLBuffer>)dst, nil, &p, sizeof(p), 2, gx, gy, 16, 16);
    }

    bool LaunchHoldoutPrep(
        void* src, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, float holdout, float sharp, bool in_premul, bool to_linear)
    {
        MetalHoldoutParams p{};
        p.src_rb = src_rb; p.dst_rb = dst_rb; p.w = w; p.h = h;
        p.holdout = holdout; p.sharp = sharp;
        p.in_premul = in_premul ? 1 : 0;
        p.to_linear = to_linear ? 1 : 0;

        NSUInteger gx = 0, gy = 0;
        Calc2DGrid(w, h, 16, 16, gx, gy);
        return EncodePass(MK_STAGE4_HOLDOUT_PREP, (__bridge id<MTLBuffer>)src, (__bridge id<MTLBuffer>)dst, nil, &p, sizeof(p), 2, gx, gy, 16, 16);
    }

    bool LaunchTentBlurH(
        void* src, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, float radius, int32_t bmode)
    {
        MetalBlurParams p{ src_rb, dst_rb, w, h, radius, bmode };
        int32_t M = (radius > 1e-5f) ? (static_cast<int32_t>(std::floor(radius)) + 1) : 0;
        size_t smem = (M > 0 && M <= 128) ? static_cast<size_t>(128 + 2 * M) * 16u : 16u;
        NSUInteger gx = (static_cast<NSUInteger>(w) + 127u) / 128u;
        NSUInteger gy = static_cast<NSUInteger>(h);
        return EncodePass(MK_STAGE4_TENT_BLUR_H, (__bridge id<MTLBuffer>)src, (__bridge id<MTLBuffer>)dst, nil,
                          &p, sizeof(p), 2, gx, gy, 128, 1, smem, true);
    }

    bool LaunchTentBlurV(
        void* src, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, float radius, int32_t bmode)
    {
        MetalBlurParams p{ src_rb, dst_rb, w, h, radius, bmode };
        int32_t M = static_cast<int32_t>(std::floor(radius)) + 1;
        size_t smem = static_cast<size_t>(32 + 2 * M) * 256u;
        // Metal 硬件 Threadgroup Memory 通常为 32KB (M <= 48)，留安全余量 M <= 44 且实测不超过设备上限
        if (M <= 44 && smem <= ctx->max_tg_mem_bytes) {
            NSUInteger gx = (static_cast<NSUInteger>(w) + 15u) / 16u;
            NSUInteger gy = (static_cast<NSUInteger>(h) + 31u) / 32u;
            return EncodePass(MK_STAGE4_TENT_BLUR_V_SMEM, (__bridge id<MTLBuffer>)src, (__bridge id<MTLBuffer>)dst, nil,
                              &p, sizeof(p), 2, gx, gy, 16, 16, smem, true);
        } else {
            NSUInteger gx = 0, gy = 0;
            Calc2DGrid(w, h, 16, 16, gx, gy);
            return EncodePass(MK_STAGE4_TENT_BLUR_V_GLOBAL, (__bridge id<MTLBuffer>)src, (__bridge id<MTLBuffer>)dst, nil,
                              &p, sizeof(p), 2, gx, gy, 16, 16);
        }
    }

    bool LaunchLensBlur(
        void* src_lin, int32_t src_rb, void* dst, int32_t dst_rb,
        int32_t w, int32_t h, float radius, int32_t bmode)
    {
        MetalBlurParams p{ src_rb, dst_rb, w, h, radius, bmode };
        int32_t ir = static_cast<int32_t>(std::ceil(radius)) + 1;
        size_t tw = static_cast<size_t>(16 + 2 * ir);
        size_t smem = tw * tw * 16u;
        if (radius <= 10.0f && smem <= ctx->max_tg_mem_bytes) {
            NSUInteger gx = 0, gy = 0;
            Calc2DGrid(w, h, 16, 16, gx, gy);
            return EncodePass(MK_STAGE4_LENS_BLUR_DISC, (__bridge id<MTLBuffer>)src_lin, (__bridge id<MTLBuffer>)dst, nil,
                              &p, sizeof(p), 2, gx, gy, 16, 16, smem, true);
        } else {
            NSUInteger gx = 0, gy = 0;
            Calc2DGrid(w, h, 16, 16, gx, gy);
            return EncodePass(MK_STAGE4_LENS_BLUR_VOGEL, (__bridge id<MTLBuffer>)src_lin, (__bridge id<MTLBuffer>)dst, nil,
                              &p, sizeof(p), 2, gx, gy, 16, 16);
        }
    }

    bool LaunchJoinBlur(
        void* orig, int32_t orig_rb, void* blur, int32_t blur_rb,
        void* dst, int32_t dst_rb, int32_t w, int32_t h, const twitch::TwitchFrameState& st)
    {
        MetalJoinBlurParams p{};
        p.orig_rb = orig_rb; p.blur_rb = blur_rb; p.dst_rb = dst_rb;
        p.w = w; p.h = h;
        p.br = st.blur_boost * st.blur_tint[0];
        p.bg = st.blur_boost * st.blur_tint[1];
        p.bb = st.blur_boost * st.blur_tint[2];
        p.mode = st.blur_transfer_mode;
        p.opacity = st.blur_opacity;

        NSUInteger gx = 0, gy = 0;
        Calc2DGrid(w, h, 16, 16, gx, gy);
        return EncodePass(MK_STAGE5_JOIN_BLUR, (__bridge id<MTLBuffer>)orig, (__bridge id<MTLBuffer>)blur, (__bridge id<MTLBuffer>)dst,
                          &p, sizeof(p), 3, gx, gy, 16, 16);
    }
};

// ============================================================================
// 全管线驻留 Metal 显存执行 RenderTwitchGPU（0~2 块临时显存乒乓复用）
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
    auto* ctx = static_cast<MetalDeviceContext*>(extra->input->gpu_data);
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
    if (err != PF_Err_NONE || !dev_info.command_queuePV) return err ? err : PF_Err_INTERNAL_STRUCT_DAMAGED;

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

    auto vram_res = ctx->AcquireTempBudget(est_temp_bytes);

    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)dev_info.command_queuePV;
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        if (!cmd_buf) return PF_Err_INTERNAL_STRUCT_DAMAGED;

        MetalDispatcher disp{};
        disp.ctx = ctx;
        disp.cmd_buf = cmd_buf;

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

        auto finish_cmd = [&](bool wait_for_temps) -> PF_Err {
            [cmd_buf commit];
            if (wait_for_temps) {
                // 使用了临时 GPUWorld 时等待执行完毕再释放，杜绝 MFR 并发下池块提前复用竞态
                [cmd_buf waitUntilCompleted];
            }
            if ([cmd_buf error] != nil) {
                LogMetalMsg("[Twitch Metal] CommandBuffer error: %s\n",
                            [[[cmd_buf error] localizedDescription] UTF8String]);
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            }
            return PF_Err_NONE;
        };

        // 1. Show Twitch Only 无触发（0 临时显存）
        if (st.show_twitch_only && !st.is_twitch_active) {
            if (!disp.LaunchClearZero(out_dev_ptr, out_rb, dw, dh)) return PF_Err_INTERNAL_STRUCT_DAMAGED;
            return finish_cmd(false);
        }

        // 2. 恒等直通（0 临时显存）
        if (st.is_identity()) {
            if (!disp.LaunchCopy(in_dev_ptr, in_rb, out_dev_ptr, out_rb, dw, dh)) return PF_Err_INTERNAL_STRUCT_DAMAGED;
            return finish_cmd(false);
        }

        // 3. 仅有 Stage 1（0 临时显存，异步零等待提交）
        if (!has_post) {
            if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, out_dev_ptr, out_rb, dw, dh, st, false))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            return finish_cmd(false);
        }

        PF_RationalScale par = output_world->pix_aspect_ratio;
        if (par.num <= 0 || par.den == 0) { par.num = 1; par.den = 1; }

        const bool can_scratch_out = (out_dev_ptr != in_dev_ptr);
        MetalTempWorld bufA, bufB;

        // 4. 无 Blur（仅 Stage 1 + Stage 2 / Stage 3）：最多 1 块临时显存
        if (!st.has_blur) {
            if (!bufA.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, queue)) {
                return PF_Err_OUT_OF_MEMORY;
            }
            if (st.has_scale_mb && st.has_slide_mb) {
                if (can_scratch_out) {
                    if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, out_dev_ptr, out_rb, dw, dh, st, true))
                        return PF_Err_INTERNAL_STRUCT_DAMAGED;
                    if (!disp.LaunchStage2(out_dev_ptr, out_rb, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true))
                        return PF_Err_INTERNAL_STRUCT_DAMAGED;
                    if (!disp.LaunchStage3(bufA.dev_ptr, bufA.rowbytes, out_dev_ptr, out_rb, dw, dh, st, false))
                        return PF_Err_INTERNAL_STRUCT_DAMAGED;
                    return finish_cmd(true);
                } else {
                    if (!bufB.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, queue))
                        return PF_Err_OUT_OF_MEMORY;
                    if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true))
                        return PF_Err_INTERNAL_STRUCT_DAMAGED;
                    if (!disp.LaunchStage2(bufA.dev_ptr, bufA.rowbytes, bufB.dev_ptr, bufB.rowbytes, dw, dh, st, true))
                        return PF_Err_INTERNAL_STRUCT_DAMAGED;
                    if (!disp.LaunchStage3(bufB.dev_ptr, bufB.rowbytes, out_dev_ptr, out_rb, dw, dh, st, false))
                        return PF_Err_INTERNAL_STRUCT_DAMAGED;
                    return finish_cmd(true);
                }
            }
            if (!disp.LaunchStage1(in_dev_ptr, in_rb, sw, sh, bufA.dev_ptr, bufA.rowbytes, dw, dh, st, true))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            bool ok = st.has_scale_mb
                ? disp.LaunchStage2(bufA.dev_ptr, bufA.rowbytes, out_dev_ptr, out_rb, dw, dh, st, false)
                : disp.LaunchStage3(bufA.dev_ptr, bufA.rowbytes, out_dev_ptr, out_rb, dw, dh, st, false);
            if (!ok) return PF_Err_INTERNAL_STRUCT_DAMAGED;
            return finish_cmd(true);
        }

        // 5. 含 Blur：最多 1~2 块临时显存乒乓复用
        if (!bufA.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, queue)) {
            return PF_Err_OUT_OF_MEMORY;
        }

        const bool mode_none = (st.blur_transfer_mode == BLUR_MODE_NONE);
        const bool do_lens   = st.use_lens_blur && (st.blur_lens_radius > 0.1f);
        const bool do_glow_h = !st.use_lens_blur && (st.blur_rx > 1e-5f);
        const bool do_glow_v = !st.use_lens_blur && (st.blur_ry > 1e-5f);
        const bool stage1_is_passthrough =
            !has_mb && !st.has_scale && !st.has_slide && !st.has_light && !st.has_color &&
            (sw == dw) && (sh == dh) && (st.in_origin_x == st.out_origin_x) && (st.in_origin_y == st.out_origin_y);

        // 5a. 纯 Blur 直通路径（仅 1 块临时显存 bufA）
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
            if (!disp.LaunchJoinBlur(in_dev_ptr, in_rb, blur_res_p, blur_res_rb, out_dev_ptr, out_rb, dw, dh, st))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            return finish_cmd(true);
        }

        // 5b. BLUR_MODE_NONE（仅 1 块临时显存 bufA + out_dev_ptr 乒乓）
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
            if (!disp.LaunchJoinBlur(cur_p, cur_rb, cur_p, cur_rb, out_dev_ptr, out_rb, dw, dh, st))
                return PF_Err_INTERNAL_STRUCT_DAMAGED;
            return finish_cmd(true);
        }

        // 5c. 常规混合模式 (mode != NONE)：orig 驻留 bufA，bufB + out_dev_ptr 做 Stage 4 乒乓（最多 2 块临时显存）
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
                if (!bufB.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, queue))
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
                if (!bufB.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, queue))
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

        if (!bufB.Allocate(gpu_suite, in_data->effect_ref, dev_idx, dw, dh, par, ctx, queue)) {
            return PF_Err_OUT_OF_MEMORY;
        }

        void* orig_p = bufA.dev_ptr;
        int32_t orig_rb = bufA.rowbytes;
        void* blur_res_p = nullptr;
        int32_t blur_res_rb = 0;

        if (st.use_lens_blur) {
            if (do_lens) {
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

        if (!disp.LaunchJoinBlur(orig_p, orig_rb, blur_res_p, blur_res_rb, out_dev_ptr, out_rb, dw, dh, st)) {
            return PF_Err_INTERNAL_STRUCT_DAMAGED;
        }
        return finish_cmd(true);
    }
}

} // namespace twitch_gpu

#endif // __APPLE__
