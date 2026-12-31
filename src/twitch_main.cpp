// Twitch MFR + GPU Accelerated After Effects Plugin 主入口
// 支持：AE SmartFX、8/16/32bpc CPU 多帧渲染 (MFR)、Windows CUDA/OpenCL 与 macOS Metal 原生 GPU 加速

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define TWITCH_EXPORT __declspec(dllexport)
#else
#define TWITCH_EXPORT __attribute__((visibility("default")))
#endif

#include "ae_abi.h"
#include "twitch_params.h"
#include "twitch_engine.h"
#include "twitch_cpu.h"
#include "twitch_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>

namespace {

// 与 twitch_pipl.bin 中的 eVER / eGLO / eGL2 严格逐比特一致
constexpr A_u_long     kPluginVersion = MakePFVersion(2, 0, 0, 0, 0); // 0x00100000
constexpr PF_OutFlags  kOutFlags =
    PF_OutFlag_WIDE_TIME_INPUT       |
    PF_OutFlag_NON_PARAM_VARY        |
    PF_OutFlag_I_EXPAND_BUFFER       |
    PF_OutFlag_SEND_UPDATE_PARAMS_UI |
    PF_OutFlag_DEEP_COLOR_AWARE      |
    PF_OutFlag_USE_OUTPUT_EXTENT;                                      // 0x06080206

constexpr PF_OutFlags2 kOutFlags2 =
    PF_OutFlag2_PARAM_GROUP_START_COLLAPSED_FLAG |
    PF_OutFlag2_SUPPORTS_SMART_RENDER            |
    PF_OutFlag2_FLOAT_COLOR_AWARE                |
    PF_OutFlag2_SUPPORTS_GPU_RENDER_F32          |
    PF_OutFlag2_SUPPORTS_THREADED_RENDERING;                           // 0x0A001408

constexpr A_long kCheckoutInputID     = 0;
constexpr A_long kCheckoutFullInputID = 1;

struct PreRenderFrameData {
    twitch::TwitchFrameState state;
    A_long input_checkout_id = kCheckoutInputID;
};

static void DeletePreRenderFrameData(void* p) {
    delete static_cast<PreRenderFrameData*>(p);
}

inline PF_LRect UnionLRect(const PF_LRect& a, const PF_LRect& b) {
    const bool a_empty = (a.right <= a.left || a.bottom <= a.top);
    const bool b_empty = (b.right <= b.left || b.bottom <= b.top);
    if (a_empty) return b;
    if (b_empty) return a;
    PF_LRect r{};
    r.left   = (std::min)(a.left,   b.left);
    r.top    = (std::min)(a.top,    b.top);
    r.right  = (std::max)(a.right,  b.right);
    r.bottom = (std::max)(a.bottom, b.bottom);
    return r;
}

inline PF_LRect IntersectLRect(const PF_LRect& a, const PF_LRect& b) {
    PF_LRect r{};
    r.left   = (std::max)(a.left,   b.left);
    r.top    = (std::max)(a.top,    b.top);
    r.right  = (std::min)(a.right,  b.right);
    r.bottom = (std::min)(a.bottom, b.bottom);
    if (r.right < r.left) r.right = r.left;
    if (r.bottom < r.top) r.bottom = r.top;
    return r;
}

static PF_Err HandleAbout(PF_InData*, PF_OutData* out_data) {
    if (out_data) {
        std::snprintf(
            out_data->return_msg,
            sizeof(out_data->return_msg),
#ifdef __APPLE__
            "Twitch 2.0 (MFR + Metal GPU Accelerated)\r"
#else
            "Twitch 2.0 (MFR + CUDA/OpenCL GPU Accelerated)\r"
#endif
            "Full 6-operator procedural glitch/twitch engine.\r"
            "Supports Multi-Frame Rendering & 8/16/32bpc + GPU F32.");
    }
    return PF_Err_NONE;
}

static PF_Err HandleGlobalSetup(PF_InData*, PF_OutData* out_data) {
    if (!out_data) return PF_Err_BAD_CALLBACK_PARAM;
    out_data->my_version = kPluginVersion;
    out_data->out_flags  = kOutFlags;
    out_data->out_flags2 = kOutFlags2;
    return PF_Err_NONE;
}

static PF_Err HandleParamsSetup(PF_InData* in_data, PF_OutData* out_data) {
    if (!in_data || !out_data) return PF_Err_BAD_CALLBACK_PARAM;
    return ae_param_util::RegisterAllTwitchParams(in_data, out_data);
}

// 1:1 复刻原版 sub_18000CC10 + sub_18006CB80：
// 根据“启用”中的 6 个算子复选框实时高亮/置灰“效果控制”中对应分组标题及其全部子控件
static PF_Err HandleUpdateParamsUI(PF_InData* in_data, PF_OutData*, PF_ParamDef* params[]) {
    if (!in_data || !params || !in_data->pica_basicP || !in_data->pica_basicP->AcquireSuite) {
        return PF_Err_NONE;
    }

    const PF_ParamUtilsSuite2* utils_suite = nullptr;
    int32_t acquired_ver = 0;
    if (in_data->pica_basicP->AcquireSuite(
            kPFParamUtilsSuite, kPFParamUtilsSuiteVersion2,
            reinterpret_cast<const void**>(&utils_suite)) == 0 && utils_suite)
    {
        acquired_ver = kPFParamUtilsSuiteVersion2;
    } else if (in_data->pica_basicP->AcquireSuite(
            kPFParamUtilsSuite, kPFParamUtilsSuiteVersion3,
            reinterpret_cast<const void**>(&utils_suite)) == 0 && utils_suite)
    {
        acquired_ver = kPFParamUtilsSuiteVersion3;
    }
    if (!utils_suite || !utils_suite->PF_UpdateParamUI) {
        return PF_Err_NONE;
    }

    struct Releaser {
        SPBasicSuite* basic;
        int32_t ver;
        ~Releaser() {
            if (basic && basic->ReleaseSuite && ver > 0) {
                basic->ReleaseSuite(kPFParamUtilsSuite, ver);
            }
        }
    } releaser{ in_data->pica_basicP, acquired_ver };

    auto set_group_enabled = [&](PF_ParamIndex toggle_idx, PF_ParamIndex first_idx, PF_ParamIndex last_idx) {
        if (!params[toggle_idx]) return;
        const bool enabled = (params[toggle_idx]->u.bd.value != 0);
        for (PF_ParamIndex i = first_idx; i <= last_idx; ++i) {
            if (!params[i]) continue;
            const bool cur_disabled = (params[i]->ui_flags & PF_PUI_DISABLED) != 0;
            if (cur_disabled == !enabled) continue; // 状态未变不重复刷新
            PF_ParamDef def = *params[i];
            if (enabled) def.ui_flags &= ~PF_PUI_DISABLED;
            else         def.ui_flags |=  PF_PUI_DISABLED;
            utils_suite->PF_UpdateParamUI(in_data->effect_ref, i, &def);
        }
    };

    // 严格对应原版 sub_18000CC10 的 6 组联动（含分组头与组内全部子参数）
    set_group_enabled(PARAM_ENABLE_BLUR,  PARAM_BLUR_GROUP_START,  PARAM_BLUR_SEED);
    set_group_enabled(PARAM_ENABLE_COLOR, PARAM_COLOR_GROUP_START, PARAM_COLOR_SEED);
    set_group_enabled(PARAM_ENABLE_LIGHT, PARAM_LIGHT_GROUP_START, PARAM_LIGHT_SEED);
    set_group_enabled(PARAM_ENABLE_SCALE, PARAM_SCALE_GROUP_START, PARAM_SCALE_SEED);
    set_group_enabled(PARAM_ENABLE_SLIDE, PARAM_SLIDE_GROUP_START, PARAM_SLIDE_SEED);
    set_group_enabled(PARAM_ENABLE_TIME,  PARAM_TIME_GROUP_START,  PARAM_TIME_SEED);

    return PF_Err_NONE;
}

static PF_Err HandleSmartPreRender(PF_InData* in_data, PF_OutData*, PF_PreRenderExtra* extra) {
    if (!in_data || !extra || !extra->input || !extra->output || !extra->cb) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }

    // 1. 线程安全签出全部参数（含上一帧快门参数，保证动画期间 Slide/Scale 运动模糊与原版一致）
    TwitchParams params{};
    PF_Err err = ae_param_util::CheckoutAllTwitchParams(in_data, params);
    if (err != PF_Err_NONE) return err;

    twitch::PrevFrameParams prev_p{};
    ae_param_util::CheckoutPrevTwitchParams(
        in_data, params, prev_p.amount, prev_p.slide_amount, prev_p.scale_amount, prev_p.randomize_minimum);

    const double ds_x = (in_data->downsample_x.den > 0)
        ? (static_cast<double>(in_data->downsample_x.num) / static_cast<double>(in_data->downsample_x.den))
        : 1.0;
    const double ds_y = (in_data->downsample_y.den > 0)
        ? (static_cast<double>(in_data->downsample_y.num) / static_cast<double>(in_data->downsample_y.den))
        : 1.0;
    // 严格对应原版 0x18006c8a0 / 0x18006c8d0：优先使用 local_time_step（时间重映射/不同帧率图层下精确对齐）
    const A_long lts = (in_data->local_time_step > 0) ? in_data->local_time_step : in_data->time_step;
    const double fps = (lts > 0)
        ? (static_cast<double>(in_data->time_scale) / static_cast<double>(lts))
        : 30.0;
    const double cur_frame = (lts > 0)
        ? (static_cast<double>(in_data->current_time) / static_cast<double>(lts))
        : 0.0;

    // 严格对应原版 0x18006ce80 (line 209) & 0x18006eb60：以完整图层逻辑尺寸（截断取整）计算位移幅度与缩放中心
    const int32_t full_w = (std::max)(1, static_cast<int32_t>(static_cast<double>(in_data->width) * ds_x));
    const int32_t full_h = (std::max)(1, static_cast<int32_t>(static_cast<double>(in_data->height) * ds_y));

    // 2. 计算确定性帧状态与 Time 算子采样时刻
    twitch::TwitchFrameState final_state = twitch::ComputeTwitchState(
        params, cur_frame, fps, full_w, full_h, ds_x, ds_y, &prev_p);
    A_long sample_time = in_data->current_time;
    if (params.enable_time && final_state.time_offset_frames != 0) {
        sample_time = twitch::ComputeFoldedSampleTime(
            in_data->current_time, lts, in_data->total_time, final_state.time_offset_frames);
    }

    // 3. 签出源图层（严格对齐原版 AE_SmartPreRender 0x18006ce80 + Twitch_GetRect 0x18000d0f0）
    const PF_LRect out_req_rect = extra->input->output_request.rect;
    PF_RenderRequest req = extra->input->output_request;
    req.channel_mask = PF_ChannelMask_ARGB;
    req.preserve_rgb_of_zero_alpha = 0;

    const bool needs_full_source =
        final_state.is_twitch_active &&
        (final_state.has_scale || final_state.has_scale_mb ||
         final_state.has_slide || final_state.has_slide_mb ||
         final_state.has_blur  || (params.border == BORDER_EXPAND));

    if (needs_full_source) {
        // 取 output_request 与完整逻辑图层 [0,0,full_w,full_h] 的并集，避免把上游外扩请求裁小
        PF_LRect full_layer_rect{ 0, 0, full_w, full_h };
        req.rect = UnionLRect(out_req_rect, full_layer_rect);
    }

    A_long active_checkout_id = kCheckoutInputID;
    PF_CheckoutResult in_result{};
    err = extra->cb->checkout_layer(
        in_data->effect_ref,
        PARAM_INPUT,
        kCheckoutInputID,
        &req,
        sample_time,
        in_data->time_step,
        in_data->time_scale,
        &in_result);
    if (err != PF_Err_NONE) return err;

    // 若上游图层实际边界更大（如前置 Grow Bounds / Motion Tile / 外扩滤镜 / 形状文字层）且需要几何采样，
    // 必须使用独立的 checkout_idL (kCheckoutFullInputID) 进行二次签出，严禁复用 kCheckoutInputID 触发 AE (78 :: 7)！
    if (needs_full_source &&
        (in_result.max_result_rect.left   < in_result.result_rect.left   ||
         in_result.max_result_rect.top    < in_result.result_rect.top    ||
         in_result.max_result_rect.right  > in_result.result_rect.right  ||
         in_result.max_result_rect.bottom > in_result.result_rect.bottom))
    {
        const int64_t max_w = static_cast<int64_t>(in_result.max_result_rect.right)  - static_cast<int64_t>(in_result.max_result_rect.left);
        const int64_t max_h = static_cast<int64_t>(in_result.max_result_rect.bottom) - static_cast<int64_t>(in_result.max_result_rect.top);
        // 仅在上游外扩画幅处于安全边界内时才签出完整 max_result_rect，避免上游无限平面撑爆内存/显存
        if (max_w > 0 && max_h > 0 && max_w <= 16384 && max_h <= 16384 &&
            static_cast<uint64_t>(max_w) * static_cast<uint64_t>(max_h) <= 67108864ull)
        {
            PF_RenderRequest full_req = req;
            full_req.rect = in_result.max_result_rect;
            PF_CheckoutResult full_res{};
            PF_Err err2 = extra->cb->checkout_layer(
                in_data->effect_ref,
                PARAM_INPUT,
                kCheckoutFullInputID,
                &full_req,
                sample_time,
                in_data->time_step,
                in_data->time_scale,
                &full_res);
            if (err2 != PF_Err_NONE) return err2;
            in_result = full_res;
            active_checkout_id = kCheckoutFullInputID;
        }
    }

    // 4. 计算输出边界（1:1 对齐原版 AE_SmartPreRender 0x18006CE80 + Twitch_GetRect 0x18000D0F0）
    // 对任意矩形按 Slide / Scale / SlideMB / Blur 外扩；若非 Expand 且越出 source_max_rect 则退回原矩形
    auto expand_rect_exact = [&](const PF_LRect& base_r, const PF_LRect& bound_r, bool allow_overflow) -> PF_LRect {
        if (!final_state.is_twitch_active || base_r.right <= base_r.left || base_r.bottom <= base_r.top) {
            return base_r;
        }
        double l = static_cast<double>(base_r.left);
        double r = static_cast<double>(base_r.right);
        double t = static_cast<double>(base_r.top);
        double b = static_cast<double>(base_r.bottom);

        if (final_state.has_slide) {
            double max_dx = 0.0, min_dx = 0.0, max_dy = 0.0, min_dy = 0.0;
            const int cnt = final_state.has_rgb_split ? 3 : 1;
            for (int c = 0; c < cnt; ++c) {
                max_dx = (std::max)(max_dx, static_cast<double>(final_state.slide_dx[c]));
                min_dx = (std::min)(min_dx, static_cast<double>(final_state.slide_dx[c]));
                max_dy = (std::max)(max_dy, static_cast<double>(final_state.slide_dy[c]));
                min_dy = (std::min)(min_dy, static_cast<double>(final_state.slide_dy[c]));
            }
            l -= max_dx;
            r -= min_dx;
            t -= max_dy;
            b -= min_dy;
        }

        // 严格对应原版 sub_18000D0F0：Scale MB 时 scale_mb_min 与 scale_mb_max 均基于原始 (l,r,t,b) 计算，不叠乘两次
        const double base_inv_sc = final_state.has_scale_mb
            ? static_cast<double>(final_state.scale_mb_min)
            : (final_state.has_scale ? static_cast<double>(final_state.inv_scale) : 1.0);
        if (base_inv_sc > 0.0 && base_inv_sc < 1.0) {
            const double ox = static_cast<double>(final_state.scale_origin_x);
            const double oy = static_cast<double>(final_state.scale_origin_y);
            const double s1 = 1.0 / base_inv_sc;
            double sl  = (l - ox) * s1 + ox;
            double sr  = (r - ox) * s1 + ox;
            double st_ = (t - oy) * s1 + oy;
            double sb  = (b - oy) * s1 + oy;
            if (final_state.has_scale_mb && final_state.scale_mb_max > 0.0f) {
                const double s2 = 1.0 / static_cast<double>(final_state.scale_mb_max);
                sl  = (std::min)(sl,  (l - ox) * s2 + ox);
                sr  = (std::max)(sr,  (r - ox) * s2 + ox);
                st_ = (std::min)(st_, (t - oy) * s2 + oy);
                sb  = (std::max)(sb,  (b - oy) * s2 + oy);
            }
            l = (std::min)(l, sl);
            r = (std::max)(r, sr);
            t = (std::min)(t, st_);
            b = (std::max)(b, sb);
        }

        double mb_x = 0.0, mb_y = 0.0;
        if (final_state.has_slide_mb) {
            // 严格对应原版 0x180068E80 (orig_decompiled.c:2300-2366)：ceil(|dx|*0.5) + 1
            const int cnt = final_state.has_rgb_split ? 3 : 1;
            for (int c = 0; c < cnt; ++c) {
                mb_x = (std::max)(mb_x, std::ceil(std::fabs(static_cast<double>(final_state.slide_mb_dx[c])) * 0.5) + 1.0);
                mb_y = (std::max)(mb_y, std::ceil(std::fabs(static_cast<double>(final_state.slide_mb_dy[c])) * 0.5) + 1.0);
            }
        }
        double bx = mb_x + (final_state.has_blur ? static_cast<double>(final_state.blur_rx) : 0.0);
        double by = mb_y + (final_state.has_blur ? static_cast<double>(final_state.blur_ry) : 0.0);
        l -= bx; r += bx;
        t -= by; b += by;

        if (!allow_overflow &&
            (l < static_cast<double>(bound_r.left) || r > static_cast<double>(bound_r.right) ||
             t < static_cast<double>(bound_r.top)  || b > static_cast<double>(bound_r.bottom)))
        {
            return base_r;
        }
        PF_LRect out_r{};
        out_r.left   = static_cast<A_long>(std::floor(l));
        out_r.top    = static_cast<A_long>(std::floor(t));
        out_r.right  = static_cast<A_long>(std::ceil(r));
        out_r.bottom = static_cast<A_long>(std::ceil(b));
        return out_r;
    };

    const bool is_expand = (params.border == BORDER_EXPAND);
    const PF_LRect src_max = in_result.max_result_rect;
    PF_LRect max_out = expand_rect_exact(src_max, src_max, is_expand);
    PF_LRect req_clamped = IntersectLRect(out_req_rect, src_max);
    PF_LRect res_out = expand_rect_exact(req_clamped, src_max, is_expand);
    res_out = IntersectLRect(res_out, max_out);

    extra->output->max_result_rect = max_out;
    extra->output->result_rect = res_out;
    extra->output->solid = 0;

    // 当输出超出 AE 请求矩形时，必须声明 RETURNS_EXTRA_PIXELS（原版 0x18006D535 & FLT.dll 0x18004CDC5）
    if (res_out.right > res_out.left && res_out.bottom > res_out.top &&
        (res_out.left < out_req_rect.left || res_out.top < out_req_rect.top ||
         res_out.right > out_req_rect.right || res_out.bottom > out_req_rect.bottom))
    {
        extra->output->flags |= PF_RenderOutputFlag_RETURNS_EXTRA_PIXELS;
    }

    // 6. 保存只读帧状态及实际生效的 checkout_id 供 SmartRender / SmartRenderGPU 线程安全消费
    auto* fdata = new (std::nothrow) PreRenderFrameData{ final_state, active_checkout_id };
    if (!fdata) return PF_Err_OUT_OF_MEMORY;
    extra->output->pre_render_data = fdata;
    extra->output->delete_pre_render_data_func = DeletePreRenderFrameData;

    // 7. 当 AE 提供有效 GPU 设备且显存准入评估通过时声明允许走原生 GPU 渲染；
    //    显存吃紧或超大规模外扩画幅时主动留给 CPU 稳健渲染，彻底避免弹窗报“显存不足”
    const int32_t in_w  = (std::max)(0, static_cast<int32_t>(in_result.result_rect.right  - in_result.result_rect.left));
    const int32_t in_h  = (std::max)(0, static_cast<int32_t>(in_result.result_rect.bottom - in_result.result_rect.top));
    const int32_t out_w = (std::max)(0, static_cast<int32_t>(res_out.right - res_out.left));
    const int32_t out_h = (std::max)(0, static_cast<int32_t>(res_out.bottom - res_out.top));
    if (extra->input->what_gpu != PF_GPU_Framework_NONE &&
        extra->input->gpu_data != nullptr &&
        twitch_gpu::CanRenderFrameOnGPU(extra->input->gpu_data, in_w, in_h, out_w, out_h, final_state))
    {
        extra->output->flags |= PF_RenderOutputFlag_GPU_RENDER_POSSIBLE;
    }

    return PF_Err_NONE;
}

static PF_Err HandleSmartRenderCPU(PF_InData* in_data, PF_OutData*, PF_SmartRenderExtra* extra) {
    if (!in_data || !extra || !extra->input || !extra->cb) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    auto* fdata = static_cast<PreRenderFrameData*>(extra->input->pre_render_data);
    if (!fdata) return PF_Err_INTERNAL_STRUCT_DAMAGED;

    const A_long checkout_id = fdata->input_checkout_id;
    PF_EffectWorld* input_world = nullptr;
    PF_EffectWorld* output_world = nullptr;
    PF_Err err = extra->cb->checkout_layer_pixels(in_data->effect_ref, checkout_id, &input_world);
    if (err != PF_Err_NONE) return err;

    struct CheckinGuard {
        PF_SmartRenderCallbacks* cb;
        PF_ProgPtr ref;
        A_long id;
        ~CheckinGuard() {
            if (cb && cb->checkin_layer_pixels) cb->checkin_layer_pixels(ref, id);
        }
    } guard{ extra->cb, in_data->effect_ref, checkout_id };

    err = extra->cb->checkout_output(in_data->effect_ref, &output_world);
    if (err != PF_Err_NONE || !output_world) return err ? err : PF_Err_INTERNAL_STRUCT_DAMAGED;

    // 空源图层时清零输出
    if (!input_world || !input_world->data || input_world->width <= 0 || input_world->height <= 0) {
        if (output_world->data && output_world->height > 0 && output_world->rowbytes > 0) {
            for (int32_t y = 0; y < output_world->height; ++y) {
                std::memset(reinterpret_cast<uint8_t*>(output_world->data) + static_cast<ptrdiff_t>(y) * output_world->rowbytes,
                            0, static_cast<size_t>(output_world->rowbytes));
            }
        }
        return PF_Err_NONE;
    }

    int32_t bitdepth = extra->input->bitdepth;
    if (bitdepth != 8 && bitdepth != 16 && bitdepth != 32) {
        // 兜底从 world_flags 推断位深
        uint8_t b3 = static_cast<uint8_t>((output_world->world_flags >> 24) & 0xFFu);
        if (b3 == 2) bitdepth = 32;
        else if (b3 == 1 || (output_world->world_flags & PF_WorldFlag_DEEP)) bitdepth = 16;
        else bitdepth = 8;
    }

    return twitch::RenderTwitchCPU(input_world, output_world, bitdepth, fdata->state);
}

static PF_Err HandleSmartRenderGPU(PF_InData* in_data, PF_OutData*, PF_SmartRenderExtra* extra) {
    if (!in_data || !extra || !extra->input || !extra->cb) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    auto* fdata = static_cast<PreRenderFrameData*>(extra->input->pre_render_data);
    if (!fdata) return PF_Err_INTERNAL_STRUCT_DAMAGED;

    const A_long checkout_id = fdata->input_checkout_id;
    PF_EffectWorld* input_world = nullptr;
    PF_EffectWorld* output_world = nullptr;
    PF_Err err = extra->cb->checkout_layer_pixels(in_data->effect_ref, checkout_id, &input_world);
    if (err != PF_Err_NONE) return err;

    struct CheckinGuard {
        PF_SmartRenderCallbacks* cb;
        PF_ProgPtr ref;
        A_long id;
        ~CheckinGuard() {
            if (cb && cb->checkin_layer_pixels) cb->checkin_layer_pixels(ref, id);
        }
    } guard{ extra->cb, in_data->effect_ref, checkout_id };

    err = extra->cb->checkout_output(in_data->effect_ref, &output_world);
    if (err != PF_Err_NONE || !output_world) return err ? err : PF_Err_INTERNAL_STRUCT_DAMAGED;

    if (!input_world || input_world->width <= 0 || input_world->height <= 0) {
        twitch::TwitchFrameState clear_st = fdata->state;
        clear_st.show_twitch_only = true;
        clear_st.is_twitch_active = false;
        return twitch_gpu::RenderTwitchGPU(in_data, extra, output_world, output_world, clear_st);
    }

    return twitch_gpu::RenderTwitchGPU(in_data, extra, input_world, output_world, fdata->state);
}

// 兼容非 SmartFX 传统 PF_Cmd_RENDER 回退路径
static PF_Err HandleLegacyRender(PF_InData* in_data, PF_OutData*, PF_ParamDef* params[], PF_LayerDef* output) {
    if (!in_data || !params || !params[PARAM_INPUT] || !output) {
        return PF_Err_BAD_CALLBACK_PARAM;
    }
    TwitchParams tp{};
    PF_Err err = ae_param_util::CheckoutAllTwitchParams(in_data, tp);
    if (err != PF_Err_NONE) return err;

    twitch::PrevFrameParams prev_p{};
    ae_param_util::CheckoutPrevTwitchParams(
        in_data, tp, prev_p.amount, prev_p.slide_amount, prev_p.scale_amount, prev_p.randomize_minimum);

    const double ds_x = (in_data->downsample_x.den > 0) ? (static_cast<double>(in_data->downsample_x.num) / in_data->downsample_x.den) : 1.0;
    const double ds_y = (in_data->downsample_y.den > 0) ? (static_cast<double>(in_data->downsample_y.num) / in_data->downsample_y.den) : 1.0;
    const A_long lts = (in_data->local_time_step > 0) ? in_data->local_time_step : in_data->time_step;
    const double fps = (lts > 0) ? (static_cast<double>(in_data->time_scale) / lts) : 30.0;
    const double cur_frame = (lts > 0) ? (static_cast<double>(in_data->current_time) / lts) : 0.0;

    PF_EffectWorld* input_world = &params[PARAM_INPUT]->u.ld;
    twitch::TwitchFrameState st = twitch::ComputeTwitchState(tp, cur_frame, fps, input_world->width, input_world->height, ds_x, ds_y, &prev_p);
    int32_t bitdepth = (output->world_flags & PF_WorldFlag_DEEP) ? 16 : 8;
    return twitch::RenderTwitchCPU(input_world, output, bitdepth, st);
}

} // namespace

extern "C" TWITCH_EXPORT PF_Err EntryPointFunc(
    PF_Cmd cmd,
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_ParamDef* params[],
    PF_LayerDef* output,
    void* extra)
{
    try {
        switch (cmd) {
        case PF_Cmd_ABOUT:
            return HandleAbout(in_data, out_data);
        case PF_Cmd_GLOBAL_SETUP:
            return HandleGlobalSetup(in_data, out_data);
        case PF_Cmd_GLOBAL_SETDOWN:
            return PF_Err_NONE;
        case PF_Cmd_PARAMS_SETUP:
            return HandleParamsSetup(in_data, out_data);
        case PF_Cmd_USER_CHANGED_PARAM:
        case PF_Cmd_UPDATE_PARAMS_UI:
            return HandleUpdateParamsUI(in_data, out_data, params);
        case PF_Cmd_SMART_PRE_RENDER:
            return HandleSmartPreRender(in_data, out_data, static_cast<PF_PreRenderExtra*>(extra));
        case PF_Cmd_SMART_RENDER:
            return HandleSmartRenderCPU(in_data, out_data, static_cast<PF_SmartRenderExtra*>(extra));
        case PF_Cmd_GPU_DEVICE_SETUP:
            return twitch_gpu::SetupGPUDevice(in_data, out_data, static_cast<PF_GPUDeviceSetupExtra*>(extra));
        case PF_Cmd_GPU_DEVICE_SETDOWN:
            return twitch_gpu::SetdownGPUDevice(in_data, out_data, static_cast<PF_GPUDeviceSetdownExtra*>(extra));
        case PF_Cmd_SMART_RENDER_GPU:
            return HandleSmartRenderGPU(in_data, out_data, static_cast<PF_SmartRenderExtra*>(extra));
        case PF_Cmd_RENDER:
            return HandleLegacyRender(in_data, out_data, params, output);
        default:
            return PF_Err_NONE;
        }
    } catch (...) {
        return PF_Err_INTERNAL_STRUCT_DAMAGED;
    }
}

#ifdef _WIN32
BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinst);
    }
    return TRUE;
}
#endif
