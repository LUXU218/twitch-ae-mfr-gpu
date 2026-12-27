#pragma once
// Twitch 核心无状态脉冲与参数计算引擎
// 100% 逐指令复刻原版 twitch.aex (0x180067d90 ~ 0x18006a417) 全部数学公式，无全局状态、MFR 原生线程安全

#include "twitch_params.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace twitch {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;
constexpr double kHalfPi = 1.57079632679489661923;
constexpr double kSqrt2 = 1.41421356237309504880;
constexpr double kInv32767 = 1.0 / 32767.0;

// 与原版 MSVC CRT srand/rand (0x180059b50 / 0x180059b68) 完全比特等价的无状态 LCG
inline uint32_t LcgStep(uint32_t& state) {
    state = state * 214013u + 2531011u;
    return (state >> 16) & 0x7FFFu;
}

// O(log n) 逐比特等价 LCG 跳跃推进（s_{k+n} = A_n * s_k + C_n mod 2^32）
inline void LcgAdvance(uint32_t& state, uint32_t steps) {
    if (steps <= 8u) {
        for (uint32_t i = 0; i < steps; ++i) {
            state = state * 214013u + 2531011u;
        }
        return;
    }
    uint32_t acc_a = 1u;
    uint32_t acc_c = 0u;
    uint32_t cur_a = 214013u;
    uint32_t cur_c = 2531011u;
    while (steps > 0u) {
        if (steps & 1u) {
            acc_a *= cur_a;
            acc_c = acc_c * cur_a + cur_c;
        }
        cur_c = (cur_a + 1u) * cur_c;
        cur_a *= cur_a;
        steps >>= 1;
    }
    state = acc_a * state + acc_c;
}

// 单格确定性随机 [0.0, 1.0]：复刻 0x180067df1 / 0x180067f7c
// cell = max(cell, -4); 空转 abs(cell) + 5 次后再取一次，乘 1/32767
inline double RawCellRand(int32_t cell, int32_t seed) {
    uint32_t s = static_cast<uint32_t>(seed);
    int32_t k = (cell < -4) ? -4 : cell;
    uint32_t skip = static_cast<uint32_t>((k < 0 ? -k : k) + 5);
    LcgAdvance(s, skip);
    return static_cast<double>(LcgStep(s)) * kInv32767;
}

// 复刻原版 0x180067d90: 找出包含 frame 的相邻两个随机脉冲尖峰时刻 [out_prev, out_next]
inline void GetSurroundingPeaks(
    double frame, int32_t period, int32_t seed,
    double& out_prev, double& out_next)
{
    const double p = static_cast<double>(period);
    const int32_t cell = static_cast<int32_t>(frame / p); // 对应原版 cvttsd2si (向零截断)

    double r_prev, r_curr, r_next;
    if (cell >= 1) {
        // cell-1 >= 0 时三格空转次数严格为 cell+4, cell+5, cell+6，一次跳跃连续取三步完全逐比特等价
        uint32_t s = static_cast<uint32_t>(seed);
        LcgAdvance(s, static_cast<uint32_t>(cell + 4));
        r_prev = static_cast<double>(LcgStep(s)) * kInv32767;
        r_curr = static_cast<double>(LcgStep(s)) * kInv32767;
        r_next = static_cast<double>(LcgStep(s)) * kInv32767;
    } else {
        r_prev = RawCellRand(cell - 1, seed);
        r_curr = RawCellRand(cell,     seed);
        r_next = RawCellRand(cell + 1, seed);
    }

    const double t_prev = (static_cast<double>(cell - 1) + r_prev) * p;
    const double t_curr = (static_cast<double>(cell)     + r_curr) * p;
    const double t_next = (static_cast<double>(cell + 1) + r_next) * p;

    if (frame < t_curr) {
        out_prev = t_prev;
        out_next = t_curr;
    } else {
        out_prev = t_curr;
        out_next = t_next;
    }
}

// 复刻原版 0x180067f40: 按帧所在周期格取 [min_rand, 1.0] 随机值
inline double GetCellRand(double frame, int32_t period, int32_t seed, double min_rand) {
    const double p = static_cast<double>(period);
    int32_t cell = static_cast<int32_t>(frame / p);
    if (frame < 0.0) {
        --cell;
    }
    const double r = RawCellRand(cell, seed);
    return (1.0 - r) * min_rand + r;
}

// 复刻原版 0x180068240: 对称双极随机值（Slide 主幅度专用，将 |r-0.5|*2 按 min_rand 抬高下界后恢复正负号）
inline double GetSignedCellRand(double frame, int32_t period, int32_t seed, double min_rand) {
    const double r = GetCellRand(frame, period, seed, 0.0);
    const double d = r - 0.5;
    const double mag = std::fabs(d) * 2.0;
    const double half = ((1.0 - mag) * min_rand + mag) * 0.5;
    const double res = (d > 0.0) ? (0.5 + half) : (0.5 - half);
    if (res < 0.0) return 0.0;
    if (res > 1.0) return 1.0;
    return res;
}

// 复刻原版 0x180067fe0: 锐利线性三角脉冲包络 [0.0, 1.0]
// 平时静止为 0.0，仅在每个随机尖峰前后 ease_in / ease_out 帧内线性拉起至 1.0 并回落至 0.0
inline double EvalPulse(double frame, int32_t period, int32_t seed, double ease_in, double ease_out) {
    double t_prev = 0.0, t_next = 0.0;
    GetSurroundingPeaks(frame, period, seed, t_prev, t_next);

    double d_out = frame - t_prev;
    if (ease_out != 0.0) d_out /= ease_out;
    double d_in = t_next - frame;
    if (ease_in != 0.0) d_in /= ease_in;

    const double v_out = 1.0 - d_out;
    const double v_in  = 1.0 - d_in;
    const double best  = (v_out > v_in) ? v_out : v_in;
    return (best > 0.0) ? best : 0.0;
}

// 复刻原版 0x180068090: 检测 [f0, f1] 之间是否穿过两脉冲之间的谷底（交叉返回 0.0，否则 -1.0）
inline double DetectValleyBetween(
    double f0, double f1, int32_t period, int32_t seed, double ease_in, double ease_out)
{
    double p0 = 0.0, n0 = 0.0, p1 = 0.0, n1 = 0.0;
    GetSurroundingPeaks(f0, period, seed, p0, n0);
    GetSurroundingPeaks(f1, period, seed, p1, n1);
    if (p0 != p1) return -1.0;

    const double inv_out = 1.0 / ease_out;
    const double inv_in  = 1.0 / ease_in;
    const double out0 = 1.0 - (f0 - p0) * inv_out;
    const double out1 = 1.0 - (f1 - p0) * inv_out;
    const double in0  = 1.0 - (n0 - f0) * inv_in;
    const double in1  = 1.0 - (n0 - f1) * inv_in;

    if ((out0 > in0 && out1 < in1) || (out0 < in0 && out1 > in1)) {
        return 0.0;
    }
    return -1.0;
}

// 复刻原版 0x1800681b0: 检测 [f0, f1] 之间是否跨过一个脉冲尖峰（跨峰返回 1.0，否则 -1.0）
inline double DetectPeakBetween(double f0, double f1, int32_t period, int32_t seed) {
    double p0 = 0.0, n0 = 0.0, p1 = 0.0, n1 = 0.0;
    GetSurroundingPeaks(f0, period, seed, p0, n0);
    GetSurroundingPeaks(f1, period, seed, p1, n1);
    return (p0 != p1) ? 1.0 : -1.0;
}

// 上一帧动态参数快照（用于快门运动模糊，复刻原版 0x1800139ae 对 frame-1 的 4 项签出）
struct PrevFrameParams {
    double amount;
    double slide_amount;
    double scale_amount;
    double randomize_minimum;
};

inline PrevFrameParams MakePrevFromCurrent(const TwitchParams& p) {
    return { p.amount, p.slide_amount, p.scale_amount, p.randomize_minimum };
}

// 内部统一采样边界模式（与 OpenCL / CUDA PTX kernel 中 bmode 参数严格一致）
// 0=MIRROR(周期 2*n), 1=TILE, 2=ZERO(IGNORE), 3=ZERO(EXPAND), 4=CLAMP
constexpr int32_t kSampleClamp = 4;

// 严格对应原版 0x18006a3e2 & 0x1800116b2 & 0x18004d500 各阶段边界模式映射
inline int32_t Stage1BorderMode(int32_t ui_border) {
    if (ui_border == BORDER_MIRROR) return BORDER_MIRROR;
    if (ui_border == BORDER_TILE)   return BORDER_TILE;
    return BORDER_IGNORE; // Ignore / Expand 在 Stage 1 越界均返回透明黑
}

inline int32_t Stage2BorderMode(int32_t ui_border) {
    if (ui_border == BORDER_MIRROR) return BORDER_MIRROR;
    if (ui_border == BORDER_TILE)   return BORDER_TILE;
    if (ui_border == BORDER_EXPAND) return BORDER_IGNORE; // Expand 时 CrashZoom 越界返透明黑 (0x1800116b2)
    return kSampleClamp;                                   // Ignore 时 CrashZoom 越界 Clamp
}

inline int32_t Stage3BorderMode(int32_t ui_border) {
    if (ui_border == BORDER_MIRROR) return BORDER_MIRROR;
    if (ui_border == BORDER_TILE)   return BORDER_TILE;
    return kSampleClamp; // Ignore / Expand 时 DirectionBlur 边界使用 Clamp (0x18006a3e2)
}

inline int32_t Stage4GlowHBorderMode() {
    return BORDER_MIRROR; // 原版 GlowBlur 水平 pass (0x18001F4B0 / 0x18004D500) 固定使用镜像边界
}

inline int32_t Stage4GlowVBorderMode(int32_t ui_border) {
    return Stage3BorderMode(ui_border); // 原版 GlowBlur 垂直 pass (0x180020030 / 0x18004E110) 跟随 Border: Mirror/Tile/Clamp
}

inline int32_t Stage4LensBorderMode(int32_t ui_border) {
    if (ui_border == BORDER_MIRROR) return BORDER_MIRROR;
    if (ui_border == BORDER_TILE)   return BORDER_TILE;
    return kSampleClamp; // 原版 LensBlur (0x180012073) 传入 [obj+0x39d0]: Mirror/Tile/Clamp
}

// 单帧渲染状态（CPU 与 GPU 共享的完全确定性渲染参数包）
struct TwitchFrameState {
    // 尺寸与坐标系原点（AE SmartFX 中 input_world 与 output_world 各自带有独立的图层坐标原点）
    int32_t src_width;
    int32_t src_height;
    int32_t out_width;
    int32_t out_height;
    int32_t in_origin_x;     // input_world->origin_x（图层坐标系）
    int32_t in_origin_y;     // input_world->origin_y（图层坐标系）
    int32_t out_origin_x;    // output_world->origin_x（图层坐标系）
    int32_t out_origin_y;    // output_world->origin_y（图层坐标系）
    int32_t origin_offset_x; // = out_origin_x - in_origin_x（输出缓冲 (0,0) 在输入缓冲下的偏移）
    int32_t origin_offset_y; // = out_origin_y - in_origin_y
    int32_t border_mode;
    bool    show_twitch_only;

    // 1. Scale（Stage 1 逆缩放 + Stage 2 径向运动模糊）
    bool  has_scale;
    float inv_scale;          // 逆映射系数 <= 1.0（启用 Scale MB 时由 Stage 2 一趟完成，此处为 1.0）
    float scale_origin_x;     // 源图坐标系像素中心 X
    float scale_origin_y;     // 源图坐标系像素中心 Y
    bool  has_scale_mb;
    float scale_mb_min;       // 径向采样最小半径比例
    float scale_mb_max;       // 径向采样最大半径比例

    // 2. Slide（Stage 1 位移 & RGB Split + Stage 3 方向运动模糊）
    bool  has_slide;
    bool  has_rgb_split;
    float slide_dx[3];        // R, G, B 独立位移 X（像素，原版采样方向 sx = x + slide_dx）
    float slide_dy[3];        // R, G, B 独立位移 Y（像素，原版采样方向 sy = y + slide_dy）
    bool  has_slide_mb;
    float slide_mb_dx[3];     // R, G, B 运动模糊完整行程向量 X（delta = start - cur）
    float slide_mb_dy[3];     // R, G, B 运动模糊完整行程向量 Y

    // 3. Light（Stage 1 亮度与非线性暗部反差）
    bool  has_light;
    float light_mult;         // >= 1 增亮；< 1 压暗并反差增强

    // 4. Color（Stage 1 乘算溢流保亮染色）
    bool  has_color;
    float color_amount;       // [0, 1]
    float color_rgb[3];       // 目标色 RGB

    // 5. Blur（Stage 4 模糊 + Stage 5 Holdout & JoinBlur）
    bool    has_blur;
    bool    use_lens_blur;
    float   blur_rx;          // 水平半径（像素）
    float   blur_ry;          // 垂直半径（像素）
    float   blur_lens_radius; // 镜头散景半径 = (rx + ry) * 0.4
    float   blur_holdout;
    float   blur_holdout_sharp;
    float   blur_boost;       // 已应用 t = min(1, B*0.1) 平滑过渡
    float   blur_opacity;     // 已应用 t = min(1, B*0.1) 平滑过渡
    float   blur_tint[3];     // 已应用 t = min(1, B*0.1) 从白向 tint 平滑过渡
    int32_t blur_transfer_mode; // BlurTransferMode (0..5)

    // 6. Time（SmartPreRender 阶段跨帧采样偏移）
    int32_t time_offset_frames;

    // 当前帧是否产生了任何 Twitch 触发（用于 Show Twitch Only）
    bool    is_twitch_active;

    // Expand 模式四方向非对称外扩像素数（严格复刻原版 0x18000d390..0x18000d52b）
    int32_t expand_left;
    int32_t expand_top;
    int32_t expand_right;
    int32_t expand_bottom;
    int32_t expand_pad_x;
    int32_t expand_pad_y;

    bool is_identity() const {
        return !has_scale && !has_scale_mb && !has_slide && !has_slide_mb &&
               !has_light && !has_color && !has_blur && !show_twitch_only &&
               in_origin_x == out_origin_x && in_origin_y == out_origin_y &&
               src_width == out_width && src_height == out_height;
    }
};

// 计算帧级 TwitchFrameState（逐指令精确对齐原版 0x180068300 ~ 0x18006a417）
inline TwitchFrameState ComputeTwitchState(
    const TwitchParams& p,
    double current_frame,
    double fps,
    int32_t src_w,
    int32_t src_h,
    double ds_x,
    double ds_y,
    const PrevFrameParams* prev_opt = nullptr)
{
    const PrevFrameParams prev_p = prev_opt ? *prev_opt : MakePrevFromCurrent(p);

    TwitchFrameState st{};
    st.src_width = src_w;
    st.src_height = src_h;
    st.out_width = src_w;
    st.out_height = src_h;
    st.border_mode = p.border;
    st.show_twitch_only = p.show_twitch_only;
    st.inv_scale = 1.0f;
    st.scale_origin_x = static_cast<float>(src_w * 0.5);
    st.scale_origin_y = static_cast<float>(src_h * 0.5);
    st.scale_mb_min = 1.0f;
    st.scale_mb_max = 1.0f;
    st.light_mult = 1.0f;
    st.blur_holdout = static_cast<float>((std::max)(0.0, p.blur_holdout));
    st.blur_holdout_sharp = static_cast<float>((std::max)(0.0, p.blur_holdout_sharp));
    st.blur_boost = 1.0f;
    st.blur_opacity = 0.0f;
    st.blur_tint[0] = 1.0f;
    st.blur_tint[1] = 1.0f;
    st.blur_tint[2] = 1.0f;
    st.blur_transfer_mode = p.blur_transfer_mode;

    const double speed = p.speed;
    if (speed <= 0.0) {
        return st;
    }

    const double master_cur  = p.amount * 0.01;
    const double master_prev = prev_p.amount * 0.01;
    const double ease_in     = p.ease_in + 1.0;
    const double ease_out    = p.ease_out + 1.0;
    const double min_r_cur   = p.randomize_minimum * 0.01;
    const double min_r_prev  = prev_p.randomize_minimum * 0.01;
    const double safe_fps    = (fps > 1e-4) ? fps : 30.0;

    // 原版 0x18000f6fb 传入 0x180068300 的 xmm2 = current_frame + 0.5
    const double f_cur  = current_frame + 0.5;
    const double f_prev = f_cur - 1.0;
    const double w_d = static_cast<double>(src_w);
    const double h_d = static_cast<double>(src_h);

    auto calc_period = [&](double op_twitches) -> int32_t {
        int32_t per = static_cast<int32_t>(safe_fps / (speed * op_twitches));
        return (per < 1) ? 1 : per;
    };

    double max_slide_mb_x = 0.0;
    double max_slide_mb_y = 0.0;
    bool slide_rgb_active = false;
    bool slide_any_active = false;
    bool slide_mb_active  = false;

    // ------------------------------------------------------------------------
    // 1. Slide 算子（精确对应 0x180068662 ~ 0x1800698c7）
    // ------------------------------------------------------------------------
    if (p.enable_slide && p.slide_twitches > 0.0) {
        const int32_t period = calc_period(p.slide_twitches);
        const int32_t s_base = p.seed + p.slide_seed;
        const double bias = -1.0 - (p.slide_tendency - 1.0) * 0.5;
        const double dir_rad = -p.slide_direction_deg * (kPi / 180.0); // 对应 0x180013ab6 负号
        const double spread  = p.slide_spread;
        const double rgb_split = p.slide_rgb_split * 0.01;
        const double slide_mb  = p.slide_motion_blur * 0.01;

        double amp_main_cur  = master_cur  * p.slide_amount;
        double amp_main_prev = master_prev * prev_p.slide_amount;

        // 主幅度：盐 +8000 (0x1f40)，使用 GetSignedCellRand (0x180068240)
        amp_main_cur  *= (GetSignedCellRand(f_cur,  period, s_base + 8000, min_r_cur)  + bias) * 2.0;
        amp_main_prev *= (GetSignedCellRand(f_prev, period, s_base + 8000, min_r_prev) + bias) * 2.0;

        // 3 个通道独立幅度：盐 +23000 (0x59d8), +24000 (0x5dc0), +25000 (0x61a8)，使用 GetCellRand (0x180067f40)
        double amp_ch_cur[3], amp_ch_prev[3];
        for (int c = 0; c < 3; ++c) {
            const int32_t salt = s_base + 23000 + c * 1000;
            amp_ch_cur[c]  = (master_cur  * p.slide_amount)      * ((GetCellRand(f_cur,  period, salt, min_r_cur)  + bias) * 2.0);
            amp_ch_prev[c] = (master_prev * prev_p.slide_amount) * ((GetCellRand(f_prev, period, salt, min_r_prev) + bias) * 2.0);
        }

        // 脉冲包络与极值修正（0x180068921 ~ 0x1800689ed）
        double env_cur  = EvalPulse(f_cur,  period, s_base, ease_in, ease_out);
        double env_prev = EvalPulse(f_prev, period, s_base, ease_in, ease_out);
        const double valley = DetectValleyBetween(f_prev, f_cur, period, s_base, ease_in, ease_out);
        const double peak   = DetectPeakBetween  (f_prev, f_cur, period, s_base);

        if (env_cur > env_prev) {
            if (valley >= 0.0 && valley < env_prev) env_prev = valley;
            if (peak   >= 0.0 && peak   > env_cur)  env_cur  = peak;
        } else {
            if (valley >= 0.0 && valley < env_cur)  env_cur  = valley;
            if (peak   >= 0.0 && peak   > env_prev) env_prev = peak;
        }

        amp_main_cur  *= env_cur;
        amp_main_prev *= env_prev;
        for (int c = 0; c < 3; ++c) {
            amp_ch_cur[c]  *= env_cur;
            amp_ch_prev[c] *= env_prev;
        }

        // 计算 4 组方向向量（主 +19000, R +20000, G +21000, B +22000）对 f_prev 与 f_cur 分别求值
        auto dir_vec = [&](double f, int32_t salt, double amp, double& ox, double& oy) {
            const double a = (GetCellRand(f, period, salt, 0.0) - 0.5) * spread * kTwoPi + dir_rad;
            ox = -std::sin(a) * amp * w_d * 0.01;
            oy = -std::cos(a) * amp * h_d * 0.01;
        };

        double main_prev_x, main_prev_y, main_cur_x, main_cur_y;
        dir_vec(f_prev, s_base + 19000, amp_main_prev, main_prev_x, main_prev_y);
        dir_vec(f_cur,  s_base + 19000, amp_main_cur,  main_cur_x,  main_cur_y);

        double ch_prev_x[3], ch_prev_y[3], ch_cur_x[3], ch_cur_y[3];
        for (int c = 0; c < 3; ++c) {
            const int32_t salt = s_base + 20000 + c * 1000;
            double ix_p, iy_p, ix_c, iy_c;
            dir_vec(f_prev, salt, amp_ch_prev[c], ix_p, iy_p);
            dir_vec(f_cur,  salt, amp_ch_cur[c],  ix_c, iy_c);
            ch_prev_x[c] = (1.0 - rgb_split) * main_prev_x + rgb_split * ix_p;
            ch_prev_y[c] = (1.0 - rgb_split) * main_prev_y + rgb_split * iy_p;
            ch_cur_x[c]  = (1.0 - rgb_split) * main_cur_x  + rgb_split * ix_c;
            ch_cur_y[c]  = (1.0 - rgb_split) * main_cur_y  + rgb_split * iy_c;
        }

        // 快门运动模糊插值 start = (1 - mb) * cur + mb * prev
        const double main_start_x = (1.0 - slide_mb) * main_cur_x + slide_mb * main_prev_x;
        const double main_start_y = (1.0 - slide_mb) * main_cur_y + slide_mb * main_prev_y;
        double ch_start_x[3], ch_start_y[3];
        for (int c = 0; c < 3; ++c) {
            ch_start_x[c] = (1.0 - slide_mb) * ch_cur_x[c] + slide_mb * ch_prev_x[c];
            ch_start_y[c] = (1.0 - slide_mb) * ch_cur_y[c] + slide_mb * ch_prev_y[c];
        }

        double main_mid_x, main_mid_y, main_mb_len = 0.0;
        double ch_mid_x[3], ch_mid_y[3];
        double ch_delta_x[3] = {0, 0, 0}, ch_delta_y[3] = {0, 0, 0};

        if (slide_mb > 0.0) {
            const double main_dx = main_start_x - main_cur_x;
            const double main_dy = main_start_y - main_cur_y;
            main_mb_len = std::hypot(main_dx, main_dy) * 0.5;
            main_mid_x = (main_cur_x + main_start_x) * 0.5;
            main_mid_y = (main_cur_y + main_start_y) * 0.5;
            max_slide_mb_x = std::ceil(std::fabs(main_dx) * 0.5);
            max_slide_mb_y = std::ceil(std::fabs(main_dy) * 0.5);

            for (int c = 0; c < 3; ++c) {
                ch_delta_x[c] = ch_start_x[c] - ch_cur_x[c];
                ch_delta_y[c] = ch_start_y[c] - ch_cur_y[c];
                ch_mid_x[c]   = (ch_cur_x[c] + ch_start_x[c]) * 0.5;
                ch_mid_y[c]   = (ch_cur_y[c] + ch_start_y[c]) * 0.5;
                max_slide_mb_x = (std::max)(max_slide_mb_x, std::ceil(std::fabs(ch_delta_x[c]) * 0.5) + 1.0);
                max_slide_mb_y = (std::max)(max_slide_mb_y, std::ceil(std::fabs(ch_delta_y[c]) * 0.5) + 1.0);
            }
        } else {
            main_mid_x = main_cur_x;
            main_mid_y = main_cur_y;
            for (int c = 0; c < 3; ++c) {
                ch_mid_x[c] = ch_cur_x[c];
                ch_mid_y[c] = ch_cur_y[c];
            }
        }

        // 原版 0x18006a1fa ~ 0x18006a360 激活判定
        if (rgb_split != 0.0) {
            for (int c = 0; c < 3; ++c) {
                if (ch_mid_x[c] != 0.0 || ch_mid_y[c] != 0.0) {
                    slide_rgb_active = true;
                }
            }
        }
        slide_any_active = slide_rgb_active || (main_mid_x != 0.0 || main_mid_y != 0.0);

        if (slide_rgb_active) {
            for (int c = 0; c < 3; ++c) {
                st.slide_dx[c]    = static_cast<float>(ch_mid_x[c]);
                st.slide_dy[c]    = static_cast<float>(ch_mid_y[c]);
                st.slide_mb_dx[c] = static_cast<float>(ch_delta_x[c]);
                st.slide_mb_dy[c] = static_cast<float>(ch_delta_y[c]);
            }
        } else {
            const double mdx = (slide_mb > 0.0) ? (main_start_x - main_cur_x) : 0.0;
            const double mdy = (slide_mb > 0.0) ? (main_start_y - main_cur_y) : 0.0;
            for (int c = 0; c < 3; ++c) {
                st.slide_dx[c]    = static_cast<float>(main_mid_x);
                st.slide_dy[c]    = static_cast<float>(main_mid_y);
                st.slide_mb_dx[c] = static_cast<float>(mdx);
                st.slide_mb_dy[c] = static_cast<float>(mdy);
            }
        }

        // 严格对齐原版 sub_180068300 尾部激活判定：slide_mb > 0 && slide_any_active && main_mb_len > 0
        slide_mb_active = (slide_mb > 0.0) && slide_any_active && (main_mb_len > 0.0);

        st.has_slide     = slide_any_active;
        st.has_rgb_split = slide_rgb_active;
        st.has_slide_mb  = slide_mb_active;
    }

    // ------------------------------------------------------------------------
    // 2. Blur 算子（精确对应 0x1800698cd ~ 0x180069a3c）
    // ------------------------------------------------------------------------
    if (p.enable_blur && p.blur_twitches > 0.0) {
        const int32_t period = calc_period(p.blur_twitches);
        const int32_t b_base = p.seed + p.blur_seed;
        const double env = EvalPulse(f_cur, period, b_base, ease_in, ease_out);
        const double rnd = GetCellRand(f_cur, period, b_base + 9000, min_r_cur);
        // 原版 0x1800698f7：B = (amount * 0.01) * blur_amount * env * rnd（无 * 0.5！）
        const double B = master_cur * p.blur_amount * env * rnd;

        // 原版 0x180069955: t = min(1.0, B * 0.1) 平滑过渡 boost / opacity / tint
        const double t = (std::min)(1.0, B * 0.1);
        const double boost_val = p.blur_boost * 0.01;
        const double opac_val  = p.blur_opacity * 0.01;
        st.blur_boost   = static_cast<float>(1.0 + (boost_val - 1.0) * t);
        st.blur_opacity = static_cast<float>(opac_val * t);
        for (int c = 0; c < 3; ++c) {
            st.blur_tint[c] = static_cast<float>((1.0 - t) + static_cast<double>(p.blur_tint[c]) * t);
        }

        const double a = (p.blur_aspect + 1.0) * 0.5;
        const double rx = std::sin(a * kHalfPi) * kSqrt2 * B * ds_x;
        const double ry = std::cos(a * kHalfPi) * kSqrt2 * B * ds_y;
        st.blur_rx = static_cast<float>((std::max)(0.0, rx));
        st.blur_ry = static_cast<float>((std::max)(0.0, ry));
        st.blur_lens_radius = static_cast<float>((rx + ry) * 0.4);
        st.use_lens_blur = p.blur_use_lens;
        st.has_blur = (rx != 0.0 || ry != 0.0);
    }

    // ------------------------------------------------------------------------
    // 3. Time 算子（精确对应 0x180069a3c ~ 0x180069b5c）
    // ------------------------------------------------------------------------
    if (p.enable_time && p.time_twitches > 0.0) {
        const int32_t period = calc_period(p.time_twitches);
        const int32_t t_base = p.seed + p.time_seed;
        const double env = EvalPulse(f_cur, period, t_base, ease_in, ease_out);
        const double rnd = GetCellRand(f_cur, period, t_base + 10000, min_r_cur);
        double T = master_cur * p.time_amount * env * rnd;
        const double dir_r = GetCellRand(f_cur, period, t_base + 10001, 0.0) - 0.5;

        // time_direction: 0=Both(popup 1), 1=ForwardOnly(popup 2), 2=BackwardOnly(popup 3)
        if (p.time_direction == TIME_BACKWARD_ONLY) {
            T = -T;
        } else if (p.time_direction == TIME_BOTH && dir_r < 0.0) {
            T = -T;
        }
        st.time_offset_frames = static_cast<int32_t>(T * safe_fps * 0.01);
    }

    // ------------------------------------------------------------------------
    // 4. Light 算子（精确对应 0x180069b72 ~ 0x180069c86）
    // ------------------------------------------------------------------------
    if (p.enable_light && p.light_twitches > 0.0) {
        const int32_t period = calc_period(p.light_twitches);
        const int32_t l_base = p.seed + p.light_seed;
        const double env = EvalPulse(f_cur, period, l_base, ease_in, ease_out);
        const double rnd = GetCellRand(f_cur, period, l_base + 11000, min_r_cur);
        const double L = master_cur * p.light_amount * env * rnd * 0.03;

        bool darker = false;
        if (p.light_behaviour == LIGHT_DARKER) {
            darker = true;
        } else if (p.light_behaviour == LIGHT_BOTH) {
            darker = ((static_cast<int32_t>(rnd * 100000.0) & 1) != 0);
        }
        const double mult = darker ? (1.0 / (1.0 + L)) : (1.0 + L);
        st.light_mult = static_cast<float>(mult);
        st.has_light = (mult != 1.0);
    }

    // ------------------------------------------------------------------------
    // 5. Color 算子（精确对应 0x180069c86 ~ 0x180069eb2）
    // ------------------------------------------------------------------------
    if (p.enable_color && p.color_twitches > 0.0) {
        const int32_t period = calc_period(p.color_twitches);
        const int32_t c_base = p.seed + p.color_seed;
        const double env = EvalPulse(f_cur, period, c_base, ease_in, ease_out);
        const double rnd = GetCellRand(f_cur, period, c_base + 12000, min_r_cur);
        const double camt = master_cur * p.color_amount * env * rnd * 0.01;
        const double crand = p.color_randomize * 0.01;

        for (int c = 0; c < 3; ++c) {
            const double rc = GetCellRand(f_cur, period, c_base + 16000 + c * 1000, 0.0);
            const double delta = (rc * 2.0 - 1.0) * crand;
            const double col = static_cast<double>(p.colorize[c]) + delta;
            st.color_rgb[c] = static_cast<float>((std::max)(0.0, (std::min)(1.0, col)));
        }
        st.color_amount = static_cast<float>(camt);
        st.has_color = (camt != 0.0);
    }

    // ------------------------------------------------------------------------
    // 6. Scale 算子（精确对应 0x180069eb2 ~ 0x18006a1d0）
    // ------------------------------------------------------------------------
    if (p.enable_scale && p.scale_twitches > 0.0) {
        const int32_t period = calc_period(p.scale_twitches);
        const int32_t k_base = p.seed + p.scale_seed;

        double amp_cur  = master_cur  * p.scale_amount * GetCellRand(f_cur,  period, k_base + 13000, min_r_cur);
        double amp_prev = master_prev * prev_p.scale_amount * GetCellRand(f_prev, period, k_base + 13000, min_r_prev);

        const double rand_ox = (GetCellRand(f_cur, period, k_base + 26000, 0.0) - 0.5) * p.scale_origin_rand * 0.01;
        const double rand_oy = (GetCellRand(f_cur, period, k_base + 27000, 0.0) - 0.5) * p.scale_origin_rand * 0.01;

        double env_cur  = EvalPulse(f_cur,  period, k_base, ease_in, ease_out);
        double env_prev = EvalPulse(f_prev, period, k_base, ease_in, ease_out);
        const double valley = DetectValleyBetween(f_prev, f_cur, period, k_base, ease_in, ease_out);
        const double peak   = DetectPeakBetween  (f_prev, f_cur, period, k_base);

        if (env_cur >= env_prev) {
            if (valley >= 0.0 && valley < env_prev) env_prev = valley;
            if (peak   >= 0.0 && peak   > env_cur)  env_cur  = peak;
        } else {
            if (valley >= 0.0 && valley < env_cur)  env_cur  = valley;
            if (peak   >= 0.0 && peak   > env_prev) env_prev = peak;
        }

        double inv_cur  = 1.0 / (1.0 + amp_cur  * env_cur  * 0.01);
        double inv_prev = 1.0 / (1.0 + amp_prev * env_prev * 0.01);
        if (inv_cur  < 0.25) inv_cur  = 0.25;
        if (inv_prev < 0.25) inv_prev = 0.25;

        const double scale_mb = p.scale_motion_blur * 0.01;
        const double inv_start = (1.0 - scale_mb) * inv_cur + scale_mb * inv_prev;

        st.inv_scale = static_cast<float>(inv_cur);
        st.scale_mb_min = 1.0f;
        st.scale_mb_max = 1.0f;
        st.has_scale_mb = false;

        if (scale_mb > 0.0 && inv_cur != inv_start) {
            // 原版 0x18006a161 ~ 0x18006a18b: 开启 Scale MB 时将 inv_scale 置 1.0，由 Stage 2 一趟覆盖 [min, max]
            st.scale_mb_min = static_cast<float>((std::min)(inv_cur, inv_start));
            st.scale_mb_max = static_cast<float>((std::max)(inv_cur, inv_start));
            st.inv_scale = 1.0f;
            st.has_scale_mb = true;
        }
        st.has_scale = (st.inv_scale != 1.0f);
        st.scale_origin_x = static_cast<float>((p.scale_origin_x + rand_ox) * w_d);
        st.scale_origin_y = static_cast<float>((p.scale_origin_y + rand_oy) * h_d);
    }

    // ------------------------------------------------------------------------
    // 7. 激活状态汇总与 Expand 模式动态边距
    // ------------------------------------------------------------------------
    st.is_twitch_active =
        st.has_slide || st.has_rgb_split || st.has_blur ||
        st.has_scale || st.has_scale_mb  ||
        (st.time_offset_frames != 0) ||
        st.has_light || st.has_color;

    // 严格复刻原版 Twitch_GetRect (0x18000d390..0x18000d52b)：
    // 所有 Border 模式都计算位移/运动模糊/模糊外扩边距，供 SmartPreRender 精确决定输出矩形与 RETURNS_EXTRA_PIXELS
    if (st.is_twitch_active) {
        double left   = 0.0;
        double top    = 0.0;
        double right  = w_d;
        double bottom = h_d;

        if (st.has_slide) {
            double max_dx = 0.0, min_dx = 0.0;
            double max_dy = 0.0, min_dy = 0.0;
            const int cnt = st.has_rgb_split ? 3 : 1;
            for (int c = 0; c < cnt; ++c) {
                max_dx = (std::max)(max_dx, static_cast<double>(st.slide_dx[c]));
                min_dx = (std::min)(min_dx, static_cast<double>(st.slide_dx[c]));
                max_dy = (std::max)(max_dy, static_cast<double>(st.slide_dy[c]));
                min_dy = (std::min)(min_dy, static_cast<double>(st.slide_dy[c]));
            }
            left   -= max_dx;
            right  -= min_dx;
            top    -= max_dy;
            bottom -= min_dy;
        }

        // 按 Scale / Scale MB 围绕 (scale_origin_x, scale_origin_y) 放大外扩（严格对应原版 0x18000D0F0：min/max 均从原始矩形计算，不二次叠加）
        const double base_inv_sc = st.has_scale_mb
            ? static_cast<double>(st.scale_mb_min)
            : (st.has_scale ? static_cast<double>(st.inv_scale) : 1.0);
        if (base_inv_sc > 0.0 && base_inv_sc < 1.0) {
            const double ox = static_cast<double>(st.scale_origin_x);
            const double oy = static_cast<double>(st.scale_origin_y);
            const double s1 = 1.0 / base_inv_sc;
            double sl = (left   - ox) * s1 + ox;
            double sr = (right  - ox) * s1 + ox;
            double st_ = (top   - oy) * s1 + oy;
            double sb = (bottom - oy) * s1 + oy;
            if (st.has_scale_mb && st.scale_mb_max > 0.0f) {
                const double s2 = 1.0 / static_cast<double>(st.scale_mb_max);
                sl  = (std::min)(sl,  (left   - ox) * s2 + ox);
                sr  = (std::max)(sr,  (right  - ox) * s2 + ox);
                st_ = (std::min)(st_, (top    - oy) * s2 + oy);
                sb  = (std::max)(sb,  (bottom - oy) * s2 + oy);
            }
            left   = (std::min)(left,   sl);
            right  = (std::max)(right,  sr);
            top    = (std::min)(top,    st_);
            bottom = (std::max)(bottom, sb);
        }

        // 叠加 Slide 运动模糊半径与 Blur 模糊半径（0x18000d50f..0x18000d52b）
        double extra_x = max_slide_mb_x;
        double extra_y = max_slide_mb_y;
        if (st.has_blur) {
            extra_x += static_cast<double>(st.blur_rx);
            extra_y += static_cast<double>(st.blur_ry);
        }
        left   -= extra_x;
        right  += extra_x;
        top    -= extra_y;
        bottom += extra_y;

        st.expand_left   = (std::max)(0, static_cast<int32_t>(std::ceil(-left)));
        st.expand_top    = (std::max)(0, static_cast<int32_t>(std::ceil(-top)));
        st.expand_right  = (std::max)(0, static_cast<int32_t>(std::ceil(right  - w_d)));
        st.expand_bottom = (std::max)(0, static_cast<int32_t>(std::ceil(bottom - h_d)));
        st.expand_pad_x  = (std::max)(st.expand_left, st.expand_right);
        st.expand_pad_y  = (std::max)(st.expand_top,  st.expand_bottom);

        if (p.border == BORDER_EXPAND) {
            // 仅在独立调用 ComputeTwitchState（非 AE SmartRender）时提供默认外扩原点参考
            st.out_origin_x    = -st.expand_left;
            st.out_origin_y    = -st.expand_top;
            st.origin_offset_x = st.out_origin_x - st.in_origin_x;
            st.origin_offset_y = st.out_origin_y - st.in_origin_y;
            st.out_width       = src_w + st.expand_left + st.expand_right;
            st.out_height      = src_h + st.expand_top  + st.expand_bottom;
        }
    }

    return st;
}

// 复刻原版 Time 算子越界乒乓折叠 (0x18000da00)
inline A_long ComputeFoldedSampleTime(
    A_long current_time, A_long time_step, A_long total_time, int32_t offset_frames)
{
    if (offset_frames == 0 || time_step <= 0 || total_time <= 0) {
        return current_time;
    }
    int64_t t = static_cast<int64_t>(current_time) +
                static_cast<int64_t>(offset_frames) * static_cast<int64_t>(time_step);
    const int64_t max_t = (std::max)(int64_t(0), static_cast<int64_t>(total_time - time_step));
    if (max_t == 0) return 0;

    if (t < 0 || t > max_t) {
        const int64_t period = 2 * max_t;
        int64_t m = t % period;
        if (m < 0) m += period;
        t = (m > max_t) ? (period - m) : m;
    }
    return static_cast<A_long>(t);
}

} // namespace twitch
