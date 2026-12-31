#pragma once
// Video Copilot Twitch 完整参数定义与原版 disk_id 映射（无缝兼容历史 .aep 工程）

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ae_abi.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <string>

// 参数索引（顺序与原版 twitch.aex 完全一致，0 为源图层 Input）
enum TwitchParamIndex : int32_t {
    PARAM_INPUT = 0,
    PARAM_AMOUNT,
    PARAM_SPEED,

    // Enable 组
    PARAM_ENABLE_GROUP_START,
    PARAM_ENABLE_BLUR,
    PARAM_ENABLE_COLOR,
    PARAM_ENABLE_LIGHT,
    PARAM_ENABLE_SCALE,
    PARAM_ENABLE_SLIDE,
    PARAM_ENABLE_TIME,
    PARAM_ENABLE_GROUP_END,

    // Behaviour 组
    PARAM_BEHAVIOUR_GROUP_START,
    PARAM_EASE_IN,
    PARAM_EASE_OUT,
    PARAM_BORDER,
    PARAM_SHOW_TWITCH_ONLY,
    PARAM_SEED,
    PARAM_RANDOMIZE_MINIMUM,
    PARAM_BEHAVIOUR_GROUP_END,

    // Operator Controls 组
    PARAM_OPERATORS_GROUP_START,

    // Blur 组
    PARAM_BLUR_GROUP_START,
    PARAM_BLUR_AMOUNT,
    PARAM_BLUR_TWITCHES,
    PARAM_BLUR_TINT,
    PARAM_BLUR_HOLDOUT,
    PARAM_BLUR_HOLDOUT_SHARPNESS,
    PARAM_BLUR_BOOST,
    PARAM_BLUR_OPACITY,
    PARAM_BLUR_TRANSFER_MODE,
    PARAM_BLUR_ASPECT,
    PARAM_BLUR_USE_LENS,
    PARAM_BLUR_SEED,
    PARAM_BLUR_GROUP_END,

    // Color 组
    PARAM_COLOR_GROUP_START,
    PARAM_COLOR_AMOUNT,
    PARAM_COLOR_TWITCHES,
    PARAM_COLOR_COLORIZE,
    PARAM_COLOR_RANDOMIZE,
    PARAM_COLOR_SEED,
    PARAM_COLOR_GROUP_END,

    // Light 组
    PARAM_LIGHT_GROUP_START,
    PARAM_LIGHT_AMOUNT,
    PARAM_LIGHT_TWITCHES,
    PARAM_LIGHT_BEHAVIOUR,
    PARAM_LIGHT_SEED,
    PARAM_LIGHT_GROUP_END,

    // Scale 组
    PARAM_SCALE_GROUP_START,
    PARAM_SCALE_AMOUNT,
    PARAM_SCALE_TWITCHES,
    PARAM_SCALE_ORIGIN,
    PARAM_SCALE_ORIGIN_RANDOMIZE,
    PARAM_SCALE_MOTION_BLUR,
    PARAM_SCALE_SEED,
    PARAM_SCALE_GROUP_END,

    // Slide 组
    PARAM_SLIDE_GROUP_START,
    PARAM_SLIDE_AMOUNT,
    PARAM_SLIDE_TWITCHES,
    PARAM_SLIDE_DIRECTION,
    PARAM_SLIDE_SPREAD,
    PARAM_SLIDE_TENDENCY,
    PARAM_SLIDE_RGB_SPLIT,
    PARAM_SLIDE_MOTION_BLUR,
    PARAM_SLIDE_SEED,
    PARAM_SLIDE_GROUP_END,

    // Time 组
    PARAM_TIME_GROUP_START,
    PARAM_TIME_AMOUNT,
    PARAM_TIME_TWITCHES,
    PARAM_TIME_DIRECTION,
    PARAM_TIME_SEED,
    PARAM_TIME_GROUP_END,

    PARAM_OPERATORS_GROUP_END,
    PARAM_NUM_PARAMS
};

// 原版 twitch.aex 实测 disk_id（逐一对应 0x180008c80 中传入的 r9d）
enum TwitchDiskID : int32_t {
    DISK_AMOUNT                  = 0x02,
    DISK_SPEED                   = 0x01,

    DISK_ENABLE_GROUP_START      = 0x40,
    DISK_ENABLE_BLUR             = 0x07,
    DISK_ENABLE_COLOR            = 0x04,
    DISK_ENABLE_LIGHT            = 0x05,
    DISK_ENABLE_SCALE            = 0x06,
    DISK_ENABLE_SLIDE            = 0x08,
    DISK_ENABLE_TIME             = 0x09,
    DISK_ENABLE_GROUP_END        = 0x41,

    DISK_BEHAVIOUR_GROUP_START   = 0x42,
    DISK_EASE_IN                 = 0x0A,
    DISK_EASE_OUT                = 0x0B,
    DISK_BORDER                  = 0x0F,
    DISK_SHOW_TWITCH_ONLY        = 0x0D,
    DISK_SEED                    = 0x10,
    DISK_RANDOMIZE_MINIMUM       = 0x3F,
    DISK_BEHAVIOUR_GROUP_END     = 0x43,

    DISK_OPERATORS_GROUP_START   = 0x0C,

    DISK_BLUR_GROUP_START        = 0x21,
    DISK_BLUR_AMOUNT             = 0x22,
    DISK_BLUR_TWITCHES           = 0x23,
    DISK_BLUR_TINT               = 0x27,
    DISK_BLUR_HOLDOUT            = 0x28,
    DISK_BLUR_HOLDOUT_SHARPNESS  = 0x3B,
    DISK_BLUR_BOOST              = 0x29,
    DISK_BLUR_OPACITY            = 0x24,
    DISK_BLUR_TRANSFER_MODE      = 0x25,
    DISK_BLUR_ASPECT             = 0x26,
    DISK_BLUR_USE_LENS           = 0x3C,
    DISK_BLUR_SEED               = 0x2A,
    DISK_BLUR_GROUP_END          = 0x2B,

    DISK_COLOR_GROUP_START       = 0x11,
    DISK_COLOR_AMOUNT            = 0x12,
    DISK_COLOR_TWITCHES          = 0x13,
    DISK_COLOR_COLORIZE          = 0x03,
    DISK_COLOR_RANDOMIZE         = 0x14,
    DISK_COLOR_SEED              = 0x15,
    DISK_COLOR_GROUP_END         = 0x16,

    DISK_LIGHT_GROUP_START       = 0x17,
    DISK_LIGHT_AMOUNT            = 0x18,
    DISK_LIGHT_TWITCHES          = 0x19,
    DISK_LIGHT_BEHAVIOUR         = 0x44,
    DISK_LIGHT_SEED              = 0x1A,
    DISK_LIGHT_GROUP_END         = 0x1B,

    DISK_SCALE_GROUP_START       = 0x1C,
    DISK_SCALE_AMOUNT            = 0x1D,
    DISK_SCALE_TWITCHES          = 0x1E,
    DISK_SCALE_ORIGIN            = 0x4E,
    DISK_SCALE_ORIGIN_RANDOMIZE  = 0x4F,
    DISK_SCALE_MOTION_BLUR       = 0x52,
    DISK_SCALE_SEED              = 0x1F,
    DISK_SCALE_GROUP_END         = 0x20,

    DISK_SLIDE_GROUP_START       = 0x2C,
    DISK_SLIDE_AMOUNT            = 0x2D,
    DISK_SLIDE_TWITCHES          = 0x2E,
    DISK_SLIDE_DIRECTION         = 0x31,
    DISK_SLIDE_SPREAD            = 0x3D,
    DISK_SLIDE_TENDENCY          = 0x3E,
    DISK_SLIDE_RGB_SPLIT         = 0x4D,
    DISK_SLIDE_MOTION_BLUR       = 0x0E,
    DISK_SLIDE_SEED              = 0x32,
    DISK_SLIDE_GROUP_END         = 0x33,

    DISK_TIME_GROUP_START        = 0x34,
    DISK_TIME_AMOUNT             = 0x38,
    DISK_TIME_TWITCHES           = 0x36,
    DISK_TIME_DIRECTION          = 0x37,
    DISK_TIME_SEED               = 0x35,
    DISK_TIME_GROUP_END          = 0x39,

    DISK_OPERATORS_GROUP_END     = 0x3A
};

// 下拉框枚举（0-based 内部值，AE Popup 为 1-based）
enum BorderMode : int32_t {
    BORDER_MIRROR = 0,
    BORDER_TILE   = 1,
    BORDER_IGNORE = 2,
    BORDER_EXPAND = 3
};

enum BlurTransferMode : int32_t {
    BLUR_MODE_NONE     = 0,
    BLUR_MODE_NORMAL   = 1,
    BLUR_MODE_SCREEN   = 2,
    BLUR_MODE_ADD      = 3,
    BLUR_MODE_MULTIPLY = 4,
    BLUR_MODE_OVERLAY  = 5
};

enum LightBehaviour : int32_t {
    LIGHT_BRIGHTER = 0,
    LIGHT_DARKER   = 1,
    LIGHT_BOTH     = 2
};

enum TimeDirection : int32_t {
    TIME_BOTH          = 0,
    TIME_FORWARD_ONLY  = 1,
    TIME_BACKWARD_ONLY = 2
};

// 单帧参数快照（纯值结构体，无指针，MFR 天然线程安全）
struct TwitchParams {
    // Master
    double amount;               // 0..inf (默认 100, 预处理时 /100)
    double speed;                // 0..inf (默认 5)

    // Enable
    bool enable_blur;
    bool enable_color;
    bool enable_light;
    bool enable_scale;
    bool enable_slide;
    bool enable_time;

    // Behaviour
    double ease_in;              // 默认 1
    double ease_out;             // 默认 1
    int32_t border;              // BorderMode (0..3)
    bool show_twitch_only;
    int32_t seed;                // 0..999
    double randomize_minimum;    // 0..100 (预处理时 *0.01)

    // Blur
    double blur_amount;          // 默认 50
    double blur_twitches;        // 默认 1
    float  blur_tint[3];         // RGB [0..1], 默认 (1,1,1)
    double blur_holdout;         // 0..1, 默认 0
    double blur_holdout_sharp;   // 0..5, 默认 1
    double blur_boost;           // 默认 100 (预处理时 *0.01)
    double blur_opacity;         // 0..100 (预处理时 *0.01)
    int32_t blur_transfer_mode;  // BlurTransferMode (0..5), 默认 Normal(1)
    double blur_aspect;          // -1..1, 默认 0
    bool   blur_use_lens;        // 默认 false
    int32_t blur_seed;

    // Color
    double color_amount;         // 默认 50
    double color_twitches;       // 默认 1
    float  colorize[3];          // RGB [0..1], 默认 (1.0, 162/255, 0.0)
    double color_randomize;      // 0..100 (预处理时 *0.01)
    int32_t color_seed;

    // Light
    double light_amount;         // 默认 50
    double light_twitches;       // 默认 1
    int32_t light_behaviour;     // LightBehaviour (0..2), 默认 Brighter(0)
    int32_t light_seed;

    // Scale
    double scale_amount;         // 默认 50
    double scale_twitches;       // 默认 1
    double scale_origin_x;       // 归一化 [0..1] 或图层坐标(在提取时统一转为完整分辨率图层像素坐标)
    double scale_origin_y;
    double scale_origin_rand;    // 0..100 (预处理时 *0.01)
    double scale_motion_blur;    // 0..100 (预处理时 *0.01)
    int32_t scale_seed;

    // Slide
    double slide_amount;         // 默认 50
    double slide_twitches;       // 默认 1
    double slide_direction_deg;  // 角度制，默认 0
    double slide_spread;         // 0..1, 默认 1
    double slide_tendency;       // -1..1, 默认 0
    double slide_rgb_split;      // 0..100 (预处理时 *0.01)
    double slide_motion_blur;    // 0..100 (预处理时 *0.01)
    int32_t slide_seed;

    // Time
    double time_amount;          // 默认 50
    double time_twitches;        // 默认 1
    int32_t time_direction;      // TimeDirection (0..2), 默认 Both(0)
    int32_t time_seed;
};

inline TwitchParams MakeDefaultTwitchParams() {
    TwitchParams p{};
    p.amount = 100.0;
    p.speed = 5.0;

    p.enable_blur  = false;
    p.enable_color = false;
    p.enable_light = false;
    p.enable_scale = false;
    p.enable_slide = false;
    p.enable_time  = false;

    p.ease_in = 1.0;
    p.ease_out = 1.0;
    p.border = BORDER_MIRROR;
    p.show_twitch_only = false;
    p.seed = 0;
    p.randomize_minimum = 0.0;

    p.blur_amount = 50.0;
    p.blur_twitches = 1.0;
    p.blur_tint[0] = 1.0f; p.blur_tint[1] = 1.0f; p.blur_tint[2] = 1.0f;
    p.blur_holdout = 0.0;
    p.blur_holdout_sharp = 1.0;
    p.blur_boost = 100.0;
    p.blur_opacity = 100.0;
    p.blur_transfer_mode = BLUR_MODE_NORMAL;
    p.blur_aspect = 0.0;
    p.blur_use_lens = false;
    p.blur_seed = 0;

    p.color_amount = 50.0;
    p.color_twitches = 1.0;
    p.colorize[0] = 1.0f;
    p.colorize[1] = static_cast<float>(162.0 / 255.0);
    p.colorize[2] = 0.0f;
    p.color_randomize = 0.0;
    p.color_seed = 0;

    p.light_amount = 50.0;
    p.light_twitches = 1.0;
    p.light_behaviour = LIGHT_BRIGHTER;
    p.light_seed = 0;

    p.scale_amount = 50.0;
    p.scale_twitches = 1.0;
    p.scale_origin_x = 0.5;
    p.scale_origin_y = 0.5;
    p.scale_origin_rand = 0.0;
    p.scale_motion_blur = 0.0;
    p.scale_seed = 0;

    p.slide_amount = 50.0;
    p.slide_twitches = 1.0;
    p.slide_direction_deg = 0.0;
    p.slide_spread = 1.0;
    p.slide_tendency = 0.0;
    p.slide_rgb_split = 0.0;
    p.slide_motion_blur = 100.0;
    p.slide_seed = 0;

    p.time_amount = 50.0;
    p.time_twitches = 1.0;
    p.time_direction = TIME_BOTH;
    p.time_seed = 0;
    return p;
}

// ============================================================================
// AE 参数注册辅助函数（Windows 自动转系统 CP_ACP/GBK，macOS 直接输出 UTF-8）
// ============================================================================
namespace ae_param_util {

#ifdef _WIN32
inline std::string WideToAnsi(const wchar_t* w) {
    if (!w || !w[0]) return std::string();
    int n = WideCharToMultiByte(CP_ACP, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return std::string();
    std::string out(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_ACP, 0, w, -1, &out[0], n, nullptr, nullptr);
    return out;
}
#else
inline std::string WideToAnsi(const wchar_t* w) {
    if (!w || !w[0]) return std::string();
    std::string out;
    for (const wchar_t* p = w; *p != 0; ++p) {
        uint32_t cp = static_cast<uint32_t>(*p);
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }
    return out;
}
#endif

// 持久化 ANSI 字符串池（供 PF_PopupDef.nameptr 长期指向，绝不悬空）
inline const char* WideToPersistentAnsi(const wchar_t* w) {
    static std::mutex mtx;
    static std::deque<std::string> pool;
    std::string s = WideToAnsi(w);
    std::lock_guard<std::mutex> lk(mtx);
    for (const auto& existing : pool) {
        if (existing == s) return existing.c_str();
    }
    pool.push_back(std::move(s));
    return pool.back().c_str();
}

// 安全将宽字符串转为系统 ANSI/GBK 并写入 32 字节定长缓冲（绝不拆半个多字节汉字）
inline void CopyNameW(char dst[32], const wchar_t* src_w) {
    std::memset(dst, 0, 32);
    if (!src_w || !src_w[0]) return;
    std::wstring cur(src_w);
    while (!cur.empty()) {
        std::string a = WideToAnsi(cur.c_str());
        if (a.size() <= 31) {
            std::memcpy(dst, a.data(), a.size());
            return;
        }
        cur.pop_back();
    }
}

inline PF_Err AddFloatSlider(
    PF_InData* in_data,
    const wchar_t* name,
    double valid_min, double valid_max,
    double slider_min, double slider_max,
    double dflt, int16_t precision, int16_t display_flags,
    int32_t disk_id,
    bool init_disabled = false)
{
    PF_ParamDef def{};
    def.id = disk_id;
    def.ui_flags = init_disabled ? PF_PUI_DISABLED : PF_PUI_NONE;
    def.param_type = PF_Param_FLOAT_SLIDER;
    def.flags = PF_ParamFlag_COLLAPSE_TWIRLY;
    CopyNameW(def.name, name);
    def.u.fs_d.value = dflt;
    def.u.fs_d.valid_min = static_cast<float>(valid_min);
    def.u.fs_d.valid_max = static_cast<float>(valid_max);
    def.u.fs_d.slider_min = static_cast<float>(slider_min);
    def.u.fs_d.slider_max = static_cast<float>(slider_max);
    def.u.fs_d.dflt = static_cast<float>(dflt);
    def.u.fs_d.precision = precision;
    def.u.fs_d.display_flags = display_flags;
    def.u.fs_d.curve_tolerance = 0.05f;
    return in_data->inter.add_param(in_data->effect_ref, -1, &def);
}

inline PF_Err AddIntSlider(
    PF_InData* in_data,
    const wchar_t* name,
    int32_t valid_min, int32_t valid_max,
    int32_t slider_min, int32_t slider_max,
    int32_t dflt, int32_t disk_id,
    bool init_disabled = false)
{
    PF_ParamDef def{};
    def.id = disk_id;
    def.ui_flags = init_disabled ? PF_PUI_DISABLED : PF_PUI_NONE;
    def.param_type = PF_Param_SLIDER;
    def.flags = PF_ParamFlag_COLLAPSE_TWIRLY;
    CopyNameW(def.name, name);
    def.u.sd.value = dflt;
    def.u.sd.valid_min = valid_min;
    def.u.sd.valid_max = valid_max;
    def.u.sd.slider_min = slider_min;
    def.u.sd.slider_max = slider_max;
    def.u.sd.dflt = dflt;
    return in_data->inter.add_param(in_data->effect_ref, -1, &def);
}

inline PF_Err AddCheckbox(
    PF_InData* in_data,
    const wchar_t* name,
    bool dflt,
    int32_t disk_id,
    bool init_disabled = false,
    PF_ParamFlags flags = PF_ParamFlag_COLLAPSE_TWIRLY)
{
    PF_ParamDef def{};
    def.id = disk_id;
    def.ui_flags = init_disabled ? PF_PUI_DISABLED : PF_PUI_NONE;
    def.param_type = PF_Param_CHECKBOX;
    def.flags = flags;
    CopyNameW(def.name, name);
    def.u.bd.value = dflt ? 1 : 0;
    def.u.bd.dephault = dflt ? 1 : 0;
    def.u.bd.nameptr = "";
    return in_data->inter.add_param(in_data->effect_ref, -1, &def);
}

inline PF_Err AddPopup(
    PF_InData* in_data,
    const wchar_t* name,
    int16_t num_choices,
    int16_t dflt_1based,
    const wchar_t* choices_pipe_sep,
    int32_t disk_id,
    bool init_disabled = false)
{
    PF_ParamDef def{};
    def.id = disk_id;
    def.ui_flags = init_disabled ? PF_PUI_DISABLED : PF_PUI_NONE;
    def.param_type = PF_Param_POPUP;
    def.flags = PF_ParamFlag_COLLAPSE_TWIRLY;
    CopyNameW(def.name, name);
    def.u.pd.value = dflt_1based;
    def.u.pd.num_choices = num_choices;
    def.u.pd.dephault = dflt_1based;
    def.u.pd.nameptr = WideToPersistentAnsi(choices_pipe_sep);
    return in_data->inter.add_param(in_data->effect_ref, -1, &def);
}

inline PF_Err AddColor(
    PF_InData* in_data,
    const wchar_t* name,
    uint8_t r, uint8_t g, uint8_t b,
    int32_t disk_id,
    bool init_disabled = false)
{
    PF_ParamDef def{};
    def.id = disk_id;
    def.ui_flags = init_disabled ? PF_PUI_DISABLED : PF_PUI_NONE;
    def.param_type = PF_Param_COLOR;
    def.flags = PF_ParamFlag_COLLAPSE_TWIRLY;
    CopyNameW(def.name, name);
    def.u.cd.value = PF_Pixel8{255, r, g, b};
    def.u.cd.dephault = PF_Pixel8{255, r, g, b};
    return in_data->inter.add_param(in_data->effect_ref, -1, &def);
}

inline PF_Err AddAngle(
    PF_InData* in_data,
    const wchar_t* name,
    double dflt_deg,
    int32_t disk_id,
    bool init_disabled = false)
{
    PF_ParamDef def{};
    def.id = disk_id;
    def.ui_flags = init_disabled ? PF_PUI_DISABLED : PF_PUI_NONE;
    def.param_type = PF_Param_ANGLE;
    def.flags = PF_ParamFlag_COLLAPSE_TWIRLY;
    CopyNameW(def.name, name);
    PF_Fixed fx = static_cast<PF_Fixed>(dflt_deg * 65536.0);
    def.u.ad.value = fx;
    def.u.ad.dephault = fx;
    return in_data->inter.add_param(in_data->effect_ref, -1, &def);
}

inline PF_Err AddPoint(
    PF_InData* in_data,
    const wchar_t* name,
    double pct_x, double pct_y,
    int32_t disk_id,
    bool init_disabled = false)
{
    PF_ParamDef def{};
    def.id = disk_id;
    def.ui_flags = init_disabled ? PF_PUI_DISABLED : PF_PUI_NONE;
    def.param_type = PF_Param_POINT;
    def.flags = PF_ParamFlag_COLLAPSE_TWIRLY;
    CopyNameW(def.name, name);
    PF_Fixed fx = static_cast<PF_Fixed>(pct_x * 65536.0);
    PF_Fixed fy = static_cast<PF_Fixed>(pct_y * 65536.0);
    def.u.td.x_value = fx;
    def.u.td.y_value = fy;
    def.u.td.x_dephault = fx;
    def.u.td.y_dephault = fy;
    def.u.td.restrict_bounds = 0;
    return in_data->inter.add_param(in_data->effect_ref, -1, &def);
}

inline PF_Err AddGroupStart(
    PF_InData* in_data,
    const wchar_t* name,
    int32_t disk_id,
    bool start_collapsed = false,
    bool init_disabled = false)
{
    PF_ParamDef def{};
    def.id = disk_id;
    def.ui_flags = init_disabled ? PF_PUI_DISABLED : PF_PUI_NONE;
    def.param_type = PF_Param_GROUP_START;
    if (start_collapsed) def.flags = PF_ParamFlag_START_COLLAPSED;
    CopyNameW(def.name, name);
    return in_data->inter.add_param(in_data->effect_ref, -1, &def);
}

inline PF_Err AddGroupEnd(PF_InData* in_data, int32_t disk_id) {
    PF_ParamDef def{};
    def.id = disk_id;
    def.param_type = PF_Param_GROUP_END;
    def.flags = PF_ParamFlag_COLLAPSE_TWIRLY;
    return in_data->inter.add_param(in_data->effect_ref, -1, &def);
}

inline PF_Err RegisterAllTwitchParams(PF_InData* in_data, PF_OutData* out_data) {
    // 原版 twitch.aex (0x18006F1E0) 将 DBL_MAX 转为 float (+inf, 0x7F800000) 写入无上限浮点滑块的 valid_max
    constexpr double kMaxF = std::numeric_limits<double>::infinity();
    constexpr PF_ParamFlags kEnableChkFlags = PF_ParamFlag_COLLAPSE_TWIRLY | PF_ParamFlag_SUPERVISE;
    PF_Err err = PF_Err_NONE;

    #define CHECK_ERR(call) do { err = (call); if (err != PF_Err_NONE) return err; } while (0)

    CHECK_ERR(AddFloatSlider(in_data, L"总量", 0.0, kMaxF, 0.0, 500.0, 100.0, 2, 0, DISK_AMOUNT));
    CHECK_ERR(AddFloatSlider(in_data, L"速度", 0.0, kMaxF, 0.0, 500.0, 5.0,   2, 0, DISK_SPEED));

    CHECK_ERR(AddGroupStart(in_data, L"启用", DISK_ENABLE_GROUP_START, false));
    CHECK_ERR(AddCheckbox(in_data, L"模糊", false, DISK_ENABLE_BLUR,  false, kEnableChkFlags));
    CHECK_ERR(AddCheckbox(in_data, L"颜色", false, DISK_ENABLE_COLOR, false, kEnableChkFlags));
    CHECK_ERR(AddCheckbox(in_data, L"亮度", false, DISK_ENABLE_LIGHT, false, kEnableChkFlags));
    CHECK_ERR(AddCheckbox(in_data, L"缩放", false, DISK_ENABLE_SCALE, false, kEnableChkFlags));
    CHECK_ERR(AddCheckbox(in_data, L"滑动", false, DISK_ENABLE_SLIDE, false, kEnableChkFlags));
    CHECK_ERR(AddCheckbox(in_data, L"时间", false, DISK_ENABLE_TIME,  false, kEnableChkFlags));
    CHECK_ERR(AddGroupEnd(in_data, DISK_ENABLE_GROUP_END));

    CHECK_ERR(AddGroupStart(in_data, L"行为控制", DISK_BEHAVIOUR_GROUP_START, true));
    CHECK_ERR(AddFloatSlider(in_data, L"缓入", 0.0, 100.0, 0.0, 5.0, 1.0, 2, 0, DISK_EASE_IN));
    CHECK_ERR(AddFloatSlider(in_data, L"缓出", 0.0, 100.0, 0.0, 5.0, 1.0, 2, 0, DISK_EASE_OUT));
    CHECK_ERR(AddPopup(in_data, L"边缘模式", 4, 1, L"镜像|平铺|忽略|扩展", DISK_BORDER));
    CHECK_ERR(AddCheckbox(in_data, L"仅显示抖动帧", false, DISK_SHOW_TWITCH_ONLY));
    CHECK_ERR(AddIntSlider(in_data, L"随机种子", 0, 999, 0, 999, 0, DISK_SEED));
    CHECK_ERR(AddFloatSlider(in_data, L"最小随机幅度", 0.0, 100.0, 0.0, 100.0, 0.0, 2, 0, DISK_RANDOMIZE_MINIMUM));
    CHECK_ERR(AddGroupEnd(in_data, DISK_BEHAVIOUR_GROUP_END));

    CHECK_ERR(AddGroupStart(in_data, L"效果控制", DISK_OPERATORS_GROUP_START, true));

    // 模糊（默认未启用 -> 初始置灰，勾选“启用 > 模糊”后高亮启用）
    CHECK_ERR(AddGroupStart(in_data, L"模糊", DISK_BLUR_GROUP_START, true, true));
    CHECK_ERR(AddFloatSlider(in_data, L"模糊数量",         0.0, kMaxF, 0.0, 100.0, 50.0,  2, 0, DISK_BLUR_AMOUNT, true));
    CHECK_ERR(AddFloatSlider(in_data, L"模糊频率 [次/秒]", 0.0, kMaxF, 0.0, 50.0,  1.0,   2, 0, DISK_BLUR_TWITCHES, true));
    CHECK_ERR(AddColor(in_data, L"模糊着色", 255, 255, 255, DISK_BLUR_TINT, true));
    CHECK_ERR(AddFloatSlider(in_data, L"模糊阈值",         0.0, kMaxF, 0.0, 1.0,   0.0,   2, 0, DISK_BLUR_HOLDOUT, true));
    CHECK_ERR(AddFloatSlider(in_data, L"模糊阈值锐度",     0.0, kMaxF, 0.0, 5.0,   1.0,   2, 0, DISK_BLUR_HOLDOUT_SHARPNESS, true));
    CHECK_ERR(AddFloatSlider(in_data, L"模糊增强",         0.0, kMaxF, 0.0, 500.0, 100.0, 2, 0, DISK_BLUR_BOOST, true));
    CHECK_ERR(AddFloatSlider(in_data, L"模糊不透明度",     0.0, 100.0, 0.0, 100.0, 100.0, 2, 0, DISK_BLUR_OPACITY, true));
    CHECK_ERR(AddPopup(in_data, L"模糊混合模式", 6, 2, L"无|正常|滤色|相加|正片叠底|叠加", DISK_BLUR_TRANSFER_MODE, true));
    CHECK_ERR(AddFloatSlider(in_data, L"模糊宽高比",      -1.0, 1.0,  -1.0, 1.0,   0.0,   2, 0, DISK_BLUR_ASPECT, true));
    CHECK_ERR(AddCheckbox(in_data, L"使用镜头模糊", false, DISK_BLUR_USE_LENS, true));
    CHECK_ERR(AddIntSlider(in_data, L"独立模糊种子", 0, 999, 0, 999, 0, DISK_BLUR_SEED, true));
    CHECK_ERR(AddGroupEnd(in_data, DISK_BLUR_GROUP_END));

    // 颜色
    CHECK_ERR(AddGroupStart(in_data, L"颜色", DISK_COLOR_GROUP_START, true, true));
    CHECK_ERR(AddFloatSlider(in_data, L"颜色数量",         0.0, kMaxF, 0.0, 100.0, 50.0, 2, 0, DISK_COLOR_AMOUNT, true));
    CHECK_ERR(AddFloatSlider(in_data, L"颜色频率 [次/秒]", 0.0, kMaxF, 0.0, 50.0,  1.0,  2, 0, DISK_COLOR_TWITCHES, true));
    CHECK_ERR(AddColor(in_data, L"着色颜色", 255, 162, 0, DISK_COLOR_COLORIZE, true));
    CHECK_ERR(AddFloatSlider(in_data, L"颜色随机",         0.0, 100.0, 0.0, 100.0, 0.0,  2, 0, DISK_COLOR_RANDOMIZE, true));
    CHECK_ERR(AddIntSlider(in_data, L"独立颜色种子", 0, 999, 0, 999, 0, DISK_COLOR_SEED, true));
    CHECK_ERR(AddGroupEnd(in_data, DISK_COLOR_GROUP_END));

    // 亮度
    CHECK_ERR(AddGroupStart(in_data, L"亮度", DISK_LIGHT_GROUP_START, true, true));
    CHECK_ERR(AddFloatSlider(in_data, L"亮度数量",         0.0, kMaxF, 0.0, 100.0, 50.0, 2, 0, DISK_LIGHT_AMOUNT, true));
    CHECK_ERR(AddFloatSlider(in_data, L"亮度频率 [次/秒]", 0.0, kMaxF, 0.0, 50.0,  1.0,  2, 0, DISK_LIGHT_TWITCHES, true));
    CHECK_ERR(AddPopup(in_data, L"亮度模式", 3, 1, L"变亮|变暗|双向", DISK_LIGHT_BEHAVIOUR, true));
    CHECK_ERR(AddIntSlider(in_data, L"独立亮度种子", 0, 999, 0, 999, 0, DISK_LIGHT_SEED, true));
    CHECK_ERR(AddGroupEnd(in_data, DISK_LIGHT_GROUP_END));

    // 缩放
    CHECK_ERR(AddGroupStart(in_data, L"缩放", DISK_SCALE_GROUP_START, true, true));
    CHECK_ERR(AddFloatSlider(in_data, L"缩放数量",         0.0, kMaxF, 0.0, 100.0, 50.0, 2, 0, DISK_SCALE_AMOUNT, true));
    CHECK_ERR(AddFloatSlider(in_data, L"缩放频率 [次/秒]", 0.0, kMaxF, 0.0, 50.0,  1.0,  2, 0, DISK_SCALE_TWITCHES, true));
    CHECK_ERR(AddPoint(in_data, L"缩放中心", 50.0, 50.0, DISK_SCALE_ORIGIN, true));
    CHECK_ERR(AddFloatSlider(in_data, L"缩放中心随机",     0.0, 100.0, 0.0, 100.0, 0.0,  2, 0, DISK_SCALE_ORIGIN_RANDOMIZE, true));
    CHECK_ERR(AddFloatSlider(in_data, L"缩放运动模糊",     0.0, 100.0, 0.0, 100.0, 0.0,  0, 0, DISK_SCALE_MOTION_BLUR, true));
    CHECK_ERR(AddIntSlider(in_data, L"独立缩放种子", 0, 999, 0, 999, 0, DISK_SCALE_SEED, true));
    CHECK_ERR(AddGroupEnd(in_data, DISK_SCALE_GROUP_END));

    // 滑动
    CHECK_ERR(AddGroupStart(in_data, L"滑动", DISK_SLIDE_GROUP_START, true, true));
    CHECK_ERR(AddFloatSlider(in_data, L"滑动数量",         0.0, kMaxF, 0.0, 100.0, 50.0,  2, 0, DISK_SLIDE_AMOUNT, true));
    CHECK_ERR(AddFloatSlider(in_data, L"滑动频率 [次/秒]", 0.0, kMaxF, 0.0, 50.0,  1.0,   2, 0, DISK_SLIDE_TWITCHES, true));
    CHECK_ERR(AddAngle(in_data, L"滑动方向", 0.0, DISK_SLIDE_DIRECTION, true));
    CHECK_ERR(AddFloatSlider(in_data, L"滑动扩散",         0.0, 1.0,   0.0, 1.0,   1.0,   2, 0, DISK_SLIDE_SPREAD, true));
    CHECK_ERR(AddFloatSlider(in_data, L"滑动倾向",        -1.0, 1.0,  -1.0, 1.0,   0.0,   2, 0, DISK_SLIDE_TENDENCY, true));
    CHECK_ERR(AddFloatSlider(in_data, L"滑动 RGB 分离",    0.0, 100.0, 0.0, 100.0, 0.0,   2, 0, DISK_SLIDE_RGB_SPLIT, true));
    CHECK_ERR(AddFloatSlider(in_data, L"滑动运动模糊",     0.0, 100.0, 0.0, 100.0, 100.0, 2, 0, DISK_SLIDE_MOTION_BLUR, true));
    CHECK_ERR(AddIntSlider(in_data, L"独立滑动种子", 0, 999, 0, 999, 0, DISK_SLIDE_SEED, true));
    CHECK_ERR(AddGroupEnd(in_data, DISK_SLIDE_GROUP_END));

    // 时间
    CHECK_ERR(AddGroupStart(in_data, L"时间", DISK_TIME_GROUP_START, true, true));
    CHECK_ERR(AddFloatSlider(in_data, L"时间数量",         0.0, kMaxF, 0.0, 100.0, 50.0, 2, 0, DISK_TIME_AMOUNT, true));
    CHECK_ERR(AddFloatSlider(in_data, L"时间频率 [次/秒]", 0.0, kMaxF, 0.0, 50.0,  1.0,  2, 0, DISK_TIME_TWITCHES, true));
    CHECK_ERR(AddPopup(in_data, L"时间方向", 3, 1, L"双向|仅向前|仅向后", DISK_TIME_DIRECTION, true));
    CHECK_ERR(AddIntSlider(in_data, L"独立时间种子", 0, 999, 0, 999, 0, DISK_TIME_SEED, true));
    CHECK_ERR(AddGroupEnd(in_data, DISK_TIME_GROUP_END));

    CHECK_ERR(AddGroupEnd(in_data, DISK_OPERATORS_GROUP_END));

    #undef CHECK_ERR
    out_data->num_params = PARAM_NUM_PARAMS;
    return PF_Err_NONE;
}

// 在 SmartPreRender / SmartRender 中线程安全地签出全部参数并构造 TwitchParams
inline PF_Err CheckoutAllTwitchParams(PF_InData* in_data, TwitchParams& out) {
    out = MakeDefaultTwitchParams();
    auto get_param = [&](PF_ParamIndex idx, PF_ParamDef& def) -> PF_Err {
        std::memset(&def, 0, sizeof(def));
        return in_data->inter.checkout_param(
            in_data->effect_ref, idx,
            in_data->current_time, in_data->time_step, in_data->time_scale, &def);
    };
    auto release_param = [&](PF_ParamDef& def) {
        in_data->inter.checkin_param(in_data->effect_ref, &def);
    };

    auto read_float = [&](PF_ParamIndex idx, double& dst) -> PF_Err {
        PF_ParamDef d{};
        PF_Err e = get_param(idx, d);
        if (e == PF_Err_NONE) { dst = d.u.fs_d.value; release_param(d); }
        return e;
    };
    auto read_int = [&](PF_ParamIndex idx, int32_t& dst) -> PF_Err {
        PF_ParamDef d{};
        PF_Err e = get_param(idx, d);
        if (e == PF_Err_NONE) { dst = d.u.sd.value; release_param(d); }
        return e;
    };
    auto read_bool = [&](PF_ParamIndex idx, bool& dst) -> PF_Err {
        PF_ParamDef d{};
        PF_Err e = get_param(idx, d);
        if (e == PF_Err_NONE) { dst = (d.u.bd.value != 0); release_param(d); }
        return e;
    };
    auto read_popup0 = [&](PF_ParamIndex idx, int32_t& dst, int32_t max_val) -> PF_Err {
        PF_ParamDef d{};
        PF_Err e = get_param(idx, d);
        if (e == PF_Err_NONE) {
            int32_t v = d.u.pd.value - 1;
            dst = (std::max)(0, (std::min)(v, max_val));
            release_param(d);
        }
        return e;
    };
    const PF_ColorParamSuite1* color_suite = nullptr;
    struct ColorSuiteReleaser {
        SPBasicSuite* basic;
        bool acquired;
        ~ColorSuiteReleaser() {
            if (acquired && basic && basic->ReleaseSuite) {
                basic->ReleaseSuite(kPFColorParamSuite, kPFColorParamSuiteVersion1);
            }
        }
    } color_releaser{ in_data->pica_basicP, false };

    auto ensure_color_suite = [&]() {
        if (!color_releaser.acquired && in_data->pica_basicP && in_data->pica_basicP->AcquireSuite) {
            if (in_data->pica_basicP->AcquireSuite(
                    kPFColorParamSuite, kPFColorParamSuiteVersion1,
                    reinterpret_cast<const void**>(&color_suite)) == 0 && color_suite)
            {
                color_releaser.acquired = true;
            }
        }
    };

    auto read_color = [&](PF_ParamIndex idx, float dst[3]) -> PF_Err {
        ensure_color_suite();
        PF_ParamDef d{};
        PF_Err e = get_param(idx, d);
        if (e == PF_Err_NONE) {
            PF_PixelFloat fp{};
            if (color_suite && color_suite->PF_GetFloatingPointColorFromColorDef &&
                color_suite->PF_GetFloatingPointColorFromColorDef(in_data->effect_ref, &d, &fp) == PF_Err_NONE)
            {
                dst[0] = fp.red;
                dst[1] = fp.green;
                dst[2] = fp.blue;
            } else {
                dst[0] = static_cast<float>(d.u.cd.value.red)   / 255.0f;
                dst[1] = static_cast<float>(d.u.cd.value.green) / 255.0f;
                dst[2] = static_cast<float>(d.u.cd.value.blue)  / 255.0f;
            }
            release_param(d);
        }
        return e;
    };
    auto read_angle = [&](PF_ParamIndex idx, double& dst_deg) -> PF_Err {
        PF_ParamDef d{};
        PF_Err e = get_param(idx, d);
        if (e == PF_Err_NONE) {
            dst_deg = static_cast<double>(d.u.ad.value) / 65536.0;
            release_param(d);
        }
        return e;
    };
    auto read_point_norm = [&](PF_ParamIndex idx, double& nx, double& ny) -> PF_Err {
        PF_ParamDef d{};
        PF_Err e = get_param(idx, d);
        if (e == PF_Err_NONE) {
            // AE 中 Point 参数签出的是降采样后的图层坐标（16.16 定点），转换为归一化 [0..1]
            double dsx = (in_data->downsample_x.den > 0) ? (static_cast<double>(in_data->downsample_x.num) / in_data->downsample_x.den) : 1.0;
            double dsy = (in_data->downsample_y.den > 0) ? (static_cast<double>(in_data->downsample_y.num) / in_data->downsample_y.den) : 1.0;
            double full_w = (std::max)(1.0, static_cast<double>(in_data->width)  * dsx);
            double full_h = (std::max)(1.0, static_cast<double>(in_data->height) * dsy);
            nx = (static_cast<double>(d.u.td.x_value) / 65536.0) / full_w;
            ny = (static_cast<double>(d.u.td.y_value) / 65536.0) / full_h;
            release_param(d);
        }
        return e;
    };

    PF_Err err = PF_Err_NONE;
    #define R(call) do { err = (call); if (err != PF_Err_NONE) return err; } while (0)

    R(read_float(PARAM_AMOUNT, out.amount));
    R(read_float(PARAM_SPEED,  out.speed));

    R(read_bool(PARAM_ENABLE_BLUR,  out.enable_blur));
    R(read_bool(PARAM_ENABLE_COLOR, out.enable_color));
    R(read_bool(PARAM_ENABLE_LIGHT, out.enable_light));
    R(read_bool(PARAM_ENABLE_SCALE, out.enable_scale));
    R(read_bool(PARAM_ENABLE_SLIDE, out.enable_slide));
    R(read_bool(PARAM_ENABLE_TIME,  out.enable_time));

    R(read_popup0(PARAM_BORDER,  out.border, 3));
    R(read_bool(PARAM_SHOW_TWITCH_ONLY, out.show_twitch_only));

    const bool any_op_enabled =
        out.enable_blur || out.enable_color || out.enable_light ||
        out.enable_scale || out.enable_slide || out.enable_time;
    if (!any_op_enabled || out.speed <= 0.0) {
        return PF_Err_NONE;
    }

    R(read_float(PARAM_EASE_IN,  out.ease_in));
    R(read_float(PARAM_EASE_OUT, out.ease_out));
    R(read_int(PARAM_SEED, out.seed));
    R(read_float(PARAM_RANDOMIZE_MINIMUM, out.randomize_minimum));

    if (out.enable_blur) {
        R(read_float(PARAM_BLUR_AMOUNT,            out.blur_amount));
        R(read_float(PARAM_BLUR_TWITCHES,          out.blur_twitches));
        R(read_color(PARAM_BLUR_TINT,              out.blur_tint));
        R(read_float(PARAM_BLUR_HOLDOUT,           out.blur_holdout));
        R(read_float(PARAM_BLUR_HOLDOUT_SHARPNESS, out.blur_holdout_sharp));
        R(read_float(PARAM_BLUR_BOOST,             out.blur_boost));
        R(read_float(PARAM_BLUR_OPACITY,           out.blur_opacity));
        R(read_popup0(PARAM_BLUR_TRANSFER_MODE,    out.blur_transfer_mode, 5));
        R(read_float(PARAM_BLUR_ASPECT,            out.blur_aspect));
        R(read_bool(PARAM_BLUR_USE_LENS,           out.blur_use_lens));
        R(read_int(PARAM_BLUR_SEED,                out.blur_seed));
    }

    if (out.enable_color) {
        R(read_float(PARAM_COLOR_AMOUNT,    out.color_amount));
        R(read_float(PARAM_COLOR_TWITCHES,  out.color_twitches));
        R(read_color(PARAM_COLOR_COLORIZE,  out.colorize));
        R(read_float(PARAM_COLOR_RANDOMIZE, out.color_randomize));
        R(read_int(PARAM_COLOR_SEED,        out.color_seed));
    }

    if (out.enable_light) {
        R(read_float(PARAM_LIGHT_AMOUNT,    out.light_amount));
        R(read_float(PARAM_LIGHT_TWITCHES,  out.light_twitches));
        R(read_popup0(PARAM_LIGHT_BEHAVIOUR, out.light_behaviour, 2));
        R(read_int(PARAM_LIGHT_SEED,        out.light_seed));
    }

    if (out.enable_scale) {
        R(read_float(PARAM_SCALE_AMOUNT,           out.scale_amount));
        R(read_float(PARAM_SCALE_TWITCHES,         out.scale_twitches));
        R(read_point_norm(PARAM_SCALE_ORIGIN,      out.scale_origin_x, out.scale_origin_y));
        R(read_float(PARAM_SCALE_ORIGIN_RANDOMIZE, out.scale_origin_rand));
        R(read_float(PARAM_SCALE_MOTION_BLUR,      out.scale_motion_blur));
        R(read_int(PARAM_SCALE_SEED,               out.scale_seed));
    }

    if (out.enable_slide) {
        R(read_float(PARAM_SLIDE_AMOUNT,      out.slide_amount));
        R(read_float(PARAM_SLIDE_TWITCHES,    out.slide_twitches));
        R(read_angle(PARAM_SLIDE_DIRECTION,   out.slide_direction_deg));
        R(read_float(PARAM_SLIDE_SPREAD,      out.slide_spread));
        R(read_float(PARAM_SLIDE_TENDENCY,    out.slide_tendency));
        R(read_float(PARAM_SLIDE_RGB_SPLIT,   out.slide_rgb_split));
        R(read_float(PARAM_SLIDE_MOTION_BLUR, out.slide_motion_blur));
        R(read_int(PARAM_SLIDE_SEED,          out.slide_seed));
    }

    if (out.enable_time) {
        R(read_float(PARAM_TIME_AMOUNT,    out.time_amount));
        R(read_float(PARAM_TIME_TWITCHES,  out.time_twitches));
        R(read_popup0(PARAM_TIME_DIRECTION, out.time_direction, 2));
        R(read_int(PARAM_TIME_SEED,        out.time_seed));
    }

    #undef R
    return PF_Err_NONE;
}

// 签出上一帧 (current_time - local_time_step) 的 4 项动态参数，严格对应原版 0x18006bd60 / 0x18006bee0
inline void CheckoutPrevTwitchParams(
    PF_InData* in_data, const TwitchParams& cur,
    double& out_amount, double& out_slide_amt, double& out_scale_amt, double& out_min_rand)
{
    out_amount    = cur.amount;
    out_slide_amt = cur.slide_amount;
    out_scale_amt = cur.scale_amount;
    out_min_rand  = cur.randomize_minimum;
    if (!in_data || !in_data->inter.checkout_param || cur.speed <= 0.0) return;

    const bool need_slide_prev = cur.enable_slide && cur.slide_twitches > 0.0 && cur.slide_motion_blur > 0.0;
    const bool need_scale_prev = cur.enable_scale && cur.scale_twitches > 0.0 && cur.scale_motion_blur > 0.0;
    if (!need_slide_prev && !need_scale_prev) return;

    const A_long lts = (in_data->local_time_step > 0) ? in_data->local_time_step : in_data->time_step;
    if (lts <= 0) return;

    const A_long prev_t = in_data->current_time - lts;
    auto read_prev = [&](PF_ParamIndex idx, double& dst) {
        PF_ParamDef d{};
        if (in_data->inter.checkout_param(
                in_data->effect_ref, idx, prev_t, in_data->time_step, in_data->time_scale, &d) == PF_Err_NONE)
        {
            dst = d.u.fs_d.value;
            in_data->inter.checkin_param(in_data->effect_ref, &d);
        }
    };
    read_prev(PARAM_AMOUNT, out_amount);
    read_prev(PARAM_RANDOMIZE_MINIMUM, out_min_rand);
    if (need_slide_prev) read_prev(PARAM_SLIDE_AMOUNT, out_slide_amt);
    if (need_scale_prev) read_prev(PARAM_SCALE_AMOUNT, out_scale_amt);
}

} // namespace ae_param_util
