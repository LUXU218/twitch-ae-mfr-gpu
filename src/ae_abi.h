#pragma once
// After Effects 64-bit C ABI 精简头文件（基于真实 AE 2026 FLT.dll / PF.dll 二进制核实）
// 仅保留 SmartFX、MFR（多帧渲染）与原生 GPU 加速所需定义，并通过 static_assert 锁定关键偏移。

#include <cstdint>
#include <cstddef>

#if defined(_MSC_VER) || defined(__clang__) || defined(__GNUC__)
#pragma pack(push, 8)
#endif

// ============================================================================
// 基础标量与通用类型
// ============================================================================
typedef int32_t  A_long;
typedef uint32_t A_u_long;
typedef int16_t  A_short;
typedef uint16_t A_u_short;
typedef int8_t   A_char;
typedef uint8_t  A_u_char;
typedef uint8_t  A_Boolean;
typedef double   PF_FpLong;
typedef float    PF_FpShort;
typedef int32_t  PF_Fixed;
typedef int32_t  PF_Err;
typedef uint8_t  PF_Boolean;
typedef int32_t  PF_ParamIndex;
typedef uint32_t PF_OutFlags;
typedef uint32_t PF_OutFlags2;
typedef uint32_t PF_InFlags;
typedef uint32_t PF_WorldFlags;
typedef uint32_t PF_ParamFlags;
typedef uint32_t PF_ParamUIFlags;
typedef int32_t  PF_PixelFormat;
typedef void*    PF_ProgPtr;
typedef void**   PF_Handle;

// 错误码
enum : PF_Err {
    PF_Err_NONE                    = 0,
    PF_Err_OUT_OF_MEMORY           = 4,
    PF_Err_INTERNAL_STRUCT_DAMAGED = 512,
    PF_Err_INVALID_INDEX           = 513,
    PF_Err_UNRECOGNIZED_PARAM_TYPE = 514,
    PF_Err_INVALID_CALLBACK        = 515,
    PF_Err_BAD_CALLBACK_PARAM      = 516,
    PF_Interrupt_CANCEL            = 517
};

// ============================================================================
// PF_Cmd 编号（已核实 AE 2026 FLT.dll & Denoiser-III.aex）
// ============================================================================
enum PF_Cmd : int32_t {
    PF_Cmd_ABOUT                       = 0,
    PF_Cmd_GLOBAL_SETUP                = 1,
    PF_Cmd_UNUSED_0                    = 2,
    PF_Cmd_GLOBAL_SETDOWN              = 3,
    PF_Cmd_PARAMS_SETUP                = 4,
    PF_Cmd_SEQUENCE_SETUP              = 5,
    PF_Cmd_SEQUENCE_RESETUP            = 6,
    PF_Cmd_SEQUENCE_FLATTEN            = 7,
    PF_Cmd_SEQUENCE_SETDOWN            = 8,
    PF_Cmd_DO_DIALOG                   = 9,
    PF_Cmd_FRAME_SETUP                 = 10,
    PF_Cmd_RENDER                      = 11,
    PF_Cmd_FRAME_SETDOWN               = 12,
    PF_Cmd_USER_CHANGED_PARAM          = 13,
    PF_Cmd_UPDATE_PARAMS_UI            = 14,
    PF_Cmd_EVENT                       = 15,
    PF_Cmd_GET_EXTERNAL_DEPENDENCIES   = 16,
    PF_Cmd_COMPLETELY_GENERAL          = 17,
    PF_Cmd_QUERY_DYNAMIC_FLAGS         = 18,
    PF_Cmd_AUDIO_RENDER                = 19,
    PF_Cmd_AUDIO_SETUP                 = 20,
    PF_Cmd_AUDIO_SETDOWN               = 21,
    PF_Cmd_ARBITRARY_CALLBACK          = 22,
    PF_Cmd_SMART_PRE_RENDER            = 23,
    PF_Cmd_SMART_RENDER                = 24,
    PF_Cmd_RESERVED1                   = 25,
    PF_Cmd_RESERVED2                   = 26,
    PF_Cmd_RESERVED3                   = 27,
    PF_Cmd_GET_FLATTENED_SEQUENCE_DATA = 28,
    PF_Cmd_TRANSLATE_PARAMS_TO_PREFS   = 29,
    PF_Cmd_RESERVED4                   = 30,
    PF_Cmd_SMART_RENDER_GPU            = 31, // 0x1F (实测 Denoiser-III.aex)
    PF_Cmd_GPU_DEVICE_SETUP            = 32, // 0x20 (实测 AE 2026 FLT.dll @ 0x18005fd17)
    PF_Cmd_GPU_DEVICE_SETDOWN          = 33  // 0x21 (实测 AE 2026 FLT.dll @ 0x18005f913)
};

// ============================================================================
// PF_OutFlags / PF_OutFlags2（已核实 AE 2026 FLT.dll & PiPL）
// ============================================================================
enum : PF_OutFlags {
    PF_OutFlag_NONE                        = 0x00000000,
    PF_OutFlag_WIDE_TIME_INPUT             = (1u << 1),   // 0x00000002 (支持 Time 跨帧采样)
    PF_OutFlag_NON_PARAM_VARY              = (1u << 2),   // 0x00000004 (输出随时间变化)
    PF_OutFlag_PIX_INDEPENDENT             = (1u << 10),  // 0x00000400
    PF_OutFlag_I_EXPAND_BUFFER             = (1u << 9),   // 0x00000200 (Border == Expand 扩张输出框)
    PF_OutFlag_SEND_UPDATE_PARAMS_UI       = (1u << 19),  // 0x00080000
    PF_OutFlag_DEEP_COLOR_AWARE            = (1u << 25),  // 0x02000000 (支持 16bpc)
    PF_OutFlag_USE_OUTPUT_EXTENT           = (1u << 26),  // 0x04000000
    PF_OutFlag_DISPLAY_ERROR_MESSAGE       = (1u << 8)
};

enum : PF_OutFlags2 {
    PF_OutFlag2_NONE                               = 0x00000000,
    PF_OutFlag2_PARAM_GROUP_START_COLLAPSED_FLAG   = (1u << 3),   // 0x00000008
    PF_OutFlag2_SUPPORTS_QUERY_DYNAMIC_FLAGS       = (1u << 7),   // 0x00000080
    PF_OutFlag2_SUPPORTS_SMART_RENDER              = (1u << 10),  // 0x00000400
    PF_OutFlag2_FLOAT_COLOR_AWARE                  = (1u << 12),  // 0x00001000 (支持 32f)
    PF_OutFlag2_SUPPORTS_GPU_RENDER_F32            = (1u << 25),  // 0x02000000 (原生 F32 GPU 渲染)
    PF_OutFlag2_SUPPORTS_THREADED_RENDERING        = (1u << 27),  // 0x08000000 (原生 AE MFR 多帧渲染)
    PF_OutFlag2_SUPPORTS_DIRECTX_RENDERING         = (1u << 29)   // 0x20000000
};

// ============================================================================
// GPU Framework 与像素格式枚举（已核实 PF.dll DeviceFrameworkToPFFramework）
// ============================================================================
enum PF_GPU_Framework : uint32_t {
    PF_GPU_Framework_NONE    = 0,
    PF_GPU_Framework_OPENCL  = 1,
    PF_GPU_Framework_METAL   = 2,
    PF_GPU_Framework_CUDA    = 3,
    PF_GPU_Framework_DIRECTX = 4
};

enum : PF_PixelFormat {
    PF_PixelFormat_INVALID      = 0,
    PF_PixelFormat_ARGB32       = 0x62677261, // 'argb' (CPU 8bpc ARGB)
    PF_PixelFormat_ARGB64       = 0x36316561, // 'ae16' (CPU 16bpc ARGB)
    PF_PixelFormat_ARGB128      = 0x32336561, // 'ae32' (CPU 32f ARGB)
    PF_PixelFormat_GPU_BGRA128  = 0x41444340  // '@CDA' (GPU 32f BGRA, 实测 PF.dll @ 0x180052a20)
};

// ============================================================================
// 几何、像素与有理数结构
// ============================================================================
struct PF_RationalScale {
    A_long   num;
    A_u_long den;
};

struct PF_LRect {
    A_long left;
    A_long top;
    A_long right;
    A_long bottom;
};

typedef PF_LRect PF_Rect;

struct PF_Pixel8 {
    A_u_char alpha;
    A_u_char red;
    A_u_char green;
    A_u_char blue;
};

struct PF_Pixel16 {
    A_u_short alpha;
    A_u_short red;
    A_u_short green;
    A_u_short blue;
};

struct PF_PixelFloat {
    PF_FpShort alpha;
    PF_FpShort red;
    PF_FpShort green;
    PF_FpShort blue;
};

// ============================================================================
// PF_EffectWorld / PF_LayerDef（sizeof == 0x78，实测 PF.dll @ 0x180005d30）
// ============================================================================
enum : PF_WorldFlags {
    PF_WorldFlag_DEEP = (1u << 0) // 16-bit flag in AE SDK
};

struct PF_EffectWorld {
    void*            reserved0;        // +0x00
    void*            reserved1;        // +0x08
    PF_WorldFlags    world_flags;      // +0x10 (byte +0x13: 0=8b, 1=16b, 2=32f)
    uint32_t         _pad_14;          // +0x14
    PF_Pixel8*       data;             // +0x18 (GPU world 时为 nullptr)
    A_long           rowbytes;         // +0x20 (行字节跨度)
    A_long           width;            // +0x24
    A_long           height;           // +0x28
    PF_Rect          extent_hint;      // +0x2C..+0x3B
    uint32_t         _pad_3c;          // +0x3C
    void*            platform_ref;     // +0x40 (GPU frame ref)
    A_long           reserved_long1;   // +0x48 (0xaaaabbbb for plugin-allocated GPU world)
    uint32_t         _pad_4c;          // +0x4C
    void*            reserved_long4;   // +0x50
    PF_RationalScale pix_aspect_ratio; // +0x58
    void*            reserved_long2;   // +0x60
    A_long           origin_x;         // +0x68
    A_long           origin_y;         // +0x6C
    A_long           reserved_long3;   // +0x70
    uint32_t         _pad_74;          // +0x74
};
typedef PF_EffectWorld PF_LayerDef;

static_assert(sizeof(PF_EffectWorld) == 0x78, "PF_EffectWorld size mismatch");
static_assert(offsetof(PF_EffectWorld, data) == 0x18, "data offset");
static_assert(offsetof(PF_EffectWorld, rowbytes) == 0x20, "rowbytes offset");
static_assert(offsetof(PF_EffectWorld, width) == 0x24, "width offset");
static_assert(offsetof(PF_EffectWorld, height) == 0x28, "height offset");
static_assert(offsetof(PF_EffectWorld, origin_x) == 0x68, "origin_x offset");
static_assert(offsetof(PF_EffectWorld, origin_y) == 0x6C, "origin_y offset");

// ============================================================================
// PF_ParamDef（sizeof == 0xB0，实测 twitch.aex & Denoiser-III.aex）
// ============================================================================
enum PF_ParamType : int32_t {
    PF_Param_RESERVED      = -1,
    PF_Param_LAYER         = 0,
    PF_Param_SLIDER        = 1,
    PF_Param_FIX_SLIDER    = 2,
    PF_Param_ANGLE         = 3,
    PF_Param_CHECKBOX      = 4,
    PF_Param_COLOR         = 5,
    PF_Param_POINT         = 6,
    PF_Param_POPUP         = 7,
    PF_Param_CUSTOM        = 8,
    PF_Param_NO_DATA       = 9,
    PF_Param_FLOAT_SLIDER  = 10,
    PF_Param_ARBITRARY_DATA= 11,
    PF_Param_PATH          = 12,
    PF_Param_GROUP_START   = 13,
    PF_Param_GROUP_END     = 14
};

enum : PF_ParamFlags {
    PF_ParamFlag_NONE              = 0,
    PF_ParamFlag_RESERVED1         = (1u << 0), // 0x01
    PF_ParamFlag_CANNOT_TIME_VARY  = (1u << 1), // 0x02 (实测原版 twitch.aex @ 0x18006f2a0)
    PF_ParamFlag_CANNOT_INTERP     = (1u << 2), // 0x04
    PF_ParamFlag_RESERVED2         = (1u << 3), // 0x08
    PF_ParamFlag_RESERVED3         = (1u << 4), // 0x10
    PF_ParamFlag_START_COLLAPSED   = (1u << 5), // 0x20 (PF_ParamFlag_COLLAPSE_TWIRLY)
    PF_ParamFlag_SUPERVISE         = (1u << 6), // 0x40 (实测原版 twitch.aex @ 0x18006f2b4)
    PF_ParamFlag_COLLAPSE_TWIRLY   = (1u << 5)
};

enum : PF_ParamUIFlags {
    PF_PUI_NONE        = 0,
    PF_PUI_DISABLED    = (1u << 5) // 0x20
};

enum : int16_t {
    PF_ValueDisplayFlag_NONE    = 0,
    PF_ValueDisplayFlag_PERCENT = 1,
    PF_ValueDisplayFlag_PIXEL   = 4 // 实测 AE 2026 TDB.dll (0x18003c1f0)：FloatSlider bit 0 = %, bit 2 (0x04) = px
};

struct PF_SliderDef {
    A_long value;           // +0x00
    char   value_str[32];   // +0x04
    char   value_desc[32];  // +0x24
    A_long valid_min;       // +0x44
    A_long valid_max;       // +0x48
    A_long slider_min;      // +0x4C
    A_long slider_max;      // +0x50
    A_long dflt;            // +0x54
};

struct PF_AngleDef {
    PF_Fixed value;         // +0x00 (16.16 degrees)
    PF_Fixed dephault;      // +0x04
};

struct PF_CheckBoxDef {
    A_long      value;      // +0x00
    PF_Boolean  dephault;   // +0x04
    uint8_t     _pad[3];    // +0x05
    const char* nameptr;    // +0x08
};

struct PF_ColorDef {
    PF_Pixel8 value;        // +0x00
    PF_Pixel8 dephault;     // +0x04
};

struct PF_PointDef {
    PF_Fixed   x_value;         // +0x00
    PF_Fixed   y_value;         // +0x04
    char       reserved[3];     // +0x08
    PF_Boolean restrict_bounds; // +0x0B
    PF_Fixed   x_dephault;      // +0x0C (percentage << 16, 0..100)
    PF_Fixed   y_dephault;      // +0x10 (percentage << 16, 0..100)
};

struct PF_PopupDef {
    A_long      value;          // +0x00 (1-based)
    A_short     num_choices;    // +0x04
    A_short     dephault;       // +0x06 (1-based)
    const char* nameptr;        // +0x08 ("A|B|C")
};

struct PF_FloatSliderDef {
    PF_FpLong  value;           // +0x00
    uint8_t    _pad_phase[40];  // +0x08..+0x2F (phase/unused in AE64)
    PF_FpShort valid_min;       // +0x30
    PF_FpShort valid_max;       // +0x34
    PF_FpShort slider_min;      // +0x38
    PF_FpShort slider_max;      // +0x3C
    PF_FpShort dflt;            // +0x40
    A_short    precision;       // +0x44
    A_short    display_flags;   // +0x46
    A_u_long   fs_flags;        // +0x48
    PF_FpShort curve_tolerance; // +0x4C
};

union PF_ParamDefUnion {
    PF_LayerDef       ld;
    PF_SliderDef      sd;
    PF_AngleDef       ad;
    PF_CheckBoxDef    bd;
    PF_ColorDef       cd;
    PF_PointDef       td;
    PF_PopupDef       pd;
    PF_FloatSliderDef fs_d;
};

struct PF_ParamDef {
    PF_ParamIndex    id;          // +0x00 (disk_id)
    PF_ParamUIFlags  ui_flags;    // +0x04
    A_short          ui_width;    // +0x08
    A_short          ui_height;   // +0x0A
    PF_ParamType     param_type;  // +0x0C
    char             name[32];    // +0x10
    PF_ParamFlags    flags;       // +0x30
    A_long           unused;      // +0x34
    PF_ParamDefUnion u;           // +0x38 (size 0x78)
};

static_assert(sizeof(PF_ParamDef) == 0xB0, "PF_ParamDef size mismatch");
static_assert(offsetof(PF_ParamDef, id) == 0x00, "ParamDef::id");
static_assert(offsetof(PF_ParamDef, ui_flags) == 0x04, "ParamDef::ui_flags");
static_assert(offsetof(PF_ParamDef, param_type) == 0x0C, "ParamDef::param_type");
static_assert(offsetof(PF_ParamDef, name) == 0x10, "ParamDef::name");
static_assert(offsetof(PF_ParamDef, flags) == 0x30, "ParamDef::flags");
static_assert(offsetof(PF_ParamDef, u) == 0x38, "ParamDef::u");
static_assert(offsetof(PF_FloatSliderDef, valid_min) == 0x30, "FloatSlider::valid_min");
static_assert(offsetof(PF_FloatSliderDef, dflt) == 0x40, "FloatSlider::dflt");
static_assert(offsetof(PF_SliderDef, valid_min) == 0x44, "Slider::valid_min");
static_assert(offsetof(PF_PointDef, x_dephault) == 0x0C, "Point::x_dephault");

// ============================================================================
// PICA SPBasicSuite
// ============================================================================
typedef int32_t SPErr;
struct SPBasicSuite {
    SPErr (*AcquireSuite)(const char* name, int32_t version, const void** suite);
    SPErr (*ReleaseSuite)(const char* name, int32_t version);
    uint8_t (*IsEqual)(const char* token1, const char* token2);
    SPErr (*AllocateBlock)(size_t size, void** block);
    SPErr (*FreeBlock)(void* block);
    SPErr (*ReallocateBlock)(void* block, size_t newSize, void** newblock);
    SPErr (*Undefined)();
};

// ============================================================================
// PF_InteractCallbacks & PF_InData / PF_OutData（sizeof == 0x198）
// ============================================================================
struct PF_InteractCallbacks {
    PF_Err (*checkout_param)(
        PF_ProgPtr effect_ref,
        PF_ParamIndex index,
        A_long what_time,
        A_long time_step,
        A_u_long time_scale,
        PF_ParamDef* param);                                       // +0x00
    PF_Err (*checkin_param)(
        PF_ProgPtr effect_ref,
        PF_ParamDef* param);                                       // +0x08
    PF_Err (*add_param)(
        PF_ProgPtr effect_ref,
        PF_ParamIndex index,
        PF_ParamDef* def);                                         // +0x10
    PF_Err (*abort)(PF_ProgPtr effect_ref);                        // +0x18
    PF_Err (*progress)(PF_ProgPtr effect_ref, A_long cur, A_long total); // +0x20
    PF_Err (*register_ui)(PF_ProgPtr effect_ref, void* cust_info); // +0x28
    PF_Err (*checkout_layer_audio)(void*);                         // +0x30
    PF_Err (*checkin_layer_audio)(void*);                          // +0x38
    PF_Err (*get_audio_data)(void*);                               // +0x40
    void*  reserved_priv[3];                                       // +0x48..+0x5F
    void*  reserved[10];                                           // +0x60..+0xAF
};

struct PF_InData {
    PF_InteractCallbacks inter;               // +0x00 (size 0xB0)
    void*                utils;               // +0xB0
    PF_ProgPtr           effect_ref;          // +0xB8
    A_long               quality;             // +0xC0
    A_short              version_major;       // +0xC4
    A_short              version_minor;       // +0xC6
    A_long               serial_num;          // +0xC8
    A_long               appl_id;             // +0xCC
    A_long               num_params;          // +0xD0
    A_long               reserved;            // +0xD4
    A_long               what_cpu;            // +0xD8
    A_long               what_fpu;            // +0xDC
    A_long               current_time;        // +0xE0
    A_long               time_step;           // +0xE4
    A_long               total_time;          // +0xE8
    A_long               local_time_step;     // +0xEC
    A_u_long             time_scale;          // +0xF0
    PF_Fixed             shutter_angle;       // +0xF4
    A_long               _pad_f8;             // +0xF8 (field/unused)
    A_long               width;               // +0xFC
    A_long               height;              // +0x100
    PF_Rect              extent_hint;         // +0x104..+0x113
    A_long               output_origin_x;     // +0x114
    A_long               output_origin_y;     // +0x118
    PF_RationalScale     downsample_x;        // +0x11C..+0x123
    PF_RationalScale     downsample_y;        // +0x124..+0x12B
    PF_RationalScale     pixel_aspect_ratio;  // +0x12C..+0x133
    A_long               in_flags;            // +0x134
    PF_Handle            global_data;         // +0x138
    PF_Handle            sequence_data;       // +0x140
    PF_Handle            frame_data;          // +0x148
    A_long               start_sampL;         // +0x150
    A_long               dur_sampL;           // +0x154
    A_long               total_sampL;         // +0x158
    A_long               src_snd_rate;        // +0x15C
    uint8_t              _audio_pad[0x20];    // +0x160..+0x17F
    SPBasicSuite*        pica_basicP;         // +0x180
    A_long               pre_effect_source_origin_x; // +0x188
    A_long               pre_effect_source_origin_y; // +0x18C
    PF_Fixed             shutter_phase;       // +0x190
    A_long               _tail_pad;           // +0x194
};

static_assert(sizeof(PF_InData) == 0x198, "PF_InData size mismatch");
static_assert(offsetof(PF_InData, utils) == 0xB0, "InData::utils");
static_assert(offsetof(PF_InData, effect_ref) == 0xB8, "InData::effect_ref");
static_assert(offsetof(PF_InData, current_time) == 0xE0, "InData::current_time");
static_assert(offsetof(PF_InData, time_step) == 0xE4, "InData::time_step");
static_assert(offsetof(PF_InData, total_time) == 0xE8, "InData::total_time");
static_assert(offsetof(PF_InData, time_scale) == 0xF0, "InData::time_scale");
static_assert(offsetof(PF_InData, width) == 0xFC, "InData::width");
static_assert(offsetof(PF_InData, height) == 0x100, "InData::height");
static_assert(offsetof(PF_InData, downsample_x) == 0x11C, "InData::downsample_x");
static_assert(offsetof(PF_InData, downsample_y) == 0x124, "InData::downsample_y");
static_assert(offsetof(PF_InData, global_data) == 0x138, "InData::global_data");
static_assert(offsetof(PF_InData, pica_basicP) == 0x180, "InData::pica_basicP");

struct PF_OutData {
    A_u_long     my_version;          // +0x00
    char         name[32];            // +0x04
    PF_Handle    global_data;         // +0x28 (padded from +0x24)
    A_long       num_params;          // +0x30
    uint32_t     _pad_34;             // +0x34
    PF_Handle    sequence_data;       // +0x38
    A_long       flat_sdata_size;     // +0x40
    uint32_t     _pad_44;             // +0x44
    PF_Handle    frame_data;          // +0x48
    A_long       width;               // +0x50
    A_long       height;              // +0x54
    A_long       origin_h;            // +0x58
    A_long       origin_v;            // +0x5C
    PF_OutFlags  out_flags;           // +0x60
    char         return_msg[256];     // +0x64..+0x163
    A_long       start_sampL;         // +0x164
    A_long       dur_sampL;           // +0x168
    uint8_t      dest_snd_pad[0x24];  // +0x16C..+0x18F
    PF_OutFlags2 out_flags2;          // +0x190
    uint32_t     _tail_pad;           // +0x194
};

static_assert(sizeof(PF_OutData) == 0x198, "PF_OutData size mismatch");
static_assert(offsetof(PF_OutData, num_params) == 0x30, "OutData::num_params");
static_assert(offsetof(PF_OutData, out_flags) == 0x60, "OutData::out_flags");
static_assert(offsetof(PF_OutData, return_msg) == 0x64, "OutData::return_msg");
static_assert(offsetof(PF_OutData, out_flags2) == 0x190, "OutData::out_flags2");

// ============================================================================
// SmartFX PreRender / SmartRender 结构（实测 AE 2026 FLT.dll）
// ============================================================================
enum : int32_t {
    PF_Field_FRAME = 0,
    PF_Field_UPPER = 1,
    PF_Field_LOWER = 2
};

enum : int32_t {
    PF_ChannelMask_NONE  = 0,
    PF_ChannelMask_ALPHA = 1,
    PF_ChannelMask_RED   = 2,
    PF_ChannelMask_GREEN = 4,
    PF_ChannelMask_BLUE  = 8,
    PF_ChannelMask_ARGB  = 0xF
};

enum : uint16_t {
    PF_RenderOutputFlag_NONE                 = 0,
    PF_RenderOutputFlag_RETURNS_EXTRA_PIXELS = 1, // bit 0: SmartFX 输出多于请求像素
    PF_RenderOutputFlag_GPU_RENDER_POSSIBLE  = 2  // bit 1: 实测 AE 2025/2026 FLT.dll: test byte ptr [rax+0x22], 2
};

struct PF_RenderRequest {
    PF_LRect   rect;                      // +0x00 (16B)
    A_long     field;                     // +0x10
    A_long     channel_mask;              // +0x14
    PF_Boolean preserve_rgb_of_zero_alpha;// +0x18
    char       unused[3];                 // +0x19
    A_long     reserved[4];               // +0x1C..+0x2B
};
static_assert(sizeof(PF_RenderRequest) == 0x2C, "PF_RenderRequest size mismatch");

struct PF_CheckoutResult {
    PF_LRect         result_rect;      // +0x00 (16B)
    PF_LRect         max_result_rect;  // +0x10 (16B)
    PF_RationalScale par;              // +0x20 (8B, 实测 AE 2025 FLT.dll CheckoutLayerPreRender +0x20)
    PF_Boolean       solid;            // +0x28 (1B)
    PF_Boolean       reservedB[3];     // +0x29..+0x2B
    A_long           ref_width;        // +0x2C (4B)
    A_long           ref_height;       // +0x30 (4B)
    A_long           reserved[6];      // +0x34..+0x4B (24B)
};
static_assert(sizeof(PF_CheckoutResult) == 0x4C, "PF_CheckoutResult size mismatch");
static_assert(offsetof(PF_CheckoutResult, par) == 0x20, "CheckoutResult::par");
static_assert(offsetof(PF_CheckoutResult, solid) == 0x28, "CheckoutResult::solid");
static_assert(offsetof(PF_CheckoutResult, ref_width) == 0x2C, "CheckoutResult::ref_width");
static_assert(offsetof(PF_CheckoutResult, ref_height) == 0x30, "CheckoutResult::ref_height");

struct PF_PreRenderInput {
    PF_RenderRequest output_request; // +0x00 (0x2C)
    A_short          bitdepth;       // +0x2C
    uint16_t         _pad_2e;        // +0x2E
    void*            gpu_data;       // +0x30
    PF_GPU_Framework what_gpu;       // +0x38
    A_u_long         device_index;   // +0x3C
};

typedef void (*PF_DeletePreRenderDataFunc)(void* pre_render_data);

struct PF_PreRenderOutput {
    PF_LRect                   result_rect;                // +0x00
    PF_LRect                   max_result_rect;            // +0x10
    PF_Boolean                 solid;                      // +0x20
    PF_Boolean                 reserved;                   // +0x21
    uint16_t                   flags;                      // +0x22 (bit 0 = GPU_RENDER_POSSIBLE)
    uint32_t                   _pad_24;                    // +0x24
    void*                      pre_render_data;            // +0x28
    PF_DeletePreRenderDataFunc delete_pre_render_data_func;// +0x30
};
static_assert(offsetof(PF_PreRenderOutput, flags) == 0x22, "PreRenderOutput::flags");

struct PF_PreRenderCallbacks {
    PF_Err (*checkout_layer)(
        PF_ProgPtr effect_ref,
        PF_ParamIndex index,
        A_long checkout_idL,
        const PF_RenderRequest* req,
        A_long what_time,
        A_long time_step,
        A_u_long time_scale,
        PF_CheckoutResult* checkout_result); // +0x00
    PF_Err (*GuidMixInPtr)(
        PF_ProgPtr effect_ref,
        A_u_long buf_sizeLu,
        const void* buf);                    // +0x08
};

struct PF_PreRenderExtra {
    PF_PreRenderInput*     input;  // +0x00
    PF_PreRenderOutput*    output; // +0x08
    PF_PreRenderCallbacks* cb;     // +0x10
};

struct PF_SmartRenderInput {
    PF_RenderRequest output_request; // +0x00 (0x2C)
    A_short          bitdepth;       // +0x2C
    uint16_t         _pad_2e;        // +0x2E
    void*            pre_render_data;// +0x30 (实测 FLT.dll @ 0x180043c38)
    void*            gpu_data;       // +0x38 (实测 FLT.dll @ 0x180043bf2)
    PF_GPU_Framework what_gpu;       // +0x40 (实测 FLT.dll @ 0x180043c0f)
    A_u_long         device_index;   // +0x44 (实测 FLT.dll @ 0x180043c29 & Denoiser-III)
};
static_assert(offsetof(PF_SmartRenderInput, bitdepth) == 0x2C, "SmartRenderInput::bitdepth");
static_assert(offsetof(PF_SmartRenderInput, pre_render_data) == 0x30, "SmartRenderInput::pre_render_data");
static_assert(offsetof(PF_SmartRenderInput, gpu_data) == 0x38, "SmartRenderInput::gpu_data");
static_assert(offsetof(PF_SmartRenderInput, what_gpu) == 0x40, "SmartRenderInput::what_gpu");
static_assert(offsetof(PF_SmartRenderInput, device_index) == 0x44, "SmartRenderInput::device_index");

struct PF_SmartRenderCallbacks {
    PF_Err (*checkout_layer_pixels)(
        PF_ProgPtr effect_ref,
        A_long checkout_idL,
        PF_EffectWorld** pixels); // +0x00
    PF_Err (*checkin_layer_pixels)(
        PF_ProgPtr effect_ref,
        A_long checkout_idL);     // +0x08
    PF_Err (*checkout_output)(
        PF_ProgPtr effect_ref,
        PF_EffectWorld** output); // +0x10
};

struct PF_SmartRenderExtra {
    PF_SmartRenderInput*     input; // +0x00
    PF_SmartRenderCallbacks* cb;    // +0x08
};

// ============================================================================
// GPU Device Setup / Setdown 与 PF_GPUDeviceSuite1（实测 AE 2026 FLT.dll）
// ============================================================================
struct PF_GPUDeviceSetupInput {
    PF_GPU_Framework what_gpu;     // +0x00
    A_u_long         device_index; // +0x04
};

struct PF_GPUDeviceSetupOutput {
    void* gpu_data;                // +0x00
};

struct PF_GPUDeviceSetupExtra {
    PF_GPUDeviceSetupInput*  input;  // +0x00
    PF_GPUDeviceSetupOutput* output; // +0x08
};

struct PF_GPUDeviceSetdownInput {
    void*            gpu_data;     // +0x00
    PF_GPU_Framework what_gpu;     // +0x08
    A_u_long         device_index; // +0x0C
};

struct PF_GPUDeviceSetdownExtra {
    PF_GPUDeviceSetdownInput* input; // +0x00
};

#ifdef __APPLE__
// macOS 官方 AE SDK (AE_EffectGPUSuites.h) PF_GPUDeviceInfo 布局（经 bindings_macos.rs 逐字段核实）
struct PF_GPUDeviceInfo {
    PF_GPU_Framework device_framework;            // +0x00 (PF_GPU_Framework_METAL == 2)
    PF_Boolean       compatibleB;                 // +0x04
    uint8_t          _pad[3];                     // +0x05
    void*            platformPV;                  // +0x08
    void*            devicePV;                    // +0x10 (id<MTLDevice>)
    void*            contextPV;                   // +0x18
    void*            command_queuePV;             // +0x20 (id<MTLCommandQueue>)
    void*            offscreen_opengl_contextPV;  // +0x28
    void*            offscreen_opengl_devicePV;   // +0x30
};
static_assert(sizeof(PF_GPUDeviceInfo) == 0x38, "macOS PF_GPUDeviceInfo size mismatch");
static_assert(offsetof(PF_GPUDeviceInfo, devicePV) == 0x10, "macOS GPUDeviceInfo::devicePV");
static_assert(offsetof(PF_GPUDeviceInfo, contextPV) == 0x18, "macOS GPUDeviceInfo::contextPV");
static_assert(offsetof(PF_GPUDeviceInfo, command_queuePV) == 0x20, "macOS GPUDeviceInfo::command_queuePV");
#else
struct PF_GPUDeviceInfo {
    PF_GPU_Framework what_gpu;            // +0x00
    PF_Boolean       out_flags;           // +0x04 (是否需 AcquireExclusiveDeviceAccess)
    uint8_t          _pad[3];             // +0x05
    void*            contextPV;           // +0x08 (CUcontext / cl_context)
    void*            command_queuePV;     // +0x10 (CUstream / cl_command_queue)
    void*            platformPV;          // +0x18 (cl_platform_id / nullptr)
    void*            devicePV;            // +0x20 (cl_device_id / CUdevice)
    size_t           out_total_memory;    // +0x28
    size_t           out_buffer_alignment;// +0x30
};
static_assert(offsetof(PF_GPUDeviceInfo, contextPV) == 0x08, "GPUDeviceInfo::contextPV");
static_assert(offsetof(PF_GPUDeviceInfo, command_queuePV) == 0x10, "GPUDeviceInfo::command_queuePV");
static_assert(offsetof(PF_GPUDeviceInfo, devicePV) == 0x20, "GPUDeviceInfo::devicePV");
#endif

static constexpr const char* kPFGPUDeviceSuite         = "PF GPU Device Suite";
static constexpr int32_t     kPFGPUDeviceSuiteVersion1 = 1;

struct PF_GPUDeviceSuite1 {
    PF_Err (*GetDeviceCount)(PF_ProgPtr effect_ref, A_u_long* device_count);                                        // +0x00
    PF_Err (*GetDeviceInfo)(PF_ProgPtr effect_ref, A_u_long device_index, PF_GPUDeviceInfo* device_infoP);          // +0x08
    PF_Err (*AcquireExclusiveDeviceAccess)(PF_ProgPtr effect_ref, A_u_long device_index);                           // +0x10
    PF_Err (*ReleaseExclusiveDeviceAccess)(PF_ProgPtr effect_ref, A_u_long device_index);                           // +0x18
    PF_Err (*AllocateDeviceMemory)(PF_ProgPtr effect_ref, A_u_long device_index, size_t size_bytes, void** memPP);  // +0x20
    PF_Err (*DisposeDeviceMemory)(PF_ProgPtr effect_ref, A_u_long device_index, void* memP);                        // +0x28
    PF_Err (*GetDeviceMemorySize)(PF_ProgPtr effect_ref, A_u_long device_index, void* memP, size_t* sizeP);         // +0x30
    PF_Err (*AllocateHostMemory)(PF_ProgPtr effect_ref, A_u_long device_index, size_t size_bytes, void** memPP);    // +0x38
    PF_Err (*DisposeHostMemory)(PF_ProgPtr effect_ref, A_u_long device_index, void* memP);                          // +0x40
    PF_Err (*GetHostMemorySize)(PF_ProgPtr effect_ref, A_u_long device_index, void* memP, size_t* sizeP);           // +0x48
    PF_Err (*CreateGPUWorld)(
        PF_ProgPtr effect_ref,
        A_u_long device_index,
        A_long width,
        A_long height,
        PF_RationalScale pixel_aspect_ratio,
        A_long field_type,
        PF_PixelFormat pixel_format,
        PF_Boolean clear_pixB,
        PF_EffectWorld** worldPP);                                                                                   // +0x50
    PF_Err (*DisposeGPUWorld)(PF_ProgPtr effect_ref, PF_EffectWorld* worldP);                                       // +0x58
    PF_Err (*GetGPUWorldData)(PF_ProgPtr effect_ref, PF_EffectWorld* worldP, void** pixPP);                         // +0x60
    PF_Err (*GetGPUWorldSize)(PF_ProgPtr effect_ref, PF_EffectWorld* worldP, size_t* sizeP);                        // +0x68
    PF_Err (*GetGPUWorldPixelFormat)(PF_ProgPtr effect_ref, PF_EffectWorld* worldP, PF_PixelFormat* fmtP);          // +0x70
};

static constexpr const char* kPFColorParamSuite         = "PF ColorParamSuite";
static constexpr int32_t     kPFColorParamSuiteVersion1 = 1;

struct PF_ColorParamSuite1 {
    PF_Err (*PF_GetFloatingPointColorFromColorDef)(
        PF_ProgPtr effect_ref,
        const PF_ParamDef* color_defP,
        PF_PixelFloat* fp_colorP);
};

static constexpr const char* kPFParamUtilsSuite         = "PF Param Utils Suite";
static constexpr int32_t     kPFParamUtilsSuiteVersion2 = 2;
static constexpr int32_t     kPFParamUtilsSuiteVersion3 = 3;

struct PF_ParamUtilsSuite2 {
    PF_Err (*PF_UpdateParamUI)(
        PF_ProgPtr effect_ref,
        PF_ParamIndex param_index,
        const PF_ParamDef* defP); // +0x00 (实测原版 twitch.aex @ 0x18006cb80)
};

// 版本编码宏（与 AE SDK PF_VERSION 保持一致）
inline constexpr A_u_long MakePFVersion(uint32_t major, uint32_t minor, uint32_t bug, uint32_t stage, uint32_t build) {
    return ((major & 0x7u) << 19) | ((minor & 0xFu) << 15) | ((bug & 0xFu) << 11) | ((stage & 0x3u) << 9) | (build & 0x1FFu);
}

#if defined(_MSC_VER) || defined(__clang__) || defined(__GNUC__)
#pragma pack(pop)
#endif
