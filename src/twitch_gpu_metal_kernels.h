#pragma once
// macOS 原生 Metal GPU 渲染核函数库（MSL 2.1+，1:1 逐像素对齐 OpenCL / CUDA / CPU 全部 5 阶段算法）
// 供 twitch_gpu_metal.mm 运行时通过 [id<MTLDevice> newLibraryWithSource:...] JIT 编译并缓存，零外部工具链依赖。

#include <cstdint>
#include <string>

namespace twitch_gpu {

// ============================================================================
// Host(C++) 与 Device(MSL) 共享的纯 4B 标量参数包（无 8B/16B 对齐漂移风险）
// ============================================================================
struct MetalClearCopyParams {
    int32_t src_rb;
    int32_t dst_rb;
    int32_t w;
    int32_t h;
};

struct MetalStage1Params {
    int32_t src_rb;
    int32_t sw;
    int32_t sh;
    int32_t dst_rb;
    int32_t dw;
    int32_t dh;
    float   off_x;
    float   off_y;
    float   ox;
    float   oy;
    float   inv_s;
    float   dx0;
    float   dy0;
    float   dx1;
    float   dy1;
    float   dx2;
    float   dy2;
    int32_t flags;
    float   light_m;
    float   cr;
    float   cg;
    float   cb;
    float   camt;
    int32_t bmode;
};

struct MetalStage2Params {
    int32_t src_rb;
    int32_t dst_rb;
    int32_t w;
    int32_t h;
    float   ox;
    float   oy;
    float   rmin;
    float   rmax;
    int32_t out_premul;
    int32_t bmode;
};

struct MetalStage3Params {
    int32_t src_rb;
    int32_t dst_rb;
    int32_t w;
    int32_t h;
    float   dx0;
    float   dy0;
    float   dx1;
    float   dy1;
    float   dx2;
    float   dy2;
    int32_t split;
    int32_t out_premul;
    int32_t bmode;
};

struct MetalHoldoutParams {
    int32_t src_rb;
    int32_t dst_rb;
    int32_t w;
    int32_t h;
    float   holdout;
    float   sharp;
    int32_t in_premul;
    int32_t to_linear;
};

struct MetalBlurParams {
    int32_t src_rb;
    int32_t dst_rb;
    int32_t w;
    int32_t h;
    float   radius;
    int32_t bmode;
};

struct MetalJoinBlurParams {
    int32_t orig_rb;
    int32_t blur_rb;
    int32_t dst_rb;
    int32_t w;
    int32_t h;
    float   br;
    float   bg;
    float   bb;
    int32_t mode;
    float   opacity;
};

// ============================================================================
// 内嵌 Metal Shading Language 源码（分段拼接，保持高可读性）
// ============================================================================
inline std::string GetTwitchMetalSource() {
    std::string s;
    s.reserve(32000);
    s += R"MSL(
#include <metal_stdlib>
using namespace metal;

struct ClearCopyParams {
    int src_rb;
    int dst_rb;
    int w;
    int h;
};

struct Stage1Params {
    int src_rb;
    int sw;
    int sh;
    int dst_rb;
    int dw;
    int dh;
    float off_x;
    float off_y;
    float ox;
    float oy;
    float inv_s;
    float dx0;
    float dy0;
    float dx1;
    float dy1;
    float dx2;
    float dy2;
    int flags;
    float light_m;
    float cr;
    float cg;
    float cb;
    float camt;
    int bmode;
};

struct Stage2Params {
    int src_rb;
    int dst_rb;
    int w;
    int h;
    float ox;
    float oy;
    float rmin;
    float rmax;
    int out_premul;
    int bmode;
};

struct Stage3Params {
    int src_rb;
    int dst_rb;
    int w;
    int h;
    float dx0;
    float dy0;
    float dx1;
    float dy1;
    float dx2;
    float dy2;
    int split;
    int out_premul;
    int bmode;
};

struct HoldoutParams {
    int src_rb;
    int dst_rb;
    int w;
    int h;
    float holdout;
    float sharp;
    int in_premul;
    int to_linear;
};

struct BlurParams {
    int src_rb;
    int dst_rb;
    int w;
    int h;
    float radius;
    int bmode;
};

struct JoinBlurParams {
    int orig_rb;
    int blur_rb;
    int dst_rb;
    int w;
    int h;
    float br;
    float bg;
    float bb;
    int mode;
    float opacity;
};

inline int mirror_glow_idx(int p, int n) {
    if (uint(p) < uint(n)) return p;
    if (n <= 1) return 0;
    int q = p / n;
    int r = p % n;
    if (p >= 0) {
        return (q & 1) ? (n - r - 1) : r;
    } else {
        int res = ((q & 1) == 0) ? (-r) : (n + r);
        return (res >= n) ? (n - 1) : res;
    }
}

inline int glow_idx_1d(int p, int n, int bmode) {
    if (uint(p) < uint(n)) return p;
    if (n <= 1) return 0;
    if (bmode == 0) return mirror_glow_idx(p, n);
    if (bmode == 1) {
        if (p >= 0) return p % n;
        int r = p - n * (p / n - 1);
        return (r == n) ? (n - 1) : r;
    }
    return (p < 0) ? 0 : (n - 1);
}

inline int wrap_int_coord(int p, int n, int bmode, thread int& valid) {
    if (uint(p) < uint(n)) { valid = 1; return p; }
    if (n <= 0) { valid = 0; return 0; }
    if (bmode == 0) { valid = 1; return mirror_glow_idx(p, n); }
    if (bmode == 1) { valid = 1; int m = p % n; return (m < 0) ? (m + n) : m; }
    if (bmode == 4) { valid = 1; return (p < 0) ? 0 : (n - 1); }
    valid = 0;
    return 0;
}

inline float wrap_coord_f(float v, int dim, int bmode, thread int& in_bounds) {
    float d = float(dim);
    if (v >= 0.0f && v < d) {
        in_bounds = 1;
        return v;
    }
    in_bounds = 0;
    if (v < 0.0f) {
        if (bmode == 0) {
            int q = int(v / d);
            float rem = v - float(q) * d;
            v = ((q & 1) != 0) ? (rem + d) : (-rem);
            if (v >= d) v = d - 1e-4f;
            if (v < 0.0f) v = 0.0f;
            return v;
        } else if (bmode == 1) {
            int q = int(v / d);
            float rem = v - float(q) * d;
            v = rem + d;
            if (v >= d) v = d - 1e-4f;
            if (v < 0.0f) v = 0.0f;
            return v;
        } else if (bmode == 4) {
            return 0.0f;
        }
        return 0.0f;
    } else {
        if (bmode == 0) {
            int q = int(v / d);
            float rem = v - float(q) * d;
            v = ((q & 1) != 0) ? (d - rem) : rem;
            if (v >= d) v = d - 1e-4f;
            if (v < 0.0f) v = 0.0f;
            return v;
        } else if (bmode == 1) {
            int q = int(v / d);
            float rem = v - float(q) * d;
            v = rem;
            if (v >= d) v = d - 1e-4f;
            if (v < 0.0f) v = 0.0f;
            return v;
        } else if (bmode == 4) {
            return d - 1.0f;
        }
        return 0.0f;
    }
}

inline float4 load_rgba_fast(device const uchar* base, int rb, int x, int y) {
    int64_t off = int64_t(y) * int64_t(rb) + int64_t(x) * 16;
    float4 bgra = *(reinterpret_cast<device const float4*>(base + off));
    return float4(bgra.z, bgra.y, bgra.x, bgra.w);
}

inline float4 load_rgba(device const uchar* base, int rb, int w, int h, int x, int y, int bmode) {
    if (uint(x) < uint(w) && uint(y) < uint(h)) {
        return load_rgba_fast(base, rb, x, y);
    }
    int vx = 0, vy = 0;
    int sx = wrap_int_coord(x, w, bmode, vx);
    int sy = wrap_int_coord(y, h, bmode, vy);
    if (!vx || !vy) return float4(0.0f, 0.0f, 0.0f, 0.0f);
    return load_rgba_fast(base, rb, sx, sy);
}

inline void store_rgba(device uchar* base, int rb, int x, int y, float4 rgba) {
    int64_t off = int64_t(y) * int64_t(rb) + int64_t(x) * 16;
    *(reinterpret_cast<device float4*>(base + off)) = float4(rgba.z, rgba.y, rgba.x, rgba.w);
}

inline float4 sample_bilinear_interior(device const uchar* base, int rb, float fx, float fy) {
    int x0 = int(fx);
    int y0 = int(fy);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    float omx = 1.0f - tx, omy = 1.0f - ty;
    int64_t r0 = int64_t(y0) * int64_t(rb) + int64_t(x0) * 16;
    int64_t r1 = r0 + int64_t(rb);
    float4 b00 = *(reinterpret_cast<device const float4*>(base + r0));
    float4 b10 = *(reinterpret_cast<device const float4*>(base + r0 + 16));
    float4 b01 = *(reinterpret_cast<device const float4*>(base + r1));
    float4 b11 = *(reinterpret_cast<device const float4*>(base + r1 + 16));
    float4 bgra = (b00 * omx + b10 * tx) * omy + (b01 * omx + b11 * tx) * ty;
    return float4(bgra.z, bgra.y, bgra.x, bgra.w);
}

inline float4 sample_wrapped_bilinear(device const uchar* base, int rb, int w, int h, float fx, float fy, int bmode) {
    int inx = 0, iny = 0;
    fx = wrap_coord_f(fx, w, bmode, inx);
    fy = wrap_coord_f(fy, h, bmode, iny);
    if ((!inx || !iny) && (bmode == 2 || bmode == 3)) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    int x0 = int(fx);
    int y0 = int(fy);
    if (x0 < 0) x0 = 0; else if (x0 >= w) x0 = w - 1;
    if (y0 < 0) y0 = 0; else if (y0 >= h) y0 = h - 1;
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    float omx = 1.0f - tx, omy = 1.0f - ty;
    int64_t r0 = int64_t(y0) * int64_t(rb) + int64_t(x0) * 16;
    int64_t dx_b = (x0 < w - 1) ? 16 : 0;
    int64_t r1 = (y0 < h - 1) ? (r0 + int64_t(rb)) : r0;
    float4 b00 = *(reinterpret_cast<device const float4*>(base + r0));
    float4 b10 = *(reinterpret_cast<device const float4*>(base + r0 + dx_b));
    float4 b01 = *(reinterpret_cast<device const float4*>(base + r1));
    float4 b11 = *(reinterpret_cast<device const float4*>(base + r1 + dx_b));
    float4 bgra = (b00 * omx + b10 * tx) * omy + (b01 * omx + b11 * tx) * ty;
    return float4(bgra.z, bgra.y, bgra.x, bgra.w);
}

inline float4 lift_alpha_premul(float4 p) {
    float mx = fmax(p.x, fmax(p.y, p.z));
    if (mx > p.w) p.w = (mx >= 1.0f) ? 1.0f : mx;
    return p;
}

inline float4 lift_alpha_unpremul(float4 p) {
    float mx = fmax(p.x, fmax(p.y, p.z));
    if (mx >= 1.0f) {
        if (mx > p.w) return float4(p.x, p.y, p.z, 1.0f);
        if (p.w > 1e-5f) {
            float inv = 1.0f / p.w;
            return float4(p.x * inv, p.y * inv, p.z * inv, p.w);
        }
        return float4(p.x, p.y, p.z, 1.0f);
    }
    if (mx > p.w) {
        if (mx > 1e-5f) {
            float inv = 1.0f / mx;
            return float4(p.x * inv, p.y * inv, p.z * inv, mx);
        }
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else if (p.w > 1e-5f) {
        float inv = 1.0f / p.w;
        return float4(p.x * inv, p.y * inv, p.z * inv, p.w);
    }
    return float4(0.0f, 0.0f, 0.0f, 0.0f);
}

inline float bt709_to_linear(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x <= 0.081f) return x * (1.0f / 4.5f);
    return pow((x + 0.099f) * (1.0f / 1.099f), 2.22222222f);
}

inline float bt709_from_linear(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x < 0.018f) return x * 4.5f;
    return 1.099f * pow(x, 0.45f) - 0.099f;
}

kernel void k_clear_zero(
    device uchar* dst [[buffer(0)]],
    constant ClearCopyParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.w || y >= p.h) return;
    int64_t off = int64_t(y) * int64_t(p.dst_rb) + int64_t(x) * 16;
    *(reinterpret_cast<device float4*>(dst + off)) = float4(0.0f, 0.0f, 0.0f, 0.0f);
}

kernel void k_copy_bgra(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ClearCopyParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.w || y >= p.h) return;
    int64_t soff = int64_t(y) * int64_t(p.src_rb) + int64_t(x) * 16;
    int64_t doff = int64_t(y) * int64_t(p.dst_rb) + int64_t(x) * 16;
    float4 v = *(reinterpret_cast<device const float4*>(src + soff));
    *(reinterpret_cast<device float4*>(dst + doff)) = v;
}

kernel void k_stage1_twitch(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant Stage1Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.dw || y >= p.dh) return;

    float sx_base = (float(x) - p.ox) * p.inv_s + p.ox + p.off_x;
    float sy_base = (float(y) - p.oy) * p.inv_s + p.oy + p.off_y;
    float4 px;
    if (p.flags & 1) {
        float4 pr = sample_wrapped_bilinear(src, p.src_rb, p.sw, p.sh, sx_base + p.dx0, sy_base + p.dy0, p.bmode);
        float4 pg = sample_wrapped_bilinear(src, p.src_rb, p.sw, p.sh, sx_base + p.dx1, sy_base + p.dy1, p.bmode);
        float4 pb = sample_wrapped_bilinear(src, p.src_rb, p.sw, p.sh, sx_base + p.dx2, sy_base + p.dy2, p.bmode);
        px = float4(pr.x, pg.y, pb.z, (pr.w + pg.w + pb.w) * (1.0f / 3.0f));
    } else if (p.flags & 2) {
        float qx = sx_base + p.dx0;
        float qy = sy_base + p.dy0;
        float swf = float(p.sw), shf = float(p.sh);
        if (fabs(qy) < 1e-5f) qy = 0.0f;
        if (fabs(qx) < 1e-5f) qx = 0.0f;
        if (fabs(qy - shf) < 1e-5f) qy = shf - 0.99f;
        if (fabs(qx - swf) < 1e-5f) qx = swf - 0.99f;
        px = sample_wrapped_bilinear(src, p.src_rb, p.sw, p.sh, qx, qy, p.bmode);
    } else {
        int sx_i = x + int(rint(p.off_x));
        int sy_i = y + int(rint(p.off_y));
        px = load_rgba(src, p.src_rb, p.sw, p.sh, sx_i, sy_i, 2);
    }

    if (p.flags & 4) {
        if (p.light_m >= 1.0f) {
            px.x *= p.light_m; px.y *= p.light_m; px.z *= p.light_m;
        } else {
            float c = 1.0f / (0.8f * p.light_m + 0.2f);
            px.x = ((px.x - 0.5f) * c + 0.5f) * p.light_m;
            px.y = ((px.y - 0.5f) * c + 0.5f) * p.light_m;
            px.z = ((px.z - 0.5f) * c + 0.5f) * p.light_m;
        }
    }

    if (p.flags & 8) {
        float nr = px.x * p.cr, ng = px.y * p.cg, nb = px.z * p.cb;
        float diff = (px.x + px.y + px.z) - (nr + ng + nb);
        float mx = fmax(nr, fmax(ng, nb));
        float d3 = diff * (1.0f / 3.0f);
        float cap = fmin(1.0f, mx + d3);
        nr = fmin(fmax(nr, 0.0f), 1.0f);
        ng = fmin(fmax(ng, 0.0f), 1.0f);
        nb = fmin(fmax(nb, 0.0f), 1.0f);
        nr += d3; diff -= d3;
        if (nr > cap) { diff += nr - cap; nr = cap; }
        float d2 = diff * 0.5f;
        ng += d2; diff -= d2;
        if (ng > cap) { diff += ng - cap; ng = cap; }
        nb += diff;
        if (nb > cap) nb = cap;
        float inv_amt = fmax(0.0f, 1.0f - p.camt);
        px.x = nr + (px.x - nr) * inv_amt;
        px.y = ng + (px.y - ng) * inv_amt;
        px.z = nb + (px.z - nb) * inv_amt;
    }

    if (p.flags & 16) {
        px.x *= px.w; px.y *= px.w; px.z *= px.w;
    }
    store_rgba(dst, p.dst_rb, x, y, px);
}
)MSL";
    s += R"MSL(
kernel void k_stage2_crash_zoom(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant Stage2Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.w || y >= p.h) return;

    float dx = float(x) - p.ox;
    float dy = float(y) - p.oy;
    float r = sqrt(dx * dx + dy * dy);
    float4 px;
    if (r <= 1e-6f) {
        px = load_rgba_fast(src, p.src_rb, x, y);
    } else {
        float inv_r = 1.0f / r;
        float ux = dx * inv_r;
        float uy = dy * inv_r;
        float lo = r * p.rmin;
        float hi = r * p.rmax + 1.0f;
        float len = hi - lo;
        int i0 = int(floor(lo));
        int i1 = int(floor(hi));
        int span = i1 - i0;
        float lim_x = float(p.w) - 1.001f;
        float lim_y = float(p.h) - 1.001f;

        if (span == 0) {
            px = sample_wrapped_bilinear(src, p.src_rb, p.w, p.h, p.ox + ux * float(i0), p.oy + uy * float(i0), p.bmode);
        } else if (span <= 192) {
            float sx0 = p.ox + ux * float(i0), sy0 = p.oy + uy * float(i0);
            float sx1 = p.ox + ux * float(i1), sy1 = p.oy + uy * float(i1);
            float w0 = float(i0 + 1) - lo;
            float w1 = hi - float(i1);
            if (sx0 >= 0.0f && sx0 < lim_x && sy0 >= 0.0f && sy0 < lim_y &&
                sx1 >= 0.0f && sx1 < lim_x && sy1 >= 0.0f && sy1 < lim_y)
            {
                float4 acc = sample_bilinear_interior(src, p.src_rb, sx0, sy0) * w0;
                float sx = sx0 + ux, sy = sy0 + uy;
                for (int k = i0 + 1; k < i1; ++k) {
                    acc += sample_bilinear_interior(src, p.src_rb, sx, sy);
                    sx += ux; sy += uy;
                }
                if (w1 > 1e-6f) acc += sample_bilinear_interior(src, p.src_rb, sx1, sy1) * w1;
                px = acc * (1.0f / len);
            } else {
                float4 acc = sample_wrapped_bilinear(src, p.src_rb, p.w, p.h, sx0, sy0, p.bmode) * w0;
                float sx = sx0 + ux, sy = sy0 + uy;
                for (int k = i0 + 1; k < i1; ++k) {
                    acc += sample_wrapped_bilinear(src, p.src_rb, p.w, p.h, sx, sy, p.bmode);
                    sx += ux; sy += uy;
                }
                if (w1 > 1e-6f) acc += sample_wrapped_bilinear(src, p.src_rb, p.w, p.h, sx1, sy1, p.bmode) * w1;
                px = acc * (1.0f / len);
            }
        } else {
            float step = len * (1.0f / 192.0f);
            float sx0 = p.ox + ux * (lo + 0.5f * step);
            float sy0 = p.oy + uy * (lo + 0.5f * step);
            float sx1 = p.ox + ux * (hi - 0.5f * step);
            float sy1 = p.oy + uy * (hi - 0.5f * step);
            float dxs = ux * step, dys = uy * step;
            float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (sx0 >= 0.0f && sx0 < lim_x && sy0 >= 0.0f && sy0 < lim_y &&
                sx1 >= 0.0f && sx1 < lim_x && sy1 >= 0.0f && sy1 < lim_y)
            {
                float sx = sx0, sy = sy0;
                for (int i = 0; i < 192; ++i) {
                    acc += sample_bilinear_interior(src, p.src_rb, sx, sy);
                    sx += dxs; sy += dys;
                }
            } else {
                float sx = sx0, sy = sy0;
                for (int i = 0; i < 192; ++i) {
                    acc += sample_wrapped_bilinear(src, p.src_rb, p.w, p.h, sx, sy, p.bmode);
                    sx += dxs; sy += dys;
                }
            }
            px = acc * (1.0f / 192.0f);
        }
    }
    px = p.out_premul ? lift_alpha_premul(px) : lift_alpha_unpremul(px);
    store_rgba(dst, p.dst_rb, x, y, px);
}

inline float4 dir_blur_ray(device const uchar* src, int src_rb, int w, int h,
                           float fx, float fy, float vx, float vy, int bmode)
{
    float len = sqrt(vx * vx + vy * vy);
    if (len <= 1e-6f) {
        return sample_wrapped_bilinear(src, src_rb, w, h, fx, fy, bmode);
    }
    float R = len * 0.5f;
    float inv_len = 1.0f / len;
    float ux = vx * inv_len;
    float uy = vy * inv_len;
    int ir = int(floor(R));
    float lim_x = float(w) - 1.001f;
    float lim_y = float(h) - 1.001f;

    if (ir <= 128) {
        float frac = R - float(ir);
        float reach = (frac > 1e-6f) ? float(ir + 1) : float(ir);
        float ex0 = fx - ux * reach, ey0 = fy - uy * reach;
        float ex1 = fx + ux * reach, ey1 = fy + uy * reach;
        float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (ex0 >= 0.0f && ex0 < lim_x && ey0 >= 0.0f && ey0 < lim_y &&
            ex1 >= 0.0f && ex1 < lim_x && ey1 >= 0.0f && ey1 < lim_y)
        {
            float sx = fx - ux * float(ir), sy = fy - uy * float(ir);
            for (int k = -ir; k <= ir; ++k) {
                acc += sample_bilinear_interior(src, src_rb, sx, sy);
                sx += ux; sy += uy;
            }
            if (frac > 1e-6f) {
                acc += (sample_bilinear_interior(src, src_rb, ex1, ey1) +
                        sample_bilinear_interior(src, src_rb, ex0, ey0)) * frac;
            }
        } else {
            float sx = fx - ux * float(ir), sy = fy - uy * float(ir);
            for (int k = -ir; k <= ir; ++k) {
                acc += sample_wrapped_bilinear(src, src_rb, w, h, sx, sy, bmode);
                sx += ux; sy += uy;
            }
            if (frac > 1e-6f) {
                acc += (sample_wrapped_bilinear(src, src_rb, w, h, ex1, ey1, bmode) +
                        sample_wrapped_bilinear(src, src_rb, w, h, ex0, ey0, bmode)) * frac;
            }
        }
        return acc * (1.0f / (R * 2.0f + 1.0f));
    } else {
        float step = R * (1.0f / 128.0f);
        float ex0 = fx - ux * R, ey0 = fy - uy * R;
        float ex1 = fx + ux * R, ey1 = fy + uy * R;
        float dxs = ux * step, dys = uy * step;
        float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (ex0 >= 0.0f && ex0 < lim_x && ey0 >= 0.0f && ey0 < lim_y &&
            ex1 >= 0.0f && ex1 < lim_x && ey1 >= 0.0f && ey1 < lim_y)
        {
            float sx = ex0, sy = ey0;
            for (int k = -128; k <= 128; ++k) {
                acc += sample_bilinear_interior(src, src_rb, sx, sy);
                sx += dxs; sy += dys;
            }
        } else {
            float sx = ex0, sy = ey0;
            for (int k = -128; k <= 128; ++k) {
                acc += sample_wrapped_bilinear(src, src_rb, w, h, sx, sy, bmode);
                sx += dxs; sy += dys;
            }
        }
        return acc * (1.0f / 257.0f);
    }
}

kernel void k_stage3_dir_blur(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant Stage3Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= p.w || y >= p.h) return;

    float fx = float(x), fy = float(y);
    float4 px;
    if (!p.split) {
        px = dir_blur_ray(src, p.src_rb, p.w, p.h, fx, fy, p.dx0, p.dy0, p.bmode);
    } else {
        float4 sr = dir_blur_ray(src, p.src_rb, p.w, p.h, fx, fy, p.dx0, p.dy0, p.bmode);
        float4 sg = dir_blur_ray(src, p.src_rb, p.w, p.h, fx, fy, p.dx1, p.dy1, p.bmode);
        float4 sb = dir_blur_ray(src, p.src_rb, p.w, p.h, fx, fy, p.dx2, p.dy2, p.bmode);
        px = float4(sr.x, sg.y, sb.z, (sr.w + sg.w + sb.w) * (1.0f / 3.0f));
    }
    px = p.out_premul ? lift_alpha_premul(px) : lift_alpha_unpremul(px);
    store_rgba(dst, p.dst_rb, x, y, px);
}

kernel void k_stage4_holdout_prep(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant HoldoutParams& hp [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= hp.w || y >= hp.h) return;

    float4 p = load_rgba_fast(src, hp.src_rb, x, y);
    if (hp.holdout > 1e-6f) {
        float lum = (p.x + p.y + p.z) * (1.0f / 3.0f) * p.w;
        if (lum < hp.holdout && lum >= 0.0f) {
            float fac = (hp.sharp > 1e-6f) ? ((lum > 1e-7f) ? pow(lum / hp.holdout, hp.sharp) : 0.0f) : 1.0f;
            p.x *= fac; p.y *= fac; p.z *= fac; p.w *= fac;
        }
    }
    if (!hp.in_premul) {
        p.x *= p.w; p.y *= p.w; p.z *= p.w;
    } else {
        p = lift_alpha_premul(p);
    }
    if (hp.to_linear) {
        p.x = bt709_to_linear(p.x);
        p.y = bt709_to_linear(p.y);
        p.z = bt709_to_linear(p.z);
    }
    store_rgba(dst, hp.dst_rb, x, y, p);
}
)MSL";
    s += R"MSL(
// Stage 4b-H: 水平精确三角核模糊（128x1 Threadgroup + 动态 Threadgroup Memory Halo + 对称半循环）
kernel void k_stage4_tent_blur_h(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant BlurParams& bp [[buffer(2)]],
    threadgroup float4* smem [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]])
{
    int y = int(tgid.y);
    if (y >= bp.h) return;
    int tx = int(lid.x);
    int x_base = int(tgid.x) * 128;
    int x = x_base + tx;

    if (bp.radius <= 1e-5f) {
        if (x < bp.w) store_rgba(dst, bp.dst_rb, x, y, load_rgba_fast(src, bp.src_rb, x, y));
        return;
    }

    int N = int(floor(bp.radius));
    float f = bp.radius - float(N);
    int M = N + 1;
    device const uchar* row = src + int64_t(y) * int64_t(bp.src_rb);

    if (M <= 128) {
        int tile_w = 128 + 2 * M;
        for (int idx = tx; idx < tile_w; idx += 128) {
            int gx = glow_idx_1d(x_base - M + idx, bp.w, bp.bmode);
            float4 bgra = *(reinterpret_cast<device const float4*>(row + int64_t(gx) * 16));
            smem[idx] = float4(bgra.z, bgra.y, bgra.x, bgra.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (x >= bp.w) return;
        float denom = float(M * M) + float(2 * N + 1) * (f - 0.5f) + f;
        float inv_denom = 1.0f / denom;
        float r_p5 = bp.radius + 0.5f;
        float f_half = 0.5f * f;
        int c = tx + M;

        float4 acc = smem[c] * r_p5;
        float wt = r_p5 - 1.0f;
        for (int k = 1; k <= N; ++k) {
            acc += (smem[c - k] + smem[c + k]) * wt;
            wt -= 1.0f;
        }
        if (f_half > 1e-7f) {
            acc += (smem[c - M] + smem[c + M]) * f_half;
        }
        store_rgba(dst, bp.dst_rb, x, y, acc * inv_denom);
    } else {
        if (x >= bp.w) return;
        float step = bp.radius * (1.0f / 128.0f);
        float r_p5 = bp.radius + 0.5f;
        float4 acc = load_rgba_fast(src, bp.src_rb, x, y) * r_p5;
        float wsum = r_p5;
        for (int k = 1; k <= 128; ++k) {
            float d = float(k) * step;
            float wt = r_p5 - d;
            if (wt <= 0.0f) break;
            int id = int(floor(d + 0.5f));
            int il = glow_idx_1d(x - id, bp.w, bp.bmode);
            int ir_ = glow_idx_1d(x + id, bp.w, bp.bmode);
            float4 bl = *(reinterpret_cast<device const float4*>(row + int64_t(il) * 16));
            float4 br = *(reinterpret_cast<device const float4*>(row + int64_t(ir_) * 16));
            float4 sum = float4(bl.z + br.z, bl.y + br.y, bl.x + br.x, bl.w + br.w);
            acc += sum * wt;
            wsum += 2.0f * wt;
        }
        store_rgba(dst, bp.dst_rb, x, y, acc * (1.0f / fmax(wsum, 1e-7f)));
    }
}

// Stage 4b-V (smem): 垂直精确三角核模糊（16x16 覆盖 16x32 Tile，适配 Metal 32KB Threadgroup Memory 上限）
kernel void k_stage4_tent_blur_v_smem(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant BlurParams& bp [[buffer(2)]],
    threadgroup float4* smem [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]])
{
    int tx = int(lid.x);
    int ty = int(lid.y);
    int x = int(tgid.x) * 16 + tx;
    int y_base = int(tgid.y) * 32;

    int N = int(floor(bp.radius));
    float f = bp.radius - float(N);
    int M = N + 1;
    int tile_h = 32 + 2 * M;
    int gx = (x < bp.w) ? x : (bp.w - 1);
    device const uchar* col = src + int64_t(gx) * 16;
    int64_t rb64 = int64_t(bp.src_rb);

    for (int r = ty; r < tile_h; r += 16) {
        int gy = glow_idx_1d(y_base - M + r, bp.h, bp.bmode);
        float4 bgra = *(reinterpret_cast<device const float4*>(col + int64_t(gy) * rb64));
        smem[r * 16 + tx] = float4(bgra.z, bgra.y, bgra.x, bgra.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (x >= bp.w) return;
    float denom = float(M * M) + float(2 * N + 1) * (f - 0.5f) + f;
    float inv_denom = 1.0f / denom;
    float r_p5 = bp.radius + 0.5f;
    float f_half = 0.5f * f;

    int y0 = y_base + ty;
    int y1 = y0 + 16;
    int c0 = ty + M;
    int c1 = c0 + 16;

    if (y0 < bp.h) {
        float4 acc0 = smem[c0 * 16 + tx] * r_p5;
        float wt = r_p5 - 1.0f;
        for (int k = 1; k <= N; ++k) {
            acc0 += (smem[(c0 - k) * 16 + tx] + smem[(c0 + k) * 16 + tx]) * wt;
            wt -= 1.0f;
        }
        if (f_half > 1e-7f) {
            acc0 += (smem[(c0 - M) * 16 + tx] + smem[(c0 + M) * 16 + tx]) * f_half;
        }
        store_rgba(dst, bp.dst_rb, x, y0, acc0 * inv_denom);
    }
    if (y1 < bp.h) {
        float4 acc1 = smem[c1 * 16 + tx] * r_p5;
        float wt = r_p5 - 1.0f;
        for (int k = 1; k <= N; ++k) {
            acc1 += (smem[(c1 - k) * 16 + tx] + smem[(c1 + k) * 16 + tx]) * wt;
            wt -= 1.0f;
        }
        if (f_half > 1e-7f) {
            acc1 += (smem[(c1 - M) * 16 + tx] + smem[(c1 + M) * 16 + tx]) * f_half;
        }
        store_rgba(dst, bp.dst_rb, x, y1, acc1 * inv_denom);
    }
}

// Stage 4b-V (global): 大半径垂直精确三角核模糊（合并访存 + 对称半循环）
kernel void k_stage4_tent_blur_v_global(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant BlurParams& bp [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= bp.w || y >= bp.h) return;

    device const uchar* col = src + int64_t(x) * 16;
    int64_t rb64 = int64_t(bp.src_rb);
    int N = int(floor(bp.radius));
    float f = bp.radius - float(N);
    int M = N + 1;

    if (M <= 128) {
        float denom = float(M * M) + float(2 * N + 1) * (f - 0.5f) + f;
        float inv_denom = 1.0f / denom;
        float r_p5 = bp.radius + 0.5f;
        float f_half = 0.5f * f;
        float4 bc = *(reinterpret_cast<device const float4*>(col + int64_t(y) * rb64));
        float4 acc = float4(bc.z, bc.y, bc.x, bc.w) * r_p5;
        float wt = r_p5 - 1.0f;
        if (y >= M && y < bp.h - M) {
            for (int k = 1; k <= N; ++k) {
                float4 bu = *(reinterpret_cast<device const float4*>(col + int64_t(y - k) * rb64));
                float4 bd = *(reinterpret_cast<device const float4*>(col + int64_t(y + k) * rb64));
                acc += float4(bu.z + bd.z, bu.y + bd.y, bu.x + bd.x, bu.w + bd.w) * wt;
                wt -= 1.0f;
            }
            if (f_half > 1e-7f) {
                float4 bu = *(reinterpret_cast<device const float4*>(col + int64_t(y - M) * rb64));
                float4 bd = *(reinterpret_cast<device const float4*>(col + int64_t(y + M) * rb64));
                acc += float4(bu.z + bd.z, bu.y + bd.y, bu.x + bd.x, bu.w + bd.w) * f_half;
            }
        } else {
            for (int k = 1; k <= N; ++k) {
                int iu = glow_idx_1d(y - k, bp.h, bp.bmode);
                int id_ = glow_idx_1d(y + k, bp.h, bp.bmode);
                float4 bu = *(reinterpret_cast<device const float4*>(col + int64_t(iu) * rb64));
                float4 bd = *(reinterpret_cast<device const float4*>(col + int64_t(id_) * rb64));
                acc += float4(bu.z + bd.z, bu.y + bd.y, bu.x + bd.x, bu.w + bd.w) * wt;
                wt -= 1.0f;
            }
            if (f_half > 1e-7f) {
                int iu = glow_idx_1d(y - M, bp.h, bp.bmode);
                int id_ = glow_idx_1d(y + M, bp.h, bp.bmode);
                float4 bu = *(reinterpret_cast<device const float4*>(col + int64_t(iu) * rb64));
                float4 bd = *(reinterpret_cast<device const float4*>(col + int64_t(id_) * rb64));
                acc += float4(bu.z + bd.z, bu.y + bd.y, bu.x + bd.x, bu.w + bd.w) * f_half;
            }
        }
        store_rgba(dst, bp.dst_rb, x, y, acc * inv_denom);
    } else {
        float step = bp.radius * (1.0f / 128.0f);
        float r_p5 = bp.radius + 0.5f;
        float4 bc = *(reinterpret_cast<device const float4*>(col + int64_t(y) * rb64));
        float4 acc = float4(bc.z, bc.y, bc.x, bc.w) * r_p5;
        float wsum = r_p5;
        for (int k = 1; k <= 128; ++k) {
            float d = float(k) * step;
            float wt = r_p5 - d;
            if (wt <= 0.0f) break;
            int id_ = int(floor(d + 0.5f));
            int iu = glow_idx_1d(y - id_, bp.h, bp.bmode);
            int idn = glow_idx_1d(y + id_, bp.h, bp.bmode);
            float4 bu = *(reinterpret_cast<device const float4*>(col + int64_t(iu) * rb64));
            float4 bd = *(reinterpret_cast<device const float4*>(col + int64_t(idn) * rb64));
            acc += float4(bu.z + bd.z, bu.y + bd.y, bu.x + bd.x, bu.w + bd.w) * wt;
            wsum += 2.0f * wt;
        }
        store_rgba(dst, bp.dst_rb, x, y, acc * (1.0f / fmax(wsum, 1e-7f)));
    }
}

// Stage 4c-1: 小半径精确圆盘散景（R<=10，动态 Threadgroup Memory Tile + 圆内行界裁剪）
kernel void k_stage4_lens_blur_disc(
    device const uchar* src_lin [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant BlurParams& bp [[buffer(2)]],
    threadgroup float4* tile [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]])
{
    int tx = int(lid.x);
    int ty = int(lid.y);
    int tid = ty * 16 + tx;
    int x_base = int(tgid.x) * 16;
    int y_base = int(tgid.y) * 16;
    int x = x_base + tx;
    int y = y_base + ty;

    int ir = int(ceil(bp.radius)) + 1;
    int tw = 16 + 2 * ir;
    int total = tw * tw;
    for (int idx = tid; idx < total; idx += 256) {
        int ly = idx / tw;
        int lx = idx - ly * tw;
        tile[idx] = load_rgba(src_lin, bp.src_rb, bp.w, bp.h, x_base - ir + lx, y_base - ir + ly, bp.bmode);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (x >= bp.w || y >= bp.h) return;

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float r_p5 = bp.radius + 0.5f;
    float r_p5_2 = r_p5 * r_p5;
    float wsum = 0.0f;
    int cx = tx + ir;
    int cy = ty + ir;
    for (int dy = -ir; dy <= ir; ++dy) {
        float fdy = float(dy);
        float rem = r_p5_2 - fdy * fdy;
        if (rem <= 0.0f) continue;
        int dx_lim = int(floor(sqrt(rem)));
        if (dx_lim > ir) dx_lim = ir;
        int row_off = (cy + dy) * tw + cx;
        for (int dx = -dx_lim; dx <= dx_lim; ++dx) {
            float dist = sqrt(float(dx * dx) + fdy * fdy);
            float wt = fmin(1.0f, r_p5 - dist);
            if (wt > 0.0f) {
                acc += tile[row_off + dx] * wt;
                wsum += wt;
            }
        }
    }
    acc *= (wsum > 1e-7f) ? (1.0f / wsum) : 1.0f;
    float4 out = float4(bt709_from_linear(acc.x), bt709_from_linear(acc.y), bt709_from_linear(acc.z), acc.w);
    store_rgba(dst, bp.dst_rb, x, y, out);
}

// Stage 4c-2: 大半径 256-tap Vogel 散景（16x16 Block + 2x 并发预取）
kernel void k_stage4_lens_blur_vogel(
    device const uchar* src_lin [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant BlurParams& bp [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= bp.w || y >= bp.h) return;

    constexpr float golden = 2.39996323f;
    constexpr float inv_n = 1.0f / 256.0f;
    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float fx = float(x) + 0.5f;
    float fy = float(y) + 0.5f;
    int reach = int(ceil(bp.radius)) + 1;
    if (x >= reach && x < bp.w - reach && y >= reach && y < bp.h - reach) {
        for (int i = 0; i < 256; i += 2) {
            float fi0 = float(i);
            float r0 = sqrt((fi0 + 0.5f) * inv_n) * bp.radius;
            float th0 = fi0 * golden;
            float fi1 = fi0 + 1.0f;
            float r1 = sqrt((fi1 + 0.5f) * inv_n) * bp.radius;
            float th1 = fi1 * golden;
            float4 p0 = load_rgba_fast(src_lin, bp.src_rb, int(floor(fx + cos(th0) * r0)), int(floor(fy + sin(th0) * r0)));
            float4 p1 = load_rgba_fast(src_lin, bp.src_rb, int(floor(fx + cos(th1) * r1)), int(floor(fy + sin(th1) * r1)));
            acc += p0 + p1;
        }
    } else {
        for (int i = 0; i < 256; ++i) {
            float fi = float(i);
            float r = sqrt((fi + 0.5f) * inv_n) * bp.radius;
            float th = fi * golden;
            int sx = int(floor(fx + cos(th) * r));
            int sy = int(floor(fy + sin(th) * r));
            acc += load_rgba(src_lin, bp.src_rb, bp.w, bp.h, sx, sy, bp.bmode);
        }
    }
    acc *= inv_n;
    float4 out = float4(bt709_from_linear(acc.x), bt709_from_linear(acc.y), bt709_from_linear(acc.z), acc.w);
    store_rgba(dst, bp.dst_rb, x, y, out);
}

kernel void k_stage5_join_blur(
    device const uchar* orig [[buffer(0)]],
    device const uchar* blur [[buffer(1)]],
    device uchar* dst [[buffer(2)]],
    constant JoinBlurParams& jp [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= jp.w || y >= jp.h) return;

    float4 b = load_rgba_fast(blur, jp.blur_rb, x, y);
    b.x *= jp.br; b.y *= jp.bg; b.z *= jp.bb;
    float4 s = lift_alpha_unpremul(b);

    if (jp.mode == 0) {
        store_rgba(dst, jp.dst_rb, x, y, s);
        return;
    }

    float4 d = load_rgba_fast(orig, jp.orig_rb, x, y);
    float da = d.w, sa = s.w;
    float dpr = d.x * da, dpg = d.y * da, dpb = d.z * da;
    float spr = s.x * sa, spg = s.y * sa, spb = s.z * sa;
    float4 out;

    if (jp.mode == 1) {
        float oma = 1.0f - sa;
        float oa = da * oma + sa;
        if (oa > 1e-5f) {
            float inv = 1.0f / oa;
            out = float4((dpr * oma + spr) * inv, (dpg * oma + spg) * inv, (dpb * oma + spb) * inv, oa);
        } else {
            out = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else if (jp.mode == 2) {
        out = lift_alpha_unpremul(float4((1.0f - spr) * dpr + spr, (1.0f - spg) * dpg + spg, (1.0f - spb) * dpb + spb, da));
    } else if (jp.mode == 3) {
        out = lift_alpha_unpremul(float4(dpr + spr, dpg + spg, dpb + spb, da));
    } else if (jp.mode == 4) {
        float oms = 1.0f - sa, omd = 1.0f - da;
        out = lift_alpha_unpremul(float4(
            dpr * oms + (s.x * dpr) * sa + spr * omd,
            dpg * oms + (s.y * dpg) * sa + spg * omd,
            dpb * oms + (s.z * dpb) * sa + spb * omd,
            da + sa * omd));
    } else {
        float omd = 1.0f - da;
        float br0 = (dpr < 0.5f) ? (2.0f * dpr * s.x) : (1.0f - 2.0f * (1.0f - fmin(1.0f, dpr)) * (1.0f - fmin(1.0f, s.x)));
        float bg0 = (dpg < 0.5f) ? (2.0f * dpg * s.y) : (1.0f - 2.0f * (1.0f - fmin(1.0f, dpg)) * (1.0f - fmin(1.0f, s.y)));
        float bb0 = (dpb < 0.5f) ? (2.0f * dpb * s.z) : (1.0f - 2.0f * (1.0f - fmin(1.0f, dpb)) * (1.0f - fmin(1.0f, s.z)));
        float oa = fmin(fmax(da, 0.0f), 1.0f);
        if (oa > 1e-5f) {
            float inv = 1.0f / oa;
            out = float4(
                (dpr + (br0 - dpr) * sa + omd * spr) * inv,
                (dpg + (bg0 - dpg) * sa + omd * spg) * inv,
                (dpb + (bb0 - dpb) * sa + omd * spb) * inv,
                oa);
        } else {
            out = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    store_rgba(dst, jp.dst_rb, x, y, d + (out - d) * jp.opacity);
}
)MSL";
    return s;
}

} // namespace twitch_gpu
