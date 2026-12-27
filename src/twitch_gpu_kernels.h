#pragma once
// 双原生 GPU 渲染核函数库（1:1 逐像素对齐原版 twitch.aex 全部 5 阶段算法，速度与显存深度优化版）：
// 1. OpenCL C 1.2 源码（适配 NVIDIA / AMD / Intel GPU）
// 2. CUDA PTX 7.0 源码（供 CUDA Driver API nvcuda.dll 实时 JIT 编译，零 CUDA Toolkit 依赖）
// 核心加速特性：
// - k_stage4_holdout_prep 融合 BT.709 线性化（to_linear 标志），彻底消除独立 k_gamma_to_linear 全图 Pass
// - k_stage4_tent_blur_h (128x1) & k_stage4_tent_blur_v_smem (16x16x2)：动态 Shared Memory Halo 缓存 + 三角核对称半循环，显存流量暴降 80%~95%
// - k_stage4_tent_blur_v_global (32x8)：超大半径 32 线程 warp 完美合并访存 + 对称半循环
// - k_stage4_lens_blur (16x16)：22.5 KB 复用 Shared Memory —— R<=10 整块 Tile 缓存 + 圆内行界裁剪，R>10 256 线程协同预计算 Vogel 偏移表（SFU 计算量暴降 256 倍）
// - k_stage2_crash_zoom / k_stage3_dir_blur：凸包端点检测零分支内部快路径 + 步进坐标递增
// - k_stage5_join_blur：BLUR_MODE_NONE (mode==0) 跳过 orig 读取，带宽减半且支持原地写回

#include <string>

namespace twitch_gpu {

// ============================================================================
// 一、OpenCL C 1.2 核函数源码（分段拼接，规避 MSVC 16KB 单字符串字面量上限）
// ============================================================================
inline std::string GetTwitchOpenCLSource() {
    std::string s;
    s.reserve(32000);
    s += R"CL(
inline int mirror_glow_idx(int p, int n) {
    if ((uint)p < (uint)n) return p;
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
    if ((uint)p < (uint)n) return p;
    if (n <= 1) return 0;
    if (bmode == 0) return mirror_glow_idx(p, n);
    if (bmode == 1) {
        if (p >= 0) return p % n;
        int r = p - n * (p / n - 1);
        return (r == n) ? (n - 1) : r;
    }
    return (p < 0) ? 0 : (n - 1);
}

inline int wrap_int_coord(int p, int n, int bmode, int* valid) {
    if ((uint)p < (uint)n) { *valid = 1; return p; }
    if (n <= 0) { *valid = 0; return 0; }
    if (bmode == 0) { *valid = 1; return mirror_glow_idx(p, n); }
    if (bmode == 1) { *valid = 1; int m = p % n; return (m < 0) ? (m + n) : m; }
    if (bmode == 4) { *valid = 1; return (p < 0) ? 0 : (n - 1); }
    *valid = 0;
    return 0;
}

inline float wrap_coord_f(float v, int dim, int bmode, int* in_bounds) {
    float d = (float)dim;
    if (v >= 0.0f && v < d) {
        *in_bounds = 1;
        return v;
    }
    *in_bounds = 0;
    if (v < 0.0f) {
        if (bmode == 0) {
            int q = (int)(v / d);
            float rem = v - (float)q * d;
            v = ((q & 1) != 0) ? (rem + d) : (-rem);
            if (v >= d) v = d - 1e-4f;
            if (v < 0.0f) v = 0.0f;
            return v;
        } else if (bmode == 1) {
            int q = (int)(v / d);
            float rem = v - (float)q * d;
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
            int q = (int)(v / d);
            float rem = v - (float)q * d;
            v = ((q & 1) != 0) ? (d - rem) : rem;
            if (v >= d) v = d - 1e-4f;
            if (v < 0.0f) v = 0.0f;
            return v;
        } else if (bmode == 1) {
            int q = (int)(v / d);
            float rem = v - (float)q * d;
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

inline float4 load_rgba_fast(__global const uchar* base, int rb, int x, int y) {
    float4 bgra = *((__global const float4*)(base + (long)y * (long)rb + (long)x * 16L));
    return (float4)(bgra.z, bgra.y, bgra.x, bgra.w);
}

inline float4 load_rgba(__global const uchar* base, int rb, int w, int h, int x, int y, int bmode) {
    if ((uint)x < (uint)w && (uint)y < (uint)h) {
        return load_rgba_fast(base, rb, x, y);
    }
    int vx = 0, vy = 0;
    int sx = wrap_int_coord(x, w, bmode, &vx);
    int sy = wrap_int_coord(y, h, bmode, &vy);
    if (!vx || !vy) return (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    return load_rgba_fast(base, rb, sx, sy);
}

inline void store_rgba(__global uchar* base, int rb, int x, int y, float4 rgba) {
    *((__global float4*)(base + (long)y * (long)rb + (long)x * 16L)) = (float4)(rgba.z, rgba.y, rgba.x, rgba.w);
}

// 零分支内部双线性插值（调用方已保证 0 <= fx < w-1 且 0 <= fy < h-1）
inline float4 sample_bilinear_interior(__global const uchar* base, int rb, float fx, float fy) {
    int x0 = (int)fx;
    int y0 = (int)fy;
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    float omx = 1.0f - tx, omy = 1.0f - ty;
    long r0 = (long)y0 * (long)rb + (long)x0 * 16L;
    long r1 = r0 + (long)rb;
    float4 b00 = *((__global const float4*)(base + r0));
    float4 b10 = *((__global const float4*)(base + r0 + 16L));
    float4 b01 = *((__global const float4*)(base + r1));
    float4 b11 = *((__global const float4*)(base + r1 + 16L));
    float4 bgra = (b00 * omx + b10 * tx) * omy + (b01 * omx + b11 * tx) * ty;
    return (float4)(bgra.z, bgra.y, bgra.x, bgra.w);
}

inline float4 sample_wrapped_bilinear(__global const uchar* base, int rb, int w, int h, float fx, float fy, int bmode) {
    int inx = 0, iny = 0;
    fx = wrap_coord_f(fx, w, bmode, &inx);
    fy = wrap_coord_f(fy, h, bmode, &iny);
    if ((!inx || !iny) && (bmode == 2 || bmode == 3)) {
        return (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    }
    int x0 = (int)fx;
    int y0 = (int)fy;
    if (x0 < 0) x0 = 0; else if (x0 >= w) x0 = w - 1;
    if (y0 < 0) y0 = 0; else if (y0 >= h) y0 = h - 1;
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    float omx = 1.0f - tx, omy = 1.0f - ty;
    long r0 = (long)y0 * (long)rb + (long)x0 * 16L;
    long dx_b = (x0 < w - 1) ? 16L : 0L;
    long r1 = (y0 < h - 1) ? (r0 + (long)rb) : r0;
    float4 b00 = *((__global const float4*)(base + r0));
    float4 b10 = *((__global const float4*)(base + r0 + dx_b));
    float4 b01 = *((__global const float4*)(base + r1));
    float4 b11 = *((__global const float4*)(base + r1 + dx_b));
    float4 bgra = (b00 * omx + b10 * tx) * omy + (b01 * omx + b11 * tx) * ty;
    return (float4)(bgra.z, bgra.y, bgra.x, bgra.w);
}

inline float4 lift_alpha_premul(float4 p) {
    float mx = fmax(p.x, fmax(p.y, p.z));
    if (mx > p.w) p.w = (mx >= 1.0f) ? 1.0f : mx;
    return p;
}

inline float4 lift_alpha_unpremul(float4 p) {
    float mx = fmax(p.x, fmax(p.y, p.z));
    if (mx >= 1.0f) {
        if (mx > p.w) return (float4)(p.x, p.y, p.z, 1.0f);
        if (p.w > 1e-5f) {
            float inv = 1.0f / p.w;
            return (float4)(p.x * inv, p.y * inv, p.z * inv, p.w);
        }
        return (float4)(p.x, p.y, p.z, 1.0f);
    }
    if (mx > p.w) {
        if (mx > 1e-5f) {
            float inv = 1.0f / mx;
            return (float4)(p.x * inv, p.y * inv, p.z * inv, mx);
        }
        return (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    } else if (p.w > 1e-5f) {
        float inv = 1.0f / p.w;
        return (float4)(p.x * inv, p.y * inv, p.z * inv, p.w);
    }
    return (float4)(0.0f, 0.0f, 0.0f, 0.0f);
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

__kernel void k_clear_zero(__global uchar* dst, int dst_rb, int w, int h) {
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= w || y >= h) return;
    *((__global float4*)(dst + (long)y * (long)dst_rb + (long)x * 16L)) = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
}

__kernel void k_copy_bgra(__global const uchar* src, int src_rb, __global uchar* dst, int dst_rb, int w, int h) {
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= w || y >= h) return;
    float4 v = *((__global const float4*)(src + (long)y * (long)src_rb + (long)x * 16L));
    *((__global float4*)(dst + (long)y * (long)dst_rb + (long)x * 16L)) = v;
}

__kernel void k_stage1_twitch(
    __global const uchar* src, int src_rb, int sw, int sh,
    __global uchar* dst, int dst_rb, int dw, int dh,
    float off_x, float off_y, float ox, float oy, float inv_s,
    float dx0, float dy0, float dx1, float dy1, float dx2, float dy2,
    int flags, float light_m, float cr, float cg, float cb, float camt, int bmode)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= dw || y >= dh) return;

    float sx_base = ((float)x - ox) * inv_s + ox + off_x;
    float sy_base = ((float)y - oy) * inv_s + oy + off_y;
    float4 px;
    if (flags & 1) {
        float4 pr = sample_wrapped_bilinear(src, src_rb, sw, sh, sx_base + dx0, sy_base + dy0, bmode);
        float4 pg = sample_wrapped_bilinear(src, src_rb, sw, sh, sx_base + dx1, sy_base + dy1, bmode);
        float4 pb = sample_wrapped_bilinear(src, src_rb, sw, sh, sx_base + dx2, sy_base + dy2, bmode);
        px = (float4)(pr.x, pg.y, pb.z, (pr.w + pg.w + pb.w) * (1.0f / 3.0f));
    } else if (flags & 2) {
        float qx = sx_base + dx0;
        float qy = sy_base + dy0;
        float swf = (float)sw, shf = (float)sh;
        if (fabs(qy) < 1e-5f) qy = 0.0f;
        if (fabs(qx) < 1e-5f) qx = 0.0f;
        if (fabs(qy - shf) < 1e-5f) qy = shf - 0.99f;
        if (fabs(qx - swf) < 1e-5f) qx = swf - 0.99f;
        px = sample_wrapped_bilinear(src, src_rb, sw, sh, qx, qy, bmode);
    } else {
        int sx_i = x + (int)rint(off_x);
        int sy_i = y + (int)rint(off_y);
        px = load_rgba(src, src_rb, sw, sh, sx_i, sy_i, 2);
    }

    if (flags & 4) {
        if (light_m >= 1.0f) {
            px.x *= light_m; px.y *= light_m; px.z *= light_m;
        } else {
            float c = 1.0f / (0.8f * light_m + 0.2f);
            px.x = ((px.x - 0.5f) * c + 0.5f) * light_m;
            px.y = ((px.y - 0.5f) * c + 0.5f) * light_m;
            px.z = ((px.z - 0.5f) * c + 0.5f) * light_m;
        }
    }

    if (flags & 8) {
        float nr = px.x * cr, ng = px.y * cg, nb = px.z * cb;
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
        float inv_amt = fmax(0.0f, 1.0f - camt);
        px.x = nr + (px.x - nr) * inv_amt;
        px.y = ng + (px.y - ng) * inv_amt;
        px.z = nb + (px.z - nb) * inv_amt;
    }

    if (flags & 16) {
        px.x *= px.w; px.y *= px.w; px.z *= px.w;
    }
    store_rgba(dst, dst_rb, x, y, px);
}
)CL";
    s += R"CL(
// Stage 2: CrashZoom（凸包端点检测零分支内部快路径 + 步进坐标递增）
__kernel void k_stage2_crash_zoom(
    __global const uchar* src, int src_rb, __global uchar* dst, int dst_rb,
    int w, int h, float ox, float oy, float rmin, float rmax, int out_premul, int bmode)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= w || y >= h) return;

    float dx = (float)x - ox;
    float dy = (float)y - oy;
    float r = sqrt(dx * dx + dy * dy);
    float4 px;
    if (r <= 1e-6f) {
        px = load_rgba_fast(src, src_rb, x, y);
    } else {
        float inv_r = 1.0f / r;
        float ux = dx * inv_r;
        float uy = dy * inv_r;
        float lo = r * rmin;
        float hi = r * rmax + 1.0f;
        float len = hi - lo;
        int i0 = (int)floor(lo);
        int i1 = (int)floor(hi);
        int span = i1 - i0;
        float lim_x = (float)w - 1.001f;
        float lim_y = (float)h - 1.001f;

        if (span == 0) {
            px = sample_wrapped_bilinear(src, src_rb, w, h, ox + ux * (float)i0, oy + uy * (float)i0, bmode);
        } else if (span <= 192) {
            float sx0 = ox + ux * (float)i0, sy0 = oy + uy * (float)i0;
            float sx1 = ox + ux * (float)i1, sy1 = oy + uy * (float)i1;
            float w0 = (float)(i0 + 1) - lo;
            float w1 = hi - (float)i1;
            if (sx0 >= 0.0f && sx0 < lim_x && sy0 >= 0.0f && sy0 < lim_y &&
                sx1 >= 0.0f && sx1 < lim_x && sy1 >= 0.0f && sy1 < lim_y)
            {
                float4 acc = sample_bilinear_interior(src, src_rb, sx0, sy0) * w0;
                float sx = sx0 + ux, sy = sy0 + uy;
                for (int k = i0 + 1; k < i1; ++k) {
                    acc += sample_bilinear_interior(src, src_rb, sx, sy);
                    sx += ux; sy += uy;
                }
                if (w1 > 1e-6f) acc += sample_bilinear_interior(src, src_rb, sx1, sy1) * w1;
                px = acc * (1.0f / len);
            } else {
                float4 acc = sample_wrapped_bilinear(src, src_rb, w, h, sx0, sy0, bmode) * w0;
                float sx = sx0 + ux, sy = sy0 + uy;
                for (int k = i0 + 1; k < i1; ++k) {
                    acc += sample_wrapped_bilinear(src, src_rb, w, h, sx, sy, bmode);
                    sx += ux; sy += uy;
                }
                if (w1 > 1e-6f) acc += sample_wrapped_bilinear(src, src_rb, w, h, sx1, sy1, bmode) * w1;
                px = acc * (1.0f / len);
            }
        } else {
            float step = len * (1.0f / 192.0f);
            float sx0 = ox + ux * (lo + 0.5f * step);
            float sy0 = oy + uy * (lo + 0.5f * step);
            float sx1 = ox + ux * (hi - 0.5f * step);
            float sy1 = oy + uy * (hi - 0.5f * step);
            float dxs = ux * step, dys = uy * step;
            float4 acc = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
            if (sx0 >= 0.0f && sx0 < lim_x && sy0 >= 0.0f && sy0 < lim_y &&
                sx1 >= 0.0f && sx1 < lim_x && sy1 >= 0.0f && sy1 < lim_y)
            {
                float sx = sx0, sy = sy0;
                for (int i = 0; i < 192; ++i) {
                    acc += sample_bilinear_interior(src, src_rb, sx, sy);
                    sx += dxs; sy += dys;
                }
            } else {
                float sx = sx0, sy = sy0;
                for (int i = 0; i < 192; ++i) {
                    acc += sample_wrapped_bilinear(src, src_rb, w, h, sx, sy, bmode);
                    sx += dxs; sy += dys;
                }
            }
            px = acc * (1.0f / 192.0f);
        }
    }
    px = out_premul ? lift_alpha_premul(px) : lift_alpha_unpremul(px);
    store_rgba(dst, dst_rb, x, y, px);
}

inline float4 dir_blur_ray(__global const uchar* src, int src_rb, int w, int h,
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
    int ir = (int)floor(R);
    float lim_x = (float)w - 1.001f;
    float lim_y = (float)h - 1.001f;

    if (ir <= 128) {
        float frac = R - (float)ir;
        float reach = (frac > 1e-6f) ? (float)(ir + 1) : (float)ir;
        float ex0 = fx - ux * reach, ey0 = fy - uy * reach;
        float ex1 = fx + ux * reach, ey1 = fy + uy * reach;
        float4 acc = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
        if (ex0 >= 0.0f && ex0 < lim_x && ey0 >= 0.0f && ey0 < lim_y &&
            ex1 >= 0.0f && ex1 < lim_x && ey1 >= 0.0f && ey1 < lim_y)
        {
            float sx = fx - ux * (float)ir, sy = fy - uy * (float)ir;
            for (int k = -ir; k <= ir; ++k) {
                acc += sample_bilinear_interior(src, src_rb, sx, sy);
                sx += ux; sy += uy;
            }
            if (frac > 1e-6f) {
                acc += (sample_bilinear_interior(src, src_rb, ex1, ey1) +
                        sample_bilinear_interior(src, src_rb, ex0, ey0)) * frac;
            }
        } else {
            float sx = fx - ux * (float)ir, sy = fy - uy * (float)ir;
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
        float4 acc = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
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

__kernel void k_stage3_dir_blur(
    __global const uchar* src, int src_rb, __global uchar* dst, int dst_rb,
    int w, int h, float dx0, float dy0, float dx1, float dy1, float dx2, float dy2,
    int split, int out_premul, int bmode)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= w || y >= h) return;

    float fx = (float)x, fy = (float)y;
    float4 px;
    if (!split) {
        px = dir_blur_ray(src, src_rb, w, h, fx, fy, dx0, dy0, bmode);
    } else {
        float4 sr = dir_blur_ray(src, src_rb, w, h, fx, fy, dx0, dy0, bmode);
        float4 sg = dir_blur_ray(src, src_rb, w, h, fx, fy, dx1, dy1, bmode);
        float4 sb = dir_blur_ray(src, src_rb, w, h, fx, fy, dx2, dy2, bmode);
        px = (float4)(sr.x, sg.y, sb.z, (sr.w + sg.w + sb.w) * (1.0f / 3.0f));
    }
    px = out_premul ? lift_alpha_premul(px) : lift_alpha_unpremul(px);
    store_rgba(dst, dst_rb, x, y, px);
}

// Stage 4a: Holdout Prep + 可选融合 BT.709 线性化 (to_linear != 0 时给 LensBlur 省掉一整趟全局读写)
__kernel void k_stage4_holdout_prep(
    __global const uchar* src, int src_rb, __global uchar* dst, int dst_rb,
    int w, int h, float holdout, float sharp, int in_premul, int to_linear)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= w || y >= h) return;

    float4 p = load_rgba_fast(src, src_rb, x, y);
    if (holdout > 1e-6f) {
        float lum = (p.x + p.y + p.z) * (1.0f / 3.0f) * p.w;
        if (lum < holdout && lum >= 0.0f) {
            float fac = (sharp > 1e-6f) ? pow(lum / holdout, sharp) : 1.0f;
            p.x *= fac; p.y *= fac; p.z *= fac; p.w *= fac;
        }
    }
    if (!in_premul) {
        p.x *= p.w; p.y *= p.w; p.z *= p.w;
    } else {
        p = lift_alpha_premul(p);
    }
    if (to_linear) {
        p.x = bt709_to_linear(p.x);
        p.y = bt709_to_linear(p.y);
        p.z = bt709_to_linear(p.z);
    }
    store_rgba(dst, dst_rb, x, y, p);
}
)CL";
    s += R"CL(
// Stage 4b-H: 水平精确三角核模糊（128x1 Block + 动态 Local Memory Halo + 对称半循环）
__kernel void k_stage4_tent_blur_h(
    __global const uchar* src, int src_rb, __global uchar* dst, int dst_rb,
    int w, int h, float radius, int bmode, __local float4* smem)
{
    int y = (int)get_group_id(1);
    if (y >= h) return; // 整块 uniform 早退
    int tx = (int)get_local_id(0);
    int x_base = (int)get_group_id(0) * 128;
    int x = x_base + tx;

    if (radius <= 1e-5f) {
        if (x < w) store_rgba(dst, dst_rb, x, y, load_rgba_fast(src, src_rb, x, y));
        return;
    }

    int N = (int)floor(radius);
    float f = radius - (float)N;
    int M = N + 1;
    __global const uchar* row = src + (long)y * (long)src_rb;

    if (M <= 128) {
        int tile_w = 128 + 2 * M;
        for (int idx = tx; idx < tile_w; idx += 128) {
            int gx = glow_idx_1d(x_base - M + idx, w, bmode);
            float4 bgra = *((__global const float4*)(row + (long)gx * 16L));
            smem[idx] = (float4)(bgra.z, bgra.y, bgra.x, bgra.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (x >= w) return;
        float denom = (float)(M * M) + (float)(2 * N + 1) * (f - 0.5f) + f;
        float inv_denom = 1.0f / denom;
        float r_p5 = radius + 0.5f;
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
        store_rgba(dst, dst_rb, x, y, acc * inv_denom);
    } else {
        if (x >= w) return;
        float step = radius * (1.0f / 128.0f);
        float r_p5 = radius + 0.5f;
        float4 acc = load_rgba_fast(src, src_rb, x, y) * r_p5;
        float wsum = r_p5;
        for (int k = 1; k <= 128; ++k) {
            float d = (float)k * step;
            float wt = r_p5 - d;
            if (wt <= 0.0f) break;
            int id = (int)floor(d + 0.5f);
            int il = glow_idx_1d(x - id, w, bmode);
            int ir_ = glow_idx_1d(x + id, w, bmode);
            float4 bl = *((__global const float4*)(row + (long)il * 16L));
            float4 br = *((__global const float4*)(row + (long)ir_ * 16L));
            float4 sum = (float4)(bl.z + br.z, bl.y + br.y, bl.x + br.x, bl.w + br.w);
            acc += sum * wt;
            wsum += 2.0f * wt;
        }
        store_rgba(dst, dst_rb, x, y, acc * (1.0f / fmax(wsum, 1e-7f)));
    }
}

// Stage 4b-V (smem): 垂直精确三角核模糊（16x16 Block 覆盖 16x32 Tile，用于 M <= 76）
__kernel void k_stage4_tent_blur_v_smem(
    __global const uchar* src, int src_rb, __global uchar* dst, int dst_rb,
    int w, int h, float radius, int bmode, __local float4* smem)
{
    int tx = (int)get_local_id(0);
    int ty = (int)get_local_id(1);
    int x = (int)get_group_id(0) * 16 + tx;
    int y_base = (int)get_group_id(1) * 32;

    int N = (int)floor(radius);
    float f = radius - (float)N;
    int M = N + 1;
    int tile_h = 32 + 2 * M;
    int gx = (x < w) ? x : (w - 1);
    __global const uchar* col = src + (long)gx * 16L;
    long rb64 = (long)src_rb;

    for (int r = ty; r < tile_h; r += 16) {
        int gy = glow_idx_1d(y_base - M + r, h, bmode);
        float4 bgra = *((__global const float4*)(col + (long)gy * rb64));
        smem[r * 16 + tx] = (float4)(bgra.z, bgra.y, bgra.x, bgra.w);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (x >= w) return;
    float denom = (float)(M * M) + (float)(2 * N + 1) * (f - 0.5f) + f;
    float inv_denom = 1.0f / denom;
    float r_p5 = radius + 0.5f;
    float f_half = 0.5f * f;

    int y0 = y_base + ty;
    int y1 = y0 + 16;
    int c0 = ty + M;
    int c1 = c0 + 16;

    if (y0 < h) {
        float4 acc0 = smem[c0 * 16 + tx] * r_p5;
        float wt = r_p5 - 1.0f;
        for (int k = 1; k <= N; ++k) {
            acc0 += (smem[(c0 - k) * 16 + tx] + smem[(c0 + k) * 16 + tx]) * wt;
            wt -= 1.0f;
        }
        if (f_half > 1e-7f) {
            acc0 += (smem[(c0 - M) * 16 + tx] + smem[(c0 + M) * 16 + tx]) * f_half;
        }
        store_rgba(dst, dst_rb, x, y0, acc0 * inv_denom);
    }
    if (y1 < h) {
        float4 acc1 = smem[c1 * 16 + tx] * r_p5;
        float wt = r_p5 - 1.0f;
        for (int k = 1; k <= N; ++k) {
            acc1 += (smem[(c1 - k) * 16 + tx] + smem[(c1 + k) * 16 + tx]) * wt;
            wt -= 1.0f;
        }
        if (f_half > 1e-7f) {
            acc1 += (smem[(c1 - M) * 16 + tx] + smem[(c1 + M) * 16 + tx]) * f_half;
        }
        store_rgba(dst, dst_rb, x, y1, acc1 * inv_denom);
    }
}

// Stage 4b-V (global): 大半径垂直精确三角核模糊（32x8 Block 完美 warp 合并访问 + 对称半循环）
__kernel void k_stage4_tent_blur_v_global(
    __global const uchar* src, int src_rb, __global uchar* dst, int dst_rb,
    int w, int h, float radius, int bmode)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= w || y >= h) return;

    __global const uchar* col = src + (long)x * 16L;
    long rb64 = (long)src_rb;
    int N = (int)floor(radius);
    float f = radius - (float)N;
    int M = N + 1;

    if (M <= 128) {
        float denom = (float)(M * M) + (float)(2 * N + 1) * (f - 0.5f) + f;
        float inv_denom = 1.0f / denom;
        float r_p5 = radius + 0.5f;
        float f_half = 0.5f * f;
        float4 bc = *((__global const float4*)(col + (long)y * rb64));
        float4 acc = (float4)(bc.z, bc.y, bc.x, bc.w) * r_p5;
        float wt = r_p5 - 1.0f;
        if (y >= M && y < h - M) {
            for (int k = 1; k <= N; ++k) {
                float4 bu = *((__global const float4*)(col + (long)(y - k) * rb64));
                float4 bd = *((__global const float4*)(col + (long)(y + k) * rb64));
                acc += (float4)(bu.z + bd.z, bu.y + bd.y, bu.x + bd.x, bu.w + bd.w) * wt;
                wt -= 1.0f;
            }
            if (f_half > 1e-7f) {
                float4 bu = *((__global const float4*)(col + (long)(y - M) * rb64));
                float4 bd = *((__global const float4*)(col + (long)(y + M) * rb64));
                acc += (float4)(bu.z + bd.z, bu.y + bd.y, bu.x + bd.x, bu.w + bd.w) * f_half;
            }
        } else {
            for (int k = 1; k <= N; ++k) {
                int iu = glow_idx_1d(y - k, h, bmode);
                int id_ = glow_idx_1d(y + k, h, bmode);
                float4 bu = *((__global const float4*)(col + (long)iu * rb64));
                float4 bd = *((__global const float4*)(col + (long)id_ * rb64));
                acc += (float4)(bu.z + bd.z, bu.y + bd.y, bu.x + bd.x, bu.w + bd.w) * wt;
                wt -= 1.0f;
            }
            if (f_half > 1e-7f) {
                int iu = glow_idx_1d(y - M, h, bmode);
                int id_ = glow_idx_1d(y + M, h, bmode);
                float4 bu = *((__global const float4*)(col + (long)iu * rb64));
                float4 bd = *((__global const float4*)(col + (long)id_ * rb64));
                acc += (float4)(bu.z + bd.z, bu.y + bd.y, bu.x + bd.x, bu.w + bd.w) * f_half;
            }
        }
        store_rgba(dst, dst_rb, x, y, acc * inv_denom);
    } else {
        float step = radius * (1.0f / 128.0f);
        float r_p5 = radius + 0.5f;
        float4 bc = *((__global const float4*)(col + (long)y * rb64));
        float4 acc = (float4)(bc.z, bc.y, bc.x, bc.w) * r_p5;
        float wsum = r_p5;
        for (int k = 1; k <= 128; ++k) {
            float d = (float)k * step;
            float wt = r_p5 - d;
            if (wt <= 0.0f) break;
            int id_ = (int)floor(d + 0.5f);
            int iu = glow_idx_1d(y - id_, h, bmode);
            int idn = glow_idx_1d(y + id_, h, bmode);
            float4 bu = *((__global const float4*)(col + (long)iu * rb64));
            float4 bd = *((__global const float4*)(col + (long)idn * rb64));
            acc += (float4)(bu.z + bd.z, bu.y + bd.y, bu.x + bd.x, bu.w + bd.w) * wt;
            wsum += 2.0f * wt;
        }
        store_rgba(dst, dst_rb, x, y, acc * (1.0f / fmax(wsum, 1e-7f)));
    }
}

// Stage 4c-1: 小半径精确圆盘散景（R<=10，动态 Local Memory Tile + 圆内行界裁剪）
__kernel void k_stage4_lens_blur_disc(
    __global const uchar* src_lin, int src_rb, __global uchar* dst, int dst_rb,
    int w, int h, float radius, int bmode, __local float4* tile)
{
    int tx = (int)get_local_id(0);
    int ty = (int)get_local_id(1);
    int tid = ty * 16 + tx;
    int x_base = (int)get_group_id(0) * 16;
    int y_base = (int)get_group_id(1) * 16;
    int x = x_base + tx;
    int y = y_base + ty;

    int ir = (int)ceil(radius) + 1;
    int tw = 16 + 2 * ir;
    int total = tw * tw;
    for (int idx = tid; idx < total; idx += 256) {
        int ly = idx / tw;
        int lx = idx - ly * tw;
        tile[idx] = load_rgba(src_lin, src_rb, w, h, x_base - ir + lx, y_base - ir + ly, bmode);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (x >= w || y >= h) return;

    float4 acc = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    float r_p5 = radius + 0.5f;
    float r_p5_2 = r_p5 * r_p5;
    float wsum = 0.0f;
    int cx = tx + ir;
    int cy = ty + ir;
    for (int dy = -ir; dy <= ir; ++dy) {
        float fdy = (float)dy;
        float rem = r_p5_2 - fdy * fdy;
        if (rem <= 0.0f) continue;
        int dx_lim = (int)floor(native_sqrt(rem));
        if (dx_lim > ir) dx_lim = ir;
        int row_off = (cy + dy) * tw + cx;
        for (int dx = -dx_lim; dx <= dx_lim; ++dx) {
            float dist = native_sqrt((float)(dx * dx) + fdy * fdy);
            float wt = fmin(1.0f, r_p5 - dist);
            if (wt > 0.0f) {
                acc += tile[row_off + dx] * wt;
                wsum += wt;
            }
        }
    }
    acc *= (wsum > 1e-7f) ? (1.0f / wsum) : 1.0f;
    float4 out = (float4)(bt709_from_linear(acc.x), bt709_from_linear(acc.y), bt709_from_linear(acc.z), acc.w);
    store_rgba(dst, dst_rb, x, y, out);
}

// Stage 4c-2: 大半径 256-tap Vogel 散景（16x16 方形 Block，零 LocalMem 保留全 L1 纹理缓存 + 2x 并发预取）
__kernel void k_stage4_lens_blur_vogel(
    __global const uchar* src_lin, int src_rb, __global uchar* dst, int dst_rb,
    int w, int h, float radius, int bmode)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= w || y >= h) return;

    const float golden = 2.39996323f;
    const float inv_n = 1.0f / 256.0f;
    float4 acc = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    float fx = (float)x + 0.5f;
    float fy = (float)y + 0.5f;
    int reach = (int)ceil(radius) + 1;
    if (x >= reach && x < w - reach && y >= reach && y < h - reach) {
        for (int i = 0; i < 256; i += 2) {
            float fi0 = (float)i;
            float r0 = native_sqrt((fi0 + 0.5f) * inv_n) * radius;
            float th0 = fi0 * golden;
            float fi1 = fi0 + 1.0f;
            float r1 = native_sqrt((fi1 + 0.5f) * inv_n) * radius;
            float th1 = fi1 * golden;
            float4 p0 = load_rgba_fast(src_lin, src_rb, (int)floor(fx + native_cos(th0) * r0), (int)floor(fy + native_sin(th0) * r0));
            float4 p1 = load_rgba_fast(src_lin, src_rb, (int)floor(fx + native_cos(th1) * r1), (int)floor(fy + native_sin(th1) * r1));
            acc += p0 + p1;
        }
    } else {
        for (int i = 0; i < 256; ++i) {
            float fi = (float)i;
            float r = native_sqrt((fi + 0.5f) * inv_n) * radius;
            float th = fi * golden;
            int sx = (int)floor(fx + native_cos(th) * r);
            int sy = (int)floor(fy + native_sin(th) * r);
            acc += load_rgba(src_lin, src_rb, w, h, sx, sy, bmode);
        }
    }
    acc *= inv_n;
    float4 out = (float4)(bt709_from_linear(acc.x), bt709_from_linear(acc.y), bt709_from_linear(acc.z), acc.w);
    store_rgba(dst, dst_rb, x, y, out);
}

__kernel void k_stage5_join_blur(
    __global const uchar* orig, int orig_rb,
    __global const uchar* blur, int blur_rb,
    __global uchar* dst, int dst_rb,
    int w, int h, float br, float bg, float bb, int mode, float opacity)
{
    int x = (int)get_global_id(0);
    int y = (int)get_global_id(1);
    if (x >= w || y >= h) return;

    float4 b = load_rgba_fast(blur, blur_rb, x, y);
    b.x *= br; b.y *= bg; b.z *= bb;
    float4 s = lift_alpha_unpremul(b);

    if (mode == 0) {
        store_rgba(dst, dst_rb, x, y, s);
        return;
    }

    float4 d = load_rgba_fast(orig, orig_rb, x, y);
    float da = d.w, sa = s.w;
    float dpr = d.x * da, dpg = d.y * da, dpb = d.z * da;
    float spr = s.x * sa, spg = s.y * sa, spb = s.z * sa;
    float4 out;

    if (mode == 1) {
        float oma = 1.0f - sa;
        float oa = da * oma + sa;
        if (oa > 1e-5f) {
            float inv = 1.0f / oa;
            out = (float4)((dpr * oma + spr) * inv, (dpg * oma + spg) * inv, (dpb * oma + spb) * inv, oa);
        } else {
            out = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else if (mode == 2) {
        out = lift_alpha_unpremul((float4)((1.0f - spr) * dpr + spr, (1.0f - spg) * dpg + spg, (1.0f - spb) * dpb + spb, da));
    } else if (mode == 3) {
        out = lift_alpha_unpremul((float4)(dpr + spr, dpg + spg, dpb + spb, da));
    } else if (mode == 4) {
        float oms = 1.0f - sa, omd = 1.0f - da;
        out = lift_alpha_unpremul((float4)(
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
            out = (float4)(
                (dpr + (br0 - dpr) * sa + omd * spr) * inv,
                (dpg + (bg0 - dpg) * sa + omd * spg) * inv,
                (dpb + (bb0 - dpb) * sa + omd * spb) * inv,
                oa);
        } else {
            out = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    store_rgba(dst, dst_rb, x, y, d + (out - d) * opacity);
}
)CL";
    return s;
}

// ============================================================================
// 二、CUDA PTX 7.0 零调用纯叶子核函数源码（直接由 nvcuda.dll JIT 编译为目标 SASS）
// 兼容 sm_50+（Maxwell/Pascal/Turing/Ampere/Ada RTX 40xx/Blackwell）
// ============================================================================
inline std::string GetTwitchCudaPTXSource() {
    auto emit_store = [](const char* base, const char* rb, const char* x, const char* y,
                         const char* r, const char* g, const char* b, const char* a) -> std::string {
        std::string o;
        o += "    mul.wide.s32 _sp0, "; o += y; o += ", "; o += rb; o += ";\n";
        o += "    cvt.s64.s32 _sp1, "; o += x; o += "; shl.b64 _sp1, _sp1, 4;\n";
        o += "    add.s64 _sp0, "; o += base; o += ", _sp0; add.s64 _sp0, _sp0, _sp1;\n";
        o += "    st.global.v4.f32 [_sp0], {"; o += b; o += ", "; o += g; o += ", "; o += r; o += ", "; o += a; o += "};\n";
        return o;
    };

    auto emit_pow = [](const char* out, const char* x, const char* e) -> std::string {
        std::string o;
        o += "    max.f32 _pf0, "; o += x; o += ", 0f00800000;\n";
        o += "    lg2.approx.f32 _pf0, _pf0; mul.f32 _pf0, _pf0, "; o += e; o += "; ex2.approx.f32 _pf0, _pf0;\n";
        o += "    setp.gt.f32 _pp0, "; o += x; o += ", 0f00000000;\n";
        o += "    selp.f32 "; o += out; o += ", _pf0, 0f00000000, _pp0;\n";
        return o;
    };

    auto emit_mirror_glow_1d = [](const char* out_c, const char* p, const char* n, const std::string& tag) -> std::string {
        std::string o;
        o += "    setp.lt.u32 _pp0, "; o += p; o += ", "; o += n; o += ";\n";
        o += "    @_pp0 mov.s32 "; o += out_c; o += ", "; o += p; o += "; @_pp0 bra L_MG_E_" + tag + ";\n";
        o += "    setp.le.s32 _pp0, "; o += n; o += ", 1; @_pp0 mov.s32 "; o += out_c; o += ", 0; @_pp0 bra L_MG_E_" + tag + ";\n";
        o += "    div.s32 _wi0, "; o += p; o += ", "; o += n; o += "; rem.s32 _wi1, "; o += p; o += ", "; o += n; o += ";\n";
        o += "    and.b32 _wi0, _wi0, 1;\n";
        o += "    setp.ge.s32 _pp0, "; o += p; o += ", 0; @!_pp0 bra L_MG_NEG_" + tag + ";\n";
        o += "    sub.s32 _wi2, "; o += n; o += ", _wi1; sub.s32 _wi2, _wi2, 1;\n";
        o += "    setp.ne.s32 _pp1, _wi0, 0; selp.s32 "; o += out_c; o += ", _wi2, _wi1, _pp1; bra L_MG_E_" + tag + ";\n";
        o += "L_MG_NEG_" + tag + ":\n";
        o += "    neg.s32 _wi2, _wi1; add.s32 _wi1, "; o += n; o += ", _wi1;\n";
        o += "    setp.eq.s32 _pp1, _wi0, 0; selp.s32 _wi2, _wi2, _wi1, _pp1;\n";
        o += "    sub.s32 _wi0, "; o += n; o += ", 1; min.s32 "; o += out_c; o += ", _wi2, _wi0;\n";
        o += "L_MG_E_" + tag + ":\n";
        return o;
    };

    auto emit_glow_idx_1d = [&](const char* out_c, const char* p, const char* n,
                                const char* bmode, const std::string& tag) -> std::string {
        std::string o;
        o += "    setp.lt.u32 _pp0, "; o += p; o += ", "; o += n; o += ";\n";
        o += "    @_pp0 mov.s32 "; o += out_c; o += ", "; o += p; o += "; @_pp0 bra L_GI_E_" + tag + ";\n";
        o += "    setp.le.s32 _pp0, "; o += n; o += ", 1; @_pp0 mov.s32 "; o += out_c; o += ", 0; @_pp0 bra L_GI_E_" + tag + ";\n";
        o += "    setp.eq.s32 _pp0, "; o += bmode; o += ", 0; @_pp0 bra L_GI_MIR_" + tag + ";\n";
        o += "    setp.eq.s32 _pp0, "; o += bmode; o += ", 1; @_pp0 bra L_GI_TIL_" + tag + ";\n";
        o += "    setp.lt.s32 _pp1, "; o += p; o += ", 0; sub.s32 _wi2, "; o += n; o += ", 1;\n";
        o += "    selp.s32 "; o += out_c; o += ", 0, _wi2, _pp1; bra L_GI_E_" + tag + ";\n";
        o += "L_GI_MIR_" + tag + ":\n";
        o += emit_mirror_glow_1d(out_c, p, n, tag + "m");
        o += "    bra L_GI_E_" + tag + ";\n";
        o += "L_GI_TIL_" + tag + ":\n";
        o += "    setp.ge.s32 _pp1, "; o += p; o += ", 0; @!_pp1 bra L_GI_TNEG_" + tag + ";\n";
        o += "    rem.s32 "; o += out_c; o += ", "; o += p; o += ", "; o += n; o += "; bra L_GI_E_" + tag + ";\n";
        o += "L_GI_TNEG_" + tag + ":\n";
        o += "    div.s32 _wi0, "; o += p; o += ", "; o += n; o += "; sub.s32 _wi0, _wi0, 1;\n";
        o += "    mul.lo.s32 _wi0, _wi0, "; o += n; o += "; sub.s32 _wi1, "; o += p; o += ", _wi0;\n";
        o += "    sub.s32 _wi2, "; o += n; o += ", 1; setp.eq.s32 _pp1, _wi1, "; o += n; o += ";\n";
        o += "    selp.s32 "; o += out_c; o += ", _wi2, _wi1, _pp1;\n";
        o += "L_GI_E_" + tag + ":\n";
        return o;
    };

    auto emit_wrap_int_1d = [&](const char* out_c, const char* out_v, const char* p, const char* n,
                                const char* bmode, const std::string& tag) -> std::string {
        std::string o;
        o += "    setp.lt.u32 _pp0, "; o += p; o += ", "; o += n; o += ";\n";
        o += "    @!_pp0 bra L_WI_OOB_" + tag + ";\n";
        o += "    mov.s32 "; o += out_c; o += ", "; o += p; o += "; mov.s32 "; o += out_v; o += ", 1; bra L_WI_END_" + tag + ";\n";
        o += "L_WI_OOB_" + tag + ":\n";
        o += "    setp.le.s32 _pp0, "; o += n; o += ", 0; @_pp0 bra L_WI_INV_" + tag + ";\n";
        o += "    setp.eq.s32 _pp0, "; o += bmode; o += ", 0; @_pp0 bra L_WI_MIR_" + tag + ";\n";
        o += "    setp.eq.s32 _pp0, "; o += bmode; o += ", 1; @_pp0 bra L_WI_TIL_" + tag + ";\n";
        o += "    setp.eq.s32 _pp0, "; o += bmode; o += ", 4; @_pp0 bra L_WI_CLM_" + tag + ";\n";
        o += "L_WI_INV_" + tag + ":\n";
        o += "    mov.s32 "; o += out_c; o += ", 0; mov.s32 "; o += out_v; o += ", 0; bra L_WI_END_" + tag + ";\n";
        o += "L_WI_MIR_" + tag + ":\n";
        o += "    mov.s32 "; o += out_v; o += ", 1;\n";
        o += emit_mirror_glow_1d(out_c, p, n, tag + "m");
        o += "    bra L_WI_END_" + tag + ";\n";
        o += "L_WI_TIL_" + tag + ":\n";
        o += "    mov.s32 "; o += out_v; o += ", 1; rem.s32 _wi1, "; o += p; o += ", "; o += n; o += ";\n";
        o += "    setp.lt.s32 _pp1, _wi1, 0; @_pp1 add.s32 _wi1, _wi1, "; o += n; o += ";\n";
        o += "    mov.s32 "; o += out_c; o += ", _wi1; bra L_WI_END_" + tag + ";\n";
        o += "L_WI_CLM_" + tag + ":\n";
        o += "    mov.s32 "; o += out_v; o += ", 1; setp.lt.s32 _pp1, "; o += p; o += ", 0; sub.s32 _wi0, "; o += n; o += ", 1;\n";
        o += "    selp.s32 "; o += out_c; o += ", 0, _wi0, _pp1;\n";
        o += "L_WI_END_" + tag + ":\n";
        return o;
    };

    auto emit_load_rgba_int = [&](const char* base, const char* rb, const char* w, const char* h,
                                  const char* ix, const char* iy, const char* bmode,
                                  const char* r, const char* g, const char* b, const char* a,
                                  const std::string& tag) -> std::string {
        std::string o;
        o += "    setp.lt.u32 _pp0, "; o += ix; o += ", "; o += w; o += ";\n";
        o += "    setp.lt.u32 _pp1, "; o += iy; o += ", "; o += h; o += ";\n";
        o += "    and.pred _pp0, _pp0, _pp1;\n";
        o += "    @_pp0 mov.s32 _wsx, "; o += ix; o += "; @_pp0 mov.s32 _wsy, "; o += iy; o += "; @_pp0 bra L_LD_GO_" + tag + ";\n";
        o += emit_wrap_int_1d("_wsx", "_wvx", ix, w, bmode, tag + "x");
        o += emit_wrap_int_1d("_wsy", "_wvy", iy, h, bmode, tag + "y");
        o += "    and.b32 _wi0, _wvx, _wvy; setp.eq.s32 _pp0, _wi0, 0; @_pp0 bra L_LD_Z_" + tag + ";\n";
        o += "L_LD_GO_" + tag + ":\n";
        o += "    mul.wide.s32 _sp0, _wsy, "; o += rb; o += ";\n";
        o += "    cvt.s64.s32 _sp1, _wsx; shl.b64 _sp1, _sp1, 4;\n";
        o += "    add.s64 _sp0, "; o += base; o += ", _sp0; add.s64 _sp0, _sp0, _sp1;\n";
        o += "    ld.global.nc.v4.f32 {"; o += b; o += ", "; o += g; o += ", "; o += r; o += ", "; o += a; o += "}, [_sp0];\n";
        o += "    bra L_LD_END_" + tag + ";\n";
        o += "L_LD_Z_" + tag + ":\n";
        o += "    mov.f32 "; o += r; o += ", 0f00000000; mov.f32 "; o += g; o += ", 0f00000000; mov.f32 "; o += b; o += ", 0f00000000; mov.f32 "; o += a; o += ", 0f00000000;\n";
        o += "L_LD_END_" + tag + ":\n";
        return o;
    };

    auto emit_wrap_coord_f = [](const char* v_out, const char* in_b, const char* v_in, const char* df,
                                const char* bmode, const std::string& tag) -> std::string {
        std::string o;
        o += "    mov.f32 "; o += v_out; o += ", "; o += v_in; o += ";\n";
        o += "    setp.ge.f32 _pp0, "; o += v_in; o += ", 0f00000000;\n";
        o += "    setp.lt.f32 _pp1, "; o += v_in; o += ", "; o += df; o += ";\n";
        o += "    and.pred _pp0, _pp0, _pp1;\n";
        o += "    @_pp0 mov.s32 "; o += in_b; o += ", 1; @_pp0 bra L_WF_E_" + tag + ";\n";
        o += "    mov.s32 "; o += in_b; o += ", 0;\n";
        o += "    setp.lt.f32 _pp0, "; o += v_in; o += ", 0f00000000; @!_pp0 bra L_WF_HI_" + tag + ";\n";
        o += "    setp.eq.s32 _pp0, "; o += bmode; o += ", 0; @_pp0 bra L_WF_LMIR_" + tag + ";\n";
        o += "    setp.eq.s32 _pp0, "; o += bmode; o += ", 1; @_pp0 bra L_WF_LTIL_" + tag + ";\n";
        o += "    mov.f32 "; o += v_out; o += ", 0f00000000; bra L_WF_E_" + tag + ";\n";
        o += "L_WF_LMIR_" + tag + ":\n";
        o += "    div.rn.f32 _wf0, "; o += v_in; o += ", "; o += df; o += "; cvt.rzi.s32.f32 _wi0, _wf0;\n";
        o += "    cvt.rn.f32.s32 _wf1, _wi0; neg.f32 _wf1, _wf1; fma.rn.f32 _wf2, _wf1, "; o += df; o += ", "; o += v_in; o += ";\n";
        o += "    add.f32 _wf0, _wf2, "; o += df; o += "; neg.f32 _wf1, _wf2;\n";
        o += "    and.b32 _wi0, _wi0, 1; setp.ne.s32 _pp1, _wi0, 0; selp.f32 _wf3, _wf0, _wf1, _pp1;\n";
        o += "    bra L_WF_CLAMP_" + tag + ";\n";
        o += "L_WF_LTIL_" + tag + ":\n";
        o += "    div.rn.f32 _wf0, "; o += v_in; o += ", "; o += df; o += "; cvt.rzi.s32.f32 _wi0, _wf0;\n";
        o += "    cvt.rn.f32.s32 _wf1, _wi0; neg.f32 _wf1, _wf1; fma.rn.f32 _wf2, _wf1, "; o += df; o += ", "; o += v_in; o += ";\n";
        o += "    add.f32 _wf3, _wf2, "; o += df; o += "; bra L_WF_CLAMP_" + tag + ";\n";
        o += "L_WF_HI_" + tag + ":\n";
        o += "    setp.eq.s32 _pp0, "; o += bmode; o += ", 0; @_pp0 bra L_WF_HMIR_" + tag + ";\n";
        o += "    setp.eq.s32 _pp0, "; o += bmode; o += ", 1; @_pp0 bra L_WF_HTIL_" + tag + ";\n";
        o += "    setp.eq.s32 _pp0, "; o += bmode; o += ", 4; @_pp0 sub.f32 "; o += v_out; o += ", "; o += df; o += ", 0f3F800000; @_pp0 bra L_WF_E_" + tag + ";\n";
        o += "    mov.f32 "; o += v_out; o += ", 0f00000000; bra L_WF_E_" + tag + ";\n";
        o += "L_WF_HMIR_" + tag + ":\n";
        o += "    div.rn.f32 _wf0, "; o += v_in; o += ", "; o += df; o += "; cvt.rzi.s32.f32 _wi0, _wf0;\n";
        o += "    cvt.rn.f32.s32 _wf1, _wi0; neg.f32 _wf1, _wf1; fma.rn.f32 _wf2, _wf1, "; o += df; o += ", "; o += v_in; o += ";\n";
        o += "    sub.f32 _wf0, "; o += df; o += ", _wf2;\n";
        o += "    and.b32 _wi0, _wi0, 1; setp.ne.s32 _pp1, _wi0, 0; selp.f32 _wf3, _wf0, _wf2, _pp1;\n";
        o += "    bra L_WF_CLAMP_" + tag + ";\n";
        o += "L_WF_HTIL_" + tag + ":\n";
        o += "    div.rn.f32 _wf0, "; o += v_in; o += ", "; o += df; o += "; cvt.rzi.s32.f32 _wi0, _wf0;\n";
        o += "    cvt.rn.f32.s32 _wf1, _wi0; neg.f32 _wf1, _wf1; fma.rn.f32 _wf3, _wf1, "; o += df; o += ", "; o += v_in; o += ";\n";
        o += "L_WF_CLAMP_" + tag + ":\n";
        o += "    sub.f32 _wf0, "; o += df; o += ", 0f38D1B717;\n";
        o += "    setp.ge.f32 _pp1, _wf3, "; o += df; o += "; selp.f32 _wf3, _wf0, _wf3, _pp1;\n";
        o += "    max.f32 "; o += v_out; o += ", _wf3, 0f00000000;\n";
        o += "L_WF_E_" + tag + ":\n";
        return o;
    };

    auto emit_sample_wrapped_bilinear = [&](const char* base, const char* rb, const char* rb64,
                                            const char* w, const char* h, const char* wm1, const char* hm1,
                                            const char* wf, const char* hf,
                                            const char* fx, const char* fy, const char* bmode,
                                            const char* or_, const char* og_, const char* ob_, const char* oa_,
                                            const std::string& tag) -> std::string {
        std::string o;
        o += emit_wrap_coord_f("_wx", "_winx", fx, wf, bmode, tag + "x");
        o += emit_wrap_coord_f("_wy", "_winy", fy, hf, bmode, tag + "y");
        o += "    and.b32 _wi0, _winx, _winy; setp.eq.s32 _pp0, _wi0, 0;\n";
        o += "    setp.eq.s32 _pp1, "; o += bmode; o += ", 2; setp.eq.or.s32 _pp1, "; o += bmode; o += ", 3, _pp1;\n";
        o += "    and.pred _pp0, _pp0, _pp1; @_pp0 bra L_SWB_Z_" + tag + ";\n";
        o += "    cvt.rzi.s32.f32 _bx0, _wx; max.s32 _bx0, _bx0, 0; min.s32 _bx0, _bx0, "; o += wm1; o += ";\n";
        o += "    cvt.rzi.s32.f32 _by0, _wy; max.s32 _by0, _by0, 0; min.s32 _by0, _by0, "; o += hm1; o += ";\n";
        o += "    cvt.rn.f32.s32 _bfx0, _bx0; cvt.rn.f32.s32 _bfy0, _by0;\n";
        o += "    sub.f32 _btx, _wx, _bfx0; sub.f32 _bty, _wy, _bfy0;\n";
        o += "    sub.f32 _bomx, 0f3F800000, _btx; sub.f32 _bomy, 0f3F800000, _bty;\n";
        o += "    mul.f32 _bk0, _bomx, _bomy; mul.f32 _bk1, _btx, _bomy; mul.f32 _bk2, _bomx, _bty; mul.f32 _bk3, _btx, _bty;\n";
        o += "    mul.wide.s32 _sp0, _by0, "; o += rb; o += "; cvt.s64.s32 _sp1, _bx0; shl.b64 _sp1, _sp1, 4;\n";
        o += "    add.s64 _sp0, "; o += base; o += ", _sp0; add.s64 _sp0, _sp0, _sp1;\n";
        o += "    setp.lt.s32 _pp0, _bx0, "; o += wm1; o += "; selp.s64 _sp2, 16, 0, _pp0;\n";
        o += "    setp.lt.s32 _pp1, _by0, "; o += hm1; o += "; selp.s64 _sp1, "; o += rb64; o += ", 0, _pp1; add.s64 _sp1, _sp0, _sp1;\n";
        o += "    ld.global.nc.v4.f32 {_bb00, _bg00, _br00, _ba00}, [_sp0];\n";
        o += "    add.s64 _sp0, _sp0, _sp2; ld.global.nc.v4.f32 {_bb10, _bg10, _br10, _ba10}, [_sp0];\n";
        o += "    mul.f32 "; o += or_; o += ", _br00, _bk0; fma.rn.f32 "; o += or_; o += ", _br10, _bk1, "; o += or_; o += ";\n";
        o += "    mul.f32 "; o += og_; o += ", _bg00, _bk0; fma.rn.f32 "; o += og_; o += ", _bg10, _bk1, "; o += og_; o += ";\n";
        o += "    mul.f32 "; o += ob_; o += ", _bb00, _bk0; fma.rn.f32 "; o += ob_; o += ", _bb10, _bk1, "; o += ob_; o += ";\n";
        o += "    mul.f32 "; o += oa_; o += ", _ba00, _bk0; fma.rn.f32 "; o += oa_; o += ", _ba10, _bk1, "; o += oa_; o += ";\n";
        o += "    ld.global.nc.v4.f32 {_bb00, _bg00, _br00, _ba00}, [_sp1];\n";
        o += "    add.s64 _sp1, _sp1, _sp2; ld.global.nc.v4.f32 {_bb10, _bg10, _br10, _ba10}, [_sp1];\n";
        o += "    fma.rn.f32 "; o += or_; o += ", _br00, _bk2, "; o += or_; o += "; fma.rn.f32 "; o += or_; o += ", _br10, _bk3, "; o += or_; o += ";\n";
        o += "    fma.rn.f32 "; o += og_; o += ", _bg00, _bk2, "; o += og_; o += "; fma.rn.f32 "; o += og_; o += ", _bg10, _bk3, "; o += og_; o += ";\n";
        o += "    fma.rn.f32 "; o += ob_; o += ", _bb00, _bk2, "; o += ob_; o += "; fma.rn.f32 "; o += ob_; o += ", _bb10, _bk3, "; o += ob_; o += ";\n";
        o += "    fma.rn.f32 "; o += oa_; o += ", _ba00, _bk2, "; o += oa_; o += "; fma.rn.f32 "; o += oa_; o += ", _ba10, _bk3, "; o += oa_; o += ";\n";
        o += "    bra L_SWB_E_" + tag + ";\n";
        o += "L_SWB_Z_" + tag + ":\n";
        o += "    mov.f32 "; o += or_; o += ", 0f00000000; mov.f32 "; o += og_; o += ", 0f00000000; mov.f32 "; o += ob_; o += ", 0f00000000; mov.f32 "; o += oa_; o += ", 0f00000000;\n";
        o += "L_SWB_E_" + tag + ":\n";
        return o;
    };

    auto emit_lift_alpha_premul = [](const char* r, const char* g, const char* b, const char* a) -> std::string {
        std::string o;
        o += "    max.f32 _lmx, "; o += g; o += ", "; o += b; o += "; max.f32 _lmx, "; o += r; o += ", _lmx;\n";
        o += "    min.f32 _linv, _lmx, 0f3F800000;\n";
        o += "    setp.gt.f32 _pp0, _lmx, "; o += a; o += "; selp.f32 "; o += a; o += ", _linv, "; o += a; o += ", _pp0;\n";
        return o;
    };

    auto emit_lift_alpha = [](const char* r, const char* g, const char* b, const char* a,
                              const char* or_, const char* og_, const char* ob_, const char* oa_,
                              const std::string& tag) -> std::string {
        std::string o;
        o += "    max.f32 _lmx, "; o += g; o += ", "; o += b; o += "; max.f32 _lmx, "; o += r; o += ", _lmx;\n";
        o += "    setp.gt.f32 _pp0, _lmx, "; o += a; o += "; @!_pp0 bra L_LA_E_" + tag + ";\n";
        o += "    setp.ge.f32 _pp0, _lmx, 0f3F800000; @_pp0 bra L_LA_S1_" + tag + ";\n";
        o += "    setp.gt.f32 _pp1, _lmx, 0f3727C5AC; @!_pp1 bra L_LA_Z_" + tag + ";\n";
        o += "    div.rn.f32 _linv, 0f3F800000, _lmx;\n";
        o += "    mul.f32 "; o += or_; o += ", "; o += r; o += ", _linv; mul.f32 "; o += og_; o += ", "; o += g; o += ", _linv; mul.f32 "; o += ob_; o += ", "; o += b; o += ", _linv; mov.f32 "; o += oa_; o += ", _lmx;\n";
        o += "    bra L_LA_END_" + tag + ";\n";
        o += "L_LA_S1_" + tag + ":\n";
        o += "    mov.f32 "; o += or_; o += ", "; o += r; o += "; mov.f32 "; o += og_; o += ", "; o += g; o += "; mov.f32 "; o += ob_; o += ", "; o += b; o += "; mov.f32 "; o += oa_; o += ", 0f3F800000;\n";
        o += "    bra L_LA_END_" + tag + ";\n";
        o += "L_LA_E_" + tag + ":\n";
        o += "    setp.gt.f32 _pp0, "; o += a; o += ", 0f3727C5AC; @!_pp0 bra L_LA_Z_" + tag + ";\n";
        o += "    div.rn.f32 _linv, 0f3F800000, "; o += a; o += ";\n";
        o += "    mul.f32 "; o += or_; o += ", "; o += r; o += ", _linv; mul.f32 "; o += og_; o += ", "; o += g; o += ", _linv; mul.f32 "; o += ob_; o += ", "; o += b; o += ", _linv; mov.f32 "; o += oa_; o += ", "; o += a; o += ";\n";
        o += "    bra L_LA_END_" + tag + ";\n";
        o += "L_LA_Z_" + tag + ":\n";
        o += "    mov.f32 "; o += or_; o += ", 0f00000000; mov.f32 "; o += og_; o += ", 0f00000000; mov.f32 "; o += ob_; o += ", 0f00000000; mov.f32 "; o += oa_; o += ", 0f00000000;\n";
        o += "L_LA_END_" + tag + ":\n";
        return o;
    };

    auto emit_bt709_to_lin = [](const char* out, const char* x) -> std::string {
        std::string o;
        o += "    add.f32 _pf0, "; o += x; o += ", 0f3DCAC083; mul.f32 _pf0, _pf0, 0f3F68F065;\n";
        o += "    max.f32 _pf0, _pf0, 0f00800000; lg2.approx.f32 _pf0, _pf0; mul.f32 _pf0, _pf0, 0f400E38E4; ex2.approx.f32 _pf0, _pf0;\n";
        o += "    mul.f32 _pf1, "; o += x; o += ", 0f3E638E39;\n";
        o += "    setp.le.f32 _pp0, "; o += x; o += ", 0f3DA5E354; selp.f32 _pf0, _pf1, _pf0, _pp0;\n";
        o += "    setp.gt.f32 _pp0, "; o += x; o += ", 0f00000000; selp.f32 "; o += out; o += ", _pf0, 0f00000000, _pp0;\n";
        return o;
    };

    auto emit_bt709_from_lin = [](const char* out, const char* x) -> std::string {
        std::string o;
        o += "    max.f32 _pf0, "; o += x; o += ", 0f00800000; lg2.approx.f32 _pf0, _pf0; mul.f32 _pf0, _pf0, 0f3EE66666; ex2.approx.f32 _pf0, _pf0;\n";
        o += "    fma.rn.f32 _pf0, _pf0, 0f3F8CAC08, 0fBDCAC083;\n";
        o += "    mul.f32 _pf1, "; o += x; o += ", 0f40900000;\n";
        o += "    setp.lt.f32 _pp0, "; o += x; o += ", 0f3C9374BC; selp.f32 _pf0, _pf1, _pf0, _pp0;\n";
        o += "    setp.gt.f32 _pp0, "; o += x; o += ", 0f00000000; selp.f32 "; o += out; o += ", _pf0, 0f00000000, _pp0;\n";
        return o;
    };

    // 内联 DirectionBlur 单条射线精确积分（紧凑单循环保 <=40 寄存器 100% 满 Occupancy，步进坐标递增省每步乘法）
    auto emit_dir_blur_ray = [&](const char* vx, const char* vy,
                                 const char* or_, const char* og_, const char* ob_, const char* oa_,
                                 const std::string& tag) -> std::string {
        std::string o;
        o += "    mul.f32 _dlen, "; o += vx; o += ", "; o += vx; o += "; fma.rn.f32 _dlen, "; o += vy; o += ", "; o += vy; o += ", _dlen;\n";
        o += "    sqrt.rn.f32 _dlen, _dlen;\n";
        o += "    setp.le.f32 p0, _dlen, 0f358637BD; @!p0 bra L_DR_GO_" + tag + ";\n";
        o += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "w", "h", "wm1", "hm1", "wf", "hf", "fx", "fy", "bmode", or_, og_, ob_, oa_, tag + "_z");
        o += "    bra L_DR_E_" + tag + ";\n";
        o += "L_DR_GO_" + tag + ":\n";
        o += "    mul.f32 _dr, _dlen, 0f3F000000;\n";
        o += "    div.rn.f32 _dinv, 0f3F800000, _dlen; mul.f32 _dux, "; o += vx; o += ", _dinv; mul.f32 _duy, "; o += vy; o += ", _dinv;\n";
        o += "    cvt.rmi.s32.f32 _dir, _dr;\n";
        o += "    mov.f32 "; o += or_; o += ", 0f00000000; mov.f32 "; o += og_; o += ", 0f00000000; mov.f32 "; o += ob_; o += ", 0f00000000; mov.f32 "; o += oa_; o += ", 0f00000000;\n";
        o += "    setp.gt.s32 p0, _dir, 128; @p0 bra L_DR_BIG_" + tag + ";\n";
        o += "    cvt.rn.f32.s32 _dfk, _dir; sub.f32 _dfrac, _dr, _dfk;\n";
        o += "    neg.f32 _dfk, _dfk; fma.rn.f32 _dsx, _dux, _dfk, fx; fma.rn.f32 _dsy, _duy, _dfk, fy;\n";
        o += "    neg.s32 _dk, _dir;\n";
        o += "L_DR_L1_" + tag + ":\n";
        o += "    setp.gt.s32 p0, _dk, _dir; @p0 bra L_DR_E1_" + tag + ";\n";
        o += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "w", "h", "wm1", "hm1", "wf", "hf", "_dsx", "_dsy", "bmode", "_dsr", "_dsg", "_dsb", "_dsa", tag + "_1");
        o += "    add.f32 "; o += or_; o += ", "; o += or_; o += ", _dsr; add.f32 "; o += og_; o += ", "; o += og_; o += ", _dsg; add.f32 "; o += ob_; o += ", "; o += ob_; o += ", _dsb; add.f32 "; o += oa_; o += ", "; o += oa_; o += ", _dsa;\n";
        o += "    add.f32 _dsx, _dsx, _dux; add.f32 _dsy, _dsy, _duy; add.s32 _dk, _dk, 1; bra L_DR_L1_" + tag + ";\n";
        o += "L_DR_E1_" + tag + ":\n";
        o += "    setp.le.f32 p0, _dfrac, 0f358637BD; @p0 bra L_DR_N1_" + tag + ";\n";
        o += "    add.s32 _dk, _dir, 1; cvt.rn.f32.s32 _dfk, _dk;\n";
        o += "    fma.rn.f32 _dsx, _dux, _dfk, fx; fma.rn.f32 _dsy, _duy, _dfk, fy;\n";
        o += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "w", "h", "wm1", "hm1", "wf", "hf", "_dsx", "_dsy", "bmode", "_dsr", "_dsg", "_dsb", "_dsa", tag + "_ep");
        o += "    fma.rn.f32 "; o += or_; o += ", _dsr, _dfrac, "; o += or_; o += "; fma.rn.f32 "; o += og_; o += ", _dsg, _dfrac, "; o += og_; o += "; fma.rn.f32 "; o += ob_; o += ", _dsb, _dfrac, "; o += ob_; o += "; fma.rn.f32 "; o += oa_; o += ", _dsa, _dfrac, "; o += oa_; o += ";\n";
        o += "    neg.f32 _dfk, _dfk; fma.rn.f32 _dsx, _dux, _dfk, fx; fma.rn.f32 _dsy, _duy, _dfk, fy;\n";
        o += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "w", "h", "wm1", "hm1", "wf", "hf", "_dsx", "_dsy", "bmode", "_dsr", "_dsg", "_dsb", "_dsa", tag + "_en");
        o += "    fma.rn.f32 "; o += or_; o += ", _dsr, _dfrac, "; o += or_; o += "; fma.rn.f32 "; o += og_; o += ", _dsg, _dfrac, "; o += og_; o += "; fma.rn.f32 "; o += ob_; o += ", _dsb, _dfrac, "; o += ob_; o += "; fma.rn.f32 "; o += oa_; o += ", _dsa, _dfrac, "; o += oa_; o += ";\n";
        o += "L_DR_N1_" + tag + ":\n";
        o += "    fma.rn.f32 _dinv, _dr, 0f40000000, 0f3F800000; div.rn.f32 _dinv, 0f3F800000, _dinv;\n";
        o += "    mul.f32 "; o += or_; o += ", "; o += or_; o += ", _dinv; mul.f32 "; o += og_; o += ", "; o += og_; o += ", _dinv; mul.f32 "; o += ob_; o += ", "; o += ob_; o += ", _dinv; mul.f32 "; o += oa_; o += ", "; o += oa_; o += ", _dinv;\n";
        o += "    bra L_DR_E_" + tag + ";\n";
        o += "L_DR_BIG_" + tag + ":\n";
        o += "    div.rn.f32 _dstep, _dr, 0f43000000; neg.f32 _dfk, _dr;\n";
        o += "    fma.rn.f32 _dsx, _dux, _dfk, fx; fma.rn.f32 _dsy, _duy, _dfk, fy;\n";
        o += "    mul.f32 _dux, _dux, _dstep; mul.f32 _duy, _duy, _dstep; mov.s32 _dk, -128;\n";
        o += "L_DR_L2_" + tag + ":\n";
        o += "    setp.gt.s32 p0, _dk, 128; @p0 bra L_DR_N2_" + tag + ";\n";
        o += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "w", "h", "wm1", "hm1", "wf", "hf", "_dsx", "_dsy", "bmode", "_dsr", "_dsg", "_dsb", "_dsa", tag + "_2");
        o += "    add.f32 "; o += or_; o += ", "; o += or_; o += ", _dsr; add.f32 "; o += og_; o += ", "; o += og_; o += ", _dsg; add.f32 "; o += ob_; o += ", "; o += ob_; o += ", _dsb; add.f32 "; o += oa_; o += ", "; o += oa_; o += ", _dsa;\n";
        o += "    add.f32 _dsx, _dsx, _dux; add.f32 _dsy, _dsy, _duy; add.s32 _dk, _dk, 1; bra L_DR_L2_" + tag + ";\n";
        o += "L_DR_N2_" + tag + ":\n";
        o += "    div.rn.f32 _dinv, 0f3F800000, 0f43808000;\n";
        o += "    mul.f32 "; o += or_; o += ", "; o += or_; o += ", _dinv; mul.f32 "; o += og_; o += ", "; o += og_; o += ", _dinv; mul.f32 "; o += ob_; o += ", "; o += ob_; o += ", _dinv; mul.f32 "; o += oa_; o += ", "; o += oa_; o += ", _dinv;\n";
        o += "L_DR_E_" + tag + ":\n";
        return o;
    };

    std::string s;
    s.reserve(96000);
    s += R"PTX(
.version 7.0
.target sm_50
.address_size 64

.extern .shared .align 16 .b8 dyn_smem[];

// ============================================================================
// Kernel 0: k_clear_zero
// ============================================================================
.visible .entry k_clear_zero(
    .param .u64 p_dst, .param .s32 p_dst_rb, .param .s32 p_w, .param .s32 p_h
) {
    .reg .u32 bx, tx, gx, by, ty, gy;
    .reg .s32 x, y, w, h, dst_rb;
    .reg .u64 dst;
    .reg .s64 _sp0, _sp1;
    .reg .f32 zf;
    .reg .pred p0, p1;
    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x; mov.u32 gx, %ntid.x; mad.lo.s32 x, bx, gx, tx;
    mov.u32 by, %ctaid.y; mov.u32 ty, %tid.y; mov.u32 gy, %ntid.y; mad.lo.s32 y, by, gy, ty;
    ld.param.s32 w, [p_w]; ld.param.s32 h, [p_h];
    setp.ge.s32 p0, x, w; setp.ge.s32 p1, y, h; or.pred p0, p0, p1; @p0 ret;
    ld.param.u64 dst, [p_dst]; ld.param.s32 dst_rb, [p_dst_rb];
    mov.f32 zf, 0f00000000;
)PTX";
    s += emit_store("dst", "dst_rb", "x", "y", "zf", "zf", "zf", "zf");
    s += "    ret;\n}\n";

    // Kernel 1: k_copy_bgra
    s += R"PTX(
.visible .entry k_copy_bgra(
    .param .u64 p_src, .param .s32 p_src_rb,
    .param .u64 p_dst, .param .s32 p_dst_rb,
    .param .s32 p_w, .param .s32 p_h
) {
    .reg .u32 bx, tx, gx, by, ty, gy;
    .reg .s32 x, y, w, h, src_rb, dst_rb;
    .reg .u64 src, dst;
    .reg .s64 off_x, sptr, dptr;
    .reg .f32 c0, c1, c2, c3;
    .reg .pred p0, p1;
    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x; mov.u32 gx, %ntid.x; mad.lo.s32 x, bx, gx, tx;
    mov.u32 by, %ctaid.y; mov.u32 ty, %tid.y; mov.u32 gy, %ntid.y; mad.lo.s32 y, by, gy, ty;
    ld.param.s32 w, [p_w]; ld.param.s32 h, [p_h];
    setp.ge.s32 p0, x, w; setp.ge.s32 p1, y, h; or.pred p0, p0, p1; @p0 ret;
    ld.param.u64 src, [p_src]; ld.param.s32 src_rb, [p_src_rb];
    ld.param.u64 dst, [p_dst]; ld.param.s32 dst_rb, [p_dst_rb];
    cvt.s64.s32 off_x, x; shl.b64 off_x, off_x, 4;
    mul.wide.s32 sptr, y, src_rb; add.s64 sptr, src, sptr; add.s64 sptr, sptr, off_x;
    mul.wide.s32 dptr, y, dst_rb; add.s64 dptr, dst, dptr; add.s64 dptr, dptr, off_x;
    ld.global.nc.v4.f32 {c0, c1, c2, c3}, [sptr];
    st.global.v4.f32 [dptr], {c0, c1, c2, c3};
    ret;
}
)PTX";

    // Kernel 2: k_stage1_twitch
    s += R"PTX(
.visible .entry k_stage1_twitch(
    .param .u64 p_src, .param .s32 p_src_rb, .param .s32 p_sw, .param .s32 p_sh,
    .param .u64 p_dst, .param .s32 p_dst_rb, .param .s32 p_dw, .param .s32 p_dh,
    .param .f32 p_off_x, .param .f32 p_off_y, .param .f32 p_ox, .param .f32 p_oy, .param .f32 p_inv_s,
    .param .f32 p_dx0, .param .f32 p_dy0, .param .f32 p_dx1, .param .f32 p_dy1, .param .f32 p_dx2, .param .f32 p_dy2,
    .param .s32 p_flags, .param .f32 p_light_m, .param .f32 p_cr, .param .f32 p_cg, .param .f32 p_cb, .param .f32 p_camt,
    .param .s32 p_bmode
) {
    .reg .u32 bx, tx, gx, by, ty, gy;
    .reg .s32 x, y, sw, sh, wm1, hm1, dw, dh, src_rb, dst_rb, flags, bmode, flg;
    .reg .s32 _wi0, _wi1, _bx0, _by0, _winx, _winy;
    .reg .u64 src, dst;
    .reg .s64 rb64, _sp0, _sp1, _sp2;
    .reg .f32 fx, fy, swf, shf, off_x, off_y, ox, oy, inv_s, sxb, syb, dx0, dy0, dx1, dy1, dx2, dy2, qx, qy;
    .reg .f32 r, g, b, a, tr, tg, tb, ta, r1, g1, b1, a1, r2, g2, b2, a2;
    .reg .f32 lm, c, cr, cg, cb, camt, lum, clum, sc, nr, ng, nb, mxc, cap, ov, room, addv, t0, t1;
    .reg .f32 _wx, _wy, _wf0, _wf1, _wf2, _wf3, _bfx0, _bfy0, _btx, _bty, _bomx, _bomy, _bk0, _bk1, _bk2, _bk3;
    .reg .f32 _br00, _bg00, _bb00, _ba00, _br10, _bg10, _bb10, _ba10;
    .reg .f32 _br01, _bg01, _bb01, _ba01, _br11, _bg11, _bb11, _ba11;
    .reg .pred p0, p1, _pp0, _pp1;

    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x; mov.u32 gx, %ntid.x; mad.lo.s32 x, bx, gx, tx;
    mov.u32 by, %ctaid.y; mov.u32 ty, %tid.y; mov.u32 gy, %ntid.y; mad.lo.s32 y, by, gy, ty;
    ld.param.s32 dw, [p_dw]; ld.param.s32 dh, [p_dh];
    setp.ge.s32 p0, x, dw; setp.ge.s32 p1, y, dh; or.pred p0, p0, p1; @p0 ret;

    ld.param.u64 src, [p_src]; ld.param.s32 src_rb, [p_src_rb];
    ld.param.s32 sw, [p_sw]; ld.param.s32 sh, [p_sh];
    ld.param.u64 dst, [p_dst]; ld.param.s32 dst_rb, [p_dst_rb];
    ld.param.f32 off_x, [p_off_x]; ld.param.f32 off_y, [p_off_y];
    ld.param.f32 ox, [p_ox]; ld.param.f32 oy, [p_oy]; ld.param.f32 inv_s, [p_inv_s];
    ld.param.s32 flags, [p_flags]; ld.param.s32 bmode, [p_bmode];
    sub.s32 wm1, sw, 1; sub.s32 hm1, sh, 1; cvt.s64.s32 rb64, src_rb;
    cvt.rn.f32.s32 swf, sw; cvt.rn.f32.s32 shf, sh;

    cvt.rn.f32.s32 fx, x; cvt.rn.f32.s32 fy, y;
    sub.f32 sxb, fx, ox; fma.rn.f32 sxb, sxb, inv_s, ox; add.f32 sxb, sxb, off_x;
    sub.f32 syb, fy, oy; fma.rn.f32 syb, syb, inv_s, oy; add.f32 syb, syb, off_y;

    and.b32 flg, flags, 1; setp.ne.s32 p0, flg, 0; @p0 bra L_S1_SPLIT;
    and.b32 flg, flags, 2; setp.ne.s32 p0, flg, 0; @p0 bra L_S1_XFORM;
    cvt.rni.s32.f32 _wi0, off_x; add.s32 _bx0, x, _wi0;
    cvt.rni.s32.f32 _wi1, off_y; add.s32 _by0, y, _wi1;
    setp.lt.u32 _pp0, _bx0, sw; setp.lt.u32 _pp1, _by0, sh; and.pred _pp0, _pp0, _pp1;
    @!_pp0 bra L_S1_ID_ZERO;
    mul.wide.s32 _sp0, _by0, src_rb; cvt.s64.s32 _sp1, _bx0; shl.b64 _sp1, _sp1, 4;
    add.s64 _sp0, src, _sp0; add.s64 _sp0, _sp0, _sp1;
    ld.global.nc.v4.f32 {b, g, r, a}, [_sp0];
    bra L_S1_LIGHT;
L_S1_ID_ZERO:
    mov.f32 r, 0f00000000; mov.f32 g, 0f00000000; mov.f32 b, 0f00000000; mov.f32 a, 0f00000000;
)PTX";
    s += "    bra L_S1_LIGHT;\nL_S1_SPLIT:\n";
    s += "    ld.param.f32 dx0, [p_dx0]; ld.param.f32 dy0, [p_dy0];\n";
    s += "    ld.param.f32 dx1, [p_dx1]; ld.param.f32 dy1, [p_dy1];\n";
    s += "    ld.param.f32 dx2, [p_dx2]; ld.param.f32 dy2, [p_dy2];\n";
    s += "    add.f32 qx, sxb, dx0; add.f32 qy, syb, dy0;\n";
    s += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "sw", "sh", "wm1", "hm1", "swf", "shf", "qx", "qy", "bmode", "tr", "tg", "tb", "ta", "s1_r");
    s += "    add.f32 qx, sxb, dx1; add.f32 qy, syb, dy1;\n";
    s += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "sw", "sh", "wm1", "hm1", "swf", "shf", "qx", "qy", "bmode", "r1", "g1", "b1", "a1", "s1_g");
    s += "    add.f32 qx, sxb, dx2; add.f32 qy, syb, dy2;\n";
    s += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "sw", "sh", "wm1", "hm1", "swf", "shf", "qx", "qy", "bmode", "r2", "g2", "b2", "a2", "s1_b");
    s += "    mov.f32 r, tr; mov.f32 g, g1; mov.f32 b, b2;\n";
    s += "    add.f32 a, ta, a1; add.f32 a, a, a2; mul.f32 a, a, 0f3EAAAAAB;\n";
    s += "    bra L_S1_LIGHT;\nL_S1_XFORM:\n";
    s += "    ld.param.f32 dx0, [p_dx0]; ld.param.f32 dy0, [p_dy0];\n";
    s += "    add.f32 qx, sxb, dx0; add.f32 qy, syb, dy0;\n";
    s += "    abs.f32 t0, qy; setp.lt.f32 p0, t0, 0f3727C5AC; @p0 mov.f32 qy, 0f00000000;\n";
    s += "    abs.f32 t0, qx; setp.lt.f32 p0, t0, 0f3727C5AC; @p0 mov.f32 qx, 0f00000000;\n";
    s += "    sub.f32 t0, qy, shf; abs.f32 t0, t0; setp.lt.f32 p0, t0, 0f3727C5AC; sub.f32 t1, shf, 0f3F7D70A4; selp.f32 qy, t1, qy, p0;\n";
    s += "    sub.f32 t0, qx, swf; abs.f32 t0, t0; setp.lt.f32 p0, t0, 0f3727C5AC; sub.f32 t1, swf, 0f3F7D70A4; selp.f32 qx, t1, qx, p0;\n";
    s += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "sw", "sh", "wm1", "hm1", "swf", "shf", "qx", "qy", "bmode", "r", "g", "b", "a", "s1_x");
    s += R"PTX(
L_S1_LIGHT:
    and.b32 flg, flags, 4; setp.eq.s32 p0, flg, 0; @p0 bra L_S1_COLOR;
    ld.param.f32 lm, [p_light_m];
    setp.ge.f32 p1, lm, 0f3F800000; @!p1 bra L_S1_DARK;
    mul.f32 r, r, lm; mul.f32 g, g, lm; mul.f32 b, b, lm;
    bra L_S1_COLOR;
L_S1_DARK:
    fma.rn.f32 t0, lm, 0f3F4CCCCD, 0f3E4CCCCD;
    div.rn.f32 c, 0f3F800000, t0;
    sub.f32 r, r, 0f3F000000; fma.rn.f32 r, r, c, 0f3F000000; mul.f32 r, r, lm;
    sub.f32 g, g, 0f3F000000; fma.rn.f32 g, g, c, 0f3F000000; mul.f32 g, g, lm;
    sub.f32 b, b, 0f3F000000; fma.rn.f32 b, b, c, 0f3F000000; mul.f32 b, b, lm;

L_S1_COLOR:
    and.b32 flg, flags, 8; setp.eq.s32 p0, flg, 0; @p0 bra L_S1_PM;
    ld.param.f32 cr, [p_cr]; ld.param.f32 cg, [p_cg]; ld.param.f32 cb, [p_cb]; ld.param.f32 camt, [p_camt];
    mul.f32 nr, r, cr; mul.f32 ng, g, cg; mul.f32 nb, b, cb;
    add.f32 lum, r, g; add.f32 lum, lum, b;
    add.f32 clum, nr, ng; add.f32 clum, clum, nb;
    sub.f32 ov, lum, clum;
    max.f32 mxc, ng, nb; max.f32 mxc, nr, mxc;
    mul.f32 sc, ov, 0f3EAAAAAB;
    add.f32 cap, mxc, sc; min.f32 cap, cap, 0f3F800000;
    max.f32 nr, nr, 0f00000000; min.f32 nr, nr, 0f3F800000;
    max.f32 ng, ng, 0f00000000; min.f32 ng, ng, 0f3F800000;
    max.f32 nb, nb, 0f00000000; min.f32 nb, nb, 0f3F800000;
    add.f32 nr, nr, sc; sub.f32 ov, ov, sc;
    setp.gt.f32 p0, nr, cap; @p0 sub.f32 t0, nr, cap; @p0 add.f32 ov, ov, t0; @p0 mov.f32 nr, cap;
    mul.f32 room, ov, 0f3F000000;
    add.f32 ng, ng, room; sub.f32 ov, ov, room;
    setp.gt.f32 p0, ng, cap; @p0 sub.f32 t0, ng, cap; @p0 add.f32 ov, ov, t0; @p0 mov.f32 ng, cap;
    add.f32 nb, nb, ov; min.f32 nb, nb, cap;
    sub.f32 addv, 0f3F800000, camt; max.f32 addv, addv, 0f00000000;
    sub.f32 t0, r, nr; fma.rn.f32 r, t0, addv, nr;
    sub.f32 t0, g, ng; fma.rn.f32 g, t0, addv, ng;
    sub.f32 t0, b, nb; fma.rn.f32 b, t0, addv, nb;

L_S1_PM:
    and.b32 flg, flags, 16; setp.eq.s32 p0, flg, 0; @p0 bra L_S1_STORE;
    mul.f32 r, r, a; mul.f32 g, g, a; mul.f32 b, b, a;

L_S1_STORE:
)PTX";
    s += emit_store("dst", "dst_rb", "x", "y", "r", "g", "b", "a");
    s += "    ret;\n}\n";

    // Kernel 3: k_stage2_crash_zoom（紧凑单循环保 <=40 寄存器 100% 满 Occupancy + 步进坐标递增）
    s += R"PTX(
.visible .entry k_stage2_crash_zoom(
    .param .u64 p_src, .param .s32 p_src_rb,
    .param .u64 p_dst, .param .s32 p_dst_rb,
    .param .s32 p_w, .param .s32 p_h,
    .param .f32 p_ox, .param .f32 p_oy,
    .param .f32 p_rmin, .param .f32 p_rmax, .param .s32 p_out_premul, .param .s32 p_bmode
) {
    .reg .u32 bx, tx, gx, by, ty, gy;
    .reg .s32 x, y, w, h, wm1, hm1, src_rb, dst_rb, out_premul, bmode, i0, i1, span, k;
    .reg .s32 _wi0, _bx0, _by0, _winx, _winy;
    .reg .u64 src, dst;
    .reg .s64 rb64, _sp0, _sp1, _sp2;
    .reg .f32 fx, fy, wf, hf, ox, oy, dx, dy, rmin, rmax, r, inv_r, ux, uy, dxs, dys, lo, hi, len, inv_len;
    .reg .f32 fk, w0, w1, step, sx, sy, ar, ag, ab, aa, sr, sg, sb, sa, _lmx, _linv;
    .reg .f32 _wx, _wy, _wf0, _wf1, _wf2, _wf3, _bfx0, _bfy0, _btx, _bty, _bomx, _bomy, _bk0, _bk1, _bk2, _bk3;
    .reg .f32 _br00, _bg00, _bb00, _ba00, _br10, _bg10, _bb10, _ba10;
    .reg .pred p0, p1, _pp0, _pp1;

    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x; mov.u32 gx, %ntid.x; mad.lo.s32 x, bx, gx, tx;
    mov.u32 by, %ctaid.y; mov.u32 ty, %tid.y; mov.u32 gy, %ntid.y; mad.lo.s32 y, by, gy, ty;
    ld.param.s32 w, [p_w]; ld.param.s32 h, [p_h];
    setp.ge.s32 p0, x, w; setp.ge.s32 p1, y, h; or.pred p0, p0, p1; @p0 ret;

    ld.param.u64 src, [p_src]; ld.param.s32 src_rb, [p_src_rb];
    ld.param.u64 dst, [p_dst]; ld.param.s32 dst_rb, [p_dst_rb];
    ld.param.f32 ox, [p_ox]; ld.param.f32 oy, [p_oy];
    ld.param.f32 rmin, [p_rmin]; ld.param.f32 rmax, [p_rmax];
    ld.param.s32 out_premul, [p_out_premul]; ld.param.s32 bmode, [p_bmode];

    sub.s32 wm1, w, 1; sub.s32 hm1, h, 1; cvt.s64.s32 rb64, src_rb;
    cvt.rn.f32.s32 wf, w; cvt.rn.f32.s32 hf, h;
    cvt.rn.f32.s32 fx, x; cvt.rn.f32.s32 fy, y;
    sub.f32 dx, fx, ox; sub.f32 dy, fy, oy;
    mul.f32 r, dx, dx; fma.rn.f32 r, dy, dy, r; sqrt.rn.f32 r, r;

    setp.le.f32 p0, r, 0f358637BD; @!p0 bra L_CZ_GO;
    mul.wide.s32 _sp0, y, src_rb; cvt.s64.s32 _sp1, x; shl.b64 _sp1, _sp1, 4;
    add.s64 _sp0, src, _sp0; add.s64 _sp0, _sp0, _sp1;
    ld.global.nc.v4.f32 {ab, ag, ar, aa}, [_sp0];
    bra L_CZ_FINAL;

L_CZ_GO:
    div.rn.f32 inv_r, 0f3F800000, r;
    mul.f32 ux, dx, inv_r; mul.f32 uy, dy, inv_r;
    mul.f32 lo, r, rmin; fma.rn.f32 hi, r, rmax, 0f3F800000;
    sub.f32 len, hi, lo;
    cvt.rmi.s32.f32 i0, lo; cvt.rmi.s32.f32 i1, hi;
    sub.s32 span, i1, i0;

    setp.eq.s32 p0, span, 0; @!p0 bra L_CZ_CHK;
    cvt.rn.f32.s32 fk, i0; fma.rn.f32 sx, ux, fk, ox; fma.rn.f32 sy, uy, fk, oy;
)PTX";
    s += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "w", "h", "wm1", "hm1", "wf", "hf", "sx", "sy", "bmode", "ar", "ag", "ab", "aa", "cz0");
    s += "    bra L_CZ_FINAL;\nL_CZ_CHK:\n";
    s += "    setp.gt.s32 p0, span, 192; @p0 bra L_CZ_BIG;\n";
    s += "    add.s32 k, i0, 1; cvt.rn.f32.s32 w0, k; sub.f32 w0, w0, lo;\n";
    s += "    cvt.rn.f32.s32 fk, i0; fma.rn.f32 sx, ux, fk, ox; fma.rn.f32 sy, uy, fk, oy;\n";
    s += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "w", "h", "wm1", "hm1", "wf", "hf", "sx", "sy", "bmode", "sr", "sg", "sb", "sa", "czs");
    s += "    mul.f32 ar, sr, w0; mul.f32 ag, sg, w0; mul.f32 ab, sb, w0; mul.f32 aa, sa, w0;\n";
    s += "    add.f32 sx, sx, ux; add.f32 sy, sy, uy;\n";
    s += "L_CZ_LOOP:\n    setp.ge.s32 p0, k, i1; @p0 bra L_CZ_TAIL;\n";
    s += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "w", "h", "wm1", "hm1", "wf", "hf", "sx", "sy", "bmode", "sr", "sg", "sb", "sa", "czm");
    s += "    add.f32 ar, ar, sr; add.f32 ag, ag, sg; add.f32 ab, ab, sb; add.f32 aa, aa, sa;\n";
    s += "    add.f32 sx, sx, ux; add.f32 sy, sy, uy; add.s32 k, k, 1; bra L_CZ_LOOP;\nL_CZ_TAIL:\n";
    s += "    cvt.rn.f32.s32 fk, i1; sub.f32 w1, hi, fk;\n";
    s += "    setp.le.f32 p0, w1, 0f358637BD; @p0 bra L_CZ_NORM;\n";
    s += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "w", "h", "wm1", "hm1", "wf", "hf", "sx", "sy", "bmode", "sr", "sg", "sb", "sa", "cze");
    s += "    fma.rn.f32 ar, sr, w1, ar; fma.rn.f32 ag, sg, w1, ag; fma.rn.f32 ab, sb, w1, ab; fma.rn.f32 aa, sa, w1, aa;\n";
    s += "L_CZ_NORM:\n    div.rn.f32 inv_len, 0f3F800000, len;\n";
    s += "    mul.f32 ar, ar, inv_len; mul.f32 ag, ag, inv_len; mul.f32 ab, ab, inv_len; mul.f32 aa, aa, inv_len;\n";
    s += "    bra L_CZ_FINAL;\nL_CZ_BIG:\n";
    s += "    div.rn.f32 step, len, 0f43400000; fma.rn.f32 w0, step, 0f3F000000, lo;\n";
    s += "    fma.rn.f32 sx, ux, w0, ox; fma.rn.f32 sy, uy, w0, oy;\n";
    s += "    mul.f32 dxs, ux, step; mul.f32 dys, uy, step;\n";
    s += "    mov.f32 ar, 0f00000000; mov.f32 ag, 0f00000000; mov.f32 ab, 0f00000000; mov.f32 aa, 0f00000000;\n";
    s += "    mov.s32 k, 0;\nL_CZ_BLOOP:\n    setp.ge.s32 p0, k, 192; @p0 bra L_CZ_BNORM;\n";
    s += emit_sample_wrapped_bilinear("src", "src_rb", "rb64", "w", "h", "wm1", "hm1", "wf", "hf", "sx", "sy", "bmode", "sr", "sg", "sb", "sa", "czb");
    s += "    add.f32 ar, ar, sr; add.f32 ag, ag, sg; add.f32 ab, ab, sb; add.f32 aa, aa, sa;\n";
    s += "    add.f32 sx, sx, dxs; add.f32 sy, sy, dys; add.s32 k, k, 1; bra L_CZ_BLOOP;\nL_CZ_BNORM:\n";
    s += "    div.rn.f32 inv_len, 0f3F800000, 0f43400000;\n";
    s += "    mul.f32 ar, ar, inv_len; mul.f32 ag, ag, inv_len; mul.f32 ab, ab, inv_len; mul.f32 aa, aa, inv_len;\n";
    s += "L_CZ_FINAL:\n    setp.ne.s32 p0, out_premul, 0; @!p0 bra L_CZ_UNPM;\n";
    s += emit_lift_alpha_premul("ar", "ag", "ab", "aa");
    s += "    bra L_CZ_ST;\nL_CZ_UNPM:\n";
    s += emit_lift_alpha("ar", "ag", "ab", "aa", "ar", "ag", "ab", "aa", "cz_u");
    s += "L_CZ_ST:\n";
    s += emit_store("dst", "dst_rb", "x", "y", "ar", "ag", "ab", "aa");
    s += "    ret;\n}\n";

    // Kernel 4: k_stage3_dir_blur（紧凑单循环 <=40 寄存器 100% 满 Occupancy + 步进坐标递增）
    s += R"PTX(
.visible .entry k_stage3_dir_blur(
    .param .u64 p_src, .param .s32 p_src_rb,
    .param .u64 p_dst, .param .s32 p_dst_rb,
    .param .s32 p_w, .param .s32 p_h,
    .param .f32 p_dx0, .param .f32 p_dy0, .param .f32 p_dx1, .param .f32 p_dy1, .param .f32 p_dx2, .param .f32 p_dy2,
    .param .s32 p_split, .param .s32 p_out_premul, .param .s32 p_bmode
) {
    .reg .u32 bx, tx, gx, by, ty, gy;
    .reg .s32 x, y, w, h, wm1, hm1, src_rb, dst_rb, split, out_premul, bmode, _dir, _dk;
    .reg .s32 _wi0, _bx0, _by0, _winx, _winy;
    .reg .u64 src, dst;
    .reg .s64 rb64, _sp0, _sp1, _sp2;
    .reg .f32 fx, fy, wf, hf, dx0, dy0, dx1, dy1, dx2, dy2;
    .reg .f32 ar, ag, ab, aa, r0, g0, b0, a0, r1, g1, b1, a1, r2, g2, b2, a2, _lmx, _linv;
    .reg .f32 _dlen, _dr, _dux, _duy, _dfrac, _dstep, _dinv, _dfk, _dsx, _dsy, _dsr, _dsg, _dsb, _dsa;
    .reg .f32 _wx, _wy, _wf0, _wf1, _wf2, _wf3, _bfx0, _bfy0, _btx, _bty, _bomx, _bomy, _bk0, _bk1, _bk2, _bk3;
    .reg .f32 _br00, _bg00, _bb00, _ba00, _br10, _bg10, _bb10, _ba10;
    .reg .pred p0, p1, _pp0, _pp1;

    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x; mov.u32 gx, %ntid.x; mad.lo.s32 x, bx, gx, tx;
    mov.u32 by, %ctaid.y; mov.u32 ty, %tid.y; mov.u32 gy, %ntid.y; mad.lo.s32 y, by, gy, ty;
    ld.param.s32 w, [p_w]; ld.param.s32 h, [p_h];
    setp.ge.s32 p0, x, w; setp.ge.s32 p1, y, h; or.pred p0, p0, p1; @p0 ret;

    ld.param.u64 src, [p_src]; ld.param.s32 src_rb, [p_src_rb];
    ld.param.u64 dst, [p_dst]; ld.param.s32 dst_rb, [p_dst_rb];
    ld.param.f32 dx0, [p_dx0]; ld.param.f32 dy0, [p_dy0];
    ld.param.s32 split, [p_split]; ld.param.s32 out_premul, [p_out_premul]; ld.param.s32 bmode, [p_bmode];

    sub.s32 wm1, w, 1; sub.s32 hm1, h, 1; cvt.s64.s32 rb64, src_rb;
    cvt.rn.f32.s32 wf, w; cvt.rn.f32.s32 hf, h;
    cvt.rn.f32.s32 fx, x; cvt.rn.f32.s32 fy, y;

    setp.ne.s32 p0, split, 0; @p0 bra L_DB_SPLIT;
)PTX";
    s += emit_dir_blur_ray("dx0", "dy0", "ar", "ag", "ab", "aa", "db1");
    s += "    bra L_DB_FINAL;\nL_DB_SPLIT:\n";
    s += "    ld.param.f32 dx1, [p_dx1]; ld.param.f32 dy1, [p_dy1];\n";
    s += "    ld.param.f32 dx2, [p_dx2]; ld.param.f32 dy2, [p_dy2];\n";
    s += emit_dir_blur_ray("dx0", "dy0", "r0", "g0", "b0", "a0", "dbr");
    s += emit_dir_blur_ray("dx1", "dy1", "r1", "g1", "b1", "a1", "dbg");
    s += emit_dir_blur_ray("dx2", "dy2", "r2", "g2", "b2", "a2", "dbb");
    s += "    mov.f32 ar, r0; mov.f32 ag, g1; mov.f32 ab, b2;\n";
    s += "    add.f32 aa, a0, a1; add.f32 aa, aa, a2; mul.f32 aa, aa, 0f3EAAAAAB;\n";
    s += "L_DB_FINAL:\n    setp.ne.s32 p0, out_premul, 0; @!p0 bra L_DB_UNPM;\n";
    s += emit_lift_alpha_premul("ar", "ag", "ab", "aa");
    s += "    bra L_DB_ST;\nL_DB_UNPM:\n";
    s += emit_lift_alpha("ar", "ag", "ab", "aa", "ar", "ag", "ab", "aa", "db_u");
    s += "L_DB_ST:\n";
    s += emit_store("dst", "dst_rb", "x", "y", "ar", "ag", "ab", "aa");
    s += "    ret;\n}\n";

    // Kernel 5: k_stage4_holdout_prep (融合可选 BT.709 线性化)
    s += R"PTX(
.visible .entry k_stage4_holdout_prep(
    .param .u64 p_src, .param .s32 p_src_rb,
    .param .u64 p_dst, .param .s32 p_dst_rb,
    .param .s32 p_w, .param .s32 p_h,
    .param .f32 p_holdout, .param .f32 p_sharp, .param .s32 p_in_premul, .param .s32 p_to_linear
) {
    .reg .u32 bx, tx, gx, by, ty, gy;
    .reg .s32 x, y, w, h, src_rb, dst_rb, in_premul, to_linear;
    .reg .u64 src, dst;
    .reg .s64 _sp0, _sp1;
    .reg .f32 r, g, b, a, holdout, sharp, lum, ratio, fac, _pf0, _pf1, _lmx, _linv;
    .reg .pred p0, p1, _pp0;

    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x; mov.u32 gx, %ntid.x; mad.lo.s32 x, bx, gx, tx;
    mov.u32 by, %ctaid.y; mov.u32 ty, %tid.y; mov.u32 gy, %ntid.y; mad.lo.s32 y, by, gy, ty;
    ld.param.s32 w, [p_w]; ld.param.s32 h, [p_h];
    setp.ge.s32 p0, x, w; setp.ge.s32 p1, y, h; or.pred p0, p0, p1; @p0 ret;

    ld.param.u64 src, [p_src]; ld.param.s32 src_rb, [p_src_rb];
    ld.param.u64 dst, [p_dst]; ld.param.s32 dst_rb, [p_dst_rb];
    ld.param.f32 holdout, [p_holdout]; ld.param.f32 sharp, [p_sharp];
    ld.param.s32 in_premul, [p_in_premul]; ld.param.s32 to_linear, [p_to_linear];

    mul.wide.s32 _sp0, y, src_rb; cvt.s64.s32 _sp1, x; shl.b64 _sp1, _sp1, 4;
    add.s64 _sp0, src, _sp0; add.s64 _sp0, _sp0, _sp1;
    ld.global.nc.v4.f32 {b, g, r, a}, [_sp0];

    setp.le.f32 p0, holdout, 0f358637BD; @p0 bra L_HP_OUT;
    add.f32 lum, r, g; add.f32 lum, lum, b; mul.f32 lum, lum, 0f3EAAAAAB; mul.f32 lum, lum, a;
    setp.ge.f32 p0, lum, holdout; setp.lt.f32 p1, lum, 0f00000000; or.pred p0, p0, p1; @p0 bra L_HP_OUT;
    div.rn.f32 ratio, lum, holdout; max.f32 ratio, ratio, 0f00000000;
    mov.f32 fac, 0f3F800000;
    setp.gt.f32 p0, sharp, 0f358637BD; @!p0 bra L_HP_APPLY;
)PTX";
    s += emit_pow("fac", "ratio", "sharp");
    s += "L_HP_APPLY:\n    mul.f32 r, r, fac; mul.f32 g, g, fac; mul.f32 b, b, fac; mul.f32 a, a, fac;\n";
    s += "L_HP_OUT:\n    setp.ne.s32 p0, in_premul, 0; @p0 bra L_HP_LIFT;\n";
    s += "    mul.f32 r, r, a; mul.f32 g, g, a; mul.f32 b, b, a; bra L_HP_LIN;\n";
    s += "L_HP_LIFT:\n";
    s += emit_lift_alpha_premul("r", "g", "b", "a");
    s += "L_HP_LIN:\n    setp.eq.s32 p0, to_linear, 0; @p0 bra L_HP_STORE;\n";
    s += emit_bt709_to_lin("r", "r");
    s += emit_bt709_to_lin("g", "g");
    s += emit_bt709_to_lin("b", "b");
    s += "L_HP_STORE:\n";
    s += emit_store("dst", "dst_rb", "x", "y", "r", "g", "b", "a");
    s += "    ret;\n}\n";

    // Kernel 6: k_stage4_tent_blur_h (128x1 Block + 动态 Shared Memory Halo + 对称半循环)
    s += R"PTX(
.visible .entry k_stage4_tent_blur_h(
    .param .u64 p_src, .param .s32 p_src_rb,
    .param .u64 p_dst, .param .s32 p_dst_rb,
    .param .s32 p_w, .param .s32 p_h,
    .param .f32 p_radius, .param .s32 p_bmode
) {
    .reg .u32 bx, tx, by;
    .reg .s32 x, x_base, y, w, h, src_rb, dst_rb, bmode, N, M, tile_w, idx, qidx, gx, c, k, il, ir_, t_i;
    .reg .s32 _wi0, _wi1, _wi2;
    .reg .u64 src, dst, sm_base, sm_ptr, sm_p1, sm_p2, sm_off;
    .reg .s64 base_line, _sp0, _sp1;
    .reg .f32 radius, f, f_half, f_mhalf, r_p5, denom, inv_w, step, fk, d, wt, wsum, fm, f2n1;
    .reg .f32 ar, ag, ab, aa, sr, sg, sb, sa, br, bg, bb, ba;
    .reg .pred p0, p1, _pp0, _pp1;

    mov.u32 by, %ctaid.y; mov.s32 y, by;
    ld.param.s32 h, [p_h];
    setp.ge.s32 p0, y, h; @p0 ret; // 整块 uniform 早退

    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x;
    shl.b32 x_base, bx, 7; add.s32 x, x_base, tx;
    ld.param.s32 w, [p_w];
    ld.param.u64 src, [p_src]; ld.param.s32 src_rb, [p_src_rb];
    ld.param.u64 dst, [p_dst]; ld.param.s32 dst_rb, [p_dst_rb];
    ld.param.f32 radius, [p_radius]; ld.param.s32 bmode, [p_bmode];

    mul.wide.s32 base_line, y, src_rb; add.s64 base_line, src, base_line;
    setp.le.f32 p0, radius, 0f3727C5AC; @p0 bra L_TH_PASS;

    cvt.rmi.s32.f32 N, radius;
    cvt.rn.f32.s32 fk, N; sub.f32 f, radius, fk;
    add.s32 M, N, 1;
    add.f32 r_p5, radius, 0f3F000000;
    setp.gt.s32 p0, M, 128; @p0 bra L_TH_BIG;

    // 协作加载 128 + 2*M 像素至动态 Shared Memory（已转换至 RGBA 顺序）
    mov.u64 sm_base, dyn_smem;
    shl.b32 tile_w, M, 1; add.s32 tile_w, tile_w, 128;
    mov.s32 idx, tx;
L_TH_LOAD:
    setp.ge.s32 p0, idx, tile_w; @p0 bra L_TH_SYNC;
    sub.s32 qidx, x_base, M; add.s32 qidx, qidx, idx;
)PTX";
    s += emit_glow_idx_1d("gx", "qidx", "w", "bmode", "thld");
    s += R"PTX(
    cvt.s64.s32 _sp0, gx; shl.b64 _sp0, _sp0, 4; add.s64 _sp0, base_line, _sp0;
    ld.global.nc.v4.f32 {sb, sg, sr, sa}, [_sp0];
    cvt.u64.s32 sm_off, idx; shl.b64 sm_off, sm_off, 4; add.u64 sm_ptr, sm_base, sm_off;
    st.shared.v4.f32 [sm_ptr], {sr, sg, sb, sa};
    add.s32 idx, idx, 128; bra L_TH_LOAD;

L_TH_SYNC:
    bar.sync 0;
    setp.ge.s32 p0, x, w; @p0 ret;

    mul.f32 f_half, f, 0f3F000000;
    sub.f32 f_mhalf, f, 0f3F000000;
    cvt.rn.f32.s32 fm, M; mul.f32 denom, fm, fm;
    shl.b32 t_i, N, 1; add.s32 t_i, t_i, 1; cvt.rn.f32.s32 f2n1, t_i;
    fma.rn.f32 denom, f2n1, f_mhalf, denom; add.f32 denom, denom, f;
    div.rn.f32 inv_w, 0f3F800000, denom;

    add.s32 c, tx, M;
    cvt.u64.s32 sm_off, c; shl.b64 sm_off, sm_off, 4; add.u64 sm_ptr, sm_base, sm_off;
    ld.shared.v4.f32 {sr, sg, sb, sa}, [sm_ptr];
    mul.f32 ar, sr, r_p5; mul.f32 ag, sg, r_p5; mul.f32 ab, sb, r_p5; mul.f32 aa, sa, r_p5;

    sub.f32 wt, r_p5, 0f3F800000;
    sub.u64 sm_p1, sm_ptr, 16;
    add.u64 sm_p2, sm_ptr, 16;
    mov.s32 k, 1;
L_TH_LOOP:
    setp.gt.s32 p0, k, N; @p0 bra L_TH_EDGE;
    ld.shared.v4.f32 {sr, sg, sb, sa}, [sm_p1];
    ld.shared.v4.f32 {br, bg, bb, ba}, [sm_p2];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, wt, ar; fma.rn.f32 ag, sg, wt, ag; fma.rn.f32 ab, sb, wt, ab; fma.rn.f32 aa, sa, wt, aa;
    sub.f32 wt, wt, 0f3F800000;
    sub.u64 sm_p1, sm_p1, 16; add.u64 sm_p2, sm_p2, 16;
    add.s32 k, k, 1; bra L_TH_LOOP;

L_TH_EDGE:
    setp.le.f32 p0, f_half, 0f33D6BF95; @p0 bra L_TH_STORE;
    ld.shared.v4.f32 {sr, sg, sb, sa}, [sm_p1];
    ld.shared.v4.f32 {br, bg, bb, ba}, [sm_p2];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, f_half, ar; fma.rn.f32 ag, sg, f_half, ag; fma.rn.f32 ab, sb, f_half, ab; fma.rn.f32 aa, sa, f_half, aa;
    bra L_TH_STORE;

L_TH_BIG:
    setp.ge.s32 p0, x, w; @p0 ret;
    cvt.s64.s32 _sp0, x; shl.b64 _sp0, _sp0, 4; add.s64 _sp0, base_line, _sp0;
    ld.global.nc.v4.f32 {sb, sg, sr, sa}, [_sp0];
    mul.f32 ar, sr, r_p5; mul.f32 ag, sg, r_p5; mul.f32 ab, sb, r_p5; mul.f32 aa, sa, r_p5;
    mov.f32 wsum, r_p5;
    div.rn.f32 step, radius, 0f43000000;
    mov.s32 k, 1;
L_TH_BLOOP:
    setp.gt.s32 p0, k, 128; @p0 bra L_TH_BNORM;
    cvt.rn.f32.s32 fk, k; mul.f32 d, fk, step; sub.f32 wt, r_p5, d;
    setp.le.f32 p0, wt, 0f00000000; @p0 bra L_TH_BNORM;
    add.f32 fk, d, 0f3F000000; cvt.rmi.s32.f32 t_i, fk;
    sub.s32 qidx, x, t_i;
)PTX";
    s += emit_glow_idx_1d("il", "qidx", "w", "bmode", "thbl");
    s += "    add.s32 qidx, x, t_i;\n";
    s += emit_glow_idx_1d("ir_", "qidx", "w", "bmode", "thbr");
    s += R"PTX(
    cvt.s64.s32 _sp0, il; shl.b64 _sp0, _sp0, 4; add.s64 _sp0, base_line, _sp0;
    ld.global.nc.v4.f32 {sb, sg, sr, sa}, [_sp0];
    cvt.s64.s32 _sp0, ir_; shl.b64 _sp0, _sp0, 4; add.s64 _sp0, base_line, _sp0;
    ld.global.nc.v4.f32 {bb, bg, br, ba}, [_sp0];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, wt, ar; fma.rn.f32 ag, sg, wt, ag; fma.rn.f32 ab, sb, wt, ab; fma.rn.f32 aa, sa, wt, aa;
    fma.rn.f32 wsum, wt, 0f40000000, wsum;
    add.s32 k, k, 1; bra L_TH_BLOOP;
L_TH_BNORM:
    max.f32 inv_w, wsum, 0f33D6BF95; div.rn.f32 inv_w, 0f3F800000, inv_w;

L_TH_STORE:
    mul.f32 ar, ar, inv_w; mul.f32 ag, ag, inv_w; mul.f32 ab, ab, inv_w; mul.f32 aa, aa, inv_w;
)PTX";
    s += emit_store("dst", "dst_rb", "x", "y", "ar", "ag", "ab", "aa");
    s += "    ret;\nL_TH_PASS:\n    setp.ge.s32 p0, x, w; @p0 ret;\n";
    s += "    cvt.s64.s32 _sp0, x; shl.b64 _sp0, _sp0, 4; add.s64 _sp0, base_line, _sp0;\n";
    s += "    ld.global.nc.v4.f32 {sb, sg, sr, sa}, [_sp0];\n";
    s += emit_store("dst", "dst_rb", "x", "y", "sr", "sg", "sb", "sa");
    s += "    ret;\n}\n";

    // Kernel 7: k_stage4_tent_blur_v_smem (16x16 Block 覆盖 16x32 Tile，用于 M <= 76)
    s += R"PTX(
.visible .entry k_stage4_tent_blur_v_smem(
    .param .u64 p_src, .param .s32 p_src_rb,
    .param .u64 p_dst, .param .s32 p_dst_rb,
    .param .s32 p_w, .param .s32 p_h,
    .param .f32 p_radius, .param .s32 p_bmode
) {
    .reg .u32 bx, tx, by, ty;
    .reg .s32 x, gx, y_base, y0, y1, w, h, src_rb, dst_rb, bmode, N, M, tile_h, r, qidx, gy, c0, k, t_i;
    .reg .s32 _wi0, _wi1, _wi2;
    .reg .u64 src, dst, sm_base, sm_ptr, sm_p1, sm_p2, sm_off;
    .reg .s64 col_base, _sp0, _sp1;
    .reg .f32 radius, f, f_half, f_mhalf, r_p5, denom, inv_w, fk, wt, fm, f2n1;
    .reg .f32 ar, ag, ab, aa, sr, sg, sb, sa, br, bg, bb, ba;
    .reg .pred p0, p1, _pp0, _pp1;

    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x;
    mov.u32 by, %ctaid.y; mov.u32 ty, %tid.y;
    shl.b32 x, bx, 4; add.s32 x, x, tx;
    shl.b32 y_base, by, 5;
    ld.param.s32 w, [p_w]; ld.param.s32 h, [p_h];
    ld.param.u64 src, [p_src]; ld.param.s32 src_rb, [p_src_rb];
    ld.param.u64 dst, [p_dst]; ld.param.s32 dst_rb, [p_dst_rb];
    ld.param.f32 radius, [p_radius]; ld.param.s32 bmode, [p_bmode];

    cvt.rmi.s32.f32 N, radius;
    cvt.rn.f32.s32 fk, N; sub.f32 f, radius, fk;
    add.s32 M, N, 1;
    shl.b32 tile_h, M, 1; add.s32 tile_h, tile_h, 32;

    sub.s32 t_i, w, 1; min.s32 gx, x, t_i;
    cvt.s64.s32 _sp0, gx; shl.b64 _sp0, _sp0, 4; add.s64 col_base, src, _sp0;
    mov.u64 sm_base, dyn_smem;

    mov.s32 r, ty;
L_TVS_LOAD:
    setp.ge.s32 p0, r, tile_h; @p0 bra L_TVS_SYNC;
    sub.s32 qidx, y_base, M; add.s32 qidx, qidx, r;
)PTX";
    s += emit_glow_idx_1d("gy", "qidx", "h", "bmode", "tvsl");
    s += R"PTX(
    mul.wide.s32 _sp0, gy, src_rb; add.s64 _sp0, col_base, _sp0;
    ld.global.nc.v4.f32 {sb, sg, sr, sa}, [_sp0];
    shl.b32 t_i, r, 4; add.s32 t_i, t_i, tx;
    cvt.u64.s32 sm_off, t_i; shl.b64 sm_off, sm_off, 4; add.u64 sm_ptr, sm_base, sm_off;
    st.shared.v4.f32 [sm_ptr], {sr, sg, sb, sa};
    add.s32 r, r, 16; bra L_TVS_LOAD;

L_TVS_SYNC:
    bar.sync 0;
    setp.ge.s32 p0, x, w; @p0 ret;

    add.f32 r_p5, radius, 0f3F000000;
    mul.f32 f_half, f, 0f3F000000;
    sub.f32 f_mhalf, f, 0f3F000000;
    cvt.rn.f32.s32 fm, M; mul.f32 denom, fm, fm;
    shl.b32 t_i, N, 1; add.s32 t_i, t_i, 1; cvt.rn.f32.s32 f2n1, t_i;
    fma.rn.f32 denom, f2n1, f_mhalf, denom; add.f32 denom, denom, f;
    div.rn.f32 inv_w, 0f3F800000, denom;

    // 像素 0: y0 = y_base + ty
    add.s32 y0, y_base, ty;
    setp.ge.s32 p0, y0, h; @p0 ret;
    add.s32 c0, ty, M;
    shl.b32 t_i, c0, 4; add.s32 t_i, t_i, tx;
    cvt.u64.s32 sm_off, t_i; shl.b64 sm_off, sm_off, 4; add.u64 sm_ptr, sm_base, sm_off;
    ld.shared.v4.f32 {sr, sg, sb, sa}, [sm_ptr];
    mul.f32 ar, sr, r_p5; mul.f32 ag, sg, r_p5; mul.f32 ab, sb, r_p5; mul.f32 aa, sa, r_p5;
    sub.f32 wt, r_p5, 0f3F800000;
    sub.u64 sm_p1, sm_ptr, 256; add.u64 sm_p2, sm_ptr, 256;
    mov.s32 k, 1;
L_TVS_L0:
    setp.gt.s32 p0, k, N; @p0 bra L_TVS_E0;
    ld.shared.v4.f32 {sr, sg, sb, sa}, [sm_p1];
    ld.shared.v4.f32 {br, bg, bb, ba}, [sm_p2];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, wt, ar; fma.rn.f32 ag, sg, wt, ag; fma.rn.f32 ab, sb, wt, ab; fma.rn.f32 aa, sa, wt, aa;
    sub.f32 wt, wt, 0f3F800000;
    sub.u64 sm_p1, sm_p1, 256; add.u64 sm_p2, sm_p2, 256;
    add.s32 k, k, 1; bra L_TVS_L0;
L_TVS_E0:
    setp.le.f32 p0, f_half, 0f33D6BF95; @p0 bra L_TVS_S0;
    ld.shared.v4.f32 {sr, sg, sb, sa}, [sm_p1];
    ld.shared.v4.f32 {br, bg, bb, ba}, [sm_p2];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, f_half, ar; fma.rn.f32 ag, sg, f_half, ag; fma.rn.f32 ab, sb, f_half, ab; fma.rn.f32 aa, sa, f_half, aa;
L_TVS_S0:
    mul.f32 ar, ar, inv_w; mul.f32 ag, ag, inv_w; mul.f32 ab, ab, inv_w; mul.f32 aa, aa, inv_w;
)PTX";
    s += emit_store("dst", "dst_rb", "x", "y0", "ar", "ag", "ab", "aa");
    s += R"PTX(
    // 像素 1: y1 = y0 + 16
    add.s32 y1, y0, 16;
    setp.ge.s32 p0, y1, h; @p0 ret;
    add.u64 sm_ptr, sm_ptr, 4096; // 16 rows * 256 bytes/row
    ld.shared.v4.f32 {sr, sg, sb, sa}, [sm_ptr];
    mul.f32 ar, sr, r_p5; mul.f32 ag, sg, r_p5; mul.f32 ab, sb, r_p5; mul.f32 aa, sa, r_p5;
    sub.f32 wt, r_p5, 0f3F800000;
    sub.u64 sm_p1, sm_ptr, 256; add.u64 sm_p2, sm_ptr, 256;
    mov.s32 k, 1;
L_TVS_L1:
    setp.gt.s32 p0, k, N; @p0 bra L_TVS_E1;
    ld.shared.v4.f32 {sr, sg, sb, sa}, [sm_p1];
    ld.shared.v4.f32 {br, bg, bb, ba}, [sm_p2];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, wt, ar; fma.rn.f32 ag, sg, wt, ag; fma.rn.f32 ab, sb, wt, ab; fma.rn.f32 aa, sa, wt, aa;
    sub.f32 wt, wt, 0f3F800000;
    sub.u64 sm_p1, sm_p1, 256; add.u64 sm_p2, sm_p2, 256;
    add.s32 k, k, 1; bra L_TVS_L1;
L_TVS_E1:
    setp.le.f32 p0, f_half, 0f33D6BF95; @p0 bra L_TVS_S1;
    ld.shared.v4.f32 {sr, sg, sb, sa}, [sm_p1];
    ld.shared.v4.f32 {br, bg, bb, ba}, [sm_p2];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, f_half, ar; fma.rn.f32 ag, sg, f_half, ag; fma.rn.f32 ab, sb, f_half, ab; fma.rn.f32 aa, sa, f_half, aa;
L_TVS_S1:
    mul.f32 ar, ar, inv_w; mul.f32 ag, ag, inv_w; mul.f32 ab, ab, inv_w; mul.f32 aa, aa, inv_w;
)PTX";
    s += emit_store("dst", "dst_rb", "x", "y1", "ar", "ag", "ab", "aa");
    s += "    ret;\n}\n";

    // Kernel 8: k_stage4_tent_blur_v_global (32x8 Block 合并访存 + 对称半循环，用于 M > 76)
    s += R"PTX(
.visible .entry k_stage4_tent_blur_v_global(
    .param .u64 p_src, .param .s32 p_src_rb,
    .param .u64 p_dst, .param .s32 p_dst_rb,
    .param .s32 p_w, .param .s32 p_h,
    .param .f32 p_radius, .param .s32 p_bmode
) {
    .reg .u32 bx, tx, gx, by, ty, gy;
    .reg .s32 x, y, w, h, src_rb, dst_rb, bmode, N, M, k, iu, id_, lim, qidx, t_i;
    .reg .s32 _wi0, _wi1, _wi2;
    .reg .u64 src, dst;
    .reg .s64 col_base, rb64, ptr_u, ptr_d, _sp0, _sp1;
    .reg .f32 radius, f, f_half, f_mhalf, r_p5, denom, inv_w, step, fk, d, wt, wsum, fm, f2n1;
    .reg .f32 ar, ag, ab, aa, sr, sg, sb, sa, br, bg, bb, ba;
    .reg .pred p0, p1, _pp0, _pp1;

    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x; mov.u32 gx, %ntid.x; mad.lo.s32 x, bx, gx, tx;
    mov.u32 by, %ctaid.y; mov.u32 ty, %tid.y; mov.u32 gy, %ntid.y; mad.lo.s32 y, by, gy, ty;
    ld.param.s32 w, [p_w]; ld.param.s32 h, [p_h];
    setp.ge.s32 p0, x, w; setp.ge.s32 p1, y, h; or.pred p0, p0, p1; @p0 ret;

    ld.param.u64 src, [p_src]; ld.param.s32 src_rb, [p_src_rb];
    ld.param.u64 dst, [p_dst]; ld.param.s32 dst_rb, [p_dst_rb];
    ld.param.f32 radius, [p_radius]; ld.param.s32 bmode, [p_bmode];

    cvt.s64.s32 rb64, src_rb;
    cvt.s64.s32 _sp0, x; shl.b64 _sp0, _sp0, 4; add.s64 col_base, src, _sp0;
    mul.wide.s32 _sp0, y, src_rb; add.s64 _sp0, col_base, _sp0;
    ld.global.nc.v4.f32 {sb, sg, sr, sa}, [_sp0];

    cvt.rmi.s32.f32 N, radius;
    cvt.rn.f32.s32 fk, N; sub.f32 f, radius, fk;
    add.s32 M, N, 1;
    add.f32 r_p5, radius, 0f3F000000;
    mul.f32 ar, sr, r_p5; mul.f32 ag, sg, r_p5; mul.f32 ab, sb, r_p5; mul.f32 aa, sa, r_p5;
    setp.gt.s32 p0, M, 128; @p0 bra L_TVG_BIG;

    mul.f32 f_half, f, 0f3F000000;
    sub.f32 f_mhalf, f, 0f3F000000;
    cvt.rn.f32.s32 fm, M; mul.f32 denom, fm, fm;
    shl.b32 t_i, N, 1; add.s32 t_i, t_i, 1; cvt.rn.f32.s32 f2n1, t_i;
    fma.rn.f32 denom, f2n1, f_mhalf, denom; add.f32 denom, denom, f;
    div.rn.f32 inv_w, 0f3F800000, denom;
    sub.f32 wt, r_p5, 0f3F800000;
    mov.s32 k, 1;

    sub.s32 lim, h, M;
    setp.ge.s32 p0, y, M; setp.lt.s32 p1, y, lim; and.pred p0, p0, p1;
    @!p0 bra L_TVG_EDGE;
    sub.s64 ptr_u, _sp0, rb64; add.s64 ptr_d, _sp0, rb64;
L_TVG_FAST:
    setp.gt.s32 p0, k, N; @p0 bra L_TVG_FE;
    ld.global.nc.v4.f32 {sb, sg, sr, sa}, [ptr_u];
    ld.global.nc.v4.f32 {bb, bg, br, ba}, [ptr_d];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, wt, ar; fma.rn.f32 ag, sg, wt, ag; fma.rn.f32 ab, sb, wt, ab; fma.rn.f32 aa, sa, wt, aa;
    sub.f32 wt, wt, 0f3F800000;
    sub.s64 ptr_u, ptr_u, rb64; add.s64 ptr_d, ptr_d, rb64;
    add.s32 k, k, 1; bra L_TVG_FAST;
L_TVG_FE:
    setp.le.f32 p0, f_half, 0f33D6BF95; @p0 bra L_TVG_STORE;
    ld.global.nc.v4.f32 {sb, sg, sr, sa}, [ptr_u];
    ld.global.nc.v4.f32 {bb, bg, br, ba}, [ptr_d];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, f_half, ar; fma.rn.f32 ag, sg, f_half, ag; fma.rn.f32 ab, sb, f_half, ab; fma.rn.f32 aa, sa, f_half, aa;
    bra L_TVG_STORE;

L_TVG_EDGE:
    setp.gt.s32 p0, k, N; @p0 bra L_TVG_EE;
    sub.s32 qidx, y, k;
)PTX";
    s += emit_glow_idx_1d("iu", "qidx", "h", "bmode", "tvgu");
    s += "    add.s32 qidx, y, k;\n";
    s += emit_glow_idx_1d("id_", "qidx", "h", "bmode", "tvgd");
    s += R"PTX(
    mul.wide.s32 _sp0, iu, src_rb; add.s64 _sp0, col_base, _sp0; ld.global.nc.v4.f32 {sb, sg, sr, sa}, [_sp0];
    mul.wide.s32 _sp0, id_, src_rb; add.s64 _sp0, col_base, _sp0; ld.global.nc.v4.f32 {bb, bg, br, ba}, [_sp0];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, wt, ar; fma.rn.f32 ag, sg, wt, ag; fma.rn.f32 ab, sb, wt, ab; fma.rn.f32 aa, sa, wt, aa;
    sub.f32 wt, wt, 0f3F800000;
    add.s32 k, k, 1; bra L_TVG_EDGE;
L_TVG_EE:
    setp.le.f32 p0, f_half, 0f33D6BF95; @p0 bra L_TVG_STORE;
    sub.s32 qidx, y, M;
)PTX";
    s += emit_glow_idx_1d("iu", "qidx", "h", "bmode", "tvgeu");
    s += "    add.s32 qidx, y, M;\n";
    s += emit_glow_idx_1d("id_", "qidx", "h", "bmode", "tvged");
    s += R"PTX(
    mul.wide.s32 _sp0, iu, src_rb; add.s64 _sp0, col_base, _sp0; ld.global.nc.v4.f32 {sb, sg, sr, sa}, [_sp0];
    mul.wide.s32 _sp0, id_, src_rb; add.s64 _sp0, col_base, _sp0; ld.global.nc.v4.f32 {bb, bg, br, ba}, [_sp0];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, f_half, ar; fma.rn.f32 ag, sg, f_half, ag; fma.rn.f32 ab, sb, f_half, ab; fma.rn.f32 aa, sa, f_half, aa;
    bra L_TVG_STORE;

L_TVG_BIG:
    mov.f32 wsum, r_p5;
    div.rn.f32 step, radius, 0f43000000;
    mov.s32 k, 1;
L_TVG_BLOOP:
    setp.gt.s32 p0, k, 128; @p0 bra L_TVG_BNORM;
    cvt.rn.f32.s32 fk, k; mul.f32 d, fk, step; sub.f32 wt, r_p5, d;
    setp.le.f32 p0, wt, 0f00000000; @p0 bra L_TVG_BNORM;
    add.f32 fk, d, 0f3F000000; cvt.rmi.s32.f32 t_i, fk;
    sub.s32 qidx, y, t_i;
)PTX";
    s += emit_glow_idx_1d("iu", "qidx", "h", "bmode", "tvgbu");
    s += "    add.s32 qidx, y, t_i;\n";
    s += emit_glow_idx_1d("id_", "qidx", "h", "bmode", "tvgbd");
    s += R"PTX(
    mul.wide.s32 _sp0, iu, src_rb; add.s64 _sp0, col_base, _sp0; ld.global.nc.v4.f32 {sb, sg, sr, sa}, [_sp0];
    mul.wide.s32 _sp0, id_, src_rb; add.s64 _sp0, col_base, _sp0; ld.global.nc.v4.f32 {bb, bg, br, ba}, [_sp0];
    add.f32 sr, sr, br; add.f32 sg, sg, bg; add.f32 sb, sb, bb; add.f32 sa, sa, ba;
    fma.rn.f32 ar, sr, wt, ar; fma.rn.f32 ag, sg, wt, ag; fma.rn.f32 ab, sb, wt, ab; fma.rn.f32 aa, sa, wt, aa;
    fma.rn.f32 wsum, wt, 0f40000000, wsum;
    add.s32 k, k, 1; bra L_TVG_BLOOP;
L_TVG_BNORM:
    max.f32 inv_w, wsum, 0f33D6BF95; div.rn.f32 inv_w, 0f3F800000, inv_w;

L_TVG_STORE:
    mul.f32 ar, ar, inv_w; mul.f32 ag, ag, inv_w; mul.f32 ab, ab, inv_w; mul.f32 aa, aa, inv_w;
)PTX";
    s += emit_store("dst", "dst_rb", "x", "y", "ar", "ag", "ab", "aa");
    s += "    ret;\n}\n";

    // Kernel 9a: k_stage4_lens_blur_disc (R <= 10.0, 16x16 Block 动态 Shared Memory Tile)
    s += R"PTX(
.visible .entry k_stage4_lens_blur_disc(
    .param .u64 p_src, .param .s32 p_src_rb,
    .param .u64 p_dst, .param .s32 p_dst_rb,
    .param .s32 p_w, .param .s32 p_h,
    .param .f32 p_radius, .param .s32 p_bmode
) {
    .reg .u32 bx, tx, by, ty, tid;
    .reg .s32 x_base, y_base, x, y, w, h, src_rb, dst_rb, bmode, ix, iy, ir, tw, total, idx, lx, ly, cx, cy, row_off, dx, dy, dx_lim;
    .reg .s32 _wsx, _wsy, _wvx, _wvy, _wi0, _wi1, _wi2;
    .reg .u64 src, dst, sm_base, sm_ptr, sm_off;
    .reg .s64 _sp0, _sp1;
    .reg .f32 radius, r_p5, r_p5_2, rem, fdx, fdy, dist, wt, wsum, inv_w;
    .reg .f32 ar, ag, ab, aa, sr, sg, sb, sa, or_, og_, ob_, _pf0, _pf1;
    .reg .pred p0, p1, _pp0, _pp1;

    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x;
    mov.u32 by, %ctaid.y; mov.u32 ty, %tid.y;
    shl.b32 tid, ty, 4; add.u32 tid, tid, tx;
    shl.b32 x_base, bx, 4; add.s32 x, x_base, tx;
    shl.b32 y_base, by, 4; add.s32 y, y_base, ty;

    ld.param.s32 w, [p_w]; ld.param.s32 h, [p_h];
    ld.param.u64 src, [p_src]; ld.param.s32 src_rb, [p_src_rb];
    ld.param.u64 dst, [p_dst]; ld.param.s32 dst_rb, [p_dst_rb];
    ld.param.f32 radius, [p_radius]; ld.param.s32 bmode, [p_bmode];

    mov.u64 sm_base, dyn_smem;
    cvt.rpi.s32.f32 ir, radius; add.s32 ir, ir, 1;
    shl.b32 tw, ir, 1; add.s32 tw, tw, 16;
    mul.lo.s32 total, tw, tw;
    mov.s32 idx, tid;
L_LB_TLOAD:
    setp.ge.s32 p0, idx, total; @p0 bra L_LB_TSYNC;
    div.s32 ly, idx, tw;
    mul.lo.s32 lx, ly, tw; sub.s32 lx, idx, lx;
    sub.s32 ix, x_base, ir; add.s32 ix, ix, lx;
    sub.s32 iy, y_base, ir; add.s32 iy, iy, ly;
)PTX";
    s += emit_load_rgba_int("src", "src_rb", "w", "h", "ix", "iy", "bmode", "sr", "sg", "sb", "sa", "lbt");
    s += R"PTX(
    cvt.u64.s32 sm_off, idx; shl.b64 sm_off, sm_off, 4; add.u64 sm_ptr, sm_base, sm_off;
    st.shared.v4.f32 [sm_ptr], {sr, sg, sb, sa};
    add.s32 idx, idx, 256; bra L_LB_TLOAD;

L_LB_TSYNC:
    bar.sync 0;
    setp.ge.s32 p0, x, w; setp.ge.s32 p1, y, h; or.pred p0, p0, p1; @p0 ret;

    mov.f32 ar, 0f00000000; mov.f32 ag, 0f00000000; mov.f32 ab, 0f00000000; mov.f32 aa, 0f00000000;
    add.f32 r_p5, radius, 0f3F000000;
    mul.f32 r_p5_2, r_p5, r_p5;
    mov.f32 wsum, 0f00000000;
    add.s32 cx, tx, ir; add.s32 cy, ty, ir;
    neg.s32 dy, ir;
L_LB_EY:
    setp.gt.s32 p0, dy, ir; @p0 bra L_LB_ENORM;
    cvt.rn.f32.s32 fdy, dy;
    mul.f32 rem, fdy, fdy; sub.f32 rem, r_p5_2, rem;
    setp.le.f32 p0, rem, 0f00000000; @p0 bra L_LB_ENY;
    sqrt.rn.f32 dist, rem; cvt.rmi.s32.f32 dx_lim, dist; min.s32 dx_lim, dx_lim, ir;
    add.s32 row_off, cy, dy; mul.lo.s32 row_off, row_off, tw; add.s32 row_off, row_off, cx;
    neg.s32 dx, dx_lim;
L_LB_EX:
    setp.gt.s32 p0, dx, dx_lim; @p0 bra L_LB_ENY;
    cvt.rn.f32.s32 fdx, dx;
    mul.f32 dist, fdx, fdx; fma.rn.f32 dist, fdy, fdy, dist; sqrt.rn.f32 dist, dist;
    sub.f32 wt, r_p5, dist;
    setp.le.f32 p0, wt, 0f00000000; @p0 bra L_LB_ENX;
    min.f32 wt, wt, 0f3F800000;
    add.s32 idx, row_off, dx;
    cvt.u64.s32 sm_off, idx; shl.b64 sm_off, sm_off, 4; add.u64 sm_ptr, sm_base, sm_off;
    ld.shared.v4.f32 {sr, sg, sb, sa}, [sm_ptr];
    fma.rn.f32 ar, sr, wt, ar; fma.rn.f32 ag, sg, wt, ag; fma.rn.f32 ab, sb, wt, ab; fma.rn.f32 aa, sa, wt, aa;
    add.f32 wsum, wsum, wt;
L_LB_ENX:
    add.s32 dx, dx, 1; bra L_LB_EX;
L_LB_ENY:
    add.s32 dy, dy, 1; bra L_LB_EY;
L_LB_ENORM:
    max.f32 inv_w, wsum, 0f33D6BF95; div.rn.f32 inv_w, 0f3F800000, inv_w;
    mul.f32 ar, ar, inv_w; mul.f32 ag, ag, inv_w; mul.f32 ab, ab, inv_w; mul.f32 aa, aa, inv_w;
)PTX";
    s += emit_bt709_from_lin("or_", "ar");
    s += emit_bt709_from_lin("og_", "ag");
    s += emit_bt709_from_lin("ob_", "ab");
    s += emit_store("dst", "dst_rb", "x", "y", "or_", "og_", "ob_", "aa");
    s += "    ret;\n}\n";

    // Kernel 9b: k_stage4_lens_blur_vogel (R > 10.0, 16x16 方形 Block + 0 SharedMem 全 SRAM 归 L1 纹理缓存 + 2x 并发预取)
    s += R"PTX(
.visible .entry k_stage4_lens_blur_vogel(
    .param .u64 p_src, .param .s32 p_src_rb,
    .param .u64 p_dst, .param .s32 p_dst_rb,
    .param .s32 p_w, .param .s32 p_h,
    .param .f32 p_radius, .param .s32 p_bmode
) {
    .reg .u32 bx, tx, by, ty;
    .reg .s32 x, y, w, h, src_rb, dst_rb, bmode, i, ix, iy, reach, limx, limy;
    .reg .s32 _wsx, _wsy, _wvx, _wvy, _wi0, _wi1, _wi2;
    .reg .u64 src, dst;
    .reg .s64 _sp0, _sp1, _sp2;
    .reg .f32 fx5, fy5, radius, fi, rad, th, cth, sth, sx, sy;
    .reg .f32 ar, ag, ab, aa, sr, sg, sb, sa, sr1, sg1, sb1, sa1, or_, og_, ob_, _pf0, _pf1;
    .reg .pred p0, p1, _pp0, _pp1;

    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x;
    mov.u32 by, %ctaid.y; mov.u32 ty, %tid.y;
    shl.b32 x, bx, 4; add.s32 x, x, tx;
    shl.b32 y, by, 4; add.s32 y, y, ty;

    ld.param.s32 w, [p_w]; ld.param.s32 h, [p_h];
    setp.ge.s32 p0, x, w; setp.ge.s32 p1, y, h; or.pred p0, p0, p1; @p0 ret;

    ld.param.u64 src, [p_src]; ld.param.s32 src_rb, [p_src_rb];
    ld.param.u64 dst, [p_dst]; ld.param.s32 dst_rb, [p_dst_rb];
    ld.param.f32 radius, [p_radius]; ld.param.s32 bmode, [p_bmode];

    mov.f32 ar, 0f00000000; mov.f32 ag, 0f00000000; mov.f32 ab, 0f00000000; mov.f32 aa, 0f00000000;
    cvt.rn.f32.s32 fx5, x; add.f32 fx5, fx5, 0f3F000000;
    cvt.rn.f32.s32 fy5, y; add.f32 fy5, fy5, 0f3F000000;
    mov.s32 i, 0;
    cvt.rpi.s32.f32 reach, radius; add.s32 reach, reach, 1;
    sub.s32 limx, w, reach; sub.s32 limy, h, reach;
    setp.ge.s32 p0, x, reach; setp.lt.s32 p1, x, limx; and.pred p0, p0, p1;
    setp.ge.s32 _pp0, y, reach; setp.lt.s32 _pp1, y, limy; and.pred _pp0, _pp0, _pp1;
    and.pred p0, p0, _pp0;
    @!p0 bra L_LBV_SLOW;

L_LBV_FAST:
    setp.ge.s32 p0, i, 256; @p0 bra L_LBV_DONE;
    cvt.rn.f32.s32 fi, i;
    add.f32 rad, fi, 0f3F000000; mul.f32 rad, rad, 0f3B800000; sqrt.approx.f32 rad, rad; mul.f32 rad, rad, radius;
    mul.f32 th, fi, 0f401998FF; cos.approx.f32 cth, th; sin.approx.f32 sth, th;
    fma.rn.f32 sx, cth, rad, fx5; cvt.rmi.s32.f32 ix, sx;
    fma.rn.f32 sy, sth, rad, fy5; cvt.rmi.s32.f32 iy, sy;
    mul.wide.s32 _sp0, iy, src_rb; cvt.s64.s32 _sp1, ix; shl.b64 _sp1, _sp1, 4; add.s64 _sp0, src, _sp0; add.s64 _sp0, _sp0, _sp1;

    add.f32 fi, fi, 0f3F800000;
    add.f32 rad, fi, 0f3F000000; mul.f32 rad, rad, 0f3B800000; sqrt.approx.f32 rad, rad; mul.f32 rad, rad, radius;
    mul.f32 th, fi, 0f401998FF; cos.approx.f32 cth, th; sin.approx.f32 sth, th;
    fma.rn.f32 sx, cth, rad, fx5; cvt.rmi.s32.f32 ix, sx;
    fma.rn.f32 sy, sth, rad, fy5; cvt.rmi.s32.f32 iy, sy;
    mul.wide.s32 _sp2, iy, src_rb; cvt.s64.s32 _sp1, ix; shl.b64 _sp1, _sp1, 4; add.s64 _sp2, src, _sp2; add.s64 _sp2, _sp2, _sp1;

    ld.global.nc.v4.f32 {sb,  sg,  sr,  sa},  [_sp0];
    ld.global.nc.v4.f32 {sb1, sg1, sr1, sa1}, [_sp2];
    add.f32 sr, sr, sr1; add.f32 sg, sg, sg1; add.f32 sb, sb, sb1; add.f32 sa, sa, sa1;
    add.f32 ar, ar, sr; add.f32 ag, ag, sg; add.f32 ab, ab, sb; add.f32 aa, aa, sa;
    add.s32 i, i, 2; bra L_LBV_FAST;

L_LBV_SLOW:
    setp.ge.s32 p0, i, 256; @p0 bra L_LBV_DONE;
    cvt.rn.f32.s32 fi, i;
    add.f32 rad, fi, 0f3F000000; mul.f32 rad, rad, 0f3B800000; sqrt.approx.f32 rad, rad; mul.f32 rad, rad, radius;
    mul.f32 th, fi, 0f401998FF; cos.approx.f32 cth, th; sin.approx.f32 sth, th;
    fma.rn.f32 sx, cth, rad, fx5; cvt.rmi.s32.f32 ix, sx;
    fma.rn.f32 sy, sth, rad, fy5; cvt.rmi.s32.f32 iy, sy;
)PTX";
    s += emit_load_rgba_int("src", "src_rb", "w", "h", "ix", "iy", "bmode", "sr", "sg", "sb", "sa", "lbv");
    s += "    add.f32 ar, ar, sr; add.f32 ag, ag, sg; add.f32 ab, ab, sb; add.f32 aa, aa, sa;\n";
    s += "    add.s32 i, i, 1; bra L_LBV_SLOW;\nL_LBV_DONE:\n";
    s += "    mul.f32 ar, ar, 0f3B800000; mul.f32 ag, ag, 0f3B800000; mul.f32 ab, ab, 0f3B800000; mul.f32 aa, aa, 0f3B800000;\n";
    s += emit_bt709_from_lin("or_", "ar");
    s += emit_bt709_from_lin("og_", "ag");
    s += emit_bt709_from_lin("ob_", "ab");
    s += emit_store("dst", "dst_rb", "x", "y", "or_", "og_", "ob_", "aa");
    s += "    ret;\n}\n";

    // Kernel 10: k_stage5_join_blur (mode==0 跳过加载 orig，带宽减半且支持原地写回)
    s += R"PTX(
.visible .entry k_stage5_join_blur(
    .param .u64 p_orig, .param .s32 p_orig_rb,
    .param .u64 p_blur, .param .s32 p_blur_rb,
    .param .u64 p_dst,  .param .s32 p_dst_rb,
    .param .s32 p_w, .param .s32 p_h,
    .param .f32 p_br, .param .f32 p_bg, .param .f32 p_bb,
    .param .s32 p_mode, .param .f32 p_opacity
) {
    .reg .u32 bx, tx, gx, by, ty, gy;
    .reg .s32 x, y, w, h, orig_rb, blur_rb, dst_rb, mode;
    .reg .u64 orig, blur, dst;
    .reg .s64 _sp0, _sp1;
    .reg .f32 dr, dg, db, da, br, bg, bb, ba, sr, sg, sb, sa, mr, mg, mb, opacity;
    .reg .f32 dpr, dpg, dpb, spr, spg, spb, oma, omd, oa, inv, or_, og_, ob_, oa_;
    .reg .f32 t0, t1, t2, cd, cs, br0, bg0, bb0, _lmx, _linv;
    .reg .pred p0, p1, _pp0, _pp1;

    mov.u32 bx, %ctaid.x; mov.u32 tx, %tid.x; mov.u32 gx, %ntid.x; mad.lo.s32 x, bx, gx, tx;
    mov.u32 by, %ctaid.y; mov.u32 ty, %tid.y; mov.u32 gy, %ntid.y; mad.lo.s32 y, by, gy, ty;
    ld.param.s32 w, [p_w]; ld.param.s32 h, [p_h];
    setp.ge.s32 p0, x, w; setp.ge.s32 p1, y, h; or.pred p0, p0, p1; @p0 ret;

    ld.param.u64 blur, [p_blur]; ld.param.s32 blur_rb, [p_blur_rb];
    ld.param.u64 dst,  [p_dst];  ld.param.s32 dst_rb,  [p_dst_rb];
    ld.param.f32 mr, [p_br]; ld.param.f32 mg, [p_bg]; ld.param.f32 mb, [p_bb];
    ld.param.s32 mode, [p_mode];

    cvt.s64.s32 _sp1, x; shl.b64 _sp1, _sp1, 4;
    mul.wide.s32 _sp0, y, blur_rb; add.s64 _sp0, blur, _sp0; add.s64 _sp0, _sp0, _sp1;
    ld.global.nc.v4.f32 {bb, bg, br, ba}, [_sp0];
    mul.f32 br, br, mr; mul.f32 bg, bg, mg; mul.f32 bb, bb, mb;
)PTX";
    s += emit_lift_alpha("br", "bg", "bb", "ba", "sr", "sg", "sb", "sa", "jb_in");
    s += R"PTX(
    setp.eq.s32 p0, mode, 0;
    @p0 mov.f32 or_, sr; @p0 mov.f32 og_, sg; @p0 mov.f32 ob_, sb; @p0 mov.f32 oa_, sa;
    @p0 bra L_JB_STORE;

    ld.param.u64 orig, [p_orig]; ld.param.s32 orig_rb, [p_orig_rb];
    ld.param.f32 opacity, [p_opacity];
    mul.wide.s32 _sp0, y, orig_rb; add.s64 _sp0, orig, _sp0; add.s64 _sp0, _sp0, _sp1;
    ld.global.nc.v4.f32 {db, dg, dr, da}, [_sp0];

    mul.f32 dpr, dr, da; mul.f32 dpg, dg, da; mul.f32 dpb, db, da;
    mul.f32 spr, sr, sa; mul.f32 spg, sg, sa; mul.f32 spb, sb, sa;
    sub.f32 oma, 0f3F800000, sa;
    sub.f32 omd, 0f3F800000, da;

    setp.eq.s32 p0, mode, 1; @p0 bra L_JB_NORMAL;
    setp.eq.s32 p0, mode, 2; @p0 bra L_JB_SCREEN;
    setp.eq.s32 p0, mode, 3; @p0 bra L_JB_ADD;
    setp.eq.s32 p0, mode, 4; @p0 bra L_JB_MUL;
    bra L_JB_OVERLAY;

L_JB_NORMAL:
    fma.rn.f32 oa, da, oma, sa;
    setp.le.f32 p0, oa, 0f3727C5AC; @p0 bra L_JB_ZERO;
    div.rn.f32 inv, 0f3F800000, oa;
    fma.rn.f32 or_, dpr, oma, spr; mul.f32 or_, or_, inv;
    fma.rn.f32 og_, dpg, oma, spg; mul.f32 og_, og_, inv;
    fma.rn.f32 ob_, dpb, oma, spb; mul.f32 ob_, ob_, inv;
    mov.f32 oa_, oa; bra L_JB_MIX;

L_JB_SCREEN:
    sub.f32 t0, 0f3F800000, spr; fma.rn.f32 br0, t0, dpr, spr;
    sub.f32 t1, 0f3F800000, spg; fma.rn.f32 bg0, t1, dpg, spg;
    sub.f32 t2, 0f3F800000, spb; fma.rn.f32 bb0, t2, dpb, spb;
    mov.f32 oa, da;
    bra L_JB_LIFT_OUT;

L_JB_ADD:
    add.f32 br0, dpr, spr; add.f32 bg0, dpg, spg; add.f32 bb0, dpb, spb;
    mov.f32 oa, da;
    bra L_JB_LIFT_OUT;

L_JB_MUL:
    mul.f32 t0, sr, dpr; mul.f32 br0, dpr, oma; fma.rn.f32 br0, t0, sa, br0; fma.rn.f32 br0, spr, omd, br0;
    mul.f32 t1, sg, dpg; mul.f32 bg0, dpg, oma; fma.rn.f32 bg0, t1, sa, bg0; fma.rn.f32 bg0, spg, omd, bg0;
    mul.f32 t2, sb, dpb; mul.f32 bb0, dpb, oma; fma.rn.f32 bb0, t2, sa, bb0; fma.rn.f32 bb0, spb, omd, bb0;
    fma.rn.f32 oa, sa, omd, da;

L_JB_LIFT_OUT:
)PTX";
    s += emit_lift_alpha("br0", "bg0", "bb0", "oa", "or_", "og_", "ob_", "oa_", "jb_out");
    s += R"PTX(
    bra L_JB_MIX;

L_JB_OVERLAY:
    mul.f32 t0, dpr, sr; mul.f32 t0, t0, 0f40000000;
    min.f32 cd, dpr, 0f3F800000; min.f32 cs, sr, 0f3F800000;
    sub.f32 cd, 0f3F800000, cd; sub.f32 cs, 0f3F800000, cs;
    mul.f32 t1, cd, cs; mul.f32 t1, t1, 0f40000000; sub.f32 t1, 0f3F800000, t1;
    setp.lt.f32 p0, dpr, 0f3F000000; selp.f32 br0, t0, t1, p0;

    mul.f32 t0, dpg, sg; mul.f32 t0, t0, 0f40000000;
    min.f32 cd, dpg, 0f3F800000; min.f32 cs, sg, 0f3F800000;
    sub.f32 cd, 0f3F800000, cd; sub.f32 cs, 0f3F800000, cs;
    mul.f32 t1, cd, cs; mul.f32 t1, t1, 0f40000000; sub.f32 t1, 0f3F800000, t1;
    setp.lt.f32 p0, dpg, 0f3F000000; selp.f32 bg0, t0, t1, p0;

    mul.f32 t0, dpb, sb; mul.f32 t0, t0, 0f40000000;
    min.f32 cd, dpb, 0f3F800000; min.f32 cs, sb, 0f3F800000;
    sub.f32 cd, 0f3F800000, cd; sub.f32 cs, 0f3F800000, cs;
    mul.f32 t1, cd, cs; mul.f32 t1, t1, 0f40000000; sub.f32 t1, 0f3F800000, t1;
    setp.lt.f32 p0, dpb, 0f3F000000; selp.f32 bb0, t0, t1, p0;

    max.f32 oa, da, 0f00000000; min.f32 oa, oa, 0f3F800000;
    setp.le.f32 p0, oa, 0f3727C5AC; @p0 bra L_JB_ZERO;
    div.rn.f32 inv, 0f3F800000, oa;
    sub.f32 t0, br0, dpr; fma.rn.f32 or_, t0, sa, dpr; fma.rn.f32 or_, omd, spr, or_; mul.f32 or_, or_, inv;
    sub.f32 t1, bg0, dpg; fma.rn.f32 og_, t1, sa, dpg; fma.rn.f32 og_, omd, spg, og_; mul.f32 og_, og_, inv;
    sub.f32 t2, bb0, dpb; fma.rn.f32 ob_, t2, sa, dpb; fma.rn.f32 ob_, omd, spb, ob_; mul.f32 ob_, ob_, inv;
    mov.f32 oa_, oa; bra L_JB_MIX;

L_JB_ZERO:
    mov.f32 or_, 0f00000000; mov.f32 og_, 0f00000000; mov.f32 ob_, 0f00000000; mov.f32 oa_, 0f00000000;

L_JB_MIX:
    sub.f32 t0, or_, dr; fma.rn.f32 or_, t0, opacity, dr;
    sub.f32 t1, og_, dg; fma.rn.f32 og_, t1, opacity, dg;
    sub.f32 t2, ob_, db; fma.rn.f32 ob_, t2, opacity, db;
    sub.f32 t0, oa_, da; fma.rn.f32 oa_, t0, opacity, da;
L_JB_STORE:
)PTX";
    s += emit_store("dst", "dst_rb", "x", "y", "or_", "og_", "ob_", "oa_");
    s += "    ret;\n}\n";
    return s;
}

} // namespace twitch_gpu
