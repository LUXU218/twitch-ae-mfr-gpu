# Twitch 原生插件底层实现原理剖析
> 对照 `src/` 完整源码，拆解一个现代 AE 原生插件如何脱离官方 SDK/CUDA Toolkit 编译、如何实现 6 大抖动算子、以及如何做到多帧渲染（MFR）+ 原生 GPU 加速 + 防爆显存。

---

## 一、全局架构与源码文件地图

从 AE 主程序点击渲染，到像素算完写回画面，整个插件由 7 个核心模块协作完成：

```mermaid
flowchart TD
    AE["After Effects 主程序<br/>(SmartFX + MFR 多线程调度)"] -->|扫描 PiPL 身份证| PIPL["gen_pipl.py / twitch_pipl.bin / Twitch.rsrc<br/>MatchName · 版本号 · MFR/GPU 标志"]
    AE -->|EntryPointFunc| MAIN["twitch_main.cpp<br/>命令分发 / UI 联动 / PreRender 签出"]
    MAIN -->|参数注册与按需签出| PARAM["twitch_params.h<br/>参数面板定义与线程安全签出"]
    MAIN -->|计算当前帧状态| ENG["twitch_engine.h<br/>无状态 LCG 跳跃 + 脉冲包络引擎"]
    MAIN -->|GPU 渲染路径| GPU["Windows: twitch_gpu.cpp + CUDA/OpenCL<br/>macOS: twitch_gpu_metal.mm + Metal"]
    MAIN -->|CPU 回退 / 8·16·32bpc| CPU["twitch_cpu.h<br/>AVX2 / NEON / 标量 + Mixed-Radix FFT + 内存池"]
    MAIN -.->|底层二进制接口定义| ABI["ae_abi.h<br/>手写双端 64 位 C ABI 结构体定义"]
```

对照源码目录 `src/`，每个文件的职责如下：

| 文件 | 核心作用 |
| :--- | :--- |
| `ae_abi.h` | 精简版 AE 双端 64 位 C ABI 头文件（含 `PF_Cmd`、`PF_InData`、`PF_GPUDeviceSuite1` 及 Windows/macOS `PF_GPUDeviceInfo` 布局，通过 `static_assert` 锁定内存偏移），无需安装 Adobe 官方 AE SDK。 |
| `gen_pipl.py` + `twitch_pipl.rc` | 按 Adobe `8BIM` 格式直接生成 Windows 二进制 PiPL 或 macOS Classic Data-Fork `.rsrc`（声明 `mi64` 与 `ma64` 双架构入口）。`eMNA = "Videocopilot Twitch"` 兼容旧 `.aep` 工程，`eSVR = 13.25` 兼容 AE 2020~2027 且保住 MFR。 |
| `twitch_params.h` | 注册与原版顺序/ID 一致的全部参数控件（Windows 转 CP_ACP/GBK，macOS 输出 UTF-8），并在 `PreRender` 中按算子开关按需签出。 |
| `twitch_main.cpp` | 插件总入口（`EntryPointFunc`）：处理开机注册、勾选开关联动置灰 UI、SmartFX 预检签出（含唯一 `checkout_id` 防报错与 Time 算子跨帧采样）以及 GPU/CPU 渲染分发。 |
| `twitch_engine.h` | **纯数学无状态引擎**：根据当前帧号与随机种子，独立算出 6 大算子（Blur / Color / Light / Scale / Slide / Time）该帧的精确抖动幅度与偏移。 |
| `twitch_gpu_kernels.h` + `twitch_gpu.cpp` | **Windows GPU 渲染引擎**：内嵌 CUDA PTX 7.0 与 OpenCL C 1.2 核函数，运行时动态加载显卡驱动编译执行，带乒乓显存复用与并发显存闸门。 |
| `twitch_gpu_metal_kernels.h` + `twitch_gpu_metal.mm` | **macOS Metal GPU 渲染引擎**：内嵌 MSL 核函数，运行时通过 `id<MTLDevice>` 编译并缓存 12 个计算管线状态，动态适配 Metal 32KB Threadgroup Memory 上限与显存闸门。 |
| `twitch_cpu.h` | **8/16/32bpc CPU 渲染引擎**：按目标平台自动选择 x86 AVX2+FMA3、ARM64 NEON 或标量回退，配合 Mixed-Radix FFT 与按物理内存比例封顶的复用内存池。 |

---

## 二、核心原理 1：无状态随机脉冲引擎（为什么支持 MFR 多帧并发）

老版 Twitch 无法支持 AE 多帧渲染，主要原因之一是内部依赖全局状态（如传统 CRT 全局 `srand()/rand()` 或跨帧缓存），多线程同时算第 10 帧和第 15 帧会互相污染。

现代复刻版在 `twitch_engine.h` 里把整个随机与时间计算彻底做成**纯函数（输入帧号与参数 -> 输出该帧状态，无任何全局变量）**：

1. **$O(\log n)$ 跳跃推进的确定性随机数（`LcgAdvance`）**
   - 严格复刻原版线性同余公式：`state = state * 214013 + 2531011`。
   - 传统写法算第 50,000 帧要循环空转 5 万次；这里用倍增快速幂把 $n$ 步递推合并成 $s_{k+n} = A_n \cdot s_k + C_n \pmod{2^{32}}$，只需十几次位运算直接跳到任意帧，且与逐帧循环**逐比特等价**。
2. **三角脉冲包络（`EvalPulse`）**
   - 把时间轴按 `Speed` 划分成周期格，每格随机落一个尖峰时刻 `t_prev` / `t_next`。
   - 平时脉冲强度为 `0`（画面静止），只有在尖峰前后 `Ease In` / `Ease Out` 窗口内线性拉起到 `1` 再回落到 `0`，形成 Twitch 标志性的“突然抽搐一下立刻回弹”的节奏。
3. **Time 算子的实现方式**
   - 画面“随机跳帧”并不是靠像素拷贝实现的，而是在 `PF_Cmd_SMART_PRE_RENDER` 阶段算出偏移帧数 `time_offset_frames`，把采样时刻折叠进图层有效范围后，直接请求 AE 签出那个目标时刻的源画面像素。

---

## 三、核心原理 2：一帧画面如何经过 5 阶段融合管线

如果像 `.aep` 预设那样叠 6 个独立效果（缩放 + 偏移 + RGB 分离 + 曝光 + 方向模糊 + 发光），AE 每经过一个效果就要把整张 4K 画面读写一次显存，既慢又爆显存。

本插件把全部 6 个算子合并进一条紧凑的 **5 阶段像素管线**：

```mermaid
flowchart LR
    IN["输入图层<br/>(可由 Time 算子跨帧签出)"] --> S1["Stage 1 融合主核<br/>Scale + Slide + Color RGB分离 + Light 闪白"]
    S1 --> S2["Stage 2<br/>Scale 径向爆发运动模糊"]
    S2 --> S3["Stage 3<br/>Slide 线性方向运动模糊"]
    S3 --> S4["Stage 4<br/>Holdout 高光阈值 + Tent三角模糊 / 镜头散景"]
    S4 --> S5["Stage 5<br/>JoinBlur 按混合模式叠回原图输出"]
```

每阶段的核心优化设计：
- **Stage 1（四合一融合核）**：把缩放坐标映射、平移与边缘模式（镜像 / 平铺 / 钳位）、RGB 三通道独立偏移色散、以及亮度闪白全部合并在**单次像素遍历**内完成。如果未开启运动模糊和 Blur，**这一步直接写进 `output`，临时显存占用为 0**。
- **Stage 2 & Stage 3（运动模糊）**：按上一帧到当前帧的速度矢量做径向缩放模糊（`k_stage2_crash_zoom`）与方向位移模糊（`k_stage3_dir_blur`）；内核经过寄存器压缩（压在 `40~48 regs`、零寄存器溢出），保证显卡高占用率。
- **Stage 4（高光提取与模糊）**：
  - `HoldoutPrep` 融合了高光阈值裁剪与 BT.709 线性色彩转换，省掉一整遍全图 Gamma Pass；
  - 普通发光模式采用**水平 + 垂直可分离三角核模糊（Tent Blur）**，GPU 端用 Shared Memory 分块缓存 Halo 像素，大幅削减显存重复读取；
  - 镜头散景模式在 GPU 端拆分小半径圆盘 Tile 核与大半径 Vogel 螺旋核，在 CPU 端大半径时走 Mixed-Radix 2/3/4/5 FFT 频域卷积。
- **Stage 5（混合输出）**：按混合模式（Add / Screen / Lighten / None 等）把光晕与主图合成写入最终输出缓冲；当 `Blur` 是唯一触发算子时直接走**纯 Blur 直通路径**，跳过 Stage 1 且只用 1 块临时显存。

---

## 四、核心原理 3：零依赖原生 GPU 加速与防爆显存机制

### 1. 为什么不装 CUDA Toolkit / AE SDK 也能双端编译出原生 GPU 插件？
常规 GPU 插件通常依赖外部 SDK 与独立着色器构建工具链。本插件采用运行时内嵌编译路线：
- **Windows 端（`twitch_gpu_kernels.h` + `twitch_gpu.cpp`）**：以字符串内嵌 **CUDA PTX 7.0**（NVIDIA）与 **OpenCL C 1.2**（AMD / Intel），启动后通过 `LoadLibrary` 动态加载系统驱动自带的 `nvcuda.dll` / `OpenCL.dll` 现场 JIT 编译并缓存。
- **macOS 端（`twitch_gpu_metal_kernels.h` + `twitch_gpu_metal.mm`）**：以字符串内嵌 **Metal Shading Language（MSL）** 核函数，启动后通过 AE 传入的 `id<MTLDevice>` 调用 `newLibraryWithSource:` 现场编译并缓存 `MTLComputePipelineState`，同时按设备 `maxThreadgroupMemoryLength`（通常 32 KB）动态判定分块共享内存路径。

### 2. 如何解决老版 Twitch“动不动显存不足 / 内存不足”的痛点？
1. **乒乓复用输出缓冲（临时显存砍半）**：多 Pass 之间将 AE 已经分配好的 `output_world` 当作交替工作区，与临时缓冲 `bufA` / `bufB` 乒乓切换，整条管线临时显存严格控制在 **0~2 块**（绝不再堆叠 3~4 块全屏 F32 帧缓冲）。
2. **MFR 并发显存预算闸门**：AE 开启多帧渲染时会同时派发 8~16 个线程，如果同时申请大块 4K 显存极易 OOM。插件按显卡总显存的 25%（封顶 `512~2048 MB`，最多 4 路并发）做动态闸门排队，用完立刻归还。
3. **适配 AE 真实显存池机制**：AE 的 `GPUFoundation` 会预先占用显卡 80%~95% 物理显存做内部池，所以不能靠查询系统剩余显存来决定是否走 GPU；插件正常走 GPU 池分配，仅当 `CreateGPUWorld` 真正失败时才同步队列重试，并在极端显存耗尽下触发短暂冷却、单帧无缝回退到 CPU 渲染，不弹窗中断导出。
4. **CPU 侧内存封顶复用池**：CPU 路径的临时工作缓冲区按物理总内存 4%（`256~640 MB`）封顶复用，避免 MFR 并发吃爆系统内存。
