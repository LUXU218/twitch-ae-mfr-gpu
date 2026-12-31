# Twitch AE MFR + GPU

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Commercial License](https://img.shields.io/badge/License-Commercial_Available-orange.svg)](COMMERCIAL-LICENSE.md)
[![Platform: Windows x64 | macOS Universal](https://img.shields.io/badge/Platform-Windows_x64_%7C_macOS_Universal-lightgrey.svg)](#运行环境要求)
[![After Effects: 2020-2027](https://img.shields.io/badge/After_Effects-2020--2027-9999FF.svg)](#运行环境要求)

适用于 Adobe After Effects（Windows x64 与 macOS Apple Silicon / Intel，2020 ~ 2027）的现代原生重制版 Twitch 插件。  
使用现代 C++17 从零构建，原生支持 **多帧渲染（MFR）** 与 **Windows CUDA PTX / OpenCL C + macOS Metal 原生 GPU 加速**，且**无需 Adobe 官方 AE SDK 与 CUDA Toolkit 即可独立编译**。

> **双许可证声明（AGPLv3 + 商业许可）**：本项目采用 [GNU AGPLv3](LICENSE) 与 [商业许可](COMMERCIAL-LICENSE.md) 双协议发布。免费使用、修改、分发或提供网络服务须严格遵守 AGPLv3 开源义务（衍生作品与对应源码必须同样以 AGPLv3 公开）；如需闭源集成、商业售卖、二次打包收费或免除 AGPLv3 开源义务，必须另行获取作者的书面商业授权。

---

## 核心特性

- **完整 6 大抖动算子与旧工程兼容**
  - 完整实现 `Blur`、`Color`、`Light`、`Scale`、`Slide`、`Time` 全部 6 组算子及 UI 置灰联动。
  - 保持插件 MatchName 为 `Videocopilot Twitch` 及一致的参数顺序/ID，可直接打开历史 `.aep` 工程。
- **原生多帧渲染（MFR）**
  - 无状态纯数学随机脉冲引擎，通过 $O(\log n)$ 线性同余快速跳跃（`LcgAdvance`）与三角脉冲包络（`EvalPulse`）消除全局状态竞争。
  - 启用 `PF_OutFlag2_SUPPORTS_THREADED_RENDERING` 与 `eSVR = 13.25`，在 AE 2022~2027 中无多帧渲染黄色警告，并实测兼容 AE 2020~2027。
- **跨平台原生 GPU 加速后端（CUDA + OpenCL + Metal）**
  - Windows 端在 `src/twitch_gpu_kernels.h` 中内嵌 CUDA PTX 7.0 与 OpenCL C 1.2 核函数，运行时动态加载显卡驱动（`nvcuda.dll` / `OpenCL.dll`）现场 JIT 编译并缓存。
  - macOS 端在 `src/twitch_gpu_metal_kernels.h` 与 `src/twitch_gpu_metal.mm` 中内嵌 Metal Shading Language 核函数，运行时通过 Metal 设备 API 编译并缓存管线状态。
  - 支持 GPU 32-bit 浮点（F32）全管线驻留显存渲染。
- **高精度 CPU 渲染与跨架构 SIMD / FFT 加速**
  - 支持 8bpc、16bpc、32bpc 全色深渲染，结合 x86_64 AVX2 / FMA3、Apple Silicon ARM64 NEON 向量化（含标量回退）与大半径 Mixed-Radix（2/3/4/5）FFT 镜头散景卷积。
- **显存与内存防爆机制**
  - 5 阶段融合管线配合输出缓冲乒乓复用，临时显存占用严格控制在 0~2 块。
  - 内建 MFR 并发显存预算闸门与显存耗尽自动回退 CPU 机制，以及按物理内存比例封顶的 CPU 复用内存池。
- **零外部 SDK 依赖独立编译**
  - `src/ae_abi.h` 内建经过 `static_assert` 布局锁定的双端 64 位 C ABI 定义，`src/gen_pipl.py` 直接生成 Windows `8BIM` PiPL 二进制或 macOS `.rsrc` 资源。Windows 仅需 MSVC Build Tools 与 Python 3，macOS 仅需 Xcode Command Line Tools（`clang++`）与 Python 3 即可一键编译。

---

## 运行环境要求

| 项目 | Windows | macOS |
| :--- | :--- | :--- |
| 操作系统 | Windows 10 / 11（64 位） | macOS 11.0（Big Sur）及以上 |
| 宿主软件 | Adobe After Effects 2020 ~ 2027 | Adobe After Effects 2020 ~ 2027 |
| CPU | 支持 AVX2 指令集的 x64 处理器 | Apple Silicon（M1~M4，原生 ARM64 NEON）或 Intel x86_64 Mac |
| GPU（可选） | 支持 CUDA（NVIDIA）或 OpenCL 1.2（AMD / Intel）的显卡驱动；无可用 GPU 时自动回退 CPU | 支持 Metal 的 Apple Silicon 或 Intel/AMD GPU；无可用 GPU 时自动回退 CPU |

---

## 安装使用

### Windows

1. 前往本仓库 [Releases](https://github.com/LUXU218/twitch-ae-mfr-gpu/releases) 页面下载最新编译好的 `Twitch.aex`（或按下方步骤自行编译）。
2. 将 `Twitch.aex` 复制到 After Effects 插件目录，例如：
   ```text
   C:\Program Files\Adobe\Adobe After Effects <版本号>\Support Files\Plug-ins\
   ```
   或公共插件目录：
   ```text
   C:\Program Files\Adobe\Common\Plug-ins\7.0\MediaCore\
   ```
3. 重启 After Effects，在效果菜单 `Video Copilot -> Twitch` 中即可调用。

### macOS

1. 前往本仓库 [Releases](https://github.com/LUXU218/twitch-ae-mfr-gpu/releases)（或 Actions 构建产物）下载 `Twitch-macOS-Universal.zip` 解压得到 `Twitch.plugin`，或按下方步骤在本机自行编译 `dist/Twitch.plugin`。
2. 将 `Twitch.plugin` 复制到 After Effects 公共插件目录：

```text
/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore/Twitch.plugin
```

若本机自行编译，也可直接运行 `./build_mac.sh --install` 自动编译并安装，重启 After Effects 后在 `Video Copilot -> Twitch` 中调用。

> **说明**：如果从网络下载的 `Twitch.plugin` 触发 macOS Gatekeeper 隔离提示，可在终端执行一次 `xattr -dr com.apple.quarantine "/Library/Application Support/Adobe/Common/Plug-ins/7.0/MediaCore/Twitch.plugin"`。

---

## 从源码编译

### Windows 编译

#### 编译依赖

- Visual Studio 2022（或 Visual Studio C++ Build Tools，包含 MSVC x64 工具集与 Windows SDK）
- Python 3（通过 `py` 启动器调用，用于生成 `twitch_pipl.bin`）

#### 编译步骤

在仓库根目录打开命令提示符（CMD）并运行：

```bat
build.bat
```

编译成功后将输出 `dist\Twitch.aex`。

如果你使用的是自定义目录或便携版 MSVC Build Tools，可在运行前设置 `VCVARS` 环境变量，或在仓库根目录创建本地配置文件 `build.local.bat`（已被 `.gitignore` 忽略）：

```bat
set "VCVARS=D:\path\to\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
```

### macOS 编译（Universal：Apple Silicon + Intel）

#### 编译依赖

- Xcode Command Line Tools（含 `clang++`、`lipo`、`codesign`，运行 `xcode-select --install` 即可安装）
- Python 3（用于生成 `Twitch.rsrc`）
- 无需安装 Adobe After Effects SDK 或旧版 Rez 工具

#### 编译步骤

在仓库根目录打开终端并运行：

```bash
chmod +x build_mac.sh
./build_mac.sh
```

默认输出同时包含 `arm64` 与 `x86_64` 的通用插件包 `dist/Twitch.plugin`，并自动执行本地 ad-hoc 签名以支持 Apple Silicon 加载。常用构建选项：

```bash
# 仅编译当前本机架构（构建更快）
./build_mac.sh --arch native

# 编译完成后自动安装到 MediaCore 公共插件目录
./build_mac.sh --install

# 若目标为不支持 AVX2 的老款 Intel Mac，可关闭 x86 AVX2 走标量回退
X86_SIMD_FLAGS="" ./build_mac.sh

# 使用开发者证书正式签名
CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)" ./build_mac.sh
```

---

## 目录结构

| 路径 | 说明 |
| :--- | :--- |
| `src/ae_abi.h` | 精简版 After Effects 双端 64 位 C ABI 结构体与常量定义 |
| `src/gen_pipl.py` | 生成 Windows `8BIM` 二进制 PiPL 与 macOS `.rsrc` 资源文件的脚本 |
| `src/twitch_pipl.rc` | Windows 资源脚本，将 PiPL 二进制嵌入 `.aex` |
| `src/twitch_params.h` | 全部参数控件定义、旧工程 ID 映射与按需签出逻辑（Windows GBK / macOS UTF-8） |
| `src/twitch_engine.h` | 无状态随机跳跃与 6 算子脉冲数学引擎 |
| `src/twitch_main.cpp` | 插件主入口、UI 联动、SmartFX PreRender 与渲染分发 |
| `src/twitch_gpu.h` / `src/twitch_gpu.cpp` | Windows CUDA / OpenCL 驱动加载、显存预算闸门与 5 阶段 GPU 管线调度 |
| `src/twitch_gpu_kernels.h` | Windows 内嵌 CUDA PTX 7.0 与 OpenCL C 1.2 核函数源码 |
| `src/twitch_gpu_metal.mm` | macOS 原生 Metal GPU 后端调度、显存闸门与管线管理 |
| `src/twitch_gpu_metal_kernels.h` | macOS 内嵌 Metal Shading Language（MSL）核函数源码 |
| `src/twitch_cpu.h` | 8/16/32bpc CPU 渲染管线、AVX2/NEON/标量 SIMD、Mixed-Radix FFT 与内存池 |
| `build.bat` | Windows 一键编译与链接 `dist\Twitch.aex` 的构建脚本 |
| `build_mac.sh` | macOS 一键编译 Universal Binary 与打包签名 `dist/Twitch.plugin` 的构建脚本 |
| `docs/architecture.md` | 底层架构与实现原理详细剖析文档 |

更多实现细节请参阅 [架构与实现原理剖析](docs/architecture.md)。

---

## 开源许可与双协议声明

Copyright (c) 2026 LUXU218.  
本项目采用 **GNU Affero General Public License v3.0（AGPL-3.0）+ 商业许可** 双协议模式发布：

- **开源协议（GNU AGPLv3）**：完整条款见 [LICENSE](LICENSE)。你可以在严格遵守 AGPLv3 的前提下免费使用、修改和分发本项目；任何基于本项目的分发版本、修改版本或通过网络提供的服务，都必须以 AGPLv3 协议公开完整对应的源代码，并保留原始版权与许可声明。
- **商业协议（Commercial License）**：详细说明见 [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)。如需在不公开对应源码的情况下进行闭源集成、商业软件/插件打包售卖、商业云渲染服务部署或其他不兼容 AGPLv3 的商业用途，必须事先联系版权方（[LUXU218](https://github.com/LUXU218)）获取书面商业授权。

> **免责与商标声明**：Adobe 与 After Effects 为 Adobe Inc. 的注册商标；Video Copilot 为 Video Copilot and Final Image Inc. 的商标。本项目为独立编写的开源技术复刻与兼容性研究实现，与上述公司无任何官方关联，亦不包含任何原版二进制文件或授权密钥。
