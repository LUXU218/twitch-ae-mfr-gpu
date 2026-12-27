#pragma once
// 双原生 GPU 后端接口（CUDA PTX + OpenCL C，MFR 并发线程安全）

#include "ae_abi.h"
#include "twitch_engine.h"

namespace twitch_gpu {

// 在 PF_Cmd_GPU_DEVICE_SETUP 中调用：初始化设备、编译缓存核函数并写入 extra->output->gpu_data
PF_Err SetupGPUDevice(PF_InData* in_data, PF_OutData* out_data, PF_GPUDeviceSetupExtra* extra);

// 在 PF_Cmd_GPU_DEVICE_SETDOWN 中调用：释放该设备的模块/程序与核函数池
PF_Err SetdownGPUDevice(PF_InData* in_data, PF_OutData* out_data, PF_GPUDeviceSetdownExtra* extra);

// 在 PF_Cmd_SMART_PRE_RENDER 中调用：结合当前设备实时可用显存评估该帧是否安全走 GPU（显存不足时返回 false，AE 自动无缝回退 CPU）
bool CanRenderFrameOnGPU(
    void* gpu_data,
    int32_t in_w, int32_t in_h,
    int32_t out_w, int32_t out_h,
    const twitch::TwitchFrameState& state);

// 在 PF_Cmd_SMART_RENDER_GPU 中调用：全管线驻留显存执行 5 阶段 Twitch 渲染
PF_Err RenderTwitchGPU(
    PF_InData* in_data,
    const PF_SmartRenderExtra* extra,
    PF_EffectWorld* input_world,
    PF_EffectWorld* output_world,
    const twitch::TwitchFrameState& state);

} // namespace twitch_gpu
