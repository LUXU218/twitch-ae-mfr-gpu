# 生成与原版 Windows x64 AE 插件二进制字节序完全一致的 PiPL 资源 (twitch_pipl.bin)
import os, struct, sys

def fourcc_le(s: str) -> bytes:
    assert len(s) == 4
    return s.encode("ascii")[::-1]

def pad4(b: bytes) -> bytes:
    rem = len(b) % 4
    return b + (b"\x00" * ((4 - rem) % 4))

def pascal_str_padded4(s: str) -> bytes:
    raw = s.encode("ascii")
    assert len(raw) < 256
    return pad4(bytes([len(raw)]) + raw)

def cstr_padded4(s: str) -> bytes:
    return pad4(s.encode("ascii") + b"\x00")

def make_prop(key: str, data: bytes, prop_id: int = 0) -> bytes:
    hdr = struct.pack("<4s4sII", fourcc_le("8BIM"), fourcc_le(key), prop_id, len(data))
    return hdr + pad4(data)

def build_pipl(subvers: int = 25) -> bytes:
    # 必须与 twitch_main.cpp 的 kPluginVersion / kOutFlags / kOutFlags2 逐比特一致
    kPluginVersion = 0x00100000  # 2.0.0
    kOutFlags      = 0x06080206  # WIDE_TIME | NON_PARAM_VARY | I_EXPAND_BUFFER | SEND_UPDATE_PARAMS_UI | DEEP_COLOR | USE_OUTPUT_EXTENT
    kOutFlags2     = 0x0A001408  # THREADED_RENDERING | GPU_RENDER_F32 | FLOAT_COLOR | SMART_RENDER | GROUP_COLLAPSED

    props = [
        make_prop("kind", fourcc_le("eFKT")),
        make_prop("name", pascal_str_padded4("Twitch")),
        make_prop("catg", pascal_str_padded4("Video Copilot")),
        make_prop("8664", cstr_padded4("EntryPointFunc")),
        # eSVR=13.25：AE 2022~2027 保留 MFR bit 27 (0x1800943E8: cmp cx, 19h) 无黄色感叹号，且实测兼容 AE 2020~2027
        make_prop("eSVR", struct.pack("<HH", 13, subvers)),
        make_prop("ePVR", struct.pack("<I", 2)),               # AE_PiPL_Version 2.0
        make_prop("eVER", struct.pack("<I", kPluginVersion)),
        make_prop("eINF", struct.pack("<H", 0)),               # AE_Effect_Info_Flags
        make_prop("eGLO", struct.pack("<I", kOutFlags)),
        make_prop("eGL2", struct.pack("<I", kOutFlags2)),
        # MatchName 保持 "Videocopilot Twitch" 以无缝兼容原版 .aep 工程
        make_prop("eMNA", pascal_str_padded4("Videocopilot Twitch")),
        make_prop("aeFL", struct.pack("<I", 0)),
    ]

    # Windows .rrc 兼容头：uint16(1) + uint32(version=0) + uint32(prop_count)
    header = struct.pack("<HII", 1, 0, len(props))
    return header + b"".join(props)

if __name__ == "__main__":
    subvers = 25
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(here, "twitch_pipl.bin")
    args = sys.argv[1:]
    if len(args) >= 1:
        subvers = int(args[0])
    if len(args) >= 2:
        out_path = args[1]
    blob = build_pipl(subvers)
    with open(out_path, "wb") as f:
        f.write(blob)
    print(f"Generated {out_path} (eSVR=13.{subvers}, {len(blob)} bytes)")
