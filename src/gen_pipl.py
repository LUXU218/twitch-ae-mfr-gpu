# 生成与原版 AE 插件二进制字节序完全一致的 PiPL 资源
# - Windows 模式（默认，与原版完全兼容）:
#     py src/gen_pipl.py [subvers=25] [out_path=src/twitch_pipl.bin]
# - macOS 模式（生成标准 Classic Mac Data-Fork .rsrc 资源文件，含 mi64 + ma64 双架构入口）:
#     python3 src/gen_pipl.py --mac [subvers=25] [out_path=build/Twitch.rsrc]
import os
import struct
import sys

# 必须与 twitch_main.cpp 的 kPluginVersion / kOutFlags / kOutFlags2 逐比特一致
kPluginVersion = 0x00100000  # 2.0.0
kOutFlags      = 0x06080206  # WIDE_TIME | NON_PARAM_VARY | I_EXPAND_BUFFER | SEND_UPDATE_PARAMS_UI | DEEP_COLOR | USE_OUTPUT_EXTENT
kOutFlags2     = 0x0A001408  # THREADED_RENDERING | GPU_RENDER_F32 | FLOAT_COLOR | SMART_RENDER | GROUP_COLLAPSED


def fourcc_le(s: str) -> bytes:
    assert len(s) == 4
    return s.encode("ascii")[::-1]


def fourcc_be(s: str) -> bytes:
    assert len(s) == 4
    return s.encode("ascii")


def pad4(b: bytes) -> bytes:
    rem = len(b) % 4
    return b + (b"\x00" * ((4 - rem) % 4))


def pascal_str_raw(s: str) -> bytes:
    raw = s.encode("ascii")
    assert len(raw) < 256
    return bytes([len(raw)]) + raw


def pascal_str_padded4(s: str) -> bytes:
    return pad4(pascal_str_raw(s))


def cstr_padded4(s: str) -> bytes:
    return pad4(s.encode("ascii") + b"\x00")


def make_prop_le(key: str, data: bytes, prop_id: int = 0) -> bytes:
    hdr = struct.pack("<4s4sII", fourcc_le("8BIM"), fourcc_le(key), prop_id, len(data))
    return hdr + pad4(data)


def make_prop_be(key: str, data: bytes, prop_id: int = 0) -> bytes:
    # macOS PiPL 规范：header 中的 length 字段记录未填充的实际字节数，随后 payload 填充至 4 字节对齐
    hdr = struct.pack(">4s4sII", fourcc_be("8BIM"), fourcc_be(key), prop_id, len(data))
    return hdr + pad4(data)


def build_pipl(subvers: int = 25) -> bytes:
    """生成 Windows x64 .rrc 兼容的二进制 PiPL（与原版逐字节一致）"""
    props = [
        make_prop_le("kind", fourcc_le("eFKT")),
        make_prop_le("name", pascal_str_padded4("Twitch")),
        make_prop_le("catg", pascal_str_padded4("Video Copilot")),
        make_prop_le("8664", cstr_padded4("EntryPointFunc")),
        # eSVR=13.25：AE 2022~2027 保留 MFR bit 27 (0x1800943E8: cmp cx, 19h) 无黄色感叹号，且实测兼容 AE 2020~2027
        make_prop_le("eSVR", struct.pack("<HH", 13, subvers)),
        make_prop_le("ePVR", struct.pack("<I", 2)),               # AE_PiPL_Version 2.0
        make_prop_le("eVER", struct.pack("<I", kPluginVersion)),
        make_prop_le("eINF", struct.pack("<H", 0)),               # AE_Effect_Info_Flags
        make_prop_le("eGLO", struct.pack("<I", kOutFlags)),
        make_prop_le("eGL2", struct.pack("<I", kOutFlags2)),
        # MatchName 保持 "Videocopilot Twitch" 以无缝兼容原版 .aep 工程
        make_prop_le("eMNA", pascal_str_padded4("Videocopilot Twitch")),
        make_prop_le("aeFL", struct.pack("<I", 0)),
    ]

    # Windows .rrc 兼容头：uint16(1) + uint32(version=0) + uint32(prop_count)
    header = struct.pack("<HII", 1, 0, len(props))
    return header + b"".join(props)


def build_pipl_macos(subvers: int = 25) -> bytes:
    """生成 macOS 大端二进制 PiPL 载荷（同时声明 CodeMacIntel64 'mi64' 与 CodeMacARM64 'ma64'）"""
    props = [
        make_prop_be("kind", fourcc_be("eFKT")),
        make_prop_be("name", pascal_str_raw("Twitch")),
        make_prop_be("catg", pascal_str_raw("Video Copilot")),
        make_prop_be("mi64", pascal_str_raw("EntryPointFunc")),
        make_prop_be("ma64", pascal_str_raw("EntryPointFunc")),
        make_prop_be("eSVR", struct.pack(">HH", 13, subvers)),
        make_prop_be("ePVR", struct.pack(">HH", 2, 0)),           # AE_PiPL_Version 2.0 (major=2, minor=0)
        make_prop_be("eVER", struct.pack(">I", kPluginVersion)),
        make_prop_be("eINF", struct.pack(">H", 0)),               # AE_Effect_Info_Flags
        make_prop_be("eGLO", struct.pack(">I", kOutFlags)),
        make_prop_be("eGL2", struct.pack(">I", kOutFlags2)),
        make_prop_be("eMNA", pascal_str_raw("Videocopilot Twitch")),
        make_prop_be("aeFL", struct.pack(">I", 0)),
    ]

    # macOS PiPL 无 Windows 2 字节保留头：直接从 uint32(version=0) + uint32(prop_count) 开始
    header = struct.pack(">II", 0, len(props))
    return header + b"".join(props)


def pack_macos_rsrc(res_type: bytes, res_id: int, payload: bytes) -> bytes:
    """将单个资源封装为标准 Classic Mac Data-Fork Resource File (.rsrc)"""
    assert len(res_type) == 4
    data_offset = 256
    data_section = struct.pack(">I", len(payload)) + payload
    data_length = len(data_section)
    map_offset = data_offset + data_length

    # Resource Map:
    # - 16B header copy
    # - 4B handle to next resource map (0)
    # - 2B file ref number (0)
    # - 2B resource file attributes (0)
    # - 2B offset from start of map to type list (= 28)
    # - 2B offset from start of map to name list (= 28 + 2 + 8 + 12 = 50)
    type_list_offset = 28
    ref_list_offset = 2 + 8  # 相对于 type list 起点
    name_list_offset = type_list_offset + ref_list_offset + 12

    type_list = struct.pack(">H4sHH", 0, res_type, 0, ref_list_offset)
    # Reference entry: int16 res_id, uint16 name_offset (0xFFFF=无名), uint32 (attrs<<24 | data_off), uint32 handle(0)
    ref_list = struct.pack(">hHII", res_id, 0xFFFF, 0, 0)

    map_tail = struct.pack(">IHHHH", 0, 0, 0, type_list_offset, name_list_offset) + type_list + ref_list
    map_length = 16 + len(map_tail)

    file_hdr = struct.pack(">IIII", data_offset, map_offset, data_length, map_length)
    padded_hdr = file_hdr + (b"\x00" * (data_offset - len(file_hdr)))
    return padded_hdr + data_section + file_hdr + map_tail


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    args = sys.argv[1:]
    mac_mode = False

    filtered = []
    for a in args:
        if a in ("--mac", "--macos", "--rsrc"):
            mac_mode = True
        else:
            filtered.append(a)

    subvers = 25
    out_path = os.path.join(here, "Twitch.rsrc" if mac_mode else "twitch_pipl.bin")
    if len(filtered) >= 1:
        subvers = int(filtered[0])
    if len(filtered) >= 2:
        out_path = filtered[1]

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    if mac_mode:
        pipl_blob = build_pipl_macos(subvers)
        rsrc_blob = pack_macos_rsrc(b"PiPL", 16000, pipl_blob)
        with open(out_path, "wb") as f:
            f.write(rsrc_blob)
        print(f"Generated macOS .rsrc: {out_path} (eSVR=13.{subvers}, pipl={len(pipl_blob)}B, rsrc={len(rsrc_blob)}B)")
    else:
        blob = build_pipl(subvers)
        with open(out_path, "wb") as f:
            f.write(blob)
        print(f"Generated {out_path} (eSVR=13.{subvers}, {len(blob)} bytes)")
