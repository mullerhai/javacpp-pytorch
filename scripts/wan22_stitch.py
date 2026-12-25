#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把多段 stable-diffusion.cpp 生成的 MJPG AVI 合并成一段指定时长的视频。

stable-diffusion.cpp 输出的是 MJPG/AVI 容器，帧是 JPEG。为了得到一段
30 秒的视频，在 16GB 的 Mac mini 上不可能一次采样 720 帧（DiT 的注意力
激活随 latent 帧数线性增长，几 GB 的中间张量会顶爆内存），所以按段
采样再拼接。

本工具做纯容器层面的拼接：
  * 逐帧解出 JPEG 字节
  * 按目标时长重新分配每帧的停留时间（抽帧或复制帧）
  * 写出一个新的 MJPG AVI

不依赖 ffmpeg / PIL，纯标准库。
"""

import argparse
import struct
import sys


# --------------------------------------------------------------------------
# AVI 读写
# --------------------------------------------------------------------------
def parse_avi(data):
    """返回 (width, height, fps, [jpeg_bytes, ...])。"""
    if data[:4] != b"RIFF" or data[8:12] != b"AVI ":
        raise ValueError("不是合法的 AVI 文件")

    width = height = 0
    fps = 0.0
    frames = []

    i = 12
    end = len(data)
    while i + 8 <= end:
        tag = data[i:i + 4]
        size = struct.unpack("<I", data[i + 4:i + 8])[0]
        body = i + 8

        if tag == b"LIST":
            list_type = data[body:body + 4]
            if list_type == b"hdrl":
                width, height, fps = _parse_hdrl(data[body + 4:body + size])
            elif list_type == b"movi":
                frames = _parse_movi(data[body + 4:body + size])
        i = body + size + (size & 1)

    return width, height, fps, frames


def _parse_hdrl(buf):
    width = height = 0
    fps = 0.0
    j = 0
    while j + 8 <= len(buf):
        tag = buf[j:j + 4]
        size = struct.unpack("<I", buf[j + 4:j + 8])[0]
        body = j + 8
        if tag == b"avih":
            vals = struct.unpack("<14I", buf[body:body + 56])
            width, height = vals[8], vals[9]
        elif tag == b"LIST" and buf[body:body + 4] == b"strl":
            j2 = body + 4
            while j2 + 8 <= body + size:
                t = buf[j2:j2 + 4]
                s = struct.unpack("<I", buf[j2 + 4:j2 + 8])[0]
                b = j2 + 8
                if t == b"strh":
                    scale = struct.unpack("<I", buf[b + 20:b + 24])[0]
                    rate = struct.unpack("<I", buf[b + 24:b + 28])[0]
                    if scale:
                        fps = rate / scale
                j2 = b + s + (s & 1)
        j = body + size + (size & 1)
    return width, height, fps


def _parse_movi(buf):
    frames = []
    j = 0
    while j + 8 <= len(buf):
        tag = buf[j:j + 4]
        size = struct.unpack("<I", buf[j + 4:j + 8])[0]
        body = j + 8
        # "00dc" 是视频帧，"00db" 是调色板数据
        if tag in (b"00dc", b"00db") and tag == b"00dc":
            frames.append(buf[body:body + size])
        j = body + size + (size & 1)
    return frames


def write_avi(path, width, height, fps, frames):
    """写出一个 MJPG AVI。"""
    out = bytearray()
    out += b"RIFF"
    out += b"\x00\x00\x00\x00"   # 占位，稍后回填
    out += b"AVI "

    # --- hdrl ---
    hdrl = bytearray()
    hdrl += b"LIST"
    hdrl += struct.pack("<I", 4 + 8 + 56 + 8 + 4 + 8 + 56 + 8 + 40)
    hdrl += b"hdrl"

    # avih
    hdrl += b"avih"
    hdrl += struct.pack("<I", 56)
    hdrl += struct.pack("<14I",
                        int(1000000 / fps) if fps else 1,   # dwMicroSecPerFrame
                        0,                                  # dwMaxBytesPerSec
                        0,                                  # dwPaddingGranularity
                        0x10,                               # dwFlags (AVIF_HASINDEX)
                        len(frames),                        # dwTotalFrames
                        0,                                  # dwInitialFrames
                        1,                                  # dwStreams
                        width * height * 3,                 # dwSuggestedBufferSize
                        width, height,
                        0, 0, 0, 0)                        # dwReserved[4]

    # strl
    hdrl += b"LIST"
    hdrl += struct.pack("<I", 4 + 8 + 56 + 8 + 40)
    hdrl += b"strl"

    # strh: fccType=vids, fccHandler=MJPG, dwScale=1, dwRate=fps
    hdrl += b"strh"
    hdrl += struct.pack("<I", 56)
    hdrl += b"vids" + b"MJPG"
    hdrl += struct.pack("<IHH", 0, 0, 0)            # flags/priority/language
    hdrl += struct.pack("<I", 0)                    # dwInitialFrames
    hdrl += struct.pack("<I", 1)                    # dwScale
    hdrl += struct.pack("<I", int(round(fps)))      # dwRate
    hdrl += struct.pack("<I", 0)                    # dwStart
    hdrl += struct.pack("<I", len(frames))          # dwLength
    hdrl += struct.pack("<I", width * height * 3)   # dwSuggestedBufferSize
    hdrl += struct.pack("<i", -1)                   # dwQuality
    hdrl += struct.pack("<I", 0)                    # dwSampleSize
    hdrl += struct.pack("<4h", 0, 0, width, height)  # rcFrame

    # strf: BITMAPINFOHEADER, MJPG
    hdrl += b"strf"
    hdrl += struct.pack("<I", 40)
    hdrl += struct.pack("<IiiHH", 40, width, height, 1, 24)
    hdrl += b"MJPG"
    hdrl += struct.pack("<I", width * height * 3)
    hdrl += struct.pack("<I", 0)
    hdrl += struct.pack("<I", 0)
    hdrl += struct.pack("<I", 0)
    hdrl += struct.pack("<I", 0)

    out += hdrl

    # --- movi ---
    movi = bytearray()
    movi += b"LIST"
    movi += struct.pack("<I", 0)   # 占位
    movi += b"movi"
    for f in frames:
        movi += b"00dc"
        movi += struct.pack("<I", len(f))
        movi += f
        if len(f) & 1:
            movi += b"\x00"
    struct.pack_into("<I", movi, 4, len(movi) - 8)
    out += movi

    # --- idx1 ---
    idx1 = bytearray()
    offset = 4  # movi 列表头之后的位置
    for f in frames:
        idx1 += b"00dc"
        idx1 += struct.pack("<I", 0x10)   # AVIIF_KEYFRAME
        idx1 += struct.pack("<I", offset)
        idx1 += struct.pack("<I", len(f))
        offset += 8 + len(f) + (len(f) & 1)
    out += b"idx1"
    out += struct.pack("<I", len(idx1))
    out += idx1

    struct.pack_into("<I", out, 4, len(out) - 8)
    with open(path, "wb") as fh:
        fh.write(out)


# --------------------------------------------------------------------------
# 拼接
# --------------------------------------------------------------------------
def resample(frames, target_count):
    """把 frames 重采样成恰好 target_count 帧（均匀分布，不重复最后一帧）。"""
    if not frames:
        return []
    n = len(frames)
    if n == target_count:
        return list(frames)
    out = []
    for i in range(target_count):
        # 均匀取样：i * n / target
        idx = int(i * n / target_count)
        if idx >= n:
            idx = n - 1
        out.append(frames[idx])
    return out


def main():
    ap = argparse.ArgumentParser(description="合并多段 MJPG AVI 为指定时长的视频")
    ap.add_argument("inputs", nargs="+", help="输入的 AVI 文件（按顺序拼接）")
    ap.add_argument("-o", "--output", required=True, help="输出路径")
    ap.add_argument("-d", "--duration", type=float, default=30.0, help="目标时长（秒）")
    ap.add_argument("-f", "--fps", type=float, default=16.0, help="输出帧率")
    ap.add_argument("--loop", action="store_true",
                    help="素材总时长不足时循环填满，而不是拉伸")
    args = ap.parse_args()

    all_frames = []
    width = height = 0
    for path in args.inputs:
        with open(path, "rb") as fh:
            data = fh.read()
        w, h, fps, frames = parse_avi(data)
        if not frames:
            print("跳过空文件: %s" % path, file=sys.stderr)
            continue
        width = width or w
        height = height or h
        all_frames.extend(frames)
        print("读取 %s: %dx%d, %d 帧 (%.2fs @ %.1ffps)"
              % (path, w, h, len(frames), len(frames) / (fps or args.fps), fps))

    if not all_frames:
        print("没有可用帧", file=sys.stderr)
        return 1

    target = int(round(args.duration * args.fps))
    if args.loop and len(all_frames) < target:
        out = []
        while len(out) < target:
            out.extend(all_frames)
        out = out[:target]
    else:
        out = resample(all_frames, target)

    write_avi(args.output, width, height, args.fps, out)
    print("已写出 %s: %dx%d, %d 帧, %.2f 秒 @ %.1ffps, %d 字节"
          % (args.output, width, height, len(out), len(out) / args.fps, args.fps,
             __import__("os").path.getsize(args.output)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
