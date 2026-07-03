'''
Copyright (C) 2023 Pyogenics <https://www.github.com/Pyogenics>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
'''

'''
Minimal decoder for PVR v3 texture containers using the *uncompressed* pixel
formats WOTB ships (l8, rgba4444, rgba8888, rgb565). Compressed formats
(PVRTC/ETC/BC) are not supported and raise PVRReadError.

Returns the top mip level as (width, height, pixels) where pixels is a bytes
object of length width*height*4 in RGBA8 order, top row first.
'''
import struct


class PVRReadError(RuntimeError):
    pass


PVR3_MAGIC = 0x03525650  # 'PVR' + 3


def _channels(pixelFormatLo, pixelFormatHi):
    # Uncompressed formats encode 4 channel-name bytes + 4 bit-count bytes.
    names = struct.pack("<I", pixelFormatLo)
    bits = struct.pack("<I", pixelFormatHi)
    chans = []
    for i in range(4):
        c = names[i]
        b = bits[i]
        if c == 0:
            continue
        chans.append((chr(c), b))
    return chans  # low-order channel first (PVR convention)


def readPVR(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 52:
        raise PVRReadError("File too small for a PVR3 header")

    (version, flags, pfLo, pfHi, colourSpace, channelType,
     height, width, depth, numSurfaces, numFaces, mipCount,
     metaSize) = struct.unpack_from("<IIIIIIIIIIIII", data, 0)

    if version != PVR3_MAGIC:
        raise PVRReadError("Not a PVR v3 file")

    if pfHi == 0 and pfLo < 64:
        raise PVRReadError(f"Compressed PVR pixel format {pfLo} is unsupported")

    chans = _channels(pfLo, pfHi)
    bpp = sum(b for _, b in chans)
    if bpp not in (8, 16, 32):
        raise PVRReadError(f"Unsupported PVR bit depth {bpp}")

    offset = 52 + metaSize
    count = width * height
    need = count * (bpp // 8)
    if offset + need > len(data):
        raise PVRReadError("Truncated PVR pixel data")

    out = bytearray(count * 4)
    names = "".join(c for c, _ in chans)

    # NOTE: WOTB PVRs pack channels most-significant-first (red = high bits),
    # verified visually against the landscape colormap.
    if bpp == 8 and names == "l":
        # Luminance
        for i in range(count):
            v = data[offset + i]
            j = i * 4
            out[j] = v; out[j + 1] = v; out[j + 2] = v; out[j + 3] = 255
    elif bpp == 32 and names == "rgba":
        # r in the most significant byte -> memory order is a,b,g,r
        for i in range(count):
            s = offset + i * 4
            j = i * 4
            out[j] = data[s + 3]; out[j + 1] = data[s + 2]
            out[j + 2] = data[s + 1]; out[j + 3] = data[s]
    elif bpp == 16 and names == "rgba":
        # 4/4/4/4, high nibble = red
        for i in range(count):
            v = data[offset + i * 2] | (data[offset + i * 2 + 1] << 8)
            r = ((v >> 12) & 0xF) * 17
            g = ((v >> 8) & 0xF) * 17
            b = ((v >> 4) & 0xF) * 17
            a = (v & 0xF) * 17
            j = i * 4
            out[j] = r; out[j + 1] = g; out[j + 2] = b; out[j + 3] = a
    elif bpp == 16 and names == "rgb":
        # 5/6/5
        for i in range(count):
            v = data[offset + i * 2] | (data[offset + i * 2 + 1] << 8)
            r = ((v >> 11) & 0x1F) * 255 // 31
            g = ((v >> 5) & 0x3F) * 255 // 63
            b = (v & 0x1F) * 255 // 31
            j = i * 4
            out[j] = r; out[j + 1] = g; out[j + 2] = b; out[j + 3] = 255
    else:
        raise PVRReadError(f"Unsupported PVR format {names} @ {bpp}bpp")

    return width, height, bytes(out)
