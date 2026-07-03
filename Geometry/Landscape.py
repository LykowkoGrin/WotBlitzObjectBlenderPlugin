'''
Copyright (C) 2023 Pyogenics <https://www.github.com/Pyogenics>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
'''

import struct
from math import isqrt

# DAVA stores heights as uint16 mapped linearly onto the landscape height range.
MAX_HEIGHT_VALUE = 65535.0


class HeightmapReadError(RuntimeError):
    pass


def _detile(raw, size, blockSize):
    '''
    DAVA stores the heightmap in square blocks (tiles). `raw` is the on-disk
    order: blocks row-major, pixels within a block row-major. Return a flat
    row-major grid. If blocks don't apply, return the data unchanged.
    '''
    if blockSize <= 1 or blockSize >= size or size % blockSize != 0:
        return list(raw)

    out = [0] * (size * size)
    blocksPerRow = size // blockSize
    idx = 0
    for by in range(blocksPerRow):
        for bx in range(blocksPerRow):
            for py in range(blockSize):
                gy = by * blockSize + py
                rowBase = gy * size + bx * blockSize
                for px in range(blockSize):
                    out[rowBase + px] = raw[idx]
                    idx += 1
    return out


def readHeightmap(path):
    '''
    Read a DAVA .heightmap file.

    Layout: uint32 size, uint32 blockSize, then size*size uint16 heights stored
    in blockSize x blockSize tiles (blocks row-major, pixels within block
    row-major). Returns (size, heights) with heights flattened row-major.
    '''
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 8:
        raise HeightmapReadError("Heightmap file too small")

    size, blockSize = struct.unpack_from("<2I", data, 0)
    if size <= 0 or 8 + size * size * 2 != len(data):
        # Header didn't match; fall back to deriving a square size.
        size = isqrt(max(0, (len(data) - 8) // 2))
        blockSize = 0
    if size <= 0:
        raise HeightmapReadError("Could not determine heightmap size")

    raw = struct.unpack_from("<%dH" % (size * size), data, 8)
    heights = _detile(raw, size, blockSize)
    return size, heights


def _sampleIndices(size, step):
    if step < 1:
        step = 1
    cols = list(range(0, size, step))
    if cols[-1] != size - 1:
        cols.append(size - 1)
    return cols


def buildLandscapeMesh(size, heights, bbox, step=1, flipV=True):
    '''
    Build a grid mesh from a heightmap.

    bbox = (minX, minY, minZ, maxX, maxY, maxZ). Returns (verts, faces, uvs).
    verts: list of (x, y, z); faces: list of quad index tuples; uvs: per-vertex (u, v).
    '''
    minX, minY, minZ, maxX, maxY, maxZ = bbox
    extentX = maxX - minX
    extentY = maxY - minY
    extentZ = maxZ - minZ
    denom = (size - 1) or 1

    indices = _sampleIndices(size, step)
    w = len(indices)

    verts = []
    uvs = []
    for gy in indices:
        fy = gy / denom
        y = minY + fy * extentY
        rowBase = gy * size
        for gx in indices:
            fx = gx / denom
            x = minX + fx * extentX
            h = heights[rowBase + gx]
            z = minZ + (h / MAX_HEIGHT_VALUE) * extentZ
            verts.append((x, y, z))
            uvs.append((fx, 1.0 - fy if flipV else fy))

    faces = []
    for r in range(w - 1):
        rowA = r * w
        rowB = rowA + w
        for c in range(w - 1):
            i = rowA + c
            faces.append((i, i + 1, rowB + c + 1, rowB + c))

    return verts, faces, uvs


def parseBBox(blob):
    '''Landscape bbox is stored as a 24-byte blob of 6 floats (min xyz, max xyz).'''
    if isinstance(blob, (bytes, bytearray)) and len(blob) >= 24:
        return struct.unpack_from("<6f", bytes(blob), 0)
    return (-1.0, -1.0, 0.0, 1.0, 1.0, 1.0)
