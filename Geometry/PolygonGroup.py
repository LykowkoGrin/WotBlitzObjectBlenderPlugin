'''
Copyright (C) 2023 Pyogenics <https://www.github.com/Pyogenics>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
'''

from struct import unpack_from


class VertexTypes:
    VERTEX = 1 << 0
    NORMAL = 1 << 1
    COLOR = 1 << 2
    TEXCOORD0 = 1 << 3
    TEXCOORD1 = 1 << 4
    TEXCOORD2 = 1 << 5
    TEXCOORD3 = 1 << 6
    TANGENT = 1 << 7
    BINORMAL = 1 << 8
    HARD_JOINTINDEX = 1 << 9
    PIVOT4 = 1 << 10
    FLEXIBILITY = 1 << 12
    ANGLE_SIN_COS = 1 << 13
    JOINTINDEX = 1 << 14
    JOINTWEIGHT = 1 << 15
    CUBETEXCOORD0 = 1 << 16
    CUBETEXCOORD1 = 1 << 17
    CUBETEXCOORD2 = 1 << 18
    CUBETEXCOORD3 = 1 << 19


# Attribute layout table, in the exact packing order DAVA uses.
# (name, bit flag, byte size)
_ATTRIBUTE_LAYOUT = [
    ("VERTEX",          VertexTypes.VERTEX,          3 * 4),
    ("NORMAL",          VertexTypes.NORMAL,          3 * 4),
    ("COLOR",           VertexTypes.COLOR,           4),
    ("TEXCOORD0",       VertexTypes.TEXCOORD0,       2 * 4),
    ("TEXCOORD1",       VertexTypes.TEXCOORD1,       2 * 4),
    ("TEXCOORD2",       VertexTypes.TEXCOORD2,       2 * 4),
    ("TEXCOORD3",       VertexTypes.TEXCOORD3,       2 * 4),
    ("TANGENT",         VertexTypes.TANGENT,         3 * 4),
    ("BINORMAL",        VertexTypes.BINORMAL,        3 * 4),
    ("HARD_JOINTINDEX", VertexTypes.HARD_JOINTINDEX, 4),
    ("CUBETEXCOORD0",   VertexTypes.CUBETEXCOORD0,   3 * 4),
    ("CUBETEXCOORD1",   VertexTypes.CUBETEXCOORD1,   3 * 4),
    ("CUBETEXCOORD2",   VertexTypes.CUBETEXCOORD2,   3 * 4),
    ("CUBETEXCOORD3",   VertexTypes.CUBETEXCOORD3,   3 * 4),
    ("PIVOT4",          VertexTypes.PIVOT4,          4 * 4),
    ("FLEXIBILITY",     VertexTypes.FLEXIBILITY,     4),
    ("ANGLE_SIN_COS",   VertexTypes.ANGLE_SIN_COS,   2 * 4),
    ("JOINTINDEX",      VertexTypes.JOINTINDEX,      4 * 4),
    ("JOINTWEIGHT",     VertexTypes.JOINTWEIGHT,     4 * 4),
]


class VertexFormat:
    '''
    Resolves the byte offset (within a vertex) of each present attribute and the
    total vertex stride, from the vertexFormat bit flags.
    Offset is -1 when the attribute is absent.
    '''
    def __init__(self, fmt):
        self.fmt = fmt
        self.offsets = {}
        stride = 0
        for name, bit, size in _ATTRIBUTE_LAYOUT:
            if fmt & bit:
                self.offsets[name] = stride
                stride += size
            else:
                self.offsets[name] = -1
        self.stride = stride

    def has(self, name):
        return self.offsets.get(name, -1) > -1

    def offset(self, name):
        return self.offsets.get(name, -1)


class PrimitiveTypes:
    TRIANGLELIST = 1
    TRIANGLESTRIP = 2
    LINELIST = 10


class PolygonGroup:
    def __init__(self, polyGroup):
        self.id = int.from_bytes(polyGroup["#id"], "little")
        self.cubeTextureCoordCount = polyGroup.get("cubeTextureCoordCount", 0)
        self.textureCoordCount = polyGroup.get("textureCoordCount", 0)
        self.primitiveType = polyGroup["rhi_primitiveType"]
        self.primitiveCount = polyGroup.get("primitiveCount", 0)
        self.vertexCount = polyGroup["vertexCount"]

        self.format = VertexFormat(polyGroup["vertexFormat"])

        # Decoded vertex attributes
        self.vertices = []          # list of (x, y, z)
        self.normals = []           # list of (x, y, z)
        self.colors = []            # list of (r, g, b, a) floats 0..1
        self.uvs = []               # list of channels, each a list of (u, v)
        self.tangents = []          # list of (x, y, z)
        self.binormals = []         # list of (x, y, z)
        self.jointIndices = []      # list of (i0, i1, i2, i3)
        self.jointWeights = []      # list of (w0, w1, w2, w3)
        self.hardJointIndices = []  # list of int

        self._parseVertices(polyGroup["vertices"])
        self._parseIndices(
            polyGroup["indices"],
            polyGroup["indexFormat"],
            polyGroup["indexCount"],
        )

    def _parseVertices(self, data):
        fmt = self.format
        stride = fmt.stride
        count = self.vertexCount

        oVert = fmt.offset("VERTEX")
        oNorm = fmt.offset("NORMAL")
        oCol = fmt.offset("COLOR")
        oTan = fmt.offset("TANGENT")
        oBin = fmt.offset("BINORMAL")
        oHard = fmt.offset("HARD_JOINTINDEX")
        oJI = fmt.offset("JOINTINDEX")
        oJW = fmt.offset("JOINTWEIGHT")

        # Texture coordinate channels present
        uvOffsets = []
        for i in range(4):
            o = fmt.offset(f"TEXCOORD{i}")
            if o > -1:
                uvOffsets.append(o)
        self.uvs = [[] for _ in uvOffsets]

        for v in range(count):
            base = v * stride
            if oVert > -1:
                self.vertices.append(unpack_from("<3f", data, base + oVert))
            if oNorm > -1:
                self.normals.append(unpack_from("<3f", data, base + oNorm))
            if oCol > -1:
                r, g, b, a = unpack_from("<4B", data, base + oCol)
                self.colors.append((r / 255.0, g / 255.0, b / 255.0, a / 255.0))
            if oTan > -1:
                self.tangents.append(unpack_from("<3f", data, base + oTan))
            if oBin > -1:
                self.binormals.append(unpack_from("<3f", data, base + oBin))
            if oHard > -1:
                (hard,) = unpack_from("<I", data, base + oHard)
                self.hardJointIndices.append(hard)
            if oJI > -1:
                self.jointIndices.append(unpack_from("<4I", data, base + oJI))
            if oJW > -1:
                self.jointWeights.append(unpack_from("<4f", data, base + oJW))
            for ch, o in enumerate(uvOffsets):
                self.uvs[ch].append(unpack_from("<2f", data, base + o))

    def _parseIndices(self, data, indexFormat, indexCount):
        # 0 = uint16, 1 = uint32
        self.indices = []
        if indexFormat == 0:
            self.indices = list(unpack_from("<" + "H" * indexCount, data, 0))
        elif indexFormat == 1:
            self.indices = list(unpack_from("<" + "I" * indexCount, data, 0))

    '''
    Primitive builders: line list, triangle list, triangle strip.
    '''
    def getTriangleList(self):
        faces = []
        idx = self.indices
        for i in range(0, len(idx) - 2, 3):
            faces.append((idx[i], idx[i + 1], idx[i + 2]))
        return faces

    def getTriangleStrip(self):
        # Convert strip -> list with correct alternating winding, dropping
        # degenerate triangles (used as stitches between strips).
        faces = []
        idx = self.indices
        for i in range(2, len(idx)):
            a, b, c = idx[i - 2], idx[i - 1], idx[i]
            if a == b or b == c or a == c:
                continue
            if i % 2 == 0:
                faces.append((a, b, c))
            else:
                faces.append((a, c, b))
        return faces

    def getLineList(self):
        edges = []
        idx = self.indices
        for i in range(0, len(idx) - 1, 2):
            edges.append((idx[i], idx[i + 1]))
        return edges

    def getFaces(self):
        if self.primitiveType == PrimitiveTypes.TRIANGLELIST:
            return self.getTriangleList(), []
        elif self.primitiveType == PrimitiveTypes.TRIANGLESTRIP:
            return self.getTriangleStrip(), []
        elif self.primitiveType == PrimitiveTypes.LINELIST:
            return [], self.getLineList()
        return [], []
