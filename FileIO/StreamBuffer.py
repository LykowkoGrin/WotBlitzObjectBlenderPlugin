'''
Copyright (C) 2023 Pyogenics <https://www.github.com/Pyogenics>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
'''

from struct import unpack, pack

# Utility class that provides a nice
# abstraction for common binary IO tasks
class StreamBuffer:
    def __init__(self, stream, endian="little"):
        self.stream = stream
        self.endian = endian

    '''
    io passthrough functions
    '''
    def tell(self):
        return self.stream.tell()

    def seek(self, offset, mode=0):
        self.stream.seek(offset, mode)

    def skip(self, count):
        self.stream.seek(count, 1)

    '''
    Int functions
    '''
    def readInt8(self, signed=True):
        value = self.stream.read(1)
        value = int.from_bytes(value, byteorder=self.endian, signed=signed)
        return value

    def readInt16(self, signed=True):
        value = self.stream.read(2)
        value = int.from_bytes(value, byteorder=self.endian, signed=signed)
        return value

    def readInt32(self, signed=True):
        value = self.stream.read(4)
        value = int.from_bytes(value, byteorder=self.endian, signed=signed)
        return value

    def readInt64(self, signed=True):
        value = self.stream.read(8)
        value = int.from_bytes(value, byteorder=self.endian, signed=signed)
        return value

    def writeInt8(self, value):
        binData = value.to_bytes(1, self.endian)
        self.stream.write(binData)

    def writeInt16(self, value):
        binData = value.to_bytes(2, self.endian)
        self.stream.write(binData)

    def writeInt32(self, value):
        binData = value.to_bytes(4, self.endian)
        self.stream.write(binData)

    def writeInt64(self, value):
        binData = value.to_bytes(8, self.endian)
        self.stream.write(binData)

    '''
    Decimal
    '''
    def readFloat(self):
        (value,) = unpack("<f", self.stream.read(4))
        return value

    def writeFloat(self, value):
        binData = bytearray(pack("<f", value))
        self.stream.write(binData)

    def readDouble(self):
        (value,) = unpack("<d", self.stream.read(8))
        return value

    def writeDouble(self, value):
        binData = bytearray(pack("<d", value))
        self.stream.write(binData)

    '''
    Composite decimal types (little endian float packs)
    '''
    def readFloats(self, count):
        return list(unpack("<" + "f" * count, self.stream.read(4 * count)))

    def readVector2(self):
        return tuple(self.readFloats(2))

    def readVector3(self):
        return tuple(self.readFloats(3))

    def readVector4(self):
        return tuple(self.readFloats(4))

    def readMatrix2(self):
        return self.readFloats(4)

    def readMatrix3(self):
        return self.readFloats(9)

    def readMatrix4(self):
        return self.readFloats(16)

    def readColor(self):
        # RGBA float color
        return tuple(self.readFloats(4))

    def readAABBox3(self):
        # min(x,y,z), max(x,y,z)
        return tuple(self.readFloats(6))

    '''
    String
    '''
    def readString(self, count):
        value = self.stream.read(count)
        return value.decode("utf-8", errors="replace")

    def writeString(self, value):
        binData = bytearray(value, "utf-8")
        self.stream.write(binData)

    '''
    Binary
    '''
    def readBytes(self, count):
        value = self.stream.read(count)
        return value

    def writeBytes(self, value):
        self.stream.write(value)
