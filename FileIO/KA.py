'''
Copyright (C) 2023 Pyogenics <https://www.github.com/Pyogenics>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
'''

from io import BytesIO

from .StreamBuffer import StreamBuffer

'''
Errors
'''
class KAReadError(RuntimeError): pass
class KAWriteError(RuntimeError): pass

'''
KeyedArchive versions
'''
KA_VERSION_1        = 0x0001  # inline key/value pairs
KA_VERSION_2        = 0x0002  # fast name (string) table + pairs
KA_VERSION_INHERIT  = 0x0102  # 258: descendant archive, uses parent string table
KA_VERSION_EMPTY    = 0xFF02  # empty archive

'''
VariantType data type ids
'''
class Types:
    NONE = 0
    BOOLEAN = 1
    INT32 = 2
    FLOAT = 3
    STRING = 4
    WIDE_STRING = 5
    BYTE_ARRAY = 6
    UINT32 = 7
    KEYED_ARCHIVE = 8
    INT64 = 9
    UINT64 = 10
    VECTOR2 = 11
    VECTOR3 = 12
    VECTOR4 = 13
    MATRIX2 = 14
    MATRIX3 = 15
    MATRIX4 = 16
    COLOR = 17
    FASTNAME = 18
    AABBOX3 = 19
    FILEPATH = 20
    FLOAT64 = 21
    INT8 = 22
    UINT8 = 23
    INT16 = 24
    UINT16 = 25
    ARRAY = 27
    TRANSFORM = 29

# Types whose value is a string. In a version 2/258 archive these are stored as
# a uint32 index into the fast name (string) table; in a version 1 archive they
# are stored inline as (uint32 length, utf-8 bytes).
_STRING_TYPES = (Types.STRING, Types.WIDE_STRING, Types.FASTNAME, Types.FILEPATH)


'''
Value reader

stringTable: dict[int -> str] when reading inside a v2/258 archive, else None.
'''
def readValue(stream, valueType, stringTable):
    if valueType == Types.NONE:
        return None
    elif valueType == Types.BOOLEAN:
        return bool(stream.readInt8(False))
    elif valueType == Types.INT32:
        return stream.readInt32()
    elif valueType == Types.FLOAT:
        return stream.readFloat()
    elif valueType in _STRING_TYPES:
        if stringTable is not None:
            return stringTable[stream.readInt32(False)]
        length = stream.readInt32(False)
        return stream.readString(length)
    elif valueType == Types.BYTE_ARRAY:
        length = stream.readInt32(False)
        return stream.readBytes(length)
    elif valueType == Types.UINT32:
        return stream.readInt32(False)
    elif valueType == Types.KEYED_ARCHIVE:
        length = stream.readInt32(False)
        buffer = StreamBuffer(BytesIO(stream.readBytes(length)))
        # Nested archives may reference the parent's string table
        return readKA(buffer, stringTable)
    elif valueType == Types.INT64:
        return stream.readInt64()
    elif valueType == Types.UINT64:
        return stream.readInt64(False)
    elif valueType == Types.VECTOR2:
        return stream.readVector2()
    elif valueType == Types.VECTOR3:
        return stream.readVector3()
    elif valueType == Types.VECTOR4:
        return stream.readVector4()
    elif valueType == Types.MATRIX2:
        return stream.readMatrix2()
    elif valueType == Types.MATRIX3:
        return stream.readMatrix3()
    elif valueType == Types.MATRIX4:
        return stream.readMatrix4()
    elif valueType == Types.COLOR:
        return stream.readColor()
    elif valueType == Types.AABBOX3:
        return stream.readAABBox3()
    elif valueType == Types.FLOAT64:
        return stream.readDouble()
    elif valueType == Types.INT8:
        return stream.readInt8()
    elif valueType == Types.UINT8:
        return stream.readInt8(False)
    elif valueType == Types.INT16:
        return stream.readInt16()
    elif valueType == Types.UINT16:
        return stream.readInt16(False)
    elif valueType == Types.ARRAY:
        length = stream.readInt32(False)
        array = []
        for _ in range(length):
            elementType = stream.readInt8(False)
            array.append(readValue(stream, elementType, stringTable))
        return array
    elif valueType == Types.TRANSFORM:
        # position(3) + scale(3) + rotation quaternion(4). Not present in the
        # sample files; kept for completeness.
        return {
            "translation": stream.readVector3(),
            "scale": stream.readVector3(),
            "rotation": stream.readVector4(),
        }
    else:
        raise KAReadError(f"Unknown VariantType id: {valueType}")


'''
KA readers
'''
def _readHeaderMagic(stream):
    magic = stream.readBytes(2)
    if magic != b"KA":
        raise KAReadError(f"Invalid KA magic string: {magic!r}")


def readKA1Body(stream):
    count = stream.readInt32(False)
    archive = {}
    for _ in range(count):
        keyType = stream.readInt8(False)
        key = readValue(stream, keyType, None)
        valueType = stream.readInt8(False)
        value = readValue(stream, valueType, None)
        archive[key] = value
    return archive


def readKA2Body(stream):
    fastNameCount = stream.readInt32(False)

    names = []
    for _ in range(fastNameCount):
        length = stream.readInt16(False)
        names.append(stream.readString(length))

    stringTable = {}
    for i in range(fastNameCount):
        stringId = stream.readInt32(False)
        stringTable[stringId] = names[i]

    count = stream.readInt32(False)
    archive = {}
    for _ in range(count):
        key = stringTable[stream.readInt32(False)]
        valueType = stream.readInt8(False)
        value = readValue(stream, valueType, stringTable)
        archive[key] = value
    return archive


def readKAInheritBody(stream, parentStringTable):
    if parentStringTable is None:
        raise KAReadError("Descendant archive (0x0102) without a parent string table")

    count = stream.readInt32(False)
    archive = {}
    for _ in range(count):
        key = parentStringTable[stream.readInt32(False)]
        valueType = stream.readInt8(False)
        value = readValue(stream, valueType, parentStringTable)
        archive[key] = value
    return archive


def readKA(stream, parentStringTable=None):
    '''
    Read a KeyedArchive, auto-detecting its version.

    parentStringTable is only used by descendant (0x0102) archives.
    '''
    _readHeaderMagic(stream)
    version = stream.readInt16(False)

    if version == KA_VERSION_1:
        return readKA1Body(stream)
    elif version == KA_VERSION_2:
        return readKA2Body(stream)
    elif version == KA_VERSION_INHERIT:
        return readKAInheritBody(stream, parentStringTable)
    elif version == KA_VERSION_EMPTY:
        return {}
    else:
        raise KAReadError(f"Unknown KA version: {version:#06x}")


# Backwards compatible aliases
def readKA1(stream):
    return readKA(stream)


'''
Helpers for typed material property blobs

Material `properties` are stored as byte arrays where the first byte is the
VariantType id followed by the packed value.
'''
def decodeTypedBlob(blob):
    if not blob:
        return None
    buffer = StreamBuffer(BytesIO(blob))
    valueType = buffer.readInt8(False)
    return readValue(buffer, valueType, None)


'''
KA writers (not implemented)
'''
def writeKA(stream): pass
