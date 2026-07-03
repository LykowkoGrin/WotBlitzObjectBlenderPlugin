'''
Copyright (C) 2023 Pyogenics <https://www.github.com/Pyogenics>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
'''

from .KA import readKA

'''
Errors
'''
class SC2ReadError(RuntimeError): pass
class SC2WriteError(RuntimeError): pass


class SC2Scene:
    '''
    Parsed representation of a DAVA SceneFileV2 (.sc2) file.

    dataNodes : list of keyed archives (NMaterial, ParticleEmitterNode, ...)
    hierarchy : list of root Entity keyed archives (each may have a nested
                '#hierarchy' list of child entities and a 'components' dict)
    materialsById : { uint64 id -> NMaterial node } convenience index
    '''
    def __init__(self, version, dataNodes, hierarchy, sceneComponents):
        self.version = version
        self.dataNodes = dataNodes
        self.hierarchy = hierarchy
        self.sceneComponents = sceneComponents

        self.materialsById = {}
        for node in dataNodes:
            if not isinstance(node, dict):
                continue
            if node.get("##name") == "NMaterial" and "#id" in node:
                self.materialsById[idToInt(node["#id"])] = node


def idToInt(value):
    '''
    Node ids are stored as 8 byte little-endian blobs; references to them
    (rb.datasource, rb.nmatname, parentMaterialKey) are plain integers.
    '''
    if isinstance(value, (bytes, bytearray)):
        return int.from_bytes(value, "little")
    return value


'''
SC2 reader
'''
def readSC2(stream):
    if stream.readBytes(4) != b"SFV2":
        raise SC2ReadError("Invalid magic string, expected 'SFV2'")

    version = stream.readInt32(False)
    nodeCount = stream.readInt32(False)

    # Version tags: a keyed archive whose contents don't affect the model.
    readKA(stream)

    # Descriptor: uint32 size followed by that many bytes.
    descriptorSize = stream.readInt32(False)
    stream.readBytes(descriptorSize)

    # Body: version 2 keyed archive holding the whole scene.
    body = readKA(stream)

    dataNodes = body.get("#dataNodes", [])
    hierarchy = body.get("#hierarchy", [])
    sceneComponents = body.get("#sceneComponents", {})

    if not isinstance(dataNodes, list):
        dataNodes = []
    if not isinstance(hierarchy, list):
        hierarchy = []

    return SC2Scene(version, dataNodes, hierarchy, sceneComponents)


'''
SC2 writer (not implemented)
'''
def writeSC2(stream): pass
