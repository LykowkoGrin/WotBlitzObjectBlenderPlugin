'''
Copyright (C) 2023 Pyogenics <https://www.github.com/Pyogenics>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
'''

bl_info = {
    "name": "DAVA Scene File format",
    "description": "Support for DAVA framework scene files (World of Tanks Blitz .sc2/.scg)",
    "author": "Pyogenics, https://www.github.com/Pyogenics",
    "version": (2, 0, 0),
    "blender": (3, 6, 0),
    "location": "File > Import-Export",
    "doc_url": "https://github.com/Pyogenics/WOTBSCPGFormat",
    "tracker_url": "https://github.com/Pyogenics/SCPG-reverse-engineering/issues",
    "category": "Import-Export"
}

import os

import bpy
from bpy.types import Operator
from bpy.props import StringProperty, BoolProperty, IntProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper
from mathutils import Matrix, Quaternion

from .FileIO.StreamBuffer import StreamBuffer
from .FileIO.SCG import readSCG
from .FileIO.SC2 import readSC2, idToInt
from .FileIO.PVR import readPVR, PVRReadError
from .Geometry.PolygonGroup import PolygonGroup, PrimitiveTypes
from .Geometry.Landscape import readHeightmap, buildLandscapeMesh, parseBBox


# Material texture slot name heuristics (base color first, then normal)
ALBEDO_SLOTS = (
    "basecolormap", "albedo", "colortexture", "tiletexture0", "texture0",
    "diffusetexture", "basecolortexture", "basetexture",
)
NORMAL_SLOTS = ("basenormalmap", "normalmap", "normaltexture", "bumptexture")

# Image formats Blender can load directly, plus .pvr which we decode ourselves.
LOADABLE_EXTS = (".png", ".tga", ".dds", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
IMAGE_EXTS = LOADABLE_EXTS + (".pvr",)

# Shaders/flags that indicate alpha-cutout foliage (trees, bushes, grass)
FOLIAGE_FX_HINTS = ("speedtree", "spherical", "grass", "leaf", "foliage",
                    "tree", "vegetation", "alphatest")


'''
Scene builder: turns a parsed SC2 scene + SCG geometry into Blender data.
'''
class DAVASceneBuilder:
    def __init__(self, scene, polyRaw, options, mapRoot=""):
        self.scene = scene
        self.polyRaw = polyRaw          # id -> raw polygon group archive
        self.options = options
        self.mapRoot = mapRoot          # folder containing the .sc2 (for relative paths)

        self._polyGroups = {}           # id -> PolygonGroup (parsed lazily)
        self._meshCache = {}            # id -> bpy mesh datablock
        self._matCache = {}             # material id -> bpy material
        self._imageCache = {}           # tex path -> bpy image
        self._folderCache = {}          # folder -> listdir cache

        self.stats = {"objects": 0, "meshes": 0, "empties": 0, "materials": 0,
                      "landscapes": 0, "images": 0}

    # ---- geometry ----
    def getPolygonGroup(self, gid):
        if gid in self._polyGroups:
            return self._polyGroups[gid]
        raw = self.polyRaw.get(gid)
        pg = None
        if raw is not None:
            try:
                pg = PolygonGroup(raw)
            except Exception as e:
                print(f"DAVA: failed to parse polygon group {gid}: {e}")
        self._polyGroups[gid] = pg
        return pg

    def getMesh(self, gid):
        if gid in self._meshCache:
            return self._meshCache[gid]
        pg = self.getPolygonGroup(gid)
        if pg is None:
            self._meshCache[gid] = None
            return None

        mesh = bpy.data.meshes.new(f"pg_{gid}")
        faces, edges = pg.getFaces()
        try:
            mesh.from_pydata(pg.vertices, edges, faces)
            # validate() drops faces with out-of-range indices; without it a
            # later custom-normals call reads out of bounds and hard-crashes
            # Blender (EXCEPTION_ACCESS_VIOLATION).
            mesh.validate(verbose=False, clean_customdata=False)
            mesh.update()
        except Exception as e:
            print(f"DAVA: from_pydata failed for pg {gid}: {e}")
            self._meshCache[gid] = None
            return None

        # UV channels
        for ch, channel in enumerate(pg.uvs):
            uvName = "UVMap" if ch == 0 else f"UVMap.{ch}"
            uvLayer = mesh.uv_layers.new(name=uvName)
            for loop in mesh.loops:
                u, v = channel[loop.vertex_index]
                uvLayer.data[loop.index].uv = (u, 1.0 - v)  # DAVA V is top-down

        # Vertex colors
        if pg.colors and hasattr(mesh, "color_attributes"):
            try:
                col = mesh.color_attributes.new("Color", "BYTE_COLOR", "CORNER")
                for loop in mesh.loops:
                    col.data[loop.index].color = pg.colors[loop.vertex_index]
            except Exception as e:
                print(f"DAVA: vertex color failed for pg {gid}: {e}")

        # Custom split normals (optional; smooth shading regardless)
        if len(mesh.polygons) > 0:
            mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        if pg.normals and self.options.get("normals", True) and len(mesh.polygons) > 0:
            self._applyNormals(mesh, pg.normals)

        # Placeholder material slot so shared meshes can carry per-object materials
        mesh.materials.append(None)

        self._meshCache[gid] = mesh
        return mesh

    @staticmethod
    def _applyNormals(mesh, vnormals):
        # Set per-loop (corner) normals rather than the per-vertex helper: the
        # per-vertex path indexes a vertex array in C and crashes on any stray
        # index, while building the corner list in Python lets us bounds-check.
        n = len(vnormals)
        try:
            loopNormals = [None] * len(mesh.loops)
            for loop in mesh.loops:
                vi = loop.vertex_index
                if vi >= n:
                    return  # inconsistent; skip rather than risk a crash
                loopNormals[loop.index] = vnormals[vi]
            mesh.normals_split_custom_set(loopNormals)
            if hasattr(mesh, "use_auto_smooth"):
                mesh.use_auto_smooth = True
        except Exception as e:
            print(f"DAVA: custom normals failed: {e}")

    # ---- materials ----
    @staticmethod
    def _activeConfig(node):
        '''PBR materials keep their real textures/fx in a config sub-archive.'''
        cfg = node.get("configArchive_0")
        return cfg if isinstance(cfg, dict) else None

    def _nodeTextures(self, node):
        merged = {}
        cfg = self._activeConfig(node)
        for src in (cfg, node):  # config takes priority over legacy top-level
            if isinstance(src, dict):
                t = src.get("textures")
                if isinstance(t, dict):
                    for slot, path in t.items():
                        merged.setdefault(slot, path)
        return merged

    def resolveTextures(self, matId):
        textures = {}
        seen = set()
        while matId and matId in self.scene.materialsById and matId not in seen:
            seen.add(matId)
            node = self.scene.materialsById[matId]
            for slot, path in self._nodeTextures(node).items():
                textures.setdefault(slot, path)
            parent = node.get("parentMaterialKey")
            matId = idToInt(parent) if parent is not None else None
        return textures

    def _listFolder(self, folder):
        if folder in self._folderCache:
            return self._folderCache[folder]
        try:
            entries = os.listdir(folder)
        except OSError:
            entries = []
        self._folderCache[folder] = entries
        return entries

    def _findImageFile(self, texRelPath):
        '''
        Find a real, loadable image next to a DAVA .tex path.
        e.g. 'speedtree/images/bush02_low2.tex' -> '.../bush02_low2.dx11.dds'
        '''
        full = self._resolveResource(texRelPath)
        if not full:
            return None
        folder = os.path.dirname(full)
        base = os.path.basename(full)
        stem = base[:-4] if base.lower().endswith(".tex") else os.path.splitext(base)[0]
        stemL = stem.lower()

        best = None
        bestRank = len(IMAGE_EXTS)
        for fn in self._listFolder(folder):
            low = fn.lower()
            ext = os.path.splitext(low)[1]
            if ext not in IMAGE_EXTS:
                continue
            stemNoExt = low[: -len(ext)]
            # exact match or a variant like "name.dx11.dds"
            if stemNoExt == stemL or stemNoExt.startswith(stemL + "."):
                rank = IMAGE_EXTS.index(ext)
                if rank < bestRank:
                    bestRank = rank
                    best = fn
        return os.path.join(folder, best) if best else None

    def getImage(self, texRelPath):
        if texRelPath in self._imageCache:
            return self._imageCache[texRelPath]

        img = None
        realPath = self._findImageFile(texRelPath)
        if realPath:
            ext = os.path.splitext(realPath)[1].lower()
            if ext == ".pvr":
                img = self._loadPVR(realPath)
            else:
                try:
                    img = bpy.data.images.load(realPath, check_existing=True)
                    self.stats["images"] += 1
                except Exception as e:
                    print(f"DAVA: failed to load image {realPath}: {e}")
                    img = None
        if img is None:
            # Placeholder that keeps the original .tex path for reference
            name = os.path.basename(texRelPath) or texRelPath
            img = bpy.data.images.new(name, 1, 1)
            img.source = "FILE"
            try:
                img.filepath = self._resolveResource(texRelPath) or texRelPath
            except Exception:
                pass

        self._imageCache[texRelPath] = img
        return img

    def _loadPVR(self, path):
        name = os.path.basename(path)
        existing = bpy.data.images.get(name)
        if existing is not None:
            return existing
        try:
            w, h, rgba = readPVR(path)
        except (PVRReadError, Exception) as e:
            print(f"DAVA: cannot decode PVR {name}: {e}")
            return None

        img = bpy.data.images.new(name, w, h, alpha=True)
        try:
            import numpy as np
            arr = np.frombuffer(rgba, dtype=np.uint8).astype(np.float32) / 255.0
            arr = arr.reshape(h, w, 4)[::-1]  # flip vertical for Blender's bottom-up pixels
            img.pixels.foreach_set(arr.ravel())
        except Exception:
            flt = [0.0] * (w * h * 4)
            for y in range(h):
                src = (h - 1 - y) * w * 4
                dst = y * w * 4
                for i in range(w * 4):
                    flt[dst + i] = rgba[src + i] / 255.0
            img.pixels.foreach_set(flt)
        img.pack()
        self.stats["images"] += 1
        return img

    def getMaterial(self, matId):
        if not matId:
            return None
        if matId in self._matCache:
            return self._matCache[matId]

        node = self.scene.materialsById.get(matId)
        name = (node.get("materialName") if node else None) or f"Material_{matId}"
        mat = bpy.data.materials.new(name)
        self.stats["materials"] += 1
        self._matCache[matId] = mat

        if not self.options["materials"] or node is None:
            return mat

        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        bsdf = nodes.get("Principled BSDF")

        # Metadata for reference
        fx = self._resolveField(matId, "fxName") or ""
        flags = self._resolveField(matId, "flags")
        if fx:
            mat["dava_fxName"] = fx
        if node.get("qualityGroup"):
            mat["dava_qualityGroup"] = node["qualityGroup"]

        isFoliage = any(h in fx.lower() for h in FOLIAGE_FX_HINTS)
        if isinstance(flags, dict) and flags.get("WIND_ANIMATION"):
            isFoliage = True

        # Build an image node per texture slot
        textures = self.resolveTextures(matId)
        texNodes = {}
        y = 400
        for slot, path in textures.items():
            if not isinstance(path, str):
                continue
            texNode = nodes.new("ShaderNodeTexImage")
            texNode.label = slot
            texNode.name = slot
            texNode.location = (-700, y)
            texNode.image = self.getImage(path)
            texNodes[slot.lower()] = texNode
            y -= 300

        def pick(candidates):
            for cand in candidates:
                for lslot, tn in texNodes.items():
                    if cand in lslot:
                        return tn
            return None

        if bsdf is None:
            return mat

        # Base colour
        baseNode = pick(ALBEDO_SLOTS)
        if baseNode is not None:
            links.new(baseNode.outputs["Color"], bsdf.inputs["Base Color"])
            if isFoliage and self._imageHasAlpha(baseNode.image):
                links.new(baseNode.outputs["Alpha"], bsdf.inputs["Alpha"])
                self._setAlphaClip(mat)

        # Normal map
        normNode = pick(NORMAL_SLOTS)
        if normNode is not None and normNode.image is not None:
            normNode.image.colorspace_settings.name = "Non-Color"
            nmap = nodes.new("ShaderNodeNormalMap")
            nmap.location = (-300, -200)
            links.new(normNode.outputs["Color"], nmap.inputs["Color"])
            links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

        # Roughness/metallic and mask maps: keep as Non-Color data nodes, left
        # unconnected (channel packing varies) so the user can wire them.
        for tn in texNodes.values():
            lname = tn.name.lower()
            if any(k in lname for k in ("rmmap", "baserm", "maskmap", "miscmap")):
                if tn.image is not None:
                    tn.image.colorspace_settings.name = "Non-Color"
        return mat

    def _resolveField(self, matId, key):
        '''Resolve a material field (checking the config archive too) up the chain.'''
        seen = set()
        while matId and matId in self.scene.materialsById and matId not in seen:
            seen.add(matId)
            node = self.scene.materialsById[matId]
            if key in node:
                return node[key]
            cfg = self._activeConfig(node)
            if cfg is not None and key in cfg:
                return cfg[key]
            parent = node.get("parentMaterialKey")
            matId = idToInt(parent) if parent is not None else None
        return None

    @staticmethod
    def _imageHasAlpha(image):
        if image is None:
            return False
        try:
            return image.depth in (32, 128) or image.channels == 4
        except Exception:
            return True  # assume alpha if unknown

    @staticmethod
    def _setAlphaClip(mat):
        # Works across Blender 3.x / 4.x / EEVEE-Next (4.2+/5.x): guard each attr
        if hasattr(mat, "blend_method"):
            mat.blend_method = "CLIP"
        if hasattr(mat, "shadow_method"):
            mat.shadow_method = "CLIP"
        if hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = 0.5
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"

    # ---- entities ----
    @staticmethod
    def _localMatrix(entity):
        comps = entity.get("components")
        if not isinstance(comps, dict):
            return Matrix.Identity(4)
        for c in comps.values():
            if isinstance(c, dict) and c.get("comp.typename") == "TransformComponent":
                t = c.get("tc.localTranslation", (0.0, 0.0, 0.0))
                r = c.get("tc.localRotation", (0.0, 0.0, 0.0, 1.0))
                s = c.get("tc.localScale", (1.0, 1.0, 1.0))
                T = Matrix.Translation(t)
                # DAVA stores quaternion as (x, y, z, w)
                R = Quaternion((r[3], r[0], r[1], r[2])).to_matrix().to_4x4()
                S = Matrix.Diagonal((s[0], s[1], s[2], 1.0)).to_4x4()
                return T @ R @ S
        return Matrix.Identity(4)

    def _renderBatches(self, entity):
        '''Yield (batch archive, lodIndex, switchIndex) for an entity, filtered by LOD option.'''
        comps = entity.get("components")
        if not isinstance(comps, dict):
            return
        for c in comps.values():
            if not isinstance(c, dict) or c.get("comp.typename") != "RenderComponent":
                continue
            ro = c.get("rc.renderObj", {})
            batches = ro.get("ro.batches", {})
            if not isinstance(batches, dict):
                continue
            for bk, bv in sorted(batches.items()):
                if not isinstance(bv, dict) or bv.get("##name") != "RenderBatch":
                    continue
                try:
                    idx = int(bk)
                except (ValueError, TypeError):
                    idx = 0
                lod = ro.get(f"rb{idx}.lodIndex", -1)
                sw = ro.get(f"rb{idx}.switchIndex", -1)
                if not self.options["lods"]:
                    if lod not in (-1, 0) or sw not in (-1, 0):
                        continue
                yield bv, lod, sw

    def _makeBatchObject(self, batch, name, collection):
        dsrc = batch.get("rb.datasource")
        if dsrc is None:
            return None
        gid = idToInt(dsrc)
        mesh = self.getMesh(gid)
        if mesh is None:
            return None

        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        self.stats["objects"] += 1
        self.stats["meshes"] += 1

        matId = batch.get("rb.nmatname")
        mat = self.getMaterial(idToInt(matId)) if matId is not None else None
        if mat is not None and len(obj.material_slots) > 0:
            obj.material_slots[0].link = "OBJECT"
            obj.material_slots[0].material = mat
        return obj

    def _makeEmpty(self, name, collection):
        obj = bpy.data.objects.new(name, None)
        obj.empty_display_size = 0.25
        collection.objects.link(obj)
        self.stats["objects"] += 1
        self.stats["empties"] += 1
        return obj

    # ---- landscape (heightmap terrain) ----
    def _landscapeRenderObjects(self, entity):
        comps = entity.get("components")
        if not isinstance(comps, dict):
            return
        for c in comps.values():
            if not isinstance(c, dict) or c.get("comp.typename") != "RenderComponent":
                continue
            ro = c.get("rc.renderObj", {})
            if isinstance(ro, dict) and ro.get("##name") == "Landscape":
                yield ro

    def _resolveResource(self, relPath):
        if not relPath or not self.mapRoot:
            return None
        parts = relPath.replace("\\", "/").split("/")
        return os.path.join(self.mapRoot, *parts)

    def _makeLandscape(self, ro, name, collection):
        if not self.options.get("landscape", True):
            return None
        hmapPath = self._resolveResource(ro.get("hmap"))
        if not hmapPath or not os.path.exists(hmapPath):
            print(f"DAVA: landscape heightmap not found: {ro.get('hmap')} "
                  f"(place the .sc2 inside its resource folder)")
            return None

        try:
            size, heights = readHeightmap(hmapPath)
        except Exception as e:
            print(f"DAVA: failed to read heightmap: {e}")
            return None

        bbox = parseBBox(ro.get("bbox"))
        step = max(1, int(self.options.get("landscape_step", 1)))
        verts, faces, uvs = buildLandscapeMesh(size, heights, bbox, step=step)

        mesh = bpy.data.meshes.new("Landscape")
        mesh.from_pydata(verts, [], faces)
        mesh.update()

        uvLayer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            uvLayer.data[loop.index].uv = uvs[loop.vertex_index]
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

        mesh.materials.append(None)
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        self.stats["objects"] += 1
        self.stats["landscapes"] += 1

        matId = ro.get("matname")
        mat = self.getMaterial(idToInt(matId)) if matId is not None else None
        if mat is not None and len(obj.material_slots) > 0:
            obj.material_slots[0].link = "OBJECT"
            obj.material_slots[0].material = mat
        return obj

    def _inactiveStateNames(self, entity):
        '''
        For a StateSwitcher entity, return the set of child names belonging to
        non-active states (to skip so alternate states don't overlap).
        '''
        names = set()
        comps = entity.get("components")
        if not isinstance(comps, dict):
            return names
        for c in comps.values():
            if not isinstance(c, dict) or c.get("comp.typename") != "StateSwitcherComponent":
                continue
            active = c.get("ssc.activeState", 0)
            count = c.get("ssc.statesCount", 0)
            for i in range(count):
                stateName = c.get(f"ssc.state{i}")
                if stateName and i != active:
                    names.add(stateName)
        return names

    def createEntity(self, entity, parentObj, collection):
        name = entity.get("name") or entity.get("##name") or "Entity"
        local = self._localMatrix(entity)
        children = entity.get("#hierarchy") or []

        # Skip non-active StateSwitcher states unless the user wants them all
        if not self.options.get("all_states", False):
            inactive = self._inactiveStateNames(entity)
            if inactive:
                children = [c for c in children if c.get("name") not in inactive]

        meshObjs = []
        for batch, lod, sw in self._renderBatches(entity):
            o = self._makeBatchObject(batch, name, collection)
            if o is not None:
                o["dava_lod"] = lod
                o["dava_switch"] = sw
                meshObjs.append(o)

        for ro in self._landscapeRenderObjects(entity):
            o = self._makeLandscape(ro, name, collection)
            if o is not None:
                meshObjs.append(o)

        # Decide the transform carrier for this entity
        carrier = None
        if len(meshObjs) == 1 and not children:
            carrier = meshObjs[0]
            carrier.matrix_basis = local
        elif meshObjs or children or self.options["empties"]:
            carrier = self._makeEmpty(name, collection)
            carrier.matrix_basis = local
            for o in meshObjs:
                o.parent = carrier
                o.matrix_parent_inverse = Matrix.Identity(4)
                o.matrix_basis = Matrix.Identity(4)

        if carrier is not None and parentObj is not None:
            carrier.parent = parentObj
            carrier.matrix_parent_inverse = Matrix.Identity(4)

        parentForChildren = carrier if carrier is not None else parentObj
        for child in children:
            self.createEntity(child, parentForChildren, collection)

    def build(self, collection):
        for root in self.scene.hierarchy:
            self.createEntity(root, None, collection)


'''
Operators
'''
class ImportDAVA(Operator, ImportHelper):
    bl_idname = "import_scene.scg"
    bl_label = "Import DAVA scene"
    bl_description = "Import a DAVA scene (.sc2 + .scg)"
    bl_options = {"UNDO", "PRESET"}

    filter_glob: StringProperty(default="*.sc2;*.scg", options={"HIDDEN"})

    import_materials: BoolProperty(
        name="Materials & textures",
        description="Build materials with texture nodes referencing DAVA texture paths",
        default=True,
    )
    import_empties: BoolProperty(
        name="Empties for non-mesh nodes",
        description="Create empties for cameras, lights, particles and grouping nodes to preserve the hierarchy",
        default=True,
    )
    import_all_lods: BoolProperty(
        name="Import all LODs",
        description="Import every LOD and switch state (off = only the highest-detail geometry)",
        default=False,
    )
    import_all_states: BoolProperty(
        name="Import all switch states",
        description="Import every StateSwitcher state (off = only the active state, "
                    "avoids overlapping duplicate objects like fences/vines)",
        default=False,
    )
    import_custom_normals: BoolProperty(
        name="Custom split normals",
        description="Apply DAVA vertex normals (turn off if a specific file crashes Blender "
                    "while importing; smooth shading is used either way)",
        default=True,
    )
    import_landscape: BoolProperty(
        name="Landscape (terrain)",
        description="Generate the terrain mesh from the .heightmap referenced by the scene "
                    "(requires the .sc2 to sit inside its resource folder)",
        default=True,
    )
    landscape_step: IntProperty(
        name="Landscape step",
        description="Sample every Nth heightmap point (1 = full 512x512 resolution, higher = lighter mesh)",
        default=1, min=1, max=16,
    )

    def invoke(self, context, event):
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        filepath = self.filepath
        base, ext = os.path.splitext(filepath)
        ext = ext.lower()
        scgPath = base + ".scg"
        sc2Path = base + ".sc2"

        # Load geometry (SCG)
        polyRaw = {}
        if os.path.exists(scgPath):
            print(f"DAVA: reading geometry {scgPath}")
            with open(scgPath, "rb") as f:
                polyRaw = readSCG(StreamBuffer(f))
        elif ext == ".scg" and os.path.exists(filepath):
            with open(filepath, "rb") as f:
                polyRaw = readSCG(StreamBuffer(f))

        collectionName = os.path.basename(base)

        # If we have a scene file, build the full scene
        if os.path.exists(sc2Path):
            print(f"DAVA: reading scene {sc2Path}")
            with open(sc2Path, "rb") as f:
                scene = readSC2(StreamBuffer(f))

            collection = bpy.data.collections.new(collectionName)
            bpy.context.scene.collection.children.link(collection)

            options = {
                "materials": self.import_materials,
                "empties": self.import_empties,
                "lods": self.import_all_lods,
                "all_states": self.import_all_states,
                "normals": self.import_custom_normals,
                "landscape": self.import_landscape,
                "landscape_step": self.landscape_step,
            }
            builder = DAVASceneBuilder(scene, polyRaw, options,
                                       mapRoot=os.path.dirname(sc2Path))
            builder.build(collection)

            s = builder.stats
            self.report(
                {"INFO"},
                f"DAVA: {s['meshes']} meshes, {s['landscapes']} landscape, "
                f"{s['empties']} empties, {s['materials']} materials, "
                f"{s['images']} textures loaded from {len(polyRaw)} polygon groups",
            )
            return {"FINISHED"}

        # Fallback: geometry-only import (no scene file next to it)
        if not polyRaw:
            self.report({"ERROR"}, "No .scg geometry found next to the selected file")
            return {"CANCELLED"}

        collection = bpy.data.collections.new(collectionName)
        bpy.context.scene.collection.children.link(collection)
        builder = DAVASceneBuilder(scene=_EmptyScene(), polyRaw=polyRaw, options={
            "materials": False, "empties": False, "lods": True})
        count = 0
        for gid in polyRaw.keys():
            mesh = builder.getMesh(gid)
            if mesh is None:
                continue
            obj = bpy.data.objects.new(f"PolygonGroup_{gid}", mesh)
            collection.objects.link(obj)
            count += 1
        self.report({"INFO"}, f"DAVA: imported {count} polygon groups (geometry only)")
        return {"FINISHED"}


class _EmptyScene:
    '''Stand-in scene for geometry-only imports (no materials/hierarchy).'''
    materialsById = {}
    hierarchy = []
    dataNodes = []


class ExportDAVA(Operator, ExportHelper):
    bl_idname = "export_scene.sc2"
    bl_label = "Export DAVA geometry"
    bl_description = "Export a scene file"

    filter_glob: StringProperty(default="*.sc2", options={"HIDDEN"})
    filename_ext = ".sc2"

    def invoke(self, context, event):
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        self.report({"WARNING"}, "DAVA export is not implemented yet")
        return {"CANCELLED"}


'''
Menu
'''
def menu_func_import_dava(self, context):
    self.layout.operator(ImportDAVA.bl_idname, text="DAVA scene (.sc2/.scg)")

def menu_func_export_dava(self, context):
    self.layout.operator(ExportDAVA.bl_idname, text="DAVA scene (.sc2/.scg)")


'''
Register
'''
classes = (
    ImportDAVA,
    ExportDAVA,
)

def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import_dava)

def unregister():
    for c in classes:
        bpy.utils.unregister_class(c)
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import_dava)
