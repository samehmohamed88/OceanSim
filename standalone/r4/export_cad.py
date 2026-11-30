"""Tessellate a local two-box R4 STEP into a metre/Z-up visual USD for one descriptor.

Requires CadQuery and usdcat (OpenUSD). This tool never downloads or packages CAD.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import cadquery as cq
import numpy as np


# The ML-47F bases are opaque. Both covers and both camera ports are closed
# solids in this assembly, so the glass shader can use their modelled thickness.
CLEAR_PARTS = {
    "brain-clear-lid": "ClearPolycarbonate",
    "battery-box-clear-lid": "ClearPolycarbonate",
    "stereo-window-acrylic-76x44x6": "ClearAcrylic",
    "down-window-acrylic-disc-50x6": "ClearAcrylic",
}
BASE_PARTS = {"brain-base-polycarbonate", "battery-box-base-polycarbonate"}
CLEAR_IOR = {"ClearPolycarbonate": 1.586, "ClearAcrylic": 1.49}
PREVIEW_CLEAR_OPACITY = 0.06


def write_material(stream, name, rgb, opacity, ior=None):
    base_path = f"/R4/Looks/{name}"
    stream.write(f'        def Material "{name}" {{\n')
    stream.write(f'            token outputs:surface.connect = <{base_path}/Surface.outputs:surface>\n')
    if ior is not None:
        stream.write(f'            token outputs:mdl:surface.connect = <{base_path}/Glass.outputs:out>\n')
        stream.write('            def Shader "Glass" {\n')
        stream.write('                uniform token info:implementationSource = "sourceAsset"\n')
        stream.write('                uniform asset info:mdl:sourceAsset = @OmniGlass.mdl@\n')
        stream.write('                uniform token info:mdl:sourceAsset:subIdentifier = "OmniGlass"\n')
        stream.write('                color3f inputs:glass_color = (1, 1, 1)\n')
        stream.write(f'                float inputs:glass_ior = {ior}\n')
        stream.write('                float inputs:frosting_roughness = 0.015\n')
        stream.write('                bool inputs:thin_walled = false\n')
        stream.write('                token outputs:out\n            }\n')
    stream.write('            def Shader "Surface" {\n                uniform token info:id = "UsdPreviewSurface"\n')
    stream.write('                color3f inputs:diffuseColor = (%.6g,%.6g,%.6g)\n' % tuple(rgb))
    stream.write(f'                float inputs:opacity = {opacity:.6g}\n')
    stream.write(f'                float inputs:roughness = {0.025 if ior is not None else 0.4}\n')
    stream.write('                token outputs:surface\n            }\n        }\n')


def instance_shapes(node, parent, inherited_color):
    location = parent * node.loc
    color = node.color or inherited_color
    if node.obj is not None:
        if not isinstance(node.obj, cq.Shape):
            raise ValueError(f"Expected a STEP shape at {node.name}")
        yield node.name, node.obj.moved(location), color
    for child in node.children:
        yield from instance_shapes(child, location, color)


def export(step, description, output):
    desc_bytes = description.read_bytes()
    desc = json.loads(desc_bytes)
    if desc["schema"] != "r4-sim-description/1":
        raise ValueError("Expected an r4-sim-description/1 file")
    switches = desc["switches"]
    if switches["duct_axis_height_mm"] != 38 or (switches["with_t1_t2"] and switches["t1_t2_pose"] != "released"):
        raise ValueError("The source installed STEP has the released motor poses at 38 mm")
    hidden = {name for group in desc["hide"].values() for name in group}
    motors = {row["solid_in_model"] for row in desc["thrusters"] if row["enabled"]}
    visible, seen, identifiers = set(), set(), set()
    materials = {}
    bounds_min, bounds_max = np.full(3, np.inf), np.full(3, -np.inf)
    triangles = 0
    assembly = cq.Assembly.importStep(str(step))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Stage in the destination filesystem for an atomic final rename.
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        ascii_path = Path(scratch) / "r4.usda"
        with ascii_path.open("w", encoding="utf-8") as stream:
            digest = hashlib.sha256(desc_bytes).hexdigest()
            stream.write('#usda 1.0\n(\n    defaultPrim = "R4"\n    metersPerUnit = 1\n')
            stream.write('    upAxis = "Z"\n    customLayerData = {\n')
            stream.write(f'        string r4DescriptionSha256 = "{digest}"\n    }}\n)\n\n')
            stream.write('def Xform "R4" {\n')
            for name, shape, color in instance_shapes(assembly, cq.Location(), None):
                if name in seen:
                    raise ValueError(f"Duplicate component name {name}")
                seen.add(name)
                if name in hidden:
                    continue
                visible.add(name)
                ident = re.sub(r"[^a-zA-Z0-9_]", "_", name)
                if not ident or ident[0].isdigit():
                    ident = "_" + ident
                if ident in identifiers:
                    raise ValueError(f"USD identifier collision for {name}")
                identifiers.add(ident)
                verts, faces = shape.tessellate(0.15, 0.22)
                points = np.array([v.toTuple() for v in verts], dtype=float) * 0.001
                if not faces or not np.isfinite(points).all():
                    raise ValueError(f"Invalid triangulation at {name}")
                triangles += len(faces)
                bounds_min = np.minimum(bounds_min, points.min(axis=0))
                bounds_max = np.maximum(bounds_max, points.max(axis=0))
                # CadQuery gives sRGB, USD displayColor expects linear RGB.
                rgba = color.toTuple() if color is not None else (0.6, 0.6, 0.6, 1.0)
                rgb = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
                opacity = 1.0 if name in BASE_PARTS else rgba[3]
                if name in CLEAR_PARTS:
                    material = CLEAR_PARTS[name]
                    opacity = PREVIEW_CLEAR_OPACITY
                else:
                    material = materials.setdefault((*rgb, opacity), f"Color_{len(materials)}")
                stream.write(f'    def Mesh "{ident}" (\n        displayName = {json.dumps(name)}\n')
                stream.write('        prepend apiSchemas = ["MaterialBindingAPI"]\n    ) {\n')
                stream.write(f'        rel material:binding = </R4/Looks/{material}>\n')
                stream.write('        uniform token subdivisionScheme = "none"\n')
                stream.write('        point3f[] points = [' + ','.join('(%.8g,%.8g,%.8g)' % tuple(p) for p in points) + ']\n')
                stream.write('        int[] faceVertexCounts = [' + ','.join(['3'] * len(faces)) + ']\n')
                stream.write('        int[] faceVertexIndices = [' + ','.join(str(v) for tri in faces for v in tri) + ']\n')
                stream.write('        color3f[] primvars:displayColor = [(%.6g,%.6g,%.6g)]\n' % tuple(rgb))
                stream.write('        float[] primvars:displayOpacity = [%.6g]\n    }\n' % opacity)
            stream.write('    def Scope "Looks" {\n')
            for (*rgb, opacity), name in materials.items():
                write_material(stream, name, rgb, opacity)
            for name, ior in CLEAR_IOR.items():
                write_material(stream, name, (1.0, 1.0, 1.0), PREVIEW_CLEAR_OPACITY, ior)
            stream.write('    }\n')
            stream.write('}\n')
        missing_optics = (set(CLEAR_PARTS) | BASE_PARTS) - visible
        if missing_optics:
            raise ValueError(f"Missing enclosure or optical components: {sorted(missing_optics)}")
        if hidden - seen or motors - visible:
            raise ValueError(f"STEP/descriptor mismatch: missing {sorted((hidden-seen) | (motors-visible))}")
        bounds = desc["bounds"]["without_the_hand_markers_and_the_group_not_fitted_yet"]
        if not (np.allclose(bounds_min, bounds["min_m"], atol=0.001, rtol=0) and
                np.allclose(bounds_max, bounds["max_m"], atol=0.001, rtol=0)):
            raise ValueError(f"Unexpected STEP bounds in metres: {bounds_min}, {bounds_max}")
        binary = Path(scratch) / "vehicle.usdc"
        subprocess.run(["usdcat", str(ascii_path), "-o", str(binary)], check=True)
        os.replace(binary, output)
    return dict(build=desc["mass_properties"]["build_state"], meshes=len(visible),
                triangles=triangles, motors=len(motors), min_m=bounds_min.tolist(),
                max_m=bounds_max.tolist(), descriptor_sha256=digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=Path, required=True)
    parser.add_argument("--description", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix not in (".usd", ".usdc"):
        parser.error("--out requires a .usd or .usdc file")
    print(json.dumps(export(args.step, args.description, args.out), indent=2))
