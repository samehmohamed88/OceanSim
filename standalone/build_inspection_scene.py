"""Build a metric, Z-up shallow-water pile inspection scene using OpenUSD, NumPy, and Pillow.

Run in a Python environment with usd-core, NumPy, and Pillow installed:
    python build_inspection_scene.py /path/to/reef-inspection/reef-inspection.usda

Choose a fresh output directory for the USD and its PNG textures. Place the ROV at (0, 0, 0)
facing +X. The generated materials illustrate shallow water and seabed lighting.
The vehicle runner supplies the sensor optics and hydrodynamics independently.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt


def write_png(path, rgb):
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)


def textures(folder, rng):
    size = 768
    y, x = np.indices((size, size)) * (2 * np.pi / size)
    ripple = np.cos(12 * x + 4 * np.sin(y) + 1.2 * np.sin(2 * y - x))
    grain = rng.normal(0, 4.5, x.shape)
    # Refraction concentrates sunlight along thin, irregular cellular boundaries.
    u = x * 6 / (2 * np.pi) + 0.38 * np.sin(y + 2 * x) + 0.12 * np.cos(5 * y - 2 * x)
    v = y * 6 / (2 * np.pi) + 0.48 * np.sin(x - y) + 0.15 * np.cos(3 * x + 4 * y)
    offsets = rng.uniform(0.15, 0.85, (6, 6, 2))
    iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
    distances = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            centres = offsets[(iu + i) % 6, (iv + j) % 6]
            distances.append(np.hypot(iu + i + centres[..., 0] - u,
                                      iv + j + centres[..., 1] - v))
    closest = np.partition(distances, 1, axis=0)[:2]
    light = np.exp(-((closest[1] - closest[0]) / 0.065) ** 2)
    sand = np.array([137, 147, 127]) + (8 * ripple + grain)[..., None]
    sand += light[..., None] * np.array([23, 28, 23])
    write_png(folder / "sand.png", sand)

    waves = np.sin(3 * x - 2 * y + 2 * np.sin(2 * y)) + 0.44 * np.cos(7 * y + x)
    fine_waves = np.cos(11 * x - 6 * y + 2.2 * np.sin(3 * y + x))
    fine_waves += 0.45 * np.sin(24 * y + 7 * x + 3.5 * np.sin(2 * y))
    slopes = 0.56 * waves + 0.34 * fine_waves
    glints = np.maximum(slopes, 0) ** 3
    sky = np.array([64, 150, 165]) + slopes[..., None] * np.array([28, 35, 29])
    write_png(folder / "surface.png", sky + glints[..., None] * np.array([32, 28, 22]))

    streaks = np.sin(8 * x + np.sin(y)) + 0.7 * np.cos(21 * x - y)
    rust = np.clip(0.55 * np.sin(3 * x + 2 * y) + 0.3 * np.cos(6 * y - 2 * x)
                   + 0.25 * streaks + grain / 40, 0, 1)
    steel = np.array([74, 88, 80]) + rust[..., None] * np.array([64, 0, -26])
    write_png(folder / "steel.png", steel + (2 * streaks + grain)[..., None])


def material(stage, name, color, texture=None, emission=None,
             roughness=0.8, opacity=1.0):
    path = "/Shallows/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path + "/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    base = surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    base.Set(Gf.Vec3f(*color))
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    surface.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    if emission:
        surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
    if texture:
        coords = UsdShade.Shader.Define(stage, path + "/UV")
        coords.CreateIdAttr("UsdPrimvarReader_float2")
        coords.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        coords.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        tex = UsdShade.Shader.Define(stage, path + "/Image")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + texture))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        for axis in ("wrapS", "wrapT"):
            tex.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(coords.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        base.ConnectToSource(tex.ConnectableAPI(), "rgb")
    surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return mat


def mesh(stage, name, points, faces, mat, uv=None, normals=None):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    shape = UsdGeom.Mesh.Define(stage, "/Shallows/" + name)
    shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points)))
    shape.CreateFaceVertexCountsAttr([len(face) for face in faces])
    indices = np.ascontiguousarray(np.asarray(faces, dtype=np.int32).ravel())
    shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices))
    shape.CreateSubdivisionSchemeAttr("none")
    shape.CreateDoubleSidedAttr(True)
    shape.CreateExtentAttr([Gf.Vec3f(*map(float, p)) for p in (points.min(0), points.max(0))])
    if uv is not None:
        st = UsdGeom.PrimvarsAPI(shape).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32).reshape(-1, 2)))
    if normals is not None:
        shape.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, np.float32).reshape(-1, 3)))
        shape.SetNormalsInterpolation("vertex")
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
    return shape


def bottom(x, y):
    return -0.90 + 0.06 * np.sin(1.1 * x + 0.6 * y) + 0.035 * np.cos(2.4 * y - x)


def relief(stage, name, coordinates, elevations, mat, repeat):
    xx, yy = np.meshgrid(coordinates, coordinates)
    zz = elevations(xx, yy)
    dzdy, dzdx = np.gradient(zz, coordinates, coordinates)
    normals = np.stack((-dzdx, -dzdy, np.ones_like(zz)), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1)[..., None]
    pts = np.stack((xx, yy, zz), axis=-1)
    ids = np.arange(xx.size).reshape(xx.shape)[:-1, :-1].ravel()
    width = xx.shape[1]
    faces = np.stack((ids, ids + 1, ids + width + 1, ids + width), axis=-1)
    return mesh(stage, name, pts, faces, mat, pts[..., :2] / repeat, normals)


def cylinder(stage, name, start, end, radius, mat):
    start, end = np.array(start, dtype=float), np.array(end, dtype=float)
    axis = end - start
    length = np.linalg.norm(axis)
    direction = axis / length
    ref = [0, 0, 1] if abs(direction[2]) < 0.9 else [0, 1, 0]
    side = np.cross(direction, ref)
    side /= np.linalg.norm(side)
    cross = np.cross(direction, side)
    angle = np.linspace(0, 2 * np.pi, 33)
    normals = np.outer(np.cos(angle), side) + np.outer(np.sin(angle), cross)
    pts = np.vstack((start + radius * normals, end + radius * normals))
    count = len(normals)
    ids = np.arange(count - 1)
    faces = np.stack((ids, ids + 1, ids + count + 1, ids + count), axis=-1)
    uv = np.vstack([np.column_stack((angle / (2 * np.pi), np.full(count, z))) for z in (0, length)])
    mesh(stage, name, pts, faces, mat, uv, np.vstack((normals, normals)))


def stones(stage, rng, mat):
    verts, faces = [], []
    # Broken shell and rounded rock accumulate along the foot of the structure.
    locations = [(0.11, -0.21), (0.04, -0.25), (0.15, -0.29), (0.37, 0.16)]
    locations.extend((rng.uniform(-4.3, 5.5), rng.uniform(-4.3, 4.3)) for _ in range(210))
    for x, y in locations:
        r = rng.uniform(0.025, 0.13) * (1.6 if x > 1 else 1)
        rx, ry, rz = r * rng.uniform([0.9, 0.6, 0.55], [1.6, 1.2, 1.0])
        base = len(verts)
        for elevation in (0, 0.65, 1.22):
            for az in np.arange(7) * (2 * np.pi / 7):
                amount = rng.uniform(0.84, 1.15)
                verts.append((x + rx * np.cos(az) * np.cos(elevation) * amount,
                              y + ry * np.sin(az) * np.cos(elevation) * amount,
                              bottom(x, y) - 0.018 + rz * np.sin(elevation) * amount))
        for row in (0, 1):
            for i in range(7):
                a, b = base + 7 * row + i, base + 7 * row + (i + 1) % 7
                faces.extend(((a, b, b + 7), (a, b + 7, a + 7)))
        for i in range(1, 6):
            faces.append((base + 14, base + 14 + i, base + 15 + i))
    mesh(stage, "Seabed/Stones", verts, faces, mat)


def grass(stage, rng, mat):
    verts, faces = [], []
    patches = [(0.36, -0.16), (-0.38, 0.24), (0.82, 0.34)]
    patches.extend((rng.uniform(-4.5, 5.5), rng.uniform(-4, 4)) for _ in range(95))
    for x, y in patches:
        for _ in range(rng.integers(8, 19)):
            bx, by = np.array([x, y]) + rng.normal(0, 0.095, 2)
            z = bottom(bx, by) - 0.012
            h, w = rng.uniform(0.08, 0.26), rng.uniform(0.005, 0.012)
            angle = rng.uniform(0, 2 * np.pi)
            dx, dy = w * np.cos(angle), w * np.sin(angle)
            b = len(verts)
            verts.extend(((bx-dx, by-dy, z), (bx+dx, by+dy, z),
                          (bx+dx+0.025, by+dy, z+h*0.55), (bx-dx+0.025, by-dy, z+h*0.55),
                          (bx+0.055+2*dx, by+2*dy, z+h)))
            faces.extend(((b, b+1, b+2), (b, b+2, b+3), (b+3, b+2, b+4)))
    mesh(stage, "Seabed/Eelgrass", verts, faces, mat)


def build_scene(output, *, include_piles=True):
    output = output.resolve()
    if output.suffix.lower() not in (".usd", ".usda", ".usdc"):
        raise ValueError("Choose a .usd, .usda or .usdc output file.")
    for name in (output.name, "sand.png", "surface.png", "steel.png"):
        path = output.with_name(name)
        if path.exists():
            raise FileExistsError(f"Scene output already exists: {path}. Choose a fresh directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4832)
    textures(output.parent, rng)
    stage = Usd.Stage.CreateNew(str(output))
    root = UsdGeom.Xform.Define(stage, "/Shallows")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    for group in ("Looks", "Seabed", "Structure", "Lights"):
        UsdGeom.Scope.Define(stage, "/Shallows/" + group)
    sand = material(stage, "Sand", (0.31, 0.34, 0.27), "sand.png")
    water = material(stage, "WaterSurface", (0.07, 0.4, 0.45), "surface.png", emission=(1.0, 7.0, 10.0),
                     roughness=0.23, opacity=0.84)
    far = material(stage, "DistantWater", (0.015, 0.085, 0.095), emission=(9.0, 150.0, 220.0))
    steel = material(stage, "WeatheredSteel", (0.27, 0.20, 0.13), "steel.png")
    collar = material(stage, "Collar", (0.13, 0.17, 0.15))
    rocks = material(stage, "Rock", (0.18, 0.23, 0.17))
    leaves = material(stage, "Eelgrass", (0.06, 0.19, 0.095))
    relief(stage, "Seabed/Sand", np.linspace(-12, 12, 97), bottom, sand, 1.04)

    def waves(x, y):
        return 1.25 + 0.045 * np.sin(4 * x + 1.2 * y) + 0.025 * np.cos(5 * y - 2 * x)
    relief(stage, "WaterSurface", np.linspace(-12, 12, 125), waves, water, 1.12)
    cylinder(stage, "WaterDistance", (0, 0, -2), (0, 0, 4), 10, far)
    for index, (x, y) in enumerate(((1.75, 0.12), (2.8, 1.1), (3.85, 2.08), (3.1, -1.55))):
        radius = 0.15 if index == 0 else 0.18
        cylinder(stage, f"Structure/Pile{index}", (x, y, -1.1), (x, y, 1.6), radius, steel)
        for band, z in enumerate((-0.38, -0.27, 0.49)):
            cylinder(stage, f"Structure/Pile{index}Band{band}", (x, y, z), (x, y, z+0.035),
                     radius + 0.011, collar)
    cylinder(stage, "Structure/Brace", (1.75, 0.12, -0.36), (2.8, 1.1, 0.53), 0.065, steel)
    cylinder(stage, "Structure/SecondBrace", (2.8, 1.1, 0.53), (3.85, 2.08, -0.36), 0.065, steel)
    stage.GetPrimAtPath("/Shallows/Structure").SetActive(include_piles)
    stones(stage, rng, rocks)
    grass(stage, rng, leaves)
    for solid in (stage.GetPrimAtPath("/Shallows/Seabed/Sand"),
                  stage.GetPrimAtPath("/Shallows/Seabed/Stones"),
                  *stage.GetPrimAtPath("/Shallows/Structure").GetChildren()):
        UsdPhysics.CollisionAPI.Apply(solid)
    # Skylight scattered through the water fills shadows throughout the inspection area.
    sky = UsdLux.DomeLight.Define(stage, "/Shallows/Lights/Skylight")
    sky.CreateIntensityAttr(780)
    sky.CreateColorAttr(Gf.Vec3f(0.55, 0.87, 0.95))
    UsdLux.ShadowAPI.Apply(sky.GetPrim()).CreateShadowEnableAttr(False)
    for name, position, radius, strength, color in (
        ("SunlitPatch", (-0.6, -1.3, 1.05), 0.75, 22000, (0.81, 0.96, 1.0)),
        ("ScatteredLight", (2.4, 1.7, 0.95), 0.85, 15000, (0.49, 0.85, 0.9)),
    ):
        lamp = UsdLux.SphereLight.Define(stage, "/Shallows/Lights/" + name)
        lamp.CreateRadiusAttr(radius)
        lamp.CreateIntensityAttr(strength)
        lamp.CreateColorAttr(Gf.Vec3f(*color))
        lamp.AddTranslateOp().Set(Gf.Vec3d(*position))
    stage.GetRootLayer().Save()
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination USD file")
    parser.add_argument("--without-piles", action="store_true", help="Disable the piles when supplying another inspection subject")
    args = parser.parse_args()
    print(build_scene(args.output, include_piles=not args.without_piles))
