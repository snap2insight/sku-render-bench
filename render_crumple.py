"""Render a product thumbnail as a thin sheet cut to its own silhouette.

blender -b -P render_crumple.py -- <matte.png> <out_root> <engine> <geometry>

engine    eevee | cycles
geometry  crumple  displace the sheet with simplex noise at two scales (the method of the paper)
          flat     leave the sheet flat
          bulge    bend the sheet around a vertical cylinder (rigid packs)
          turn     wrap the sheet on a vertical cylinder and turn it about its axis (rigid round packs)

Each thumbnail gets 5 light directions x 11 small rotations = 55 views, written to
<out_root>/<thumbnail name>/<light>_<phi>_<theta>_<psi>.jpg. Views that already exist are skipped.

Environment variables
  DTD_DIR      `images` folder of the Describable Textures Dataset (backgrounds)
  SYN_RES      height of the full frame in pixels before cropping to the sheet (512)
  SYN_TAA      Eevee anti-aliasing samples (64)
  SYN_SPP      Cycles samples per pixel (16)
  SYN_DENOISE  1 turns the Cycles denoiser on (0)
  SYN_VIEWS    render a random subset fixed per thumbnail (0 = all). The number is drawn from the 65
               (light, pose) entries, in which the neutral pose appears three times per light, so the
               number of distinct views can be slightly lower than requested
  SYN_NOISE    `view` draws a new noise field for every view (ablation); default is one fixed field
  SYN_TRIM     1 trims the background border with ImageMagick `convert` after rendering (1)
  SYN_PYLIBS   folder with numpy, scipy, Pillow and opensimplex for Blender's Python
               (with numba in it the OpenSimplex noise is JIT-compiled: same values, about 100 times faster)
"""
from functools import reduce
import glob
from itertools import combinations, product
from math import radians
import operator
import os
from os import makedirs
from os.path import basename, exists, join, splitext
import random
from subprocess import Popen
import sys
import zlib

if os.environ.get('SYN_PYLIBS'):
    sys.path.insert(0, os.environ['SYN_PYLIBS'])

import bmesh
import bpy
import bpy_extras
import numpy as np
import opensimplex
from PIL import Image, ImageFile
from scipy.spatial import Delaunay

ImageFile.LOAD_TRUNCATED_IMAGES = True

# small rotations of the sheet in degrees: phi tilts it up/down, theta rolls it in the image plane, psi turns it left/right
POSES = (list(product(range(-30, 31, 15), [0], [0])) + list(product([0], range(-3, 4, 3), [0]))
         + list(product([0], [0], range(-30, 31, 15))))
LIGHT_ROTATIONS = range(-100, 101, 50)   # sun direction around the vertical axis, degrees


def crumple_height(x, z, w, gen):
    """Simplex noise at two scales: a fine one and a coarse one, mixed with weight w."""
    fine = (gen.noise2(x, z) + 1) ** 0.2
    coarse = (gen.noise2((1 / 10) * x, (1 / 10) * z) + 1) ** 4
    return w * fine + (1 - w) * coarse


def get_mesh(img):
    """Triangulate the thumbnail's silhouette into a flat mesh in the xz plane, 20 units on its longer side."""
    img = np.array(img)
    mask = img[:, :, 3] if img.shape[2] == 4 else np.ones(img.shape[:2])

    yy, xx = np.where(mask)
    miny, maxy = yy.min(), yy.max()
    minx, maxx = xx.min(), xx.max()

    # about 50 scan lines along the longer side
    if maxx - minx < maxy - miny:
        nvy = 50
        nvx = 50 * (maxx - minx) // (maxy - miny)
    else:
        nvx = 50
        nvy = 50 * (maxy - miny) // (maxx - minx)

    ox = (minx + maxx) / 2
    oy = (miny + maxy) / 2
    r = 20 / max(maxx - minx, maxy - miny)
    verts = []
    for y in np.linspace(miny, maxy, nvy):
        y = int(y)
        xx = np.where(mask[y, :])[0].tolist()
        nxx = len(xx)
        idxs = range(nxx) if nxx <= nvx else range(0, nxx, nxx // nvy + 1)
        for i in idxs:
            verts.append(((xx[i] - ox) * r, (oy - y) * r))

    vertices = np.array([(x, 0, z) for x, z in verts]).ravel()

    # keep the triangles that join two consecutively sampled points
    simplices = Delaunay(verts).simplices
    adjacent = [np.abs(simplices[:, i] - simplices[:, j]) == 1 for i, j in combinations(range(3), 2)]
    vert_idxs = simplices[reduce(operator.or_, adjacent)].ravel()

    loop_start = np.arange(0, vert_idxs.shape[0], 3)
    num_loops = loop_start.shape[0]
    loop_total = np.hstack([3] * num_loops)

    mesh = bpy.data.meshes.new(name='packaging_mesh')
    mesh.vertices.add(vertices.shape[0] // 3)
    mesh.vertices.foreach_set("co", vertices)
    mesh.loops.add(vert_idxs.shape[0])
    mesh.loops.foreach_set("vertex_index", vert_idxs)
    mesh.polygons.add(num_loops)
    mesh.polygons.foreach_set("loop_start", loop_start)
    mesh.polygons.foreach_set("loop_total", loop_total)
    mesh.update()
    mesh.validate()

    return mesh, (minx, miny, maxx, maxy), vertices


def map_uv(ob, vertices):
    """Planar projection: the thumbnail spans the bounding box of the sheet."""
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode='EDIT')
    me = bpy.context.active_object.data
    bm = bmesh.from_edit_mesh(me)
    uv_layer = bm.loops.layers.uv.verify()

    xx, zz = vertices[::3], vertices[2::3]
    x1, x2 = xx.min(), xx.max()
    z1, z2 = zz.min(), zz.max()
    for face in bm.faces:
        for loop in face.loops:
            x, z = loop.vert.co.xz
            loop[uv_layer].uv = ((x - x1) / (x2 - x1), (z - z1) / (z2 - z1))

    bmesh.update_edit_mesh(me)
    bpy.ops.object.mode_set(mode='OBJECT')


def add_light():
    light_data = bpy.data.lights.new(name="light", type='SUN')
    light_data.energy = 10
    light_object = bpy.data.objects.new(name="light", object_data=light_data)
    bpy.context.collection.objects.link(light_object)
    bpy.context.view_layer.objects.active = light_object
    light_object.location = (0, -80, 20)
    light_object.rotation_euler = (radians(10), radians(0), radians(0))
    return light_object


def add_camera():
    cam_data = bpy.data.cameras.new("camera")
    cam_data.lens = 50
    cam_object = bpy.data.objects.new(name='camera', object_data=cam_data)
    cam_object.location = (0, -40, 0)
    cam_object.rotation_euler = (radians(90), radians(0), radians(0))
    bpy.context.collection.objects.link(cam_object)
    bpy.context.view_layer.objects.active = cam_object
    bpy.context.scene.camera = cam_object
    return cam_object


def image_material(name, image):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
    tex.image = image
    mat.node_tree.links.new(bsdf.inputs['Base Color'], tex.outputs['Color'])
    return mat, bsdf, tex


def set_material(ob, mat):
    if ob.data.materials:
        ob.data.materials[0] = mat
    else:
        ob.data.materials.append(mat)


def main():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(confirm=False)

    path, out_root, engine, geometry = sys.argv[sys.argv.index('--') + 1:]
    random.seed(basename(path))   # the random stream is seeded per thumbnail

    scene = bpy.context.scene
    scene.eevee.taa_render_samples = int(os.environ.get('SYN_TAA', '64'))
    if engine == 'cycles':
        scene.render.engine = 'CYCLES'
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'CUDA'
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        scene.cycles.device = 'GPU'
        scene.cycles.samples = int(os.environ.get('SYN_SPP', '16'))
        scene.cycles.use_denoising = os.environ.get('SYN_DENOISE', '0') == '1'

    img = Image.open(path)
    iw, ih = img.size

    # the sheet, textured with the thumbnail
    mesh, bbox, vertices = get_mesh(img)
    ob = bpy.data.objects.new('packaging', mesh)
    scene.collection.objects.link(ob)
    map_uv(ob, vertices)

    crop = np.array(img.crop(bbox), dtype=np.float32)
    ch, cw = crop.shape[:2]
    if crop.shape[2] == 3:
        crop = np.dstack([crop, np.ones(crop.shape[:2], dtype=np.float32) * 255])
    bimg = bpy.data.images.new('bimg', cw, ch, alpha=False)
    bimg.pixels.foreach_set(crop[::-1, :].ravel() / 255)
    mat, bsdf, _ = image_material("packaging_wrapper", bimg)
    bsdf.inputs['Roughness'].default_value = 0.1
    set_material(ob, mat)
    for poly in ob.data.polygons:
        poly.use_smooth = True

    # a textured background plane behind the sheet
    bg_paths = glob.glob(join(os.environ.get('DTD_DIR', 'dtd/images'), '**', '*.jpg'), recursive=True)
    bpy.ops.mesh.primitive_plane_add(size=50, location=(0, 20, 0), rotation=(radians(90), 0, 0))
    bg_ob = bpy.context.selected_objects[0]
    bg_ob.name = 'bg_plane'
    bg_mat, _, bg_tex = image_material("BG_Wrapper", bpy.data.images.load(bg_paths[0]))
    set_material(bg_ob, bg_mat)

    light_object = add_light()
    add_camera()

    # frame the camera on the flat sheet
    bg_ob.select_set(state=False)
    ob.select_set(state=True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode='OBJECT')
    res = int(os.environ.get('SYN_RES', '512'))
    scene.render.resolution_x = res * iw // ih
    scene.render.resolution_y = res
    bpy.ops.view3d.camera_to_view_selected()
    scene.render.image_settings.file_format = 'JPEG'

    dir_path = join(out_root, splitext(basename(path))[0])
    makedirs(dir_path, exist_ok=True)

    n_views = int(os.environ.get('SYN_VIEWS', '0'))
    all_views = [(i, pose) for i in range(len(LIGHT_ROTATIONS)) for pose in POSES]
    keep = set(random.Random(basename(path) + 'views').sample(all_views, n_views)) if n_views else set(all_views)

    xx = vertices[::3]
    x1, x2 = xx.min(), xx.max()
    half_width, centre_x = (x2 - x1) / 2, (x1 + x2) / 2

    for i, light_rot in enumerate(LIGHT_ROTATIONS):
        for phi, theta, psi in POSES:
            save_path = join(dir_path, f'{i:03d}_{phi:03d}_{theta:03d}_{psi:03d}.jpg')
            if exists(save_path) or (i, (phi, theta, psi)) not in keep:
                continue

            bg_tex.image = bpy.data.images.load(random.choice(bg_paths))
            light_object.rotation_euler = (radians(30), radians(0), radians(light_rot))
            ob.rotation_euler = (radians(phi), radians(theta), radians(psi))

            bpy.ops.object.mode_set(mode='EDIT')
            bm = bmesh.from_edit_mesh(bpy.data.meshes['packaging_mesh'])

            # Four draws that an earlier version of the deformation used. They no longer affect the geometry and
            # are kept so that the random stream, and with it every released render, stays the same.
            for _ in range(4):
                random.random()

            sign = -1 if random.random() < 0.5 else 1   # relief towards or away from the camera
            w = random.uniform(0.2, 0.8)                # mix of the fine and the coarse noise scale
            if os.environ.get('SYN_NOISE') == 'view':
                gen = opensimplex.OpenSimplex(zlib.crc32(f'{basename(path)}_{i}_{phi}_{theta}_{psi}'.encode()) & 0x7fffffff)
            else:
                gen = opensimplex.OpenSimplex(0)        # one noise field for all views; only sign and w change
            bulge_r = half_width * random.uniform(1.05, 2.5)
            bulge_floor = np.sqrt(bulge_r ** 2 - half_width ** 2)
            turn_r = half_width / random.uniform(1.0, 1.5)
            turn_phi = random.uniform(-0.7, 0.7)

            for vi, v in enumerate(bm.verts):
                if geometry == 'crumple':
                    v.co.y = sign * crumple_height(v.co.x, v.co.z, w, gen)
                elif geometry == 'bulge':   # convex to the camera
                    v.co.y = -(np.sqrt(max(bulge_r ** 2 - (v.co.x - centre_x) ** 2, 0.0)) - bulge_floor)
                elif geometry == 'turn':    # the label slides sideways and part of it leaves view
                    th = max(-1.54, min(1.54, (float(xx[vi]) - centre_x) / turn_r + turn_phi))
                    v.co.x = centre_x + turn_r * np.sin(th)
                    v.co.y = -turn_r * np.cos(th)
                else:
                    v.co.y = 0.0

            # render only the projected bounding box of the deformed sheet
            px, py, _ = zip(*[bpy_extras.object_utils.world_to_camera_view(scene, scene.camera, ob.matrix_world @ v.co)
                              for v in bm.verts])
            del bm
            bpy.ops.object.mode_set(mode='OBJECT')

            scene.render.filepath = save_path
            scene.render.use_border = True
            scene.render.border_min_x = np.clip(min(px), 0, 1.0)
            scene.render.border_max_x = np.clip(max(px), 0, 1.0)
            scene.render.border_min_y = np.clip(min(py), 0, 1.0)
            scene.render.border_max_y = np.clip(max(py), 0, 1.0)
            bpy.ops.render.render(write_still=True)

            if os.environ.get('SYN_TRIM', '1') == '1':
                Popen(f'convert "{save_path}" -fuzz 2% -define trim:percent-background=0% -trim +repage "{save_path}"',
                      shell=True).communicate()


if __name__ == '__main__':
    main()
