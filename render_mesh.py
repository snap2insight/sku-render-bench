"""Render a thumbnail on a generic chips-bag mesh.

blender -b -P render_mesh.py -- <matte.png> <out_root> <mode> [n_views]      (n_views: photo mode only, default 55)

mode = mesh   the look of render_crumple.py (Eevee, sun light, DTD background, the same 5x11 view grid) on a
              pillow-bag mesh scaled to the thumbnail's aspect ratio, with its own framing and random seed.
mode = photo  high-realism arm: Cycles path tracing, HDRI + overhead area light, glossy film material with
              wrinkle bump, shelf board, back wall, neighbouring bags, shelf-lip price strip, perspective camera.
"""
import glob
import os
import random
import sys
from math import cos, pi, radians, sin
from os import makedirs
from os.path import basename, dirname, exists, join, splitext

if os.environ.get('SYN_PYLIBS'):
    sys.path.insert(0, os.environ['SYN_PYLIBS'])

import bpy
import bpy_extras
import numpy as np
from mathutils import Vector
from PIL import Image
from scipy import ndimage as ndi

BAG_OBJ = os.environ.get('BAG_OBJ', 'assets/bag.obj')   # the pillow-bag mesh (any closed bag mesh facing -y works)
DTD = os.environ.get('DTD_DIR', 'dtd/images')
HDRI = os.environ.get('HDRI_DIR', 'assets/hdri')   # indoor environment maps (*.hdr), see README


def texture_from_matte(path):
    """Crop the matte to the product and fill the transparent corners with the nearest product colour."""
    im = np.array(Image.open(path).convert('RGBA'))
    mask = im[:, :, 3] > 128
    if mask.mean() < 0.05:  # matting failed: fall back to everything that is not near-white
        mask = (im[:, :, :3].astype(int).sum(2) < 720)
    yy, xx = np.where(mask)
    y0, y1, x0, x1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
    rgb, mask = im[y0:y1, x0:x1, :3], mask[y0:y1, x0:x1]
    idx = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    rgb = rgb[idx[0], idx[1]]
    h, w = rgb.shape[:2]
    px = np.dstack([rgb.astype(np.float32) / 255, np.ones((h, w), np.float32)])
    bimg = bpy.data.images.new('tex_' + basename(path), w, h, alpha=False)
    bimg.pixels.foreach_set(px[::-1].ravel())
    return bimg, w / h


def make_bag(name, bimg, aspect, photo):
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.import_scene.obj(filepath=BAG_OBJ)
    ob = bpy.context.selected_objects[0]
    ob.name = name
    me = ob.data
    co = np.array([v.co[:] for v in me.vertices])
    mn, mx = co.min(0), co.max(0)
    uv = me.uv_layers.active or me.uv_layers.new()
    for poly in me.polygons:  # planar front projection: the thumbnail spans the bag's bounding box
        poly.use_smooth = True
        for li in poly.loop_indices:
            c = co[me.loops[li].vertex_index]
            uv.data[li].uv = ((c[0] - mn[0]) / (mx[0] - mn[0]), (c[1] - mn[1]) / (mx[1] - mn[1]))
    size = mx - mn
    ob.scale = (aspect / (size[0] / size[1]), 1, 1)  # keep the thumbnail's aspect ratio

    mat = bpy.data.materials.new(name + '_mat')
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes['Principled BSDF']
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = bimg
    tex.extension = 'EXTEND'
    nt.links.new(bsdf.inputs['Base Color'], tex.outputs['Color'])
    bsdf.inputs['Roughness'].default_value = 0.1
    if photo:
        noise = nt.nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = random.uniform(1.5, 5)
        noise.inputs['Detail'].default_value = 6
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = random.uniform(0.15, 0.5)
        nt.links.new(bump.inputs['Height'], noise.outputs['Fac'])
        nt.links.new(bsdf.inputs['Normal'], bump.outputs['Normal'])
        ramp = nt.nodes.new('ShaderNodeMapRange')
        ramp.inputs['To Min'].default_value = random.uniform(0.12, 0.25)
        ramp.inputs['To Max'].default_value = random.uniform(0.3, 0.5)
        nt.links.new(ramp.inputs['Value'], noise.outputs['Fac'])
        nt.links.new(bsdf.inputs['Roughness'], ramp.outputs['Result'])
        bsdf.inputs['Metallic'].default_value = random.uniform(0, 0.25)
        bsdf.inputs['Clearcoat'].default_value = random.uniform(0.3, 1)
        bsdf.inputs['Clearcoat Roughness'].default_value = random.uniform(0.03, 0.2)
    me.materials.clear()
    me.materials.append(mat)

    wr = bpy.data.textures.new(name + '_wr', 'CLOUDS')
    wr.noise_scale = random.uniform(2, 6)
    mod = ob.modifiers.new('wrinkle', 'DISPLACE')
    mod.texture = wr
    mod.strength = random.uniform(0.2, 0.8)
    mod.mid_level = 0.5
    ob.rotation_euler = (radians(90), 0, 0)  # upright: width X, height Z, front faces -Y
    return ob, size[0] * ob.scale[0], size[1], mod, wr


def textured_plane(name, size, loc, rot, img_path=None, colour=None):
    bpy.ops.mesh.primitive_plane_add(size=size, location=loc, rotation=rot)
    pl = bpy.context.selected_objects[0]
    pl.name = name
    mat = bpy.data.materials.new(name + '_mat')
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes['Principled BSDF']
    node = None
    if img_path:
        node = mat.node_tree.nodes.new('ShaderNodeTexImage')
        node.image = bpy.data.images.load(img_path)
        mat.node_tree.links.new(bsdf.inputs['Base Color'], node.outputs['Color'])
    else:
        bsdf.inputs['Base Color'].default_value = (*colour, 1)
    pl.data.materials.append(mat)
    return pl, node


def view_bbox(scene, ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    pts = [bpy_extras.object_utils.world_to_camera_view(scene, scene.camera, ev.matrix_world @ Vector(c)) for c in ev.bound_box]
    xs, ys = [p.x for p in pts], [p.y for p in pts]
    return min(xs), max(xs), min(ys), max(ys)


def set_border(scene, box, margins=(0, 0, 0, 0)):
    x0, x1, y0, y1 = box
    w, h = x1 - x0, y1 - y0
    r = scene.render
    r.use_border, r.use_crop_to_border = True, True
    r.border_min_x = float(np.clip(x0 - margins[0] * w, 0, 1))
    r.border_max_x = float(np.clip(x1 + margins[1] * w, 0, 1))
    r.border_min_y = float(np.clip(y0 - margins[2] * h, 0, 1))
    r.border_max_y = float(np.clip(y1 + margins[3] * h, 0, 1))


def look_at(cam, target):
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat('-Z', 'Y').to_euler()


def main():
    argv = sys.argv[sys.argv.index('--') + 1:]
    path, out_root, mode = argv[:3]
    n_views = int(argv[3]) if len(argv) > 3 else 55
    photo = mode == 'photo'
    random.seed(basename(path) + mode)
    out_dir = join(out_root, splitext(basename(path))[0])
    makedirs(out_dir, exist_ok=True)

    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(confirm=False)
    scene = bpy.context.scene
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 92
    scene.render.resolution_x = scene.render.resolution_y = int(os.environ.get('SYN_RES_MESH', '1024'))
    scene.eevee.taa_render_samples = int(os.environ.get('SYN_TAA', '64'))
    scene.render.resolution_percentage = 100

    bimg, aspect = texture_from_matte(path)
    bag, bw, bh, mod, wr = make_bag('bag', bimg, aspect, photo)

    cam_data = bpy.data.cameras.new('camera')
    cam_data.lens = 50
    cam = bpy.data.objects.new('camera', cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    dist = 2.6 * max(bw, bh)  # bag fills roughly half of the frame; the border crop does the rest

    if not photo:
        bg_paths = glob.glob(join(DTD, '**', '*.jpg'), recursive=True)
        _, bg_node = textured_plane('bg', 12 * max(bw, bh), (0, 20, 0), (radians(90), 0, 0), img_path=bg_paths[0])
        light_data = bpy.data.lights.new('sun', 'SUN')
        light_data.energy = 10
        light = bpy.data.objects.new('sun', light_data)
        scene.collection.objects.link(light)
        light.location = (0, -80, 20)
        cam.location = (0, -dist, 0)
        cam.rotation_euler = (radians(90), 0, 0)
        poses = sorted(set([(p, 0, 0) for p in range(-30, 31, 15)] + [(0, t, 0) for t in range(-3, 4, 3)]
                           + [(0, 0, s) for s in range(-30, 31, 15)]))
        for i, light_rot in enumerate(range(-100, 101, 50)):
            for phi, theta, psi in poses:
                save = join(out_dir, f'{i:03d}_{phi:03d}_{theta:03d}_{psi:03d}.jpg')
                if exists(save):
                    continue
                bg_node.image = bpy.data.images.load(random.choice(bg_paths))
                light.rotation_euler = (radians(30), 0, radians(light_rot))
                bag.rotation_euler = (radians(90 + phi), radians(theta), radians(psi))
                mod.strength = random.uniform(0.2, 0.8)
                wr.noise_scale = random.uniform(2, 6)
                bpy.context.view_layer.update()
                set_border(scene, view_bbox(scene, bag))
                scene.render.filepath = save
                bpy.ops.render.render(write_still=True)
        return

    # ---------------------------------------------------------------- photo mode
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'CUDA'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.device = 'GPU'
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.render.resolution_x = scene.render.resolution_y = 512

    world = bpy.data.worlds.new('world')
    scene.world = world
    world.use_nodes = True
    wn = world.node_tree
    env = wn.nodes.new('ShaderNodeTexEnvironment')
    mapping = wn.nodes.new('ShaderNodeMapping')
    coord = wn.nodes.new('ShaderNodeTexCoord')
    wn.links.new(mapping.inputs['Vector'], coord.outputs['Generated'])
    wn.links.new(env.inputs['Vector'], mapping.outputs['Vector'])
    wn.links.new(wn.nodes['Background'].inputs['Color'], env.outputs['Color'])
    hdris = sorted(glob.glob(join(HDRI, '*.hdr')))

    area_data = bpy.data.lights.new('ceiling', 'AREA')
    area_data.size = 30
    area = bpy.data.objects.new('ceiling', area_data)
    scene.collection.objects.link(area)

    bottom = -bh / 2
    shelf, _ = textured_plane('shelf', 400, (0, 0, bottom - 0.3), (0, 0, 0), colour=(0.6, 0.6, 0.6))
    wall, _ = textured_plane('wall', 400, (0, 12, 0), (radians(90), 0, 0), colour=(0.2, 0.2, 0.2))
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -3.5, bottom))
    lip = bpy.context.selected_objects[0]
    lip_mat = bpy.data.materials.new('lip')
    lip_mat.use_nodes = True
    lip.data.materials.append(lip_mat)

    # neighbours: two more bags textured with other products from the same folder
    others = [p for p in sorted(glob.glob(join(dirname(path), '*.png'))) if p != path]
    nbrs = []
    for k, side in enumerate((-1, 1)):
        nimg, nasp = texture_from_matte(random.choice(others))
        nb = make_bag(f'nbr{k}', nimg, nasp, True)
        nbrs.append((nb, side))

    for v in range(n_views):
        save = join(out_dir, f'{v:03d}.jpg')
        if exists(save):
            continue
        env.image = bpy.data.images.load(random.choice(hdris), check_existing=True)
        mapping.inputs['Rotation'].default_value = (0, 0, random.uniform(0, 2 * pi))
        wn.nodes['Background'].inputs['Strength'].default_value = random.uniform(0.15, 1.6)
        area.location = (random.uniform(-10, 10), random.uniform(-25, -5), random.uniform(25, 45))
        area.rotation_euler = (radians(random.uniform(-25, 0)), 0, 0)
        area_data.energy = random.choice([0, 0, random.uniform(5000, 120000)])
        area_data.color = (1, random.uniform(0.9, 1), random.uniform(0.8, 1))

        bag.rotation_euler = (radians(90 + random.uniform(-12, 12)), radians(random.uniform(-4, 4)), radians(random.uniform(-15, 15)))
        mod.strength = random.uniform(0.2, 0.9)
        wr.noise_scale = random.uniform(2, 6)
        gap = random.uniform(-0.12, 0.05)  # bags on a shelf overlap or nearly touch
        for (nb, nw, nh, _, _), side in nbrs:
            nb.location = (side * (bw / 2 + nw / 2 + gap * bw), random.uniform(-0.8, 0.8), bottom + nh / 2)
            nb.rotation_euler = (radians(90 + random.uniform(-10, 10)), 0, radians(random.uniform(-15, 15)))
            nb.hide_render = random.random() < 0.15
        g = random.uniform(0.3, 0.9)
        shelf.data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (g, g, g * random.uniform(0.85, 1), 1)
        g = random.uniform(0.02, 0.5)
        wall.data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (g, g, g, 1)
        lip.hide_render = random.random() < 0.4
        lip.scale = (400, 0.3, bh * random.uniform(0.04, 0.2))
        lip.location = (0, random.uniform(-4.5, -2.8), bottom + random.uniform(-0.02, 0.03) * bh)
        c = random.choice([(0.9, 0.9, 0.9), (0.95, 0.85, 0.2), (0.8, 0.1, 0.1), (0.15, 0.15, 0.15), (0.85, 0.85, 0.8)])
        lip_mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (*c, 1)

        az, el = radians(random.uniform(-25, 25)), radians(random.uniform(-8, 22))
        cam.location = (dist * sin(az) * cos(el), -dist * cos(az) * cos(el), dist * sin(el))
        look_at(cam, (0, 0, 0))
        cam_data.lens = random.uniform(35, 70)
        bpy.context.view_layer.update()
        m = [random.uniform(-0.03, 0.1) for _ in range(4)]  # detector-box jitter lets neighbours bleed in
        set_border(scene, view_bbox(scene, bag), m)
        scene.render.filepath = save
        bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    main()
