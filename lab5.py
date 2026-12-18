"""ЛР 5: обратная трассировка лучей для сцены из треугольников."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull


EPS = 1e-6


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def triangles_of_object(obj):
    """Строит треугольники пола, куба или пирамиды."""
    x, y = obj["position"][:2]
    if obj["type"] == "floor":
        s = obj["size"] / 2
        v = np.array([[x - s, y - s, 0], [x + s, y - s, 0],
                      [x + s, y + s, 0], [x - s, y + s, 0]])
        return v[[[0, 1, 2], [0, 2, 3]]]
    if obj["type"] == "cube":
        s = obj["size"]
        center = np.array([x, y, s / 2])
        v = np.array(list(product([-s / 2, s / 2], repeat=3))) + center
    elif obj["type"] == "pyramid":
        s = obj["size"] / 2
        v = np.array([[x - s, y - s, 0], [x + s, y - s, 0],
                      [x + s, y + s, 0], [x - s, y + s, 0],
                      [x, y, obj["height"]]])
    else:
        raise ValueError(f'Неизвестный объект: {obj["type"]}')
    faces = v[ConvexHull(v).simplices]
    center = v.mean(axis=0)
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    inward = np.einsum("ij,ij->i", normals, faces[:, 0] - center) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return faces


def make_scene(config):
    pieces, material_ids = [], []
    for i, obj in enumerate(config["objects"]):
        faces = triangles_of_object(obj)
        pieces.append(faces)
        material_ids.extend([i] * len(faces))
    faces = np.concatenate(pieces)
    n = unit(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]))
    return faces, n, np.array(material_ids)


def trace(origins, directions, faces, max_distance=np.inf):
    """Ближайшее пересечение луча и треугольника по Мёллеру–Трумбору."""
    best = np.full(len(directions), np.inf)
    hit = np.full(len(directions), -1, dtype=int)
    for i, (a, b, c) in enumerate(faces):
        e1, e2 = b - a, c - a
        h = np.cross(directions, e2)
        det = h @ e1
        inv_det = np.divide(1, det, out=np.zeros_like(det),
                            where=np.abs(det) > EPS)
        s = origins - a
        u = np.einsum("ij,ij->i", s, h) * inv_det
        q = np.cross(s, e1)
        v = np.einsum("ij,ij->i", directions, q) * inv_det
        t = (q @ e2) * inv_det
        inside = ((np.abs(det) > EPS) & (u >= -EPS) & (v >= -EPS)
                  & (u + v <= 1 + EPS))
        selected = np.flatnonzero(inside & (t > EPS) & (t < best)
                                  & (t < max_distance))
        best[selected] = t[selected]
        hit[selected] = i
    return hit, best


def cosine_bounce(normals, rng):
    """Случайные направления над поверхностью с распределением cos(theta)/pi."""
    u, v = rng.random((2, len(normals)))
    radius = np.sqrt(u)
    angle = 2 * np.pi * v
    helper = np.tile([0., 0., 1.], (len(normals), 1))
    helper[np.abs(normals[:, 2]) > .9] = [1., 0., 0.]
    tangent = unit(np.cross(helper, normals))
    bitangent = np.cross(normals, tangent)
    return (tangent * (radius * np.cos(angle))[:, None]
            + bitangent * (radius * np.sin(angle))[:, None]
            + normals * np.sqrt(1 - u)[:, None])


def render(config, shadows=True):
    faces, normals, material_ids = make_scene(config)
    final_width, final_height = config["resolution"]
    aa = config.get("antialiasing", 1)
    width, height = final_width * aa, final_height * aa
    eye = np.array(config["camera"]["eye"], dtype=float)
    target = np.array(config["camera"]["target"], dtype=float)
    forward = unit(target - eye)
    right = unit(np.cross(forward, [0, 0, 1]))
    up = np.cross(right, forward)
    scale = np.tan(np.deg2rad(config["camera"]["fov_degrees"]) / 2)
    xx, yy = np.meshgrid((2 * (np.arange(width) + .5) / width - 1) * width / height,
                         1 - 2 * (np.arange(height) + .5) / height)
    directions = unit(forward + scale * (xx[..., None] * right + yy[..., None] * up))
    directions = directions.reshape(-1, 3)
    origins = np.broadcast_to(eye, directions.shape)
    rays = np.arange(len(directions))
    throughput = np.ones((len(directions), 3))
    rgb = np.zeros_like(throughput)
    background = np.array(config["background"], dtype=float)
    rng = np.random.default_rng(config.get("seed", 7))
    primary_hits = None

    for bounce in range(config.get("max_bounces", 2)):
        hit, distance = trace(origins, directions, faces)
        if bounce == 0:
            primary_hits = hit.reshape(height, width)
        missed = hit < 0
        rgb[rays[missed]] += throughput[missed] * background
        mask = ~missed
        if not np.any(mask):
            break
        p = origins[mask] + distance[mask, None] * directions[mask]
        n = normals[hit[mask]]
        view = -directions[mask]
        objects = config["objects"]
        mats = [objects[j]["material"] for j in material_ids[hit[mask]]]
        kd = np.array([m["diffuse"] for m in mats])
        ks = np.array([m["specular"] for m in mats])
        power = np.array([m["shininess"] for m in mats])
        direct = np.zeros_like(kd)
        for light in config["lights"]:
            light_pos = np.array(light["position"], dtype=float)
            to_light = light_pos - p
            r2 = np.einsum("ij,ij->i", to_light, to_light)
            r = np.sqrt(r2)
            l = to_light / r[:, None]
            nl = np.maximum(np.einsum("ij,ij->i", n, l), 0)
            emission_axis = unit(np.array(light["target"]) - light_pos)
            emission = np.maximum((-l) @ emission_axis, 0)
            visible = (nl > 0) & (emission > 0)
            if shadows and np.any(visible):
                idx = np.flatnonzero(visible)
                blockers, _ = trace(p[idx] + EPS * 10 * n[idx], l[idx],
                                    faces, r[idx] - EPS * 10)
                visible[idx] = blockers < 0
            reflected = 2 * nl[:, None] * n - l
            spec = np.maximum(np.einsum("ij,ij->i", reflected, view), 0) ** power
            # L_o = L_i (k_d cos α + k_s max(0, R·V)^q)
            diffuse = kd * nl[:, None]
            glossy = ks * spec[:, None]
            intensity = np.array(light["intensity"], dtype=float)
            incoming = (visible * emission / r2)[:, None] * intensity
            direct += incoming * (diffuse + glossy)

        rgb[rays[mask]] += throughput[mask] * direct
        if bounce + 1 == config.get("max_bounces", 2):
            break
        # При PDF = cos(theta)/pi множитель Ламберта сокращается до kd.
        throughput = throughput[mask] * kd
        rays = rays[mask]
        origins = p + EPS * 10 * n
        directions = cosine_bounce(n, rng)

    # Усреднение подпикселей в линейном RGB, нормировка и гамма-коррекция.
    rgb = rgb.reshape(final_height, aa, final_width, aa, 3).mean(axis=(1, 3))
    settings = config["normalization"]
    mode = settings["mode"]
    if config["gamma"] <= 0:
        raise ValueError("gamma должна быть больше нуля")
    if mode == "max":
        normalizer = np.max(rgb)
    elif mode == "mean":
        if settings["target_mean"] <= 0:
            raise ValueError("target_mean должна быть больше нуля")
        luminance = rgb @ np.array([0.2126, 0.7152, 0.0722])
        normalizer = np.mean(luminance) / settings["target_mean"]
    elif mode == "fixed":
        normalizer = settings["value"]
        if normalizer <= 0:
            raise ValueError("value должен быть больше нуля")
    else:
        raise ValueError(f"Неизвестный режим нормировки: {mode}")
    normalizer = max(normalizer, EPS)
    display = np.clip(rgb / normalizer, 0, 1) ** (1 / config["gamma"])
    image = Image.fromarray(np.uint8(np.rint(display * 255)), "RGB")
    return image, rgb, primary_hits, normalizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("scene.json")))
    parser.add_argument("--output", default="result.png")
    parser.add_argument("--no-shadows", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))

    print("max_bounces =", config.get("max_bounces", 2), "aa =", config.get("antialiasing"))

    image, linear, hit, normalizer = render(config, shadows=not args.no_shadows)
    image.save(args.output)
    print(f"Треугольников: {len(make_scene(config)[0])}; пикселей: {image.width}x{image.height}")
    print(f"Лучей с пересечением: {np.count_nonzero(hit >= 0)} из {hit.size}")
    print(f"Делитель нормировки ({config['normalization']['mode']}): {normalizer:.6f}")
    print(f"Файл: {args.output}")


if __name__ == "__main__":
    main()
