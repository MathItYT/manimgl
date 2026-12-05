"""
What a Mesh3D is made of, as a metallic-roughness material, the one glTF and Blender's
Principled BSDF share:

    brick = PBRMaterial(
        texture="bricks.jpg",            # its color, an image, multiplied by `color`
        bump="bricks_height.png",        # relief from a grayscale image, or normal_map= one
        roughness=0.9,
        uv_scale=(6, 3),                 # the image repeated six times across, three up
    )
    glowing = PBRMaterial(color=WHITE, emissive=WHITE, emissive_strength=1.5)
    wall = Mesh3D(Rectangle(14, 7), material=brick)

Images are a file's name, found as images are, a PIL image or an array of pixels. Lit by the
scene's lights, see manimlib.mobject.lights; in a scene with none a Mesh3D is lit as every other
surface is, and only its color and emission show.
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Materials'

import hashlib
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from manimlib.constants import BLACK
from manimlib.utils.color import color_to_rgb

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Opacity
    from manimlib.typing import ManimColor

__all__ = ["PBRMaterial", "normal_map_from_height", "texture_path", "gradient_environment"]


def _save(image: Image.Image) -> str:
    """An image as a file, named by its contents so that each is written once"""
    image = image.convert("RGBA")
    digest = hashlib.sha1(image.tobytes() + str(image.size).encode()).hexdigest()
    folder = Path(tempfile.gettempdir()) / "manimgl_textures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{digest}.png"
    if not path.exists():
        image.save(path, "PNG", compress_level=1)
    return str(path)


def _as_image(source) -> Image.Image:
    if isinstance(source, Image.Image):
        return source
    if isinstance(source, np.ndarray):
        array = source
        if array.dtype != np.uint8:
            array = np.clip(array * (255 if array.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
        return Image.fromarray(array)
    from manimlib.utils.images import get_full_raster_image_path
    return Image.open(get_full_raster_image_path(str(source)))


def texture_path(source) -> str:
    """Where the image `source` is as a file the gpu reads, see the module's docstring"""
    if isinstance(source, (str, Path)) and not isinstance(source, np.ndarray):
        from manimlib.utils.images import get_full_raster_image_path
        return str(get_full_raster_image_path(str(source)))
    return _save(_as_image(source))


def normal_map_from_height(source, strength: float = 2.0) -> Image.Image:
    """
    A tangent space normal map from a grayscale height map, white high: how a surface leans
    where its height changes, for relief without moving any point. Wraps round its edges, so
    that a tiling height map makes a tiling normal map.
    """
    height = np.asarray(_as_image(source).convert("L"), dtype=np.float64) / 255.0
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    dy = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * strength
    normal = np.stack([-dx, -dy, np.ones_like(height)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return Image.fromarray(np.round((normal * 0.5 + 0.5) * 255).astype(np.uint8))


def _flat(rgba) -> str:
    return _save(Image.fromarray(np.array([[rgba]], dtype=np.uint8), "RGBA"))


class PBRMaterial(object):
    """
    color: multiplies the mesh's own colors, those of what it was made from; None leaves them
    texture: an image for its color, see the module's docstring
    normal_map: a tangent space normal map; bump: a grayscale height map made into one, as
        strong as bump_strength
    normal_strength: how strongly the normal map tilts the surface
    roughness: from 0, a mirror, to 1, matte; metallic: from 0, plastic or stone, to 1, metal
    metallic_roughness_map: an image whose green says roughness and blue metalness, as glTF
        has it, each multiplying the factor
    emissive: the color it gives off itself, whatever lights it; black for none
    emissive_strength, emissive_map: how strongly, and an image multiplying it
    uv_scale, uv_offset: how many times images repeat across it, and where they start
    screen_reflections: whether it mirrors what else is on screen, as well as its
        surroundings; costly where it covers much of the frame, a city's windows say. A
        number between 0 and 1 mirrors it that much, see Mesh3D.set_screen_reflections
    alpha_cutoff: above 0, its color image's alpha cuts it out, a leaf or a fence say, kept
        where the alpha is at least this and gone elsewhere, its shadow too; 0 for none
    """

    def __init__(
        self,
        color: ManimColor | None = None,
        texture=None,
        normal_map=None,
        bump=None,
        bump_strength: float = 2.0,
        normal_strength: float = 1.0,
        roughness: float = 0.5,
        metallic: float = 0.0,
        metallic_roughness_map=None,
        emissive: ManimColor = BLACK,
        emissive_strength: float = 1.0,
        emissive_map=None,
        uv_scale: tuple[float, float] = (1.0, 1.0),
        uv_offset: tuple[float, float] = (0.0, 0.0),
        opacity: Opacity = 1.0,
        alpha_cutoff: float = 0.0,
        screen_reflections: bool = True,
    ):
        self.color = color
        self.texture = texture
        if bump is not None and normal_map is None:
            normal_map = normal_map_from_height(bump, bump_strength)
        self.normal_map = normal_map
        self.normal_strength = normal_strength
        self.roughness = roughness
        self.metallic = metallic
        self.metallic_roughness_map = metallic_roughness_map
        self.emissive = emissive
        self.emissive_strength = emissive_strength
        self.emissive_map = emissive_map
        self.uv_scale = tuple(uv_scale)
        self.uv_offset = tuple(uv_offset)
        self.opacity = opacity
        self.alpha_cutoff = alpha_cutoff
        self.screen_reflections = screen_reflections

    def uniforms(self) -> dict:
        base = (1.0, 1.0, 1.0) if self.color is None else color_to_rgb(self.color)
        emissive = np.asarray(color_to_rgb(self.emissive)) * self.emissive_strength
        return dict(
            base_color=[*base, self.opacity],
            emissive=[*emissive, float(getattr(self, "alpha_cutoff", 0.0))],
            pbr=[self.roughness, self.metallic, self.normal_strength, 0.0],
            uv_transform=[*self.uv_scale, *self.uv_offset],
            options=[float(np.clip(float(getattr(self, "screen_reflections", True)), 0.0, 1.0)), 0.0, 0.0, 0.0],
        )

    def texture_files(self) -> dict[str, str]:
        """Each image the shader reads, a flat one standing in for each not given"""
        white = _flat((255, 255, 255, 255))
        return {
            "BaseColorMap": texture_path(self.texture) if self.texture is not None else white,
            "NormalMap": texture_path(self.normal_map) if self.normal_map is not None else _flat((128, 128, 255, 255)),
            "MetalRoughMap": texture_path(self.metallic_roughness_map) if self.metallic_roughness_map is not None else white,
            "EmissiveMap": texture_path(self.emissive_map) if self.emissive_map is not None else white,
        }

    def copy(self) -> PBRMaterial:
        result = object.__new__(PBRMaterial)
        result.__dict__.update(self.__dict__)
        return result


def gradient_environment(
    zenith: ManimColor = "#4a6a9a",
    horizon: ManimColor = "#c8c8c8",
    ground: ManimColor = "#3a3330",
    sun: ManimColor | None = None,
    sun_direction=(0.4, -0.6, 0.7),
    size: tuple[int, int] = (512, 256),
) -> Image.Image:
    """
    Surroundings for Scene.set_environment made of colors: a sky from `zenith` down to
    `horizon`, the ground below, and a sun along `sun_direction` if given, as an equirectangular
    image with z up
    """
    w, h = size
    v = (np.arange(h) + 0.5) / h
    u = (np.arange(w) + 0.5) / w
    theta = v * np.pi
    phi = (u - 0.5) * 2 * np.pi
    z = np.cos(theta)[:, None] * np.ones((1, w))
    x = np.sin(theta)[:, None] * np.cos(phi)[None, :]
    y = np.sin(theta)[:, None] * np.sin(phi)[None, :]
    top, mid, low = (np.asarray(color_to_rgb(c)) for c in (zenith, horizon, ground))
    up = np.clip(z, 0, 1)[..., None] ** 0.6
    down = np.clip(-z, 0, 1)[..., None] ** 0.4
    image = np.where(z[..., None] >= 0, mid * (1 - up) + top * up, mid * (1 - down) + low * down)
    if sun is not None:
        d = np.asarray(sun_direction, dtype=float)
        d /= np.linalg.norm(d)
        glow = np.clip(x * d[0] + y * d[1] + z * d[2], 0, 1) ** 400
        image = image + np.asarray(color_to_rgb(sun))[None, None, :] * glow[..., None] * 3
    return Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
