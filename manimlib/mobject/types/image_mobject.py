from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Media & Shaders'

import numpy as np
from PIL import Image

from manimlib.constants import DL, DR, UL, UR
from manimlib.mobject.mobject import Mobject
from manimlib.renderer.texture import ImageFile
from manimlib.utils.bezier import inverse_interpolate
from manimlib.utils.images import get_full_raster_image_path
from manimlib.utils.iterables import listify
from manimlib.utils.iterables import resize_with_interpolation
from manimlib.typing import UnsignedFloat

from typing import TYPE_CHECKING
from manimlib.typing import PositiveFloat
from manimlib.typing import OneOf

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import ImagePath
    from typing import Sequence, Tuple
    from manimlib.renderer.texture import TextureSource
    from manimlib.typing import Vect3


class ImageMobject(Mobject):
    shader_file: str = "image.wgsl"
    data_dtype: np.dtype = np.dtype([
        ('point', np.float32, (3,)),
        ('im_coords', np.float32, (2,)),
        ('opacity', np.float32, (1,)),
    ])
    # The four corners are expanded into the two triangles covering them by the vertex
    # shader, six of the vertices drawn doing that and the rest collapsing
    verts_per_record: int = 6

    def __init__(
        self,
        filename: Annotated[ImagePath, Example('"image.png"')],
        height: PositiveFloat = 4.0,
        flip: Annotated[bool, OneOf("flip_horizontal")] = False,
        mirror: Annotated[bool, OneOf("flip_horizontal")] = False,
        flip_horizontal: Annotated[bool, OneOf("flip_horizontal")] = False,
        flip_vertical: bool = False,
        **kwargs
    ):
        self.height = height
        super().__init__(textures={"Texture": self.init_texture(filename)}, **kwargs)
        if flip or mirror or flip_horizontal or flip_vertical:
            self.mirror(
                horizontal=bool(flip or mirror or flip_horizontal),
                vertical=bool(flip_vertical),
            )

    def init_texture(self, filename: str) -> TextureSource:
        """
        Where the pixels drawn over the four corners come from, which for an image is the
        file itself. Overridden by anything drawing the same quad from somewhere else, a
        frame of a video say, see VideoMobject.
        """
        self.image_path = get_full_raster_image_path(filename)
        self.image = Image.open(self.image_path)
        return ImageFile(self.image_path)

    def init_data(self) -> None:
        super().init_data(length=4)
        self.data["point"] = [UL, DL, UR, DR]
        self.data["im_coords"] = [(0, 0), (0, 1), (1, 0), (1, 1)]
        self.data["opacity"] = self.opacity

    def get_source_size(self) -> Tuple[int, int]:
        """The pixel size of what is drawn, which is what fixes the aspect ratio"""
        return self.image.size

    def init_points(self) -> None:
        width, height = self.get_source_size()
        self.set_width(2 * width / height, stretch=True)
        self.set_height(self.height)

    def set_opacity(self, opacity: float, recurse: bool = True):
        with self.data.being_written() as data:
            data["opacity"][:, 0] = resize_with_interpolation(
                np.array(listify(opacity)),
                self.get_num_points()
            )
        return self

    def set_color(self, color, opacity=None, recurse=None):
        return self

    def mirror(self, horizontal: bool = True, vertical: bool = False):
        with self.data.being_written() as data:
            if horizontal:
                data["im_coords"][:, 0] = 1.0 - data["im_coords"][:, 0]
            if vertical:
                data["im_coords"][:, 1] = 1.0 - data["im_coords"][:, 1]
        return self

    def flip_horizontal(self):
        return self.mirror(horizontal=True, vertical=False)

    def flip_vertical(self):
        return self.mirror(horizontal=False, vertical=True)

    def point_to_rgb(self, point: Vect3) -> Vect3:
        x0, y0 = self.get_corner(UL)[:2]
        x1, y1 = self.get_corner(DR)[:2]
        x_alpha = inverse_interpolate(x0, x1, point[0])
        y_alpha = inverse_interpolate(y0, y1, point[1])
        if not (0 <= x_alpha <= 1 and 0 <= y_alpha <= 1):
            raise ValueError("Cannot sample color from outside an image")

        pw, ph = self.image.size
        rgb = self.image.getpixel((
            int((pw - 1) * x_alpha),
            int((ph - 1) * y_alpha),
        ))[:3]
        return np.array(rgb) / 255

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="2.5" y="4.5" width="19" height="15" rx="1.5" fill="#1E293B" stroke="#94A3B8" stroke-width="1.3"/>'
        '<circle cx="16.5" cy="9" r="2" fill="#FFFF00"/>'
        '<path d="M3.5 18.5L9.5 11L13 15.2L15.5 12.8L20.5 18.5Z" fill="#83C167"/>'
        '</svg>'
    )
