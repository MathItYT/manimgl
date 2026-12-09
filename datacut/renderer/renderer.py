from __future__ import annotations

import wgpu
import numpy as np

from datacut.constants import FRAME_WIDTH
from datacut.renderer.depth_peeling import DepthPeeler
from datacut.renderer.gpu import Gpu, RenderPass, UNIFORM_BLOCKS, RECORDS
from datacut.renderer.material import Material
from datacut.renderer.post_process import MobjectPostProcessor
from datacut.renderer.shared_buffer import SharedBuffer
from datacut.utils import native as native_ops
from datacut.utils.iterables import batch_by_comparison
from datacut.utils.render_geometry import leader_bounds
from datacut.utils.render_geometry import order_leaders
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Callable, Iterable
    from datacut.mobject.mobject import Mobject
    from datacut.renderer.drawing import Drawing
    from datacut.renderer.shared_buffer import SharedBuffer

# Imported on first use, see Renderer.get_vfx_group, since importing it here would be circular
CameraFrame = None


def _exact_float(value) -> bool:
    """Whether a z_index compares as a float64 just as it does as itself"""
    if type(value) is float:
        return True
    return type(value) in (int, bool) and -2**53 <= value <= 2**53


def native_leaders_order(
    z: list,
    bbs: list[np.ndarray],
    fixed: list[bool],
    owner: list[int],
    r_extras: list[float],
    camera: tuple[float, float, float] | None,
    groups: list,
) -> list[int] | None:
    """
    order_leaders of leader_bounds, worked out natively, see datacut.utils.native: None for
    what would not come out the same, z_indices which do not compare as float64s do and boxes
    not held in float64, left to those two.
    """
    if not all(_exact_float(v) for v in z):
        return None
    if not all(bb.dtype == np.float64 for bb in bbs):
        return None
    numbers: dict[int, int] = {}
    group_numbers = [
        -1 if g is None else numbers.setdefault(id(g), len(numbers))
        for g in groups
    ]
    return native_ops.leaders_order_from_bounds(
        [float(v) for v in z], bbs, fixed, owner, r_extras, camera, group_numbers,
    )

FRAMES_BEFORE_BUNDLING = 2


class Bundling(object):
    def __init__(self, allowed: bool = True):
        self.allowed = allowed
        self.bundle: Any = None
        self.settled = 0
        self.stale = True

    def invalidate(self) -> None:
        self.stale = True

    def take(self, make: Callable[[], Any]) -> Any:
        if self.stale:
            self.stale = False
            self.settled = 0
            self.bundle = None
        else:
            self.settled += 1
            if self.bundle is None and self.allowed and self.settled >= FRAMES_BEFORE_BUNDLING:
                self.bundle = make()
        return self.bundle


class Renderer(object):
    def __init__(self, gpu: Gpu, bundle: bool = True, together: bool = True):
        self.gpu = gpu
        self.camera: Any = None
        self.post_processor = MobjectPostProcessor(self.gpu)
        self.post_processor.renderer = self
        self.may_merge = together
        self.bundling = Bundling(allowed=bundle)
        self.materials: dict[tuple, Material] = dict()
        self.drawings: dict[Mobject, Drawing] = dict()
        self.offscreen_drawings: dict[Mobject, Drawing] = dict()
        self.offscreen_leaders: dict[Mobject, list[Drawing]] = dict()
        self.drawn: list[Drawing] = []
        self.leaders: list[Drawing] = []
        self.run_lengths: tuple = ()
        self.samples = gpu.samples
        self.rebinds = 0
        self.shared_buffers: dict[tuple, SharedBuffer] = dict()
        # See-through surfaces tested for depth are depth peeled after the rest of the frame,
        # see renderer.depth_peeling; turned off, they are drawn with the rest, in no order
        self.depth_peeling = True
        self.peeler = DepthPeeler(gpu)
        self.peeled: list[Drawing] = []

    def uniform_buffer(self, block_size: int) -> SharedBuffer:
        return self.shared_buffer(
            ("uniforms", block_size), self.gpu.mobject_layout, wgpu.BufferUsage.UNIFORM,
            "min-uniform-buffer-offset-alignment", UNIFORM_BLOCKS * block_size,
        )

    def data_buffer(self, record_size: int) -> SharedBuffer:
        layout, _ = self.gpu.bind_layouts()
        return self.shared_buffer(
            ("records", record_size), layout, wgpu.BufferUsage.STORAGE,
            "min-storage-buffer-offset-alignment", RECORDS * record_size,
        )

    def shared_buffer(
        self, key: tuple, layout: Any, usage: int, limit: str, first_capacity: int,
    ) -> SharedBuffer:
        if key not in self.shared_buffers:
            self.shared_buffers[key] = SharedBuffer(
                self.gpu, layout, usage, self.gpu.device.limits[limit], first_capacity, owner=self,
            )
        return self.shared_buffers[key]

    def begin_writes(self) -> None:
        for shared in self.shared_buffers.values():
            shared.reset()

    def end_writes(self) -> None:
        for shared in self.shared_buffers.values():
            shared.upload()

    def release(self) -> None:
        self.bundling.invalidate()
        for shared in self.shared_buffers.values():
            shared.destroy()
        self.shared_buffers.clear()
        self.drawings.clear()
        self.offscreen_drawings.clear()
        self.offscreen_leaders.clear()
        self.materials.clear()
        self.drawn = []
        self.leaders = []
        self.peeled = []
        self.peeler.release()

    def get_vfx_group(self, mob: Mobject) -> Mobject | None:
        global CameraFrame
        if CameraFrame is None:
            from datacut.camera.camera_frame import CameraFrame
        group = getattr(mob, "_vfx_group", None)
        if group is not None and not isinstance(group, CameraFrame) and getattr(group, "has_vfx", lambda: False)():
            return group
        local = getattr(mob, "_vfx_local", None)
        if local is not None and not isinstance(local, CameraFrame) and getattr(local, "has_vfx", lambda: False)():
            return local
        if not isinstance(mob, CameraFrame) and getattr(mob, "has_vfx", lambda: False)():
            return mob
        return None

    def get_frame_vfx_list(self, mobjects: Iterable[Mobject] | None = None) -> list[Any]:
        effects: list[Any] = []
        seen_ids: set[int] = set()
        cam = self.camera
        if cam is not None:
            for eff in getattr(cam, "get_vfx_list", lambda: getattr(cam, "_vfx_effects", []))():
                if id(eff) not in seen_ids:
                    seen_ids.add(id(eff))
                    effects.append(eff)
            frame = getattr(cam, "frame", None)
            if frame is not None:
                for eff in getattr(frame, "get_vfx_list", lambda: [])():
                    if id(eff) not in seen_ids:
                        seen_ids.add(id(eff))
                        effects.append(eff)
        if mobjects is not None:
            from datacut.camera.camera_frame import CameraFrame
            for mob in mobjects:
                if isinstance(mob, CameraFrame):
                    for eff in mob.get_vfx_list():
                        if id(eff) not in seen_ids:
                            seen_ids.add(id(eff))
                            effects.append(eff)
        return effects

    def optimize_leaders_dag(self, leaders: list[Drawing]) -> list[Drawing]:
        """Reorder leaders using an occlusion DAG to batch VFX passes
        without changing the visual order (respecting 2D overlaps and z_index).
        """
        n = len(leaders)
        if n <= 1:
            return leaders

        # Only applied in 2D, so as not to disturb back-to-front depth in 3D
        frame = getattr(self.camera, "frame", None)
        if frame is not None:
            phi = getattr(frame, "get_phi", lambda: 0.0)()
            theta = getattr(frame, "get_theta", lambda: 0.0)()
            if abs(phi) > 1e-3 or abs(theta) > 1e-3:
                return leaders

        groups = [self.get_vfx_group(ldr.mobject) for ldr in leaders]
        unique_groups = {g for g in groups if g is not None}
        if not unique_groups:
            return leaders

        if frame is not None:
            cam_c = frame.get_center()
            cam_cx, cam_cy = float(cam_c[0]), float(cam_c[1])
            inv_scale = 1.0 / max(float(frame.get_scale()), 1e-6)
            camera = (cam_cx, cam_cy, inv_scale)
        else:
            camera = None

        # The bounding box of every member with points, and which leader it belongs to,
        # gathered into each leader's box by render_geometry.leader_bounds or natively
        bbs: list[np.ndarray] = []
        fixed: list[bool] = []
        owner: list[int] = []
        r_extras = [0.0] * n
        for idx_ldr, ldr in enumerate(leaders):
            members = ldr.members if ldr.members else (ldr,)
            n_before = len(bbs)
            for d in members:
                mob = d.mobject
                if not mob.has_points():
                    continue
                bbs.append(mob.get_bounding_box())
                fixed.append(
                    "is_fixed_in_frame" in mob.uniforms.array.dtype.names
                    and bool(mob.uniforms.array["is_fixed_in_frame"][0])
                )
                owner.append(idx_ldr)
            if len(bbs) > n_before:
                r_extra = 0.0
                grp = groups[idx_ldr]
                if grp is not None and hasattr(grp, "get_vfx_list"):
                    for eff in grp.get_vfx_list():
                        rad = float(getattr(eff, "radius", 0.0))
                        off = getattr(eff, "offset", None)
                        if off is not None and np.ndim(off) == 0:
                            # A share of the frame, as ChromaticAberration's, not pixels
                            r_extra = max(r_extra, rad * 0.015 + abs(float(off)) * FRAME_WIDTH)
                            continue
                        off_mag = float(np.hypot(off[0], off[1])) if off is not None else 0.0
                        r_extra = max(r_extra, (rad + off_mag) * 0.015)
                r_extras[idx_ldr] = r_extra

        z = [ldr.mobject.z_index for ldr in leaders]
        order = None
        if native_ops.leaders_order_from_bounds is not None:
            order = native_leaders_order(z, bbs, fixed, owner, r_extras, camera, groups)
        if order is None:
            bboxes = leader_bounds(bbs, fixed, owner, r_extras, camera)
            order = order_leaders(z, bboxes, groups)
        return [leaders[i] for i in order]

    def _prepare_offscreen_mobject(
        self,
        mobject: Mobject,
        held: dict[Mobject, Drawing],
    ) -> list[Drawing]:
        mob_drawings: list[Drawing] = []
        for sm in mobject.get_family():
            drawing_class = sm.drawing_class
            if len(sm.data) == 0 or not drawing_class.draws(sm):
                continue
            drawing = held.get(sm)
            if drawing is None or drawing.replacements is not sm.shader_code_replacements:
                drawing = drawing_class(self.material_for(sm, drawing_class), sm)
            self.offscreen_drawings[sm] = drawing
            drawing.write_uniforms()
            drawing.realize_textures()
            mob_drawings.append(drawing)

        if not mob_drawings:
            return []

        if not self.may_merge or len(mob_drawings) == 1:
            for d in mob_drawings:
                d.members = None
            leaders = list(mob_drawings)
        else:
            self.compare_uniforms(mob_drawings)
            runs = batch_by_comparison(
                mob_drawings,
                lambda prev, d: d.can_follow(prev),
            )
            leaders = []
            for run in runs:
                run[0].members = run if len(run) > 1 else None
                leaders.append(run[0])

        for leader in leaders:
            leader.write_records()

        return leaders

    def prepare_offscreen_mobjects(self, mobjects: Iterable[Mobject]) -> None:
        held = self.offscreen_drawings
        self.offscreen_drawings = dict()
        self.offscreen_leaders = dict()

        candidate_effects: list[Any] = []
        seen_effect_ids: set[int] = set()
        seen_holder_ids: set[int] = set()

        def collect_from_holder(holder: Any) -> None:
            if holder is None or id(holder) in seen_holder_ids:
                return
            seen_holder_ids.add(id(holder))
            for eff in getattr(holder, "get_vfx_list", lambda: [])():
                if id(eff) not in seen_effect_ids:
                    seen_effect_ids.add(id(eff))
                    candidate_effects.append(eff)

        for mobject in mobjects:
            for mob in mobject.get_family():
                collect_from_holder(mob)
                collect_from_holder(getattr(mob, "_vfx_group", None))
                collect_from_holder(getattr(mob, "_vfx_local", None))

        for eff in self.get_frame_vfx_list(mobjects):
            if id(eff) not in seen_effect_ids:
                seen_effect_ids.add(id(eff))
                candidate_effects.append(eff)

        for eff in candidate_effects:
            mask_mob = getattr(eff, "mask", None)
            if mask_mob is None or mask_mob in self.offscreen_leaders:
                continue
            if hasattr(eff, "_ensure_solid_stencil"):
                eff._ensure_solid_stencil(mask_mob)
            self.offscreen_leaders[mask_mob] = self._prepare_offscreen_mobject(mask_mob, held)

    def render_mobject_to_view(
        self,
        encoder: Any,
        mobject: Mobject,
        view: Any,
        load_op: wgpu.LoadOp = wgpu.LoadOp.clear
    ) -> None:
        leaders = self.offscreen_leaders.get(mobject)
        if leaders is None:
            self.begin_writes()
            leaders = self._prepare_offscreen_mobject(mobject, self.offscreen_drawings)
            self.offscreen_leaders[mobject] = leaders
            self.end_writes()

        if self.samples > 1:
            att = {
                "color_attachments": [{
                    "view": self.post_processor.msaa_mask_view,
                    "resolve_target": view,
                    "load_op": load_op,
                    "store_op": wgpu.StoreOp.store,
                    "clear_value": (0.0, 0.0, 0.0, 0.0),
                }],
                "depth_stencil_attachment": {
                    "view": self.post_processor.layer_depth_view,
                    "depth_clear_value": 1.0,
                    "depth_load_op": wgpu.LoadOp.clear,
                    "depth_store_op": wgpu.StoreOp.store,
                    "stencil_clear_value": 0,
                    "stencil_load_op": wgpu.LoadOp.clear,
                    "stencil_store_op": wgpu.StoreOp.store,
                },
            }
        else:
            att = {
                "color_attachments": [{
                    "view": view,
                    "load_op": load_op,
                    "store_op": wgpu.StoreOp.store,
                    "clear_value": (0.0, 0.0, 0.0, 0.0),
                }],
                "depth_stencil_attachment": {
                    "view": self.post_processor.layer_depth_view,
                    "depth_clear_value": 1.0,
                    "depth_load_op": wgpu.LoadOp.clear,
                    "depth_store_op": wgpu.StoreOp.store,
                    "stencil_clear_value": 0,
                    "stencil_load_op": wgpu.LoadOp.clear,
                    "stencil_store_op": wgpu.StoreOp.store,
                },
            }
        rp = RenderPass(encoder.begin_render_pass(**att), self.gpu.frame_bind_group)
        for ldr in leaders:
            ldr.draw(rp)
        rp.encoder.end()

    def draw(self, mobjects: Iterable[Mobject], attachments: dict) -> None:
        gpu = self.gpu
        drawings = self.resolve(mobjects)
        if drawings != self.drawn:
            self.bundling.invalidate()
        self.drawn = drawings

        rebinds = self.rebinds
        self.begin_writes()
        regroup = False
        for drawing in drawings:
            if drawing.write_uniforms():
                regroup = True
            drawing.realize_textures()
            vfx_sig = (
                self.get_vfx_group(drawing.mobject),
                getattr(drawing.mobject, "_vfx_local", None),
            )
            if getattr(drawing, "_vfx_sig", (None, None)) != vfx_sig:
                drawing._vfx_sig = vfx_sig
                regroup = True
                self.bundling.invalidate()
            if drawing.invalidated:
                self.bundling.invalidate()

        if self.bundling.stale or regroup or not hasattr(self, "grouped"):
            lengths = self.group(drawings)
            if lengths != self.run_lengths:
                self.bundling.invalidate()
            self.run_lengths = lengths
            self.grouped = self.leaders

        for leader in self.grouped:
            leader.write_records()
            if leader.invalidated:
                self.bundling.invalidate()
        self.prepare_offscreen_mobjects(mobjects)
        self.end_writes()

        if self.rebinds != rebinds or gpu.samples != self.samples:
            self.bundling.invalidate()
        self.samples = gpu.samples

        # Only what the camera can see is drawn this frame, see out_of_view; shadows are made
        # from everything, see render_shadows
        self.leaders = self.grouped
        planes = self.view_volume()
        if planes is not None:
            visible = [ldr for ldr in self.grouped if not self.out_of_view(ldr, planes)]
            key = tuple(map(id, visible))
            if key != getattr(self, "_visible_key", None):
                self._visible_key = key
                self.bundling.invalidate()
            self.leaders = visible
        self.split_peeled()

        has_any_vfx = any(leader._vfx_sig[0] is not None for leader in self.leaders)
        frame_effects = self.get_frame_vfx_list(mobjects)
        has_frame_vfx = len(frame_effects) > 0

        if not has_any_vfx and not has_frame_vfx:
            self.render_scene_aux()
            bundle = self.bundling.take(lambda: gpu.bundle(self.make_draws))
            with gpu.render_pass(attachments) as render_pass:
                if bundle is None:
                    self.make_draws(render_pass)
                else:
                    render_pass.replay(bundle)
            self.draw_peeled(attachments)
            return

        target_view = attachments["color_attachments"][0]["view"]
        final_target = attachments["color_attachments"][0].get("resolve_target") or target_view
        color_tex = getattr(target_view, "texture", getattr(target_view, "_texture", None))
        width = int(color_tex.size[0])
        height = int(color_tex.size[1])
        self.post_processor.resize(width, height)
        self.post_processor.camera = self.camera

        # Advance the pipeline's continuous time each frame
        fps = getattr(self.camera, "fps", 30.0) if self.camera else 30.0
        self.post_processor.time += 1.0 / max(float(fps), 1.0)

        active_frame_effects = [
            e for e in frame_effects
            if getattr(e, "is_active", lambda p: True)(self.post_processor)
        ]

        if not has_any_vfx and not active_frame_effects:
            self.render_scene_aux()
            bundle = self.bundling.take(lambda: gpu.bundle(self.make_draws))
            with gpu.render_pass(attachments) as render_pass:
                if bundle is None:
                    self.make_draws(render_pass)
                else:
                    render_pass.replay(bundle)
            self.draw_peeled(attachments)
            return

        self.bundling.invalidate()

        # -------------------------------------------------------------
        # 1. Contiguous grouping by VFX group, optimized by the DAG
        # -------------------------------------------------------------
        ordered_leaders = self.solid_before_composites(self.optimize_leaders_dag(self.leaders))
        # Effects which leave what is fixed in the frame alone, a depth of field say, are applied
        # before it is drawn, and it is laid over what they made, see draw_overlays
        sparing = [e for e in active_frame_effects if getattr(e, "spares_overlays", False)]
        overlays: list[Drawing] = []
        if sparing:
            overlays = [ldr for ldr in ordered_leaders if self.is_overlay(ldr)] + list(self.fixed_overlays)
            ordered_leaders = [ldr for ldr in ordered_leaders if not self.is_overlay(ldr)]
        batches: list[tuple[list[Drawing], Mobject | None]] = []
        curr_batch: list[Drawing] = []
        curr_group: Mobject | None = None
        for leader in ordered_leaders:
            grp = self.get_vfx_group(leader.mobject)
            if not batches:
                curr_batch.append(leader)
                curr_group = grp
                batches.append((curr_batch, curr_group))
            elif grp is curr_group:
                curr_batch.append(leader)
            else:
                curr_batch = [leader]
                curr_group = grp
                batches.append((curr_batch, curr_group))

        # -------------------------------------------------------------
        # 2. A SINGLE COMMAND ENCODER FOR THE WHOLE FRAME
        # -------------------------------------------------------------
        encoder = gpu.device.create_command_encoder()
        self.render_shadows(encoder)
        self.render_reflections(encoder)
        first_draw = True
        clear_color = tuple(attachments["color_attachments"][0]["clear_value"])
        accum_view = self.post_processor.scene_view if active_frame_effects else final_target
        scene_depth_view = attachments["depth_stencil_attachment"]["view"]
        # What has been drawn so far this frame, for drawing again magnified, see LiquidGlass
        drawn_before: list = []
        zoomed_uses = 0

        for batch_leaders, group in batches:
            if group is None:
                # Plain batches with no post-processing effects
                if first_draw:
                    if self.samples > 1:
                        pass_att = {
                            "color_attachments": [{
                                "view": target_view,
                                "resolve_target": accum_view,
                                "load_op": wgpu.LoadOp.clear,
                                "store_op": wgpu.StoreOp.store,
                                "clear_value": clear_color,
                            }],
                            "depth_stencil_attachment": {
                                "view": scene_depth_view,
                                "depth_load_op": wgpu.LoadOp.clear,
                                "depth_store_op": wgpu.StoreOp.store,
                                "depth_clear_value": 1.0,
                                "stencil_load_op": wgpu.LoadOp.clear,
                                "stencil_store_op": wgpu.StoreOp.store,
                                "stencil_clear_value": 0,
                            },
                        }
                    else:
                        pass_att = {
                            "color_attachments": [{
                                "view": accum_view,
                                "load_op": wgpu.LoadOp.clear,
                                "store_op": wgpu.StoreOp.store,
                                "clear_value": clear_color,
                            }],
                            "depth_stencil_attachment": {
                                "view": scene_depth_view,
                                "depth_load_op": wgpu.LoadOp.clear,
                                "depth_store_op": wgpu.StoreOp.store,
                                "depth_clear_value": 1.0,
                                "stencil_load_op": wgpu.LoadOp.clear,
                                "stencil_store_op": wgpu.StoreOp.store,
                                "stencil_clear_value": 0,
                            },
                        }
                    rp = RenderPass(encoder.begin_render_pass(**pass_att), gpu.frame_bind_group)
                    for ldr in batch_leaders:
                        ldr.draw(rp)
                    rp.encoder.end()
                    first_draw = False
                else:
                    if self.samples > 1:
                        layer_att = self.post_processor.get_layer_attachments(
                            depth_view=scene_depth_view,
                            clear_color=True,
                            depth_load_op=wgpu.LoadOp.load,
                        )
                        rp = RenderPass(encoder.begin_render_pass(**layer_att), gpu.frame_bind_group)
                        for ldr in batch_leaders:
                            ldr.draw(rp)
                        rp.encoder.end()
                        self.post_processor.blit(encoder, self.post_processor.layer_view, accum_view)
                    else:
                        pass_att = {
                            "color_attachments": [{
                                "view": accum_view,
                                "load_op": wgpu.LoadOp.load,
                                "store_op": wgpu.StoreOp.store,
                                "clear_value": clear_color,
                            }],
                            "depth_stencil_attachment": {
                                "view": scene_depth_view,
                                "depth_load_op": wgpu.LoadOp.load,
                                "depth_store_op": wgpu.StoreOp.store,
                                "depth_clear_value": 1.0,
                                "stencil_load_op": wgpu.LoadOp.load,
                                "stencil_store_op": wgpu.StoreOp.store,
                                "stencil_clear_value": 0,
                            },
                        }
                        rp = RenderPass(encoder.begin_render_pass(**pass_att), gpu.frame_bind_group)
                        for ldr in batch_leaders:
                            ldr.draw(rp)
                        rp.encoder.end()
            else:
                # Batches that have visual effects
                if first_draw:
                    if self.samples > 1:
                        clear_pass_msaa = encoder.begin_render_pass(
                            color_attachments=[{
                                "view": target_view,
                                "load_op": wgpu.LoadOp.clear,
                                "store_op": wgpu.StoreOp.store,
                                "clear_value": clear_color,
                            }],
                            depth_stencil_attachment={
                                "view": scene_depth_view,
                                "depth_clear_value": 1.0,
                                "depth_load_op": wgpu.LoadOp.clear,
                                "depth_store_op": wgpu.StoreOp.store,
                                "stencil_clear_value": 0,
                                "stencil_load_op": wgpu.LoadOp.clear,
                                "stencil_store_op": wgpu.StoreOp.store,
                            }
                        )
                        clear_pass_msaa.end()
                        clear_pass_accum = encoder.begin_render_pass(
                            color_attachments=[{
                                "view": accum_view,
                                "load_op": wgpu.LoadOp.clear,
                                "store_op": wgpu.StoreOp.store,
                                "clear_value": clear_color,
                            }]
                        )
                        clear_pass_accum.end()
                    else:
                        clear_pass = encoder.begin_render_pass(
                            color_attachments=[{
                                "view": accum_view,
                                "load_op": wgpu.LoadOp.clear,
                                "store_op": wgpu.StoreOp.store,
                                "clear_value": clear_color,
                            }],
                            depth_stencil_attachment={
                                "view": scene_depth_view,
                                "depth_clear_value": 1.0,
                                "depth_load_op": wgpu.LoadOp.clear,
                                "depth_store_op": wgpu.StoreOp.store,
                                "stencil_clear_value": 0,
                                "stencil_load_op": wgpu.LoadOp.clear,
                                "stencil_store_op": wgpu.StoreOp.store,
                            }
                        )
                        clear_pass.end()
                    first_draw = False

                # Group leaders, preserving depth order (z-order) between static and local ones
                segments: list[tuple[Mobject | None, list[Drawing]]] = []
                local_segment_map: dict[Mobject, list[Drawing]] = dict()
                for ldr in batch_leaders:
                    local_mob = getattr(ldr.mobject, "_vfx_local", None)
                    if local_mob is not None and local_mob is not group and getattr(local_mob, "has_vfx", lambda: False)():
                        is_active = any(
                            getattr(e, "is_active", lambda p: True)(self.post_processor)
                            for e in local_mob.get_vfx_list()
                        )
                        if is_active:
                            if local_mob in local_segment_map:
                                local_segment_map[local_mob].append(ldr)
                            else:
                                seg_ldrs = [ldr]
                                local_segment_map[local_mob] = seg_ldrs
                                segments.append((local_mob, seg_ldrs))
                            continue
                    if segments and segments[-1][0] is None:
                        segments[-1][1].append(ldr)
                    else:
                        segments.append((None, [ldr]))

                layer_initialized = False
                for local_mob, seg_ldrs in segments:
                    if local_mob is None:
                        if not layer_initialized:
                            layer_att = self.post_processor.get_layer_attachments(
                                depth_view=scene_depth_view,
                                clear_color=True,
                                depth_load_op=wgpu.LoadOp.load,
                            )
                            layer_rp = RenderPass(encoder.begin_render_pass(**layer_att), gpu.frame_bind_group)
                            for ldr in seg_ldrs:
                                ldr.draw(layer_rp)
                            layer_rp.encoder.end()
                            layer_initialized = True
                        elif self.samples > 1:
                            scratch_att = self.post_processor.get_scratch_attachments(
                                depth_view=scene_depth_view,
                                clear_color=True,
                                depth_load_op=wgpu.LoadOp.load,
                            )
                            scratch_rp = RenderPass(encoder.begin_render_pass(**scratch_att), gpu.frame_bind_group)
                            for ldr in seg_ldrs:
                                ldr.draw(scratch_rp)
                            scratch_rp.encoder.end()
                            self.post_processor.blit(encoder, self.post_processor.layer_view_b, self.post_processor.layer_view)
                        else:
                            layer_att = self.post_processor.get_layer_attachments(
                                depth_view=scene_depth_view,
                                clear_color=False,
                                depth_load_op=wgpu.LoadOp.load,
                            )
                            layer_rp = RenderPass(encoder.begin_render_pass(**layer_att), gpu.frame_bind_group)
                            for ldr in seg_ldrs:
                                ldr.draw(layer_rp)
                            layer_rp.encoder.end()
                    else:
                        if not layer_initialized:
                            clear_pass = encoder.begin_render_pass(color_attachments=[{
                                "view": self.post_processor.layer_view,
                                "load_op": wgpu.LoadOp.clear,
                                "store_op": wgpu.StoreOp.store,
                                "clear_value": (0.0, 0.0, 0.0, 0.0),
                            }])
                            clear_pass.end()
                            layer_initialized = True

                        scratch_att = self.post_processor.get_scratch_attachments(
                            depth_view=scene_depth_view,
                            clear_color=True,
                            depth_load_op=wgpu.LoadOp.load,
                        )
                        scratch_rp = RenderPass(encoder.begin_render_pass(**scratch_att), gpu.frame_bind_group)
                        for ldr in seg_ldrs:
                            ldr.draw(scratch_rp)
                        scratch_rp.encoder.end()

                        local_active_effects = sorted(
                            [eff for eff in local_mob.get_vfx_list() if getattr(eff, "is_active", lambda p: True)(self.post_processor)],
                            key=lambda e: getattr(e, "order", 50)
                        )
                        num_local = len(local_active_effects)
                        if num_local == 1:
                            local_active_effects[0].apply(
                                self.post_processor,
                                encoder,
                                self.post_processor.layer_view_b,
                                self.post_processor.layer_view,
                                load_op=wgpu.LoadOp.load,
                            )
                        elif num_local > 1:
                            curr_in = self.post_processor.layer_view_b
                            curr_out = self.post_processor.layer_view_c
                            for idx, eff in enumerate(local_active_effects):
                                is_last = (idx == num_local - 1)
                                dest_view = self.post_processor.layer_view if is_last else curr_out
                                load_op = wgpu.LoadOp.load if is_last else wgpu.LoadOp.clear
                                eff.apply(
                                    self.post_processor,
                                    encoder,
                                    curr_in,
                                    dest_view,
                                    load_op=load_op,
                                )
                                if not is_last:
                                    curr_in, curr_out = curr_out, curr_in

                if not layer_initialized:
                    clear_pass = encoder.begin_render_pass(color_attachments=[{
                        "view": self.post_processor.layer_view,
                        "load_op": wgpu.LoadOp.clear,
                        "store_op": wgpu.StoreOp.store,
                        "clear_value": (0.0, 0.0, 0.0, 0.0),
                    }])
                    clear_pass.end()

                # Background snapshot, conditional on `needs_bg`
                all_candidate_effects = list(getattr(group, "get_vfx_list", lambda: [])())
                for local_mob in local_segment_map:
                    all_candidate_effects.extend(getattr(local_mob, "get_vfx_list", lambda: [])())

                needs_bg_snapshot = any(
                    getattr(eff, "needs_bg", False)
                    and getattr(eff, "is_active", lambda p: True)(self.post_processor)
                    for eff in all_candidate_effects
                )
                if needs_bg_snapshot:
                    self.post_processor.copy_target_to_bg(encoder, accum_view)

                # A magnifying glass reads what is behind it drawn again magnified, rather than
                # the frame's pixels stretched, so that it stays sharp
                zoomed = []
                for eff in all_candidate_effects:
                    wants = getattr(eff, "wants_zoomed_background", None)
                    if wants is None or not wants(self.post_processor):
                        continue
                    color, msaa, depth = self.post_processor.zoom_targets()
                    frame_group = gpu.zoomed_frame_bind_group(
                        zoomed_uses, eff.mobject.get_center(), eff.zoom,
                    )
                    zoomed_uses += 1
                    zoom_pass = encoder.begin_render_pass(
                        color_attachments=[{
                            "view": msaa if msaa is not None else color,
                            "resolve_target": color if msaa is not None else None,
                            "load_op": wgpu.LoadOp.clear,
                            "store_op": wgpu.StoreOp.store,
                            "clear_value": clear_color,
                        }],
                        depth_stencil_attachment={
                            "view": depth,
                            "depth_clear_value": 1.0,
                            "depth_load_op": wgpu.LoadOp.clear,
                            "depth_store_op": wgpu.StoreOp.store,
                            "stencil_clear_value": 0,
                            "stencil_load_op": wgpu.LoadOp.clear,
                            "stencil_store_op": wgpu.StoreOp.store,
                        },
                    )
                    zoom_rp = RenderPass(zoom_pass, frame_group)
                    for ldr in drawn_before:
                        ldr.draw(zoom_rp)
                    zoom_pass.end()
                    eff._zoomed_view = color
                    zoomed.append(eff)

                # Run the group's effect chain and composite over accum_view
                self.post_processor.process_mobject(
                    encoder,
                    accum_view,
                    group,
                    batch_mobjects=[ldr.mobject for ldr in batch_leaders],
                )
                for eff in zoomed:
                    eff._zoomed_view = None
            drawn_before.extend(batch_leaders)

        if first_draw:
            clear_pass_empty = encoder.begin_render_pass(
                color_attachments=[{
                    "view": accum_view,
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                    "clear_value": clear_color,
                }]
            )
            clear_pass_empty.end()

        # What can be seen through, over the scene and under what effects the frame has
        if self.peeled:
            self.peeler.render(encoder, self.peeled, accum_view, scene_depth_view)
        if self.fixed_overlays and not sparing:
            self.draw_overlays(encoder, self.fixed_overlays, accum_view)

        # -------------------------------------------------------------
        # 3. Final-frame post-processing, resolve, and submit to the GPU
        # -------------------------------------------------------------
        if active_frame_effects and sparing:
            rest = [e for e in active_frame_effects if e not in sparing]
            middle = self.overlay_target(final_target) if rest else final_target
            self.post_processor.process_frame(encoder, accum_view, middle, sparing)
            self.draw_overlays(encoder, overlays, middle)
            if rest:
                self.post_processor.process_frame(encoder, middle, final_target, rest)
        elif active_frame_effects:
            self.post_processor.process_frame(encoder, accum_view, final_target, active_frame_effects)

        # A single command buffer submitted to the device queue
        gpu.queue.submit([encoder.finish()])
        if self.peeled:
            self.peeler.submitted()

    def split_peeled(self) -> None:
        """
        Takes out of the frame's leaders what is depth peeled, see DepthPeeler.takes, into
        self.peeled, drawn after the rest of the frame, see draw_peeled.
        When anything is depth peeled, fixed-in-frame overlays are also held aside into
        self.fixed_overlays so they composite ON TOP of the peeled layers.
        """
        peeled = []
        fixed_overlays = []
        if self.depth_peeling:
            peeled = [
                ldr for ldr in self.leaders
                if not self.is_overlay(ldr)
                and DepthPeeler.takes(ldr, ldr._vfx_sig[0] is not None, self.samples)
            ]
            if peeled:
                taken = set(map(id, peeled))
                fixed_overlays = [
                    ldr for ldr in self.leaders
                    if id(ldr) not in taken and self.is_overlay(ldr)
                ]
                taken.update(map(id, fixed_overlays))
                self.leaders = [ldr for ldr in self.leaders if id(ldr) not in taken]
        # A bundle replays the leaders it was recorded with
        key = (tuple(map(id, peeled)), tuple(map(id, fixed_overlays)))
        if key != getattr(self, "_peeled_key", ((), ())):
            self._peeled_key = key
            self.bundling.invalidate()
        self.peeled = peeled
        self.fixed_overlays = fixed_overlays

    def draw_peeled(self, attachments: dict) -> None:
        """The frame's depth peeled surfaces, over what `attachments` hold of it, followed by fixed-in-frame overlays."""
        if not self.peeled and not self.fixed_overlays:
            return
        color = attachments["color_attachments"][0]
        target = color.get("resolve_target") or color["view"]
        depth = attachments["depth_stencil_attachment"]["view"]
        encoder = self.gpu.device.create_command_encoder()
        peeled_ran = bool(self.peeled) and self.peeler.render(encoder, self.peeled, target, depth)
        if self.fixed_overlays:
            tex = getattr(target, "texture", getattr(target, "_texture", None))
            if tex is not None:
                self.post_processor.resize(int(tex.size[0]), int(tex.size[1]))
            self.draw_overlays(encoder, self.fixed_overlays, target)
        if peeled_ran or self.fixed_overlays:
            self.gpu.queue.submit([encoder.finish()])
            if peeled_ran:
                self.peeler.submitted()

    @staticmethod
    def _is_fixed_in_frame(mob) -> bool:
        return (
            "is_fixed_in_frame" in mob.uniforms.array.dtype.names
            and bool(mob.uniforms["is_fixed_in_frame"])
        )

    def is_overlay(self, ldr) -> bool:
        """Fixed in the frame and with no effects of its own: drawn over the scene, not in it"""
        mob = ldr.mobject
        return self._is_fixed_in_frame(mob) and self.get_vfx_group(mob) is None

    def overlay_target(self, like_view: Any) -> Any:
        """A texture the size of the frame for effects to go on from, once overlays are drawn"""
        texture = getattr(like_view, "texture", getattr(like_view, "_texture", None))
        size = (int(texture.size[0]), int(texture.size[1]))
        if getattr(self, "_overlay_size", None) != size:
            self._overlay_texture = self.gpu.device.create_texture(
                size=(*size, 1), format=texture.format,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING,
            )
            self._overlay_view = self._overlay_texture.create_view()
            self._overlay_size = size
        return self._overlay_view

    def draw_overlays(self, encoder: Any, overlays: list, target_view: Any) -> None:
        """What is fixed in the frame, drawn on a layer of its own and laid over target_view"""
        if not overlays:
            return
        processor = self.post_processor
        attachments = processor.get_layer_attachments(clear_color=True, depth_load_op=wgpu.LoadOp.clear)
        render_pass = RenderPass(encoder.begin_render_pass(**attachments), self.gpu.frame_bind_group)
        for ldr in overlays:
            ldr.draw(render_pass)
        render_pass.encoder.end()
        processor.blit(encoder, processor.layer_view, target_view)

    def solid_before_composites(self, leaders: list) -> list:
        """
        Opaque depth tested surfaces moved ahead of any depth tested group with effects before
        them. Such a group's effects, a glow say, are laid over what is drawn so far without
        writing depth, so a wall drawn after a glowing mesh in front of it would paint over the
        glow wherever the mesh itself does not stand; the wall drawn first, depth keeps it behind
        the mesh and the glow over it. Surfaces tested for depth may be drawn in any order among
        themselves, and anything not tested for depth keeps its place.
        """
        def solid(ldr) -> bool:
            mob = ldr.mobject
            return (
                ldr.depth_test and self.get_vfx_group(mob) is None
                and getattr(mob, "is_opaque", lambda: False)()
                and not ("is_fixed_in_frame" in mob.uniforms.array.dtype.names and mob.uniforms["is_fixed_in_frame"])
            )

        def composite(ldr) -> bool:
            return ldr.depth_test and self.get_vfx_group(ldr.mobject) is not None

        out: list = []
        for ldr in leaders:
            if solid(ldr):
                at = len(out)
                while at > 0 and composite(out[at - 1]):
                    at -= 1
                out.insert(at, ldr)
            else:
                out.append(ldr)
        return out

    def render_scene_aux(self) -> None:
        """Runs shadow and scene-reflection pre-passes together in one submission when needed"""
        encoder = self.gpu.device.create_command_encoder()
        did_shadows = self.render_shadows(encoder)
        did_refl = self.render_reflections(encoder)
        if did_shadows or did_refl:
            self.gpu.queue.submit([encoder.finish()])

    def render_shadows(self, encoder: Any = None) -> bool:
        """
        The shadow maps, each the depth of every shadow casting mesh as its light sees it, see
        mobject.lights: drawn before the main pass, and only when a light or a mesh has moved
        since they were last drawn
        """
        from datacut.renderer.gpu import SHADOW_FORMAT
        from datacut.renderer.shader_source import MOBJECT_GROUP, RESOURCE_GROUP
        gpu = self.gpu
        count = getattr(gpu, "shadow_count", 0)
        if not count:
            self._shadow_signature = None
            return False
        casters = set(map(id, getattr(gpu, "shadow_casters", [])))
        # Everything that casts, seen or not: a building behind the camera shades the street
        everything = getattr(self, "grouped", self.leaders)
        leaders = [ldr for ldr in everything if id(ldr.mobject) in casters and ldr.records > 0]
        signature = (gpu.shadow_signature, tuple(id(ldr) for ldr in leaders))
        if signature == getattr(self, "_shadow_signature", None):
            return False
        self._shadow_signature = signature
        own_encoder = encoder is None
        if own_encoder:
            encoder = gpu.device.create_command_encoder()
        # What does not move, a city say, drawn once into maps of its own and copied each time
        # the rest has moved, see Mesh3D.static_shadow: a car going down a street then costs
        # the car's shadow a frame, not the whole city's
        static = [ldr for ldr in leaders if getattr(ldr.mobject, "static_shadow", False)]
        moving = [ldr for ldr in leaders if not getattr(ldr.mobject, "static_shadow", False)]
        if static and moving:
            size = gpu.shadow_map_size
            if getattr(self, "_static_shadow_size", None) != size:
                self._static_shadow_texture = gpu.device.create_texture(
                    size=(size, size, len(gpu.shadow_layer_views)), format=SHADOW_FORMAT,
                    usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
                )
                self._static_shadow_views = [
                    self._static_shadow_texture.create_view(
                        dimension=wgpu.TextureViewDimension.d2, base_array_layer=i, array_layer_count=1,
                    )
                    for i in range(len(gpu.shadow_layer_views))
                ]
                self._static_shadow_size = size
                self._static_signature = None
            static_signature = (
                gpu.shadow_signature[0], count,
                tuple((id(ldr), ldr.data_version, ldr.uniform_version) for ldr in static),
            )
            if static_signature != getattr(self, "_static_signature", None):
                self._static_signature = static_signature
                for layer in range(count):
                    self._draw_casters(encoder, self._static_shadow_views[layer], layer, static, clear=True)
            for layer in range(count):
                encoder.copy_texture_to_texture(
                    {"texture": self._static_shadow_texture, "mip_level": 0, "origin": (0, 0, layer)},
                    {"texture": gpu.shadow_texture, "mip_level": 0, "origin": (0, 0, layer)},
                    (size, size, 1),
                )
                self._draw_casters(encoder, gpu.shadow_layer_views[layer], layer, moving, clear=False)
        else:
            for layer in range(count):
                self._draw_casters(encoder, gpu.shadow_layer_views[layer], layer, leaders, clear=True)
        if own_encoder:
            gpu.queue.submit([encoder.finish()])
        return True

    def _draw_casters(self, encoder: Any, view: Any, layer: int, leaders: list, clear: bool) -> None:
        """The depth of `leaders` as light `layer` sees it, into `view`, cleared first or not"""
        from datacut.renderer.gpu import SHADOW_FORMAT
        from datacut.renderer.shader_source import MOBJECT_GROUP, RESOURCE_GROUP
        gpu = self.gpu
        pipelines = self.__dict__.setdefault("_shadow_pipelines", {})
        native = encoder.begin_render_pass(
            color_attachments=[],
            depth_stencil_attachment={
                "view": view,
                "depth_clear_value": 1.0,
                "depth_load_op": wgpu.LoadOp.clear if clear else wgpu.LoadOp.load,
                "depth_store_op": wgpu.StoreOp.store,
            },
        )
        render_pass = RenderPass(native, gpu.shadow_frame_bind_group(layer))
        for ldr in leaders:
            material = ldr.material
            pipeline = pipelines.get(id(material))
            if pipeline is None:
                pipeline = gpu.device.create_render_pipeline(
                    layout=material.pipeline_layout,
                    vertex={"module": material.modules["main"], "entry_point": "vs_shadow", "buffers": []},
                    # Only to cut out what is cut out, see PBRMaterial.alpha_cutoff
                    fragment={"module": material.modules["main"], "entry_point": "fs_shadow", "targets": []},
                    primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
                    depth_stencil={
                        "format": SHADOW_FORMAT,
                        "depth_write_enabled": True,
                        "depth_compare": wgpu.CompareFunction.less,
                        # Pushed a little away from the light, so that a surface does not
                        # shadow itself in speckles
                        "depth_bias": 2,
                        "depth_bias_slope_scale": 2.0,
                    },
                    multisample={"count": 1},
                )
                pipelines[id(material)] = pipeline
            render_pass.bind(MOBJECT_GROUP, material.uniform_buffer.bind_group, (ldr.uniform_offset,))
            render_pass.bind(RESOURCE_GROUP, ldr.resource_bind_group(), (ldr.data_offset,))
            render_pass.draw(pipeline, material.verts_per_record * ldr.records)
        native.end()

    def render_reflections(self, encoder: Any = None) -> bool:
        """
        Draws lit meshes into a low-cost linear HDR color + depth buffer read by screen-space
        reflections (SSR) in mesh.wgsl, updating only when the camera, lights, or meshes change
        """
        from datacut.renderer.gpu import REFLECTION_FORMAT, SHADOW_FORMAT
        from datacut.renderer.pipeline import BLEND
        from datacut.renderer.shader_source import MOBJECT_GROUP, RESOURCE_GROUP
        gpu = self.gpu
        refl_meshes = getattr(gpu, "reflection_meshes", [])
        if not refl_meshes:
            self._reflection_signature = None
            return False
        mesh_ids = set(map(id, refl_meshes))
        leaders = [ldr for ldr in self.leaders if id(ldr.mobject) in mesh_ids and ldr.records > 0]
        if not leaders:
            self._reflection_signature = None
            return False
        signature = (
            gpu.frame_uniforms.version,
            tuple((id(ldr), ldr.data_version, ldr.uniform_version) for ldr in leaders),
        )
        prev_sig = getattr(self, "_reflection_signature", None)
        if signature == prev_sig:
            return False
        # In interactive window preview, update low-res SSR reflections every 2nd moving frame
        # (30 Hz reflections on 60 Hz motion) to save ~3 ms/frame without visible loss.
        if (
            prev_sig is not None
            and getattr(getattr(self, "camera", None), "window", None) is not None
        ):
            skip = getattr(self, "_reflection_skip_toggle", False)
            self._reflection_skip_toggle = not skip
            if skip:
                return False
        self._reflection_signature = signature
        pipelines = self.__dict__.setdefault("_reflection_pipelines", {})
        own_encoder = encoder is None
        if own_encoder:
            encoder = gpu.device.create_command_encoder()
        clear_col = tuple(getattr(self.camera, "background_rgba", (0.0, 0.0, 0.0, 1.0)))
        lin_clear = (
            float(max(clear_col[0], 0.0) ** 2.2),
            float(max(clear_col[1], 0.0) ** 2.2),
            float(max(clear_col[2], 0.0) ** 2.2),
            float(clear_col[3]),
        )
        native = encoder.begin_render_pass(
            color_attachments=[{
                "view": gpu.reflection_view,
                "load_op": wgpu.LoadOp.clear,
                "store_op": wgpu.StoreOp.store,
                "clear_value": lin_clear,
            }],
            depth_stencil_attachment={
                "view": gpu.reflection_depth_view,
                "depth_clear_value": 1.0,
                "depth_load_op": wgpu.LoadOp.clear,
                "depth_store_op": wgpu.StoreOp.store,
            },
        )
        render_pass = RenderPass(native, gpu.reflection_frame_bind_group())
        for ldr in leaders:
            material = ldr.material
            is_opaque = getattr(ldr.mobject, "is_opaque", lambda: True)()
            key = (id(material), is_opaque)
            pipeline = pipelines.get(key)
            if pipeline is None:
                pipeline = gpu.device.create_render_pipeline(
                    layout=material.pipeline_layout,
                    vertex={"module": material.modules["main"], "entry_point": "vs_main", "buffers": []},
                    fragment={
                        "module": material.modules["main"],
                        "entry_point": "fs_main",
                        "targets": [{"format": REFLECTION_FORMAT, "blend": BLEND}],
                    },
                    primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
                    depth_stencil={
                        "format": SHADOW_FORMAT,
                        "depth_write_enabled": is_opaque,
                        "depth_compare": wgpu.CompareFunction.less,
                    },
                    multisample={"count": 1},
                )
                pipelines[key] = pipeline
            render_pass.bind(MOBJECT_GROUP, material.uniform_buffer.bind_group, (ldr.uniform_offset,))
            render_pass.bind(RESOURCE_GROUP, ldr.resource_bind_group(), (ldr.data_offset,))
            render_pass.draw(pipeline, material.verts_per_record * ldr.records)
        native.end()
        if own_encoder:
            gpu.queue.submit([encoder.finish()])
        return True

    def make_draws(self, render_pass: RenderPass) -> None:
        for leader in self.leaders:
            leader.draw(render_pass)

    def view_volume(self):
        """
        What the camera sees, as the matrix taking the scene to its view and the scales of
        project_point.wgsl, for leaving out of the frame's draw what is wholly outside it; None
        where there is no frame to go by
        """
        camera = getattr(self, "camera", None)
        frame = getattr(camera, "frame", None)
        if frame is None:
            return None
        from datacut.constants import FRAME_HEIGHT, FRAME_WIDTH
        return (
            np.asarray(frame.get_view_matrix(), dtype=np.float64),
            2.0 / FRAME_WIDTH, 2.0 / FRAME_HEIGHT,
            frame.get_scale() / frame.get_focal_distance(),
            np.asarray(frame.get_implied_camera_location(), dtype=np.float64),
        )

    def out_of_view(self, leader, planes) -> bool:
        """
        Whether every mesh drawn by `leader` is wholly outside the frame, by its bounding box:
        a city split into parts draws only the parts in front of the camera. Only meshes are
        left out, and nothing fixed in the frame
        """
        from datacut.mobject.mesh3d import Mesh3D
        view, fx, fy, k, eye = planes
        for drawing in (leader.members or [leader]):
            mob = drawing.mobject
            if not isinstance(mob, Mesh3D) or mob.uniforms["is_fixed_in_frame"].any():
                return False
            low, _, high = mob.get_bounding_box()
            # Drawn only from so near or so far, see Mesh3D.draw_range: a detailed version of
            # something near and a lighter one far away
            if mob.draw_range is not None:
                distance = float(np.linalg.norm(eye - np.clip(eye, low, high)))
                if not (mob.draw_range[0] <= distance < mob.draw_range[1]):
                    continue
            corners = np.array([[x, y, z, 1.0] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
            v = corners @ view.T
            w = 1.0 - v[:, 2] * k
            # A little room, the frame's own width being what the window makes it
            sx, sy = v[:, 0] * fx * 0.8, v[:, 1] * fy * 0.8
            if (w <= 0).all() or (sx > w).all() or (sx < -w).all() or (sy > w).all() or (sy < -w).all():
                continue
            return False
        return True

    def group(self, drawings: list[Drawing]) -> tuple:
        if not self.may_merge:
            self.leaders = list(drawings)
            return (1,) * len(drawings)
        self.compare_uniforms(drawings)
        runs = batch_by_comparison(
            drawings,
            # Each drawing's effects as draw settled them this frame, see _vfx_sig there
            lambda prev, drawing: (
                drawing.can_follow(prev)
                and prev._vfx_sig[0] is drawing._vfx_sig[0]
                and prev._vfx_sig[1] is drawing._vfx_sig[1]
            )
        )
        self.leaders = []
        lengths = []
        for run in runs:
            run[0].members = run if len(run) > 1 else None
            self.leaders.append(run[0])
            lengths.append(len(run))
        return tuple(lengths)

    def compare_uniforms(self, drawings: list[Drawing]) -> None:
        matching: dict[SharedBuffer, list[bool]] = dict()
        for drawing in drawings:
            buffer = drawing.material.uniform_buffer
            claims = matching.get(buffer)
            if claims is None:
                claims = matching[buffer] = buffer.matching_claims()
            drawing.repeats_uniforms = claims[drawing.uniform_offset // buffer.window]

    def resolve(self, mobjects: Iterable[Mobject]) -> list[Drawing]:
        held = self.drawings
        self.drawings = dict()
        drawn = []
        for mobject in mobjects:
            for mob in mobject.get_family():
                if getattr(mob, "hidden", False):
                    continue
                drawing_class = mob.drawing_class
                if len(mob.data) == 0 or not drawing_class.draws(mob):
                    continue
                drawing = held.get(mob)
                if drawing is None or drawing.replacements is not mob.shader_code_replacements:
                    drawing = drawing_class(self.material_for(mob, drawing_class), mob)
                self.drawings[mob] = drawing
                drawn.append(drawing)

        # Draw order: non-fixed scene objects first, then fixed-in-frame overlays on top;
        # within each group by z_index, and among what is tested for depth, what is opaque first,
        # which writes depth, then what can be seen through, which does not, so that it tints what
        # is behind it. Nothing is ordered by distance: a see-through surface tested for depth is
        # depth peeled, see renderer.depth_peeling, which needs no order, and what is drawn
        # here keeps the order it was added in.
        if len(drawn) > 1:
            drawn.sort(key=lambda d: (1 if self._is_fixed_in_frame(d.mobject) else 0, d.mobject.z_index))
            if any(d.mobject.depth_test for d in drawn):
                def depth_sort_key(d: Drawing):
                    mob = d.mobject
                    is_fixed = 1 if self._is_fixed_in_frame(mob) else 0
                    is_transparent = 0 if getattr(mob, "is_opaque", lambda: True)() else 1
                    return (is_fixed, mob.z_index, is_transparent)

                depth_indices = [i for i, d in enumerate(drawn) if d.mobject.depth_test]
                depth_drawings = [drawn[i] for i in depth_indices]
                depth_drawings.sort(key=depth_sort_key)
                for idx, d in zip(depth_indices, depth_drawings):
                    drawn[idx] = d

        return drawn

    def material_for(self, mobject: Mobject, drawing_class: type) -> Material:
        key = drawing_class.key(mobject)
        if key not in self.materials:
            self.materials[key] = Material(
                self.gpu, mobject, drawing_class.module_specs(mobject), owner=self,
            )
        return self.materials[key]
