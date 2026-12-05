from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Groups & Booleans'

import sys
import numpy as np

from manimlib.mobject.types.vectorized_mobject import VMobject

if sys.platform != "emscripten":
    import pathops


def _convert_vmobject_to_svg_path(vmobject: VMobject) -> str:
    commands = []
    for submob in vmobject.family_members_with_points():
        for subpath in submob.get_subpaths():
            if len(subpath) == 0:
                continue
            quads = vmobject.get_bezier_tuples_from_points(subpath)
            start = subpath[0]
            commands.append(f"M {start[0]} {start[1]}")
            for p0, p1, p2 in quads:
                commands.append(f"Q {p1[0]} {p1[1]} {p2[0]} {p2[1]}")
            if vmobject.consider_points_equal(subpath[0], subpath[-1]):
                commands.append("Z")
    return " ".join(commands)


def _native_convert_vmobject_to_skia_path(vmobject: VMobject) -> pathops.Path:
    path = pathops.Path()
    for submob in vmobject.family_members_with_points():
        for subpath in submob.get_subpaths():
            quads = vmobject.get_bezier_tuples_from_points(subpath)
            start = subpath[0]
            path.moveTo(*start[:2])
            for p0, p1, p2 in quads:
                path.quadTo(*p1[:2], *p2[:2])
            if vmobject.consider_points_equal(subpath[0], subpath[-1]):
                path.close()
    return path


def _native_convert_skia_path_to_vmobject(path: pathops.Path, vmobject: VMobject) -> VMobject:
    PathVerb = pathops.PathVerb
    current_path_start = np.array([0.0, 0.0, 0.0])
    for path_verb, points in path:
        if path_verb == PathVerb.CLOSE:
            vmobject.add_line_to(current_path_start)
        else:
            points = np.hstack((np.array(points), np.zeros((len(points), 1))))
            if path_verb == PathVerb.MOVE:
                for point in points:
                    current_path_start = point
                    vmobject.start_new_path(point)
            elif path_verb == PathVerb.CUBIC:
                vmobject.add_cubic_bezier_curve_to(*points)
            elif path_verb == PathVerb.LINE:
                vmobject.add_line_to(points[0])
            elif path_verb == PathVerb.QUAD:
                vmobject.add_quadratic_bezier_curve_to(*points)
            else:
                raise Exception(f"Unsupported: {path_verb}")
    return vmobject.reverse_points()


def _browser_boolean(target: VMobject, vmobjects: list[VMobject], operation: str) -> VMobject:
    from manimlib.mobject.svg import svg_parse
    from manimlib.mobject.svg.svg_mobject import VMobjectFromSVGPath
    from manimlib.utils.browser_pathops import browser_pathops

    svg_paths = [_convert_vmobject_to_svg_path(mob) for mob in vmobjects]
    d = browser_pathops.combine(svg_paths, operation)
    if not d:
        return target
    svg = svg_parse.SVG.parse(f'<svg xmlns="http://www.w3.org/2000/svg"><path d="{d}"/></svg>')
    path_objs = [el for el in svg.elements() if isinstance(el, svg_parse.Path)]
    if not path_objs:
        return target
    path_mob = VMobjectFromSVGPath(path_objs[0])
    points = path_mob.get_points()
    if len(points) > 0:
        target.set_points(points)
    return target


class Union(VMobject):
    def __init__(self, *vmobjects: VMobject, **kwargs):
        if len(vmobjects) < 2:
            raise ValueError("At least 2 mobjects needed for Union.")
        super().__init__(**kwargs)
        if sys.platform == "emscripten":
            _browser_boolean(self, list(vmobjects), "UNION")
            return
        outpen = pathops.Path()
        paths = [_native_convert_vmobject_to_skia_path(vmobject) for vmobject in vmobjects]
        pathops.union(paths, outpen.getPen())
        _native_convert_skia_path_to_vmobject(outpen, self)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 6.3Q22.0 12.0 22.0 17.7Q17.7 17.7 13.4 17.7Q12.7 18.3 11.9 18.6Q10.6 19.1 9.1 19.1Q7.7 19.1 6.4 18.6Q5.1 18.1 4.1 17.1Q3.1 16.0 2.5 14.7Q2.0 13.4 2.0 12.0Q2.0 10.6 2.5 9.3Q3.1 8.0 4.1 6.9Q5.1 5.9 6.4 5.4Q7.7 4.9 9.1 4.9Q10.6 4.9 11.9 5.4Q12.7 5.7 13.4 6.3Q17.7 6.3 22.0 6.3Z" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Difference(VMobject):
    def __init__(self, subject: VMobject, clip: VMobject, **kwargs):
        super().__init__(**kwargs)
        if sys.platform == "emscripten":
            _browser_boolean(self, [subject, clip], "DIFFERENCE")
            return
        outpen = pathops.Path()
        pathops.difference([_native_convert_vmobject_to_skia_path(subject)], [_native_convert_vmobject_to_skia_path(clip)], outpen.getPen())
        _native_convert_skia_path_to_vmobject(outpen, self)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M20.0 20.0Q20.0 20.0 20.0 20.0Q19.0 20.8 17.8 21.2Q16.0 22.0 14.0 22.0Q12.0 22.0 10.2 21.2Q8.3 20.5 6.9 19.1Q5.5 17.7 4.8 15.8Q4.0 14.0 4.0 12.0Q4.0 10.0 4.8 8.2Q5.5 6.3 6.9 4.9Q8.3 3.5 10.2 2.8Q12.0 2.0 14.0 2.0Q16.0 2.0 17.8 2.8Q19.0 3.2 20.0 4.0Q17.0 4.0 14.0 4.0Q14.0 12.0 14.0 20.0Q17.0 20.0 20.0 20.0Z" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Intersection(VMobject):
    def __init__(self, *vmobjects: VMobject, **kwargs):
        if len(vmobjects) < 2:
            raise ValueError("At least 2 mobjects needed for Intersection.")
        super().__init__(**kwargs)
        if sys.platform == "emscripten":
            _browser_boolean(self, list(vmobjects), "INTERSECT")
            return
        outpen = pathops.Path()
        pathops.intersection([_native_convert_vmobject_to_skia_path(vmobjects[0])], [_native_convert_vmobject_to_skia_path(vmobjects[1])], outpen.getPen())
        for _i in range(2, len(vmobjects)):
            new_outpen = pathops.Path()
            pathops.intersection([outpen], [_native_convert_vmobject_to_skia_path(vmobjects[_i])], new_outpen.getPen())
            outpen = new_outpen
        _native_convert_skia_path_to_vmobject(outpen, self)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M17.0 12.0Q17.0 12.0 17.0 12.0Q17.0 14.5 16.0 16.8Q15.1 19.1 13.3 20.8Q12.7 21.5 12.0 22.0Q9.5 22.0 7.0 22.0Q7.0 12.0 7.0 2.0Q9.5 2.0 12.0 2.0Q12.7 2.5 13.3 3.2Q15.1 4.9 16.0 7.2Q17.0 9.5 17.0 12.0Z" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Exclusion(VMobject):
    def __init__(self, *vmobjects: VMobject, **kwargs):
        if len(vmobjects) < 2:
            raise ValueError("At least 2 mobjects needed for Exclusion.")
        super().__init__(**kwargs)
        if sys.platform == "emscripten":
            _browser_boolean(self, list(vmobjects), "XOR")
            return
        outpen = pathops.Path()
        pathops.xor([_native_convert_vmobject_to_skia_path(vmobjects[0])], [_native_convert_vmobject_to_skia_path(vmobjects[1])], outpen.getPen())
        for _i in range(2, len(vmobjects)):
            new_outpen = pathops.Path()
            pathops.xor([outpen], [_native_convert_vmobject_to_skia_path(vmobjects[_i])], new_outpen.getPen())
            outpen = new_outpen
        _native_convert_skia_path_to_vmobject(outpen, self)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M16.3 12.0Q16.3 12.0 16.3 12.0Q16.3 10.6 15.7 9.3Q15.2 8.0 14.2 6.9Q13.8 6.6 13.4 6.3Q17.7 6.3 22.0 6.3Q22.0 12.0 22.0 17.7Q17.7 17.7 13.4 17.7Q13.8 17.4 14.2 17.1Q15.2 16.0 15.7 14.7Q16.3 13.4 16.3 12.0ZM13.4 6.3Q13.4 6.3 13.4 6.3Q12.0 6.3 10.6 6.3Q10.6 12.0 10.6 17.7Q12.0 17.7 13.4 17.7Q12.7 18.3 11.9 18.6Q10.6 19.1 9.1 19.1Q7.7 19.1 6.4 18.6Q5.1 18.1 4.1 17.1Q3.1 16.0 2.5 14.7Q2.0 13.4 2.0 12.0Q2.0 10.6 2.5 9.3Q3.1 8.0 4.1 6.9Q5.1 5.9 6.4 5.4Q7.7 4.9 9.1 4.9Q10.6 4.9 11.9 5.4Q12.7 5.7 13.4 6.3Z" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
