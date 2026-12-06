from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Transform'

import itertools as it
from difflib import SequenceMatcher

from manimlib.animation.composition import AnimationGroup
from manimlib.animation.fading import FadeIn, FadeOut
from manimlib.animation.transform import Transform
from manimlib.mobject.mobject import Mobject
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.mobject.svg.string_mobject import StringMobject

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Duration, Proportion
    from typing import Iterable
    from manimlib.scene.scene import Scene


class TransformMatchingParts(AnimationGroup):
    def __init__(
        self,
        source: Mobject,
        target: Mobject,
        matched_pairs: Iterable[tuple[Mobject, Mobject]] = [],
        match_animation: type = Transform,
        mismatch_animation: type = Transform,
        run_time: Duration = 2,
        lag_ratio: Proportion = 0,
        **kwargs,
    ):
        self.source = source
        self.target = target
        self._source_starting_copy = source.copy() if source is not target else None
        self.match_animation = match_animation
        self.mismatch_animation = mismatch_animation
        self.anim_config = dict(**kwargs)

        # We will progressively build up a list of transforms
        # from pieces in source to those in target. These
        # two lists keep track of which pieces are accounted
        # for so far
        self.source_pieces = source.family_members_with_points()
        self.target_pieces = target.family_members_with_points()
        self.anims = []

        for pair in matched_pairs:
            self.add_transform(*pair)

        # Match any pairs with the same shape
        for pair in self.find_pairs_with_matching_shapes(self.source_pieces, self.target_pieces):
            self.add_transform(*pair)

        # Finally, account for mismatches
        for source_piece in self.source_pieces:
            if any([source_piece in anim.mobject.get_family() for anim in self.anims]):
                continue
            self.anims.append(FadeOut(
                source_piece,
                **self.anim_config
            ))
        for target_piece in self.target_pieces:
            if any([target_piece in anim.mobject.get_family() for anim in self.anims]):
                continue
            self.anims.append(FadeIn(
                target_piece,
                **self.anim_config
            ))

        super().__init__(
            *self.anims,
            run_time=run_time,
            lag_ratio=lag_ratio,
        )

    def add_transform(
        self,
        source: Mobject,
        target: Mobject,
    ):
        new_source_pieces = source.family_members_with_points()
        new_target_pieces = target.family_members_with_points()
        if len(new_source_pieces) == 0 or len(new_target_pieces) == 0:
            # Don't animate null sorces or null targets
            return
        source_is_new = all(char in self.source_pieces for char in new_source_pieces)
        target_is_new = all(char in self.target_pieces for char in new_target_pieces)
        if not source_is_new or not target_is_new:
            return

        transform_type = self.mismatch_animation
        if source.has_same_shape_as(target):
            transform_type = self.match_animation

        self.anims.append(transform_type(source, target, **self.anim_config))
        for char in new_source_pieces:
            self.source_pieces.remove(char)
        for char in new_target_pieces:
            self.target_pieces.remove(char)

    def find_pairs_with_matching_shapes(
        self,
        chars1: list[Mobject],
        chars2: list[Mobject]
    ) -> list[tuple[Mobject, Mobject]]:
        result = []
        for char1, char2 in it.product(chars1, chars2):
            if char1.has_same_shape_as(char2):
                result.append((char1, char2))
        return result

    def clean_up_from_scene(self, scene: Scene) -> None:
        super().clean_up_from_scene(scene)
        scene.remove(self.mobject, self.source)
        if self._source_starting_copy is not None and self.source is not self.target:
            self.source.become(self._source_starting_copy)
        scene.add(self.target)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M7.6 9.2Q4.8 9.2 2.0 9.2Q2.0 12.0 2.0 14.8Q4.8 14.8 7.6 14.8Q7.6 12.0 7.6 9.2Z" fill="#58C4DD" fill-opacity="0.57" stroke="#C7E9F1" stroke-opacity="0.94" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.2 12.0Q14.2 11.4 14.0 10.8Q13.7 10.2 13.3 9.8Q12.9 9.3 12.3 9.1Q11.7 8.9 11.1 8.9Q10.5 8.9 9.9 9.1Q9.3 9.3 8.9 9.8Q8.4 10.2 8.2 10.8Q7.9 11.4 7.9 12.0Q7.9 12.6 8.2 13.2Q8.4 13.8 8.9 14.2Q9.3 14.7 9.9 14.9Q10.5 15.1 11.1 15.1Q11.7 15.1 12.3 14.9Q12.9 14.7 13.3 14.2Q13.7 13.8 14.0 13.2Q14.2 12.6 14.2 12.0Z" fill="#FFFF00" fill-opacity="0.03" stroke="#FFF1B6" stroke-opacity="0.06" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M23.5 9.2Q20.7 9.2 17.9 9.2Q17.9 12.0 17.9 14.8Q20.7 14.8 23.5 14.8Q23.5 12.0 23.5 9.2Z" fill="#58C4DD" fill-opacity="0.24" stroke="#C7E9F1" stroke-opacity="0.41" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 12.0Q30.1 11.4 29.9 10.8Q29.6 10.2 29.2 9.8Q28.7 9.3 28.2 9.1Q27.6 8.9 27.0 8.9Q26.3 8.9 25.8 9.1Q25.2 9.3 24.7 9.8Q24.3 10.2 24.1 10.8Q23.8 11.4 23.8 12.0Q23.8 12.6 24.1 13.2Q24.3 13.8 24.7 14.2Q25.2 14.7 25.8 14.9Q26.3 15.1 27.0 15.1Q27.6 15.1 28.2 14.9Q28.7 14.7 29.2 14.2Q29.6 13.8 29.9 13.2Q30.1 12.6 30.1 12.0Z" fill="#FFFF00" fill-opacity="0.36" stroke="#FFF1B6" stroke-opacity="0.59" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M39.4 9.2Q36.6 9.2 33.8 9.2Q33.8 12.0 33.8 14.8Q36.6 14.8 39.4 14.8Q39.4 12.0 39.4 9.2Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 12.0Q46.0 11.4 45.8 10.8Q45.5 10.2 45.1 9.8Q44.6 9.3 44.1 9.1Q43.5 8.9 42.9 8.9Q42.2 8.9 41.7 9.1Q41.1 9.3 40.6 9.8Q40.2 10.2 40.0 10.8Q39.7 11.4 39.7 12.0Q39.7 12.6 40.0 13.2Q40.2 13.8 40.6 14.2Q41.1 14.7 41.7 14.9Q42.2 15.1 42.9 15.1Q43.5 15.1 44.1 14.9Q44.6 14.7 45.1 14.2Q45.5 13.8 45.8 13.2Q46.0 12.6 46.0 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class TransformMatchingShapes(TransformMatchingParts):
    """Alias for TransformMatchingParts"""
    pass

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M7.6 9.2Q4.8 9.2 2.0 9.2Q2.0 12.0 2.0 14.8Q4.8 14.8 7.6 14.8Q7.6 12.0 7.6 9.2Z" fill="#58C4DD" fill-opacity="0.57" stroke="#C7E9F1" stroke-opacity="0.94" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.2 12.0Q14.2 11.4 14.0 10.8Q13.7 10.2 13.3 9.8Q12.9 9.3 12.3 9.1Q11.7 8.9 11.1 8.9Q10.5 8.9 9.9 9.1Q9.3 9.3 8.9 9.8Q8.4 10.2 8.2 10.8Q7.9 11.4 7.9 12.0Q7.9 12.6 8.2 13.2Q8.4 13.8 8.9 14.2Q9.3 14.7 9.9 14.9Q10.5 15.1 11.1 15.1Q11.7 15.1 12.3 14.9Q12.9 14.7 13.3 14.2Q13.7 13.8 14.0 13.2Q14.2 12.6 14.2 12.0Z" fill="#FFFF00" fill-opacity="0.03" stroke="#FFF1B6" stroke-opacity="0.06" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M23.5 9.2Q20.7 9.2 17.9 9.2Q17.9 12.0 17.9 14.8Q20.7 14.8 23.5 14.8Q23.5 12.0 23.5 9.2Z" fill="#58C4DD" fill-opacity="0.24" stroke="#C7E9F1" stroke-opacity="0.41" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 12.0Q30.1 11.4 29.9 10.8Q29.6 10.2 29.2 9.8Q28.7 9.3 28.2 9.1Q27.6 8.9 27.0 8.9Q26.3 8.9 25.8 9.1Q25.2 9.3 24.7 9.8Q24.3 10.2 24.1 10.8Q23.8 11.4 23.8 12.0Q23.8 12.6 24.1 13.2Q24.3 13.8 24.7 14.2Q25.2 14.7 25.8 14.9Q26.3 15.1 27.0 15.1Q27.6 15.1 28.2 14.9Q28.7 14.7 29.2 14.2Q29.6 13.8 29.9 13.2Q30.1 12.6 30.1 12.0Z" fill="#FFFF00" fill-opacity="0.36" stroke="#FFF1B6" stroke-opacity="0.59" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M39.4 9.2Q36.6 9.2 33.8 9.2Q33.8 12.0 33.8 14.8Q36.6 14.8 39.4 14.8Q39.4 12.0 39.4 9.2Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 12.0Q46.0 11.4 45.8 10.8Q45.5 10.2 45.1 9.8Q44.6 9.3 44.1 9.1Q43.5 8.9 42.9 8.9Q42.2 8.9 41.7 9.1Q41.1 9.3 40.6 9.8Q40.2 10.2 40.0 10.8Q39.7 11.4 39.7 12.0Q39.7 12.6 40.0 13.2Q40.2 13.8 40.6 14.2Q41.1 14.7 41.7 14.9Q42.2 15.1 42.9 15.1Q43.5 15.1 44.1 14.9Q44.6 14.7 45.1 14.2Q45.5 13.8 45.8 13.2Q46.0 12.6 46.0 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class TransformMatchingStrings(TransformMatchingParts):
    def __init__(
        self,
        source: StringMobject,
        target: StringMobject,
        matched_keys: Iterable[str] = [],
        key_map: dict[str, str] = dict(),
        matched_pairs: Iterable[tuple[VMobject, VMobject]] = [],
        **kwargs,
    ):
        matched_pairs = [
            *matched_pairs,
            *self.matching_blocks(source, target, matched_keys, key_map),
        ]

        super().__init__(
            source, target,
            matched_pairs=matched_pairs,
            **kwargs,
        )

    @staticmethod
    def _annotate_tokens(mob: StringMobject) -> list[tuple[tuple[int, int], list[int], str, str, str]]:
        raw_tokens = sorted(
            [t for t in mob.get_token_submob_map() if t[1]],
            key=lambda t: t[0][0]
        )
        s = mob.string
        n = len(s)
        is_tex = mob.__class__.__name__ in ("Tex", "TexText", "SingleStringTex")
        script_spans: list[tuple[int, int, str, str]] = []

        def find_matching_delim(open_idx: int, open_ch: str, close_ch: str) -> int:
            depth = 1
            for j in range(open_idx + 1, n):
                if s[j] == open_ch and (not is_tex or j == 0 or s[j - 1] != "\\"):
                    depth += 1
                elif s[j] == close_ch and (not is_tex or j == 0 or s[j - 1] != "\\"):
                    depth -= 1
                    if depth == 0:
                        return j + 1
            return n

        def get_script_arg_end(idx: int) -> int:
            while idx < n and s[idx].isspace():
                idx += 1
            if idx >= n:
                return idx
            if is_tex and s[idx] == "{":
                return find_matching_delim(idx, "{", "}")
            if not is_tex and s[idx] == "(":
                return find_matching_delim(idx, "(", ")")
            for (t_start, t_end), _, _ in raw_tokens:
                if t_start >= idx:
                    return t_end
            return idx + 1

        for i, ch in enumerate(s):
            if ch in "^_" and (i == 0 or s[i - 1] != "\\"):
                arg_end = get_script_arg_end(i + 1)
                base_sym = ""
                for (t_start, t_end), _, tok_sym in reversed(raw_tokens):
                    if t_end <= i:
                        in_prev_script = False
                        for sp_start, sp_end, _, sp_base in script_spans:
                            if sp_start <= t_start and t_end <= sp_end:
                                base_sym = sp_base
                                in_prev_script = True
                                break
                        if not in_prev_script:
                            base_sym = tok_sym
                        break
                script_spans.append((i + 1, arg_end, ch, base_sym))

        annotated: list[tuple[tuple[int, int], list[int], str, str, str]] = []
        for span, idxs, sym in raw_tokens:
            t_start, t_end = span
            prefix = ""
            base = ""
            for sp_start, sp_end, op_ch, sp_base in script_spans:
                if sp_start <= t_start and t_end <= sp_end:
                    prefix += op_ch
                    if not base:
                        base = sp_base
            annotated.append((span, idxs, sym, prefix, base))
        return annotated

    def matching_blocks(
        self,
        source: StringMobject,
        target: StringMobject,
        matched_keys: Iterable[str],
        key_map: dict[str, str]
    ) -> list[tuple[VMobject, VMobject]]:
        tokens1 = self._annotate_tokens(source)
        tokens2 = self._annotate_tokens(target)

        # Start with user specified matches
        user_pairs = [(source[key1], target[key2]) for key1, key2 in key_map.items()]
        user_pairs += [(source[key], target[key]) for key in matched_keys]
        blocks: list[tuple[VMobject, VMobject]] = []
        for sub_source, sub_target in user_pairs:
            if (
                isinstance(sub_source, VGroup)
                and isinstance(sub_target, VGroup)
                and len(sub_source) == len(sub_target)
                and len(sub_source) > 0
            ):
                for s_part, t_part in zip(sub_source, sub_target):
                    blocks.append((s_part, t_part))
            else:
                blocks.append((sub_source, sub_target))

        # Nullify any intersections with those matches in the two token lists
        matched1 = [False] * len(tokens1)
        matched2 = [False] * len(tokens2)
        for sub_source, sub_target in blocks:
            s_fam = set(sub_source.family_members_with_points())
            t_fam = set(sub_target.family_members_with_points())
            for i, tok1 in enumerate(tokens1):
                if any(
                    source.submobjects[idx] in s_fam
                    for idx in tok1[1]
                    if idx < len(source.submobjects)
                ):
                    matched1[i] = True
            for j, tok2 in enumerate(tokens2):
                if any(
                    target.submobjects[idx] in t_fam
                    for idx in tok2[1]
                    if idx < len(target.submobjects)
                ):
                    matched2[j] = True

        # Group together longest matching substrings from most specific context to general
        for key_fn in (
            lambda t: f"{t[4]}::{t[3]}::{t[2]}" if t[3] else t[2],
            lambda t: f"{t[3]}::{t[2]}" if t[3] else t[2],
            lambda t: t[2],
        ):
            syms1 = [f"__null1_{i}__" if matched1[i] else key_fn(tok) for i, tok in enumerate(tokens1)]
            syms2 = [f"__null2_{j}__" if matched2[j] else key_fn(tok) for j, tok in enumerate(tokens2)]
            while True:
                matcher = SequenceMatcher(None, syms1, syms2, autojunk=False)
                match = matcher.find_longest_match(0, len(syms1), 0, len(syms2))
                if match.size == 0:
                    break

                for k in range(match.size):
                    i1 = match.a + k
                    i2 = match.b + k
                    s_idxs = [idx for idx in tokens1[i1][1] if idx < len(source.submobjects)]
                    t_idxs = [idx for idx in tokens2[i2][1] if idx < len(target.submobjects)]
                    if s_idxs and t_idxs:
                        s_mob = (
                            source.submobjects[s_idxs[0]]
                            if len(s_idxs) == 1
                            else VGroup(*(source.submobjects[idx] for idx in s_idxs))
                        )
                        t_mob = (
                            target.submobjects[t_idxs[0]]
                            if len(t_idxs) == 1
                            else VGroup(*(target.submobjects[idx] for idx in t_idxs))
                        )
                        blocks.append((s_mob, t_mob))
                    matched1[i1] = True
                    matched2[i2] = True
                    syms1[i1] = f"__null1_{i1}__"
                    syms2[i2] = f"__null2_{i2}__"

        return blocks

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<text x="12" y="8.5" text-anchor="middle" fill="#DDDDDD" font-size="8.5" font-weight="700" font-family="sans-serif">ab</text>'
        '<path d="M9 10.5L15 15M15 10.5L9 15" stroke="#58C4DD" stroke-width="1.1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<text x="12" y="22" text-anchor="middle" fill="#FFFF00" font-size="8.5" font-weight="700" font-family="sans-serif">ba</text>'
        '</svg>'
    )


class TransformMatchingTex(TransformMatchingStrings):
    """Alias for TransformMatchingStrings"""
    pass

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<text x="12" y="9" text-anchor="middle" fill="#DDDDDD" font-size="10" font-weight="400" font-family="serif" font-style="italic">xy</text>'
        '<path d="M8 10.5L16 15M16 10.5L8 15" stroke="#58C4DD" stroke-width="1.1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<text x="12" y="22" text-anchor="middle" fill="#FFFF00" font-size="10" font-weight="400" font-family="serif" font-style="italic">yx</text>'
        '</svg>'
    )
