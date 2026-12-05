from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Text & Math'

import numpy as np

from manimlib.constants import DOWN, LEFT, RIGHT, ORIGIN
from manimlib.constants import DEG
from manimlib.mobject.numbers import DecimalNumber
from manimlib.mobject.svg.tex_mobject import Tex
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.typing import UnsignedFloat, UnsignedInt

from typing import TYPE_CHECKING
from manimlib.typing import Annotated, Kwargs

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from typing import Sequence, Union, Optional
    from manimlib.typing import ManimColor, Vect3, VectNArray, Self

    StringMatrixType = Union[Sequence[Sequence[str]], np.ndarray[int, np.dtype[np.str_]]]
    FloatMatrixType = Union[Sequence[Sequence[float]], VectNArray]
    VMobjectMatrixType = Sequence[Sequence[VMobject]]
    GenericMatrixType = Union[FloatMatrixType, StringMatrixType, VMobjectMatrixType]


class Matrix(VMobject):
    def __init__(
        self,
        matrix: Annotated[GenericMatrixType, Example('[[1, 0], [0, 1]]')],
        v_buff: float = 0.5,
        h_buff: float = 0.5,
        bracket_h_buff: float = 0.2,
        bracket_v_buff: float = 0.25,
        height: UnsignedFloat | None = None,
        element_config: dict = dict(),
        element_alignment_corner: Vect3 = DOWN,
        ellipses_row: Optional[int] = None,
        ellipses_col: Optional[int] = None,
    ):
        """
        Matrix can either include numbers, tex_strings,
        or mobjects
        """
        super().__init__()

        self.mob_matrix = self.create_mobject_matrix(
            matrix, v_buff, h_buff, element_alignment_corner,
            **element_config
        )

        # Create helpful groups for the elements
        n_cols = len(self.mob_matrix[0])
        self.elements = [elem for row in self.mob_matrix for elem in row]
        self.columns = VGroup(*(
            VGroup(*(row[i] for row in self.mob_matrix))
            for i in range(n_cols)
        ))
        self.rows = VGroup(*(VGroup(*row) for row in self.mob_matrix))
        if height is not None:
            self.rows.set_height(height - 2 * bracket_v_buff)
        self.brackets = self.create_brackets(self.rows, bracket_v_buff, bracket_h_buff)
        self.ellipses = []

        # Add elements and brackets
        self.add(*self.elements)
        self.add(*self.brackets)
        self.center()

        # Potentially add ellipses
        self.swap_entries_for_ellipses(
            ellipses_row,
            ellipses_col,
        )

        # Draw fills together
        self.draw_fills_together_if_disjoint()

    @classmethod
    async def create(
        cls,
        matrix: GenericMatrixType,
        v_buff: float = 0.5,
        h_buff: float = 0.5,
        bracket_h_buff: float = 0.2,
        bracket_v_buff: float = 0.25,
        height: UnsignedFloat | None = None,
        element_config: dict = dict(),
        element_alignment_corner: Vect3 = DOWN,
        ellipses_row: Optional[int] = None,
        ellipses_col: Optional[int] = None,
    ) -> Matrix:
        import sys
        if sys.platform != "emscripten":
            return cls(
                matrix,
                v_buff=v_buff,
                h_buff=h_buff,
                bracket_h_buff=bracket_h_buff,
                bracket_v_buff=bracket_v_buff,
                height=height,
                element_config=element_config,
                element_alignment_corner=element_alignment_corner,
                ellipses_row=ellipses_row,
                ellipses_col=ellipses_col,
            )
        inst = cls.__new__(cls)
        VMobject.__init__(inst)
        inst.mob_matrix = await inst.create_mobject_matrix_async(
            matrix, v_buff, h_buff, element_alignment_corner,
            **element_config
        )
        n_cols = len(inst.mob_matrix[0])
        inst.elements = [elem for row in inst.mob_matrix for elem in row]
        inst.columns = VGroup(*(
            VGroup(*(row[i] for row in inst.mob_matrix))
            for i in range(n_cols)
        ))
        inst.rows = VGroup(*(VGroup(*row) for row in inst.mob_matrix))
        if height is not None:
            inst.rows.set_height(height - 2 * bracket_v_buff)
        inst.brackets = await inst.create_brackets_async(inst.rows, bracket_v_buff, bracket_h_buff)
        inst.ellipses = []
        inst.add(*inst.elements)
        inst.add(*inst.brackets)
        inst.center()
        await inst.swap_entries_for_ellipses_async(ellipses_row, ellipses_col)
        inst.draw_fills_together_if_disjoint()
        return inst

    def copy(self, deep: bool = False):
        result = super().copy(deep)
        self_family = self.get_family()
        copy_family = result.get_family()
        for attr in ["elements", "ellipses"]:
            setattr(result, attr, [
                copy_family[self_family.index(mob)]
                for mob in getattr(self, attr)
            ])
        return result

    def create_mobject_matrix(
        self,
        matrix: GenericMatrixType,
        v_buff: float,
        h_buff: float,
        aligned_corner: Vect3,
        **element_config
    ) -> VMobjectMatrixType:
        """
        Creates and organizes the matrix of mobjects
        """
        mob_matrix = [
            [
                self.element_to_mobject(element, **element_config)
                for element in row
            ]
            for row in matrix
        ]
        max_width = max(elem.get_width() for row in mob_matrix for elem in row)
        max_height = max(elem.get_height() for row in mob_matrix for elem in row)
        x_step = (max_width + h_buff) * RIGHT
        y_step = (max_height + v_buff) * DOWN
        for i, row in enumerate(mob_matrix):
            for j, elem in enumerate(row):
                elem.move_to(i * y_step + j * x_step, aligned_corner)
        return mob_matrix

    def element_to_mobject(self, element, **config) -> VMobject:
        if isinstance(element, VMobject):
            return element
        elif isinstance(element, float | complex):
            return DecimalNumber(element, **config)
        else:
            return Tex(str(element), **config)

    def create_brackets(self, rows, v_buff: float, h_buff: float) -> VGroup:
        brackets = Tex("".join((
            R"\left[\begin{array}{c}",
            *len(rows) * [R"\quad \\"],
            R"\end{array}\right]",
        )))
        brackets.set_height(rows.get_height() + v_buff)
        l_bracket = brackets[:len(brackets) // 2]
        r_bracket = brackets[len(brackets) // 2:]
        l_bracket.next_to(rows, LEFT, h_buff)
        r_bracket.next_to(rows, RIGHT, h_buff)
        return VGroup(l_bracket, r_bracket)

    async def create_mobject_matrix_async(
        self,
        matrix: GenericMatrixType,
        v_buff: float,
        h_buff: float,
        aligned_corner: Vect3,
        **element_config
    ) -> VMobjectMatrixType:
        mob_matrix = []
        for row in matrix:
            mob_row = []
            for element in row:
                mob_row.append(await self.element_to_mobject_async(element, **element_config))
            mob_matrix.append(mob_row)
        max_width = max(elem.get_width() for row in mob_matrix for elem in row)
        max_height = max(elem.get_height() for row in mob_matrix for elem in row)
        x_step = (max_width + h_buff) * RIGHT
        y_step = (max_height + v_buff) * DOWN
        for i, row in enumerate(mob_matrix):
            for j, elem in enumerate(row):
                elem.move_to(i * y_step + j * x_step, aligned_corner)
        return mob_matrix

    async def element_to_mobject_async(self, element, **config) -> VMobject:
        import inspect
        if isinstance(element, VMobject):
            return element
        elif isinstance(element, float | complex):
            return await DecimalNumber.create(element, **config)
        else:
            res = Tex.create(str(element), **config)
            return await res if inspect.isawaitable(res) else res

    async def create_brackets_async(self, rows, v_buff: float, h_buff: float) -> VGroup:
        import inspect
        brackets = Tex.create("".join((
            R"\left[\begin{array}{c}",
            *len(rows) * [R"\quad \\"],
            R"\end{array}\right]",
        )))
        if inspect.isawaitable(brackets):
            brackets = await brackets
        brackets.set_height(rows.get_height() + v_buff)
        l_bracket = brackets[:len(brackets) // 2]
        r_bracket = brackets[len(brackets) // 2:]
        l_bracket.next_to(rows, LEFT, h_buff)
        r_bracket.next_to(rows, RIGHT, h_buff)
        return VGroup(l_bracket, r_bracket)

    def get_column(self, index: int):
        if not 0 <= index < len(self.columns):
            raise IndexError(f"Index {index} out of bound for matrix with {len(self.columns)} columns")
        return self.columns[index]

    def get_row(self, index: int):
        if not 0 <= index < len(self.rows):
            raise IndexError(f"Index {index} out of bound for matrix with {len(self.rows)} rows")
        return self.rows[index]

    def get_columns(self) -> VGroup:
        return self.columns

    def get_rows(self) -> VGroup:
        return self.rows

    def set_column_colors(self, *colors: ManimColor) -> Self:
        columns = self.get_columns()
        for color, column in zip(colors, columns):
            column.set_color(color)
        return self

    def add_background_to_entries(self) -> Self:
        for mob in self.get_entries():
            mob.add_background_rectangle()
        return self

    def swap_entry_for_dots(self, entry, dots):
        dots.move_to(entry)
        entry.become(dots)
        if entry in self.elements:
            self.elements.remove(entry)
        if entry not in self.ellipses:
            self.ellipses.append(entry)

    def swap_entries_for_ellipses(
        self,
        row_index: Optional[int] = None,
        col_index: Optional[int] = None,
        height_ratio: float = 0.65,
        width_ratio: float = 0.4
    ):
        rows = self.get_rows()
        cols = self.get_columns()

        avg_row_height = rows.get_height() / len(rows)
        vdots_height = height_ratio * avg_row_height

        avg_col_width = cols.get_width() / len(cols)
        hdots_width = width_ratio * avg_col_width

        use_vdots = row_index is not None and -len(rows) <= row_index < len(rows)
        use_hdots = col_index is not None and -len(cols) <= col_index < len(cols)

        if use_vdots:
            for column in cols:
                # Add vdots
                dots = Tex(R"\vdots")
                dots.set_height(vdots_height)
                self.swap_entry_for_dots(column[row_index], dots)
        if use_hdots:
            for row in rows:
                # Add hdots
                dots = Tex(R"\hdots")
                dots.set_width(hdots_width)
                self.swap_entry_for_dots(row[col_index], dots)
        if use_vdots and use_hdots:
            rows[row_index][col_index].rotate(-45 * DEG)
        return self

    async def swap_entries_for_ellipses_async(
        self,
        row_index: Optional[int] = None,
        col_index: Optional[int] = None,
        height_ratio: float = 0.65,
        width_ratio: float = 0.4
    ):
        import inspect
        rows = self.get_rows()
        cols = self.get_columns()

        avg_row_height = rows.get_height() / len(rows)
        vdots_height = height_ratio * avg_row_height

        avg_col_width = cols.get_width() / len(cols)
        hdots_width = width_ratio * avg_col_width

        use_vdots = row_index is not None and -len(rows) <= row_index < len(rows)
        use_hdots = col_index is not None and -len(cols) <= col_index < len(cols)

        if use_vdots:
            for column in cols:
                dots = Tex.create(R"\vdots")
                if inspect.isawaitable(dots):
                    dots = await dots
                dots.set_height(vdots_height)
                self.swap_entry_for_dots(column[row_index], dots)
        if use_hdots:
            for row in rows:
                dots = Tex.create(R"\hdots")
                if inspect.isawaitable(dots):
                    dots = await dots
                dots.set_width(hdots_width)
                self.swap_entry_for_dots(row[col_index], dots)
        if use_vdots and use_hdots:
            rows[row_index][col_index].rotate(-45 * DEG)
        return self

    def get_mob_matrix(self) -> VMobjectMatrixType:
        return self.mob_matrix

    def get_entries(self) -> VGroup:
        return VGroup(*self.elements)

    def get_brackets(self) -> VGroup:
        return VGroup(*self.brackets)

    def get_ellipses(self) -> VGroup:
        return VGroup(*self.ellipses)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M8.0 5.2Q7.8 5.4 7.5 5.5Q7.3 5.6 6.9 5.6Q6.9 5.7 6.9 5.8Q7.2 5.8 7.4 5.7Q7.5 5.7 7.7 5.6Q7.7 7.1 7.7 8.6Q7.7 8.6 7.7 8.7Q7.6 8.7 7.6 8.8Q7.6 8.8 7.5 8.8Q7.3 8.8 7.2 8.8Q7.1 8.8 7.0 8.8Q7.0 8.9 7.0 9.0Q7.1 9.0 7.3 9.0Q7.6 9.0 7.9 9.0Q8.3 9.0 8.5 9.0Q8.7 9.0 8.8 9.0Q8.8 8.9 8.8 8.8Q8.7 8.8 8.6 8.8Q8.5 8.8 8.4 8.8Q8.3 8.8 8.2 8.8Q8.2 8.7 8.2 8.7Q8.1 8.6 8.1 8.6Q8.1 7.0 8.1 5.4Q8.1 5.3 8.1 5.2Q8.1 5.2 8.0 5.2Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.3 9.0Q16.9 9.0 17.3 8.5Q17.6 8.0 17.6 7.1Q17.6 6.4 17.4 6.0Q17.3 5.5 17.0 5.3Q16.9 5.2 16.7 5.1Q16.5 5.1 16.3 5.1Q15.7 5.1 15.4 5.6Q15.1 6.1 15.1 7.1Q15.1 7.9 15.4 8.4Q15.7 9.0 16.3 9.0ZM17.0 5.9Q17.0 6.0 17.0 6.3Q17.0 6.6 17.0 7.0Q17.0 7.4 17.0 7.7Q17.0 8.0 17.0 8.2Q16.9 8.5 16.8 8.7Q16.6 8.9 16.3 8.9Q16.2 8.9 16.1 8.8Q16.0 8.8 16.0 8.7Q15.8 8.6 15.8 8.4Q15.7 8.2 15.7 7.9Q15.7 7.8 15.6 7.6Q15.6 7.3 15.6 7.0Q15.6 6.6 15.7 6.4Q15.7 6.1 15.7 5.9Q15.7 5.7 15.8 5.6Q15.9 5.4 16.0 5.3Q16.1 5.3 16.2 5.3Q16.3 5.2 16.3 5.2Q16.6 5.2 16.8 5.4Q16.9 5.6 17.0 5.9Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.7 18.9Q8.4 18.9 8.7 18.4Q9.0 17.9 9.0 17.0Q9.0 16.3 8.8 15.9Q8.7 15.4 8.4 15.2Q8.3 15.1 8.1 15.0Q7.9 15.0 7.8 15.0Q7.1 15.0 6.8 15.5Q6.5 16.0 6.5 17.0Q6.5 17.8 6.8 18.3Q7.1 18.9 7.7 18.9ZM8.4 15.8Q8.4 15.9 8.4 16.2Q8.4 16.5 8.4 16.9Q8.4 17.3 8.4 17.6Q8.4 17.9 8.4 18.1Q8.3 18.4 8.2 18.6Q8.0 18.8 7.7 18.8Q7.6 18.8 7.5 18.7Q7.5 18.7 7.4 18.6Q7.2 18.5 7.2 18.3Q7.1 18.1 7.1 17.8Q7.1 17.7 7.1 17.5Q7.1 17.3 7.1 16.9Q7.1 16.5 7.1 16.3Q7.1 16.0 7.1 15.9Q7.1 15.6 7.2 15.5Q7.3 15.3 7.4 15.2Q7.5 15.2 7.6 15.2Q7.7 15.1 7.7 15.1Q8.0 15.1 8.2 15.3Q8.3 15.5 8.4 15.8Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.6 15.1Q16.4 15.3 16.1 15.4Q15.9 15.5 15.5 15.5Q15.5 15.6 15.5 15.7Q15.8 15.7 15.9 15.7Q16.1 15.6 16.3 15.5Q16.3 17.0 16.3 18.5Q16.3 18.5 16.3 18.6Q16.2 18.6 16.2 18.7Q16.2 18.7 16.1 18.7Q15.9 18.7 15.8 18.7Q15.7 18.7 15.6 18.7Q15.6 18.8 15.6 18.9Q15.7 18.9 15.9 18.9Q16.1 18.9 16.5 18.9Q16.9 18.9 17.1 18.9Q17.3 18.9 17.4 18.9Q17.4 18.8 17.4 18.7Q17.3 18.7 17.2 18.7Q17.1 18.7 16.9 18.7Q16.8 18.7 16.8 18.7Q16.8 18.6 16.8 18.6Q16.7 18.5 16.7 18.5Q16.7 16.9 16.7 15.3Q16.7 15.2 16.7 15.1Q16.7 15.1 16.6 15.1Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.7 20.0Q3.1 20.0 2.4 20.0Q2.4 12.0 2.4 4.0Q3.1 4.0 3.7 4.0Q3.8 4.0 3.9 4.0Q3.9 3.9 3.9 3.8Q3.9 3.7 3.9 3.6Q3.8 3.6 3.7 3.6Q2.9 3.6 2.0 3.6Q2.0 12.0 2.0 20.4Q2.9 20.4 3.7 20.4Q3.8 20.4 3.9 20.4Q3.9 20.3 3.9 20.2Q3.9 20.1 3.9 20.0Q3.8 20.0 3.7 20.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.3 20.4Q21.1 20.4 22.0 20.4Q22.0 12.0 22.0 3.6Q21.1 3.6 20.3 3.6Q20.2 3.6 20.1 3.6Q20.1 3.7 20.1 3.8Q20.1 3.9 20.1 4.0Q20.2 4.0 20.3 4.0Q20.9 4.0 21.6 4.0Q21.6 12.0 21.6 20.0Q20.9 20.0 20.3 20.0Q20.2 20.0 20.1 20.0Q20.1 20.1 20.1 20.2Q20.1 20.3 20.1 20.4Q20.2 20.4 20.3 20.4Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class DecimalMatrix(Matrix):
    def __init__(
        self,
        matrix: Annotated[FloatMatrixType, Example('[[1.5, 0.0], [0.0, 2.5]]')],
        num_decimal_places: UnsignedInt = 2,
        decimal_config: Annotated[dict, Kwargs("manimlib.mobject.numbers.DecimalNumber", exclude=('number', 'num_decimal_places'))] = dict(),
        **config
    ):
        self.float_matrix = matrix
        super().__init__(
            matrix,
            element_config=dict(
                num_decimal_places=num_decimal_places,
                **decimal_config
            ),
            **config
        )

    def element_to_mobject(self, element, **decimal_config) -> DecimalNumber:
        return DecimalNumber(element, **decimal_config)

    async def element_to_mobject_async(self, element, **decimal_config) -> DecimalNumber:
        return await DecimalNumber.create(element, **decimal_config)

    @classmethod
    async def create(
        cls,
        matrix: FloatMatrixType,
        num_decimal_places: UnsignedInt = 2,
        decimal_config: Annotated[dict, Kwargs("manimlib.mobject.numbers.DecimalNumber", exclude=('number', 'num_decimal_places'))] = dict(),
        **config
    ) -> DecimalMatrix:
        inst = await Matrix.create.__func__(
            cls,
            matrix,
            element_config=dict(
                num_decimal_places=num_decimal_places,
                **decimal_config
            ),
            **config
        )
        inst.float_matrix = matrix
        return inst

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="5,10 10,10 11,10 11,10 11,9 11,9 10,8 10,8 10,8 10,8 9,8 8,8 6,8 5,9" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="14,10 14,10 19,10 20,10 20,9 20,9 19,8 19,8 19,8 19,8 14,8 14,9 14,9" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="5,16 6,16 11,16 11,15 11,15 11,14 11,14 11,14 10,14 10,14 10,14 6,14 5,14 5,14" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="14,16 19,16 20,15 20,14 19,14 19,14 19,14 19,14 19,14 18,14 17,14 15,14 15,14 14,14 14,14 14,14 14,14 14,14" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="2,13 3,16 4,16 4,16 4,8 4,8 3,8" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="21,13 21,16 21,16 21,16 22,16 22,8 21,8 21,8 21,8" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '</svg>'
    )


class IntegerMatrix(DecimalMatrix):
    def __init__(
        self,
        matrix: Annotated[FloatMatrixType, Example('[[1, 0], [0, 1]]')],
        num_decimal_places: UnsignedInt = 0,
        decimal_config: Annotated[dict, Kwargs("manimlib.mobject.numbers.DecimalNumber", exclude=('number', 'num_decimal_places'))] = dict(),
        **config
    ):
        super().__init__(matrix, num_decimal_places, decimal_config, **config)

    @classmethod
    async def create(
        cls,
        matrix: FloatMatrixType,
        num_decimal_places: UnsignedInt = 0,
        decimal_config: Annotated[dict, Kwargs("manimlib.mobject.numbers.DecimalNumber", exclude=('number', 'num_decimal_places'))] = dict(),
        **config
    ) -> IntegerMatrix:
        return await super().create(matrix, num_decimal_places, decimal_config, **config)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M8.0 5.2Q7.8 5.4 7.5 5.5Q7.3 5.6 6.9 5.6Q6.9 5.7 6.9 5.8Q7.2 5.8 7.4 5.7Q7.5 5.7 7.7 5.6Q7.7 7.1 7.7 8.6Q7.7 8.6 7.7 8.7Q7.6 8.7 7.6 8.8Q7.6 8.8 7.5 8.8Q7.3 8.8 7.2 8.8Q7.1 8.8 7.0 8.8Q7.0 8.9 7.0 9.0Q7.1 9.0 7.3 9.0Q7.6 9.0 7.9 9.0Q8.3 9.0 8.5 9.0Q8.7 9.0 8.8 9.0Q8.8 8.9 8.8 8.8Q8.7 8.8 8.6 8.8Q8.5 8.8 8.4 8.8Q8.3 8.8 8.2 8.8Q8.2 8.7 8.2 8.7Q8.1 8.6 8.1 8.6Q8.1 7.0 8.1 5.4Q8.1 5.3 8.1 5.2Q8.1 5.2 8.0 5.2Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.3 9.0Q16.9 9.0 17.3 8.5Q17.6 8.0 17.6 7.1Q17.6 6.4 17.4 6.0Q17.3 5.5 17.0 5.3Q16.9 5.2 16.7 5.1Q16.5 5.1 16.3 5.1Q15.7 5.1 15.4 5.6Q15.1 6.1 15.1 7.1Q15.1 7.9 15.4 8.4Q15.7 9.0 16.3 9.0ZM17.0 5.9Q17.0 6.0 17.0 6.3Q17.0 6.6 17.0 7.0Q17.0 7.4 17.0 7.7Q17.0 8.0 17.0 8.2Q16.9 8.5 16.8 8.7Q16.6 8.9 16.3 8.9Q16.2 8.9 16.1 8.8Q16.0 8.8 16.0 8.7Q15.8 8.6 15.8 8.4Q15.7 8.2 15.7 7.9Q15.7 7.8 15.6 7.6Q15.6 7.3 15.6 7.0Q15.6 6.6 15.7 6.4Q15.7 6.1 15.7 5.9Q15.7 5.7 15.8 5.6Q15.9 5.4 16.0 5.3Q16.1 5.3 16.2 5.3Q16.3 5.2 16.3 5.2Q16.6 5.2 16.8 5.4Q16.9 5.6 17.0 5.9Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.7 18.9Q8.4 18.9 8.7 18.4Q9.0 17.9 9.0 17.0Q9.0 16.3 8.8 15.9Q8.7 15.4 8.4 15.2Q8.3 15.1 8.1 15.0Q7.9 15.0 7.8 15.0Q7.1 15.0 6.8 15.5Q6.5 16.0 6.5 17.0Q6.5 17.8 6.8 18.3Q7.1 18.9 7.7 18.9ZM8.4 15.8Q8.4 15.9 8.4 16.2Q8.4 16.5 8.4 16.9Q8.4 17.3 8.4 17.6Q8.4 17.9 8.4 18.1Q8.3 18.4 8.2 18.6Q8.0 18.8 7.7 18.8Q7.6 18.8 7.5 18.7Q7.5 18.7 7.4 18.6Q7.2 18.5 7.2 18.3Q7.1 18.1 7.1 17.8Q7.1 17.7 7.1 17.5Q7.1 17.3 7.1 16.9Q7.1 16.5 7.1 16.3Q7.1 16.0 7.1 15.9Q7.1 15.6 7.2 15.5Q7.3 15.3 7.4 15.2Q7.5 15.2 7.6 15.2Q7.7 15.1 7.7 15.1Q8.0 15.1 8.2 15.3Q8.3 15.5 8.4 15.8Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.6 15.1Q16.4 15.3 16.1 15.4Q15.9 15.5 15.5 15.5Q15.5 15.6 15.5 15.7Q15.8 15.7 15.9 15.7Q16.1 15.6 16.3 15.5Q16.3 17.0 16.3 18.5Q16.3 18.5 16.3 18.6Q16.2 18.6 16.2 18.7Q16.2 18.7 16.1 18.7Q15.9 18.7 15.8 18.7Q15.7 18.7 15.6 18.7Q15.6 18.8 15.6 18.9Q15.7 18.9 15.9 18.9Q16.1 18.9 16.5 18.9Q16.9 18.9 17.1 18.9Q17.3 18.9 17.4 18.9Q17.4 18.8 17.4 18.7Q17.3 18.7 17.2 18.7Q17.1 18.7 16.9 18.7Q16.8 18.7 16.8 18.7Q16.8 18.6 16.8 18.6Q16.7 18.5 16.7 18.5Q16.7 16.9 16.7 15.3Q16.7 15.2 16.7 15.1Q16.7 15.1 16.6 15.1Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.7 20.0Q3.1 20.0 2.4 20.0Q2.4 12.0 2.4 4.0Q3.1 4.0 3.7 4.0Q3.8 4.0 3.9 4.0Q3.9 3.9 3.9 3.8Q3.9 3.7 3.9 3.6Q3.8 3.6 3.7 3.6Q2.9 3.6 2.0 3.6Q2.0 12.0 2.0 20.4Q2.9 20.4 3.7 20.4Q3.8 20.4 3.9 20.4Q3.9 20.3 3.9 20.2Q3.9 20.1 3.9 20.0Q3.8 20.0 3.7 20.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.3 20.4Q21.1 20.4 22.0 20.4Q22.0 12.0 22.0 3.6Q21.1 3.6 20.3 3.6Q20.2 3.6 20.1 3.6Q20.1 3.7 20.1 3.8Q20.1 3.9 20.1 4.0Q20.2 4.0 20.3 4.0Q20.9 4.0 21.6 4.0Q21.6 12.0 21.6 20.0Q20.9 20.0 20.3 20.0Q20.2 20.0 20.1 20.0Q20.1 20.1 20.1 20.2Q20.1 20.3 20.1 20.4Q20.2 20.4 20.3 20.4Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class TexMatrix(Matrix):
    def __init__(
        self,
        matrix: Annotated[StringMatrixType, Example('[["a", "b"], ["c", "d"]]')],
        tex_config: Annotated[dict, Kwargs("manimlib.mobject.svg.tex_mobject.Tex")] = dict(),
        **config,
    ):
        super().__init__(
            matrix,
            element_config=tex_config,
            **config
        )

    @classmethod
    async def create(
        cls,
        matrix: StringMatrixType,
        tex_config: Annotated[dict, Kwargs("manimlib.mobject.svg.tex_mobject.Tex")] = dict(),
        **config,
    ) -> TexMatrix:
        return await super().create(matrix, element_config=tex_config, **config)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M9.0 8.3Q9.0 8.2 9.0 8.2Q8.9 8.2 8.9 8.2Q8.9 8.2 8.8 8.2Q8.8 8.2 8.8 8.3Q8.7 8.6 8.6 8.8Q8.5 9.0 8.4 9.0Q8.3 9.0 8.3 8.9Q8.3 8.8 8.3 8.7Q8.3 8.7 8.3 8.6Q8.3 8.5 8.3 8.3Q8.5 7.7 8.6 7.1Q8.7 7.0 8.7 6.9Q8.7 6.9 8.7 6.9Q8.7 6.8 8.6 6.7Q8.6 6.7 8.5 6.7Q8.4 6.7 8.4 6.8Q8.3 6.8 8.3 6.9Q8.2 6.7 8.1 6.7Q7.9 6.6 7.8 6.6Q7.5 6.6 7.3 6.7Q7.0 6.9 6.8 7.1Q6.6 7.4 6.5 7.7Q6.4 7.9 6.4 8.2Q6.4 8.6 6.6 8.9Q6.8 9.1 7.2 9.1Q7.4 9.1 7.5 9.0Q7.7 8.9 7.9 8.7Q7.9 8.9 8.1 9.0Q8.2 9.1 8.4 9.1Q8.6 9.1 8.8 8.8Q8.9 8.7 9.0 8.3ZM8.1 7.0Q8.1 7.1 8.2 7.1Q8.2 7.2 8.2 7.2Q8.2 7.2 8.2 7.3Q8.2 7.3 8.2 7.3Q8.0 7.8 7.9 8.4Q7.9 8.4 7.9 8.5Q7.8 8.5 7.8 8.6Q7.6 8.8 7.5 8.9Q7.3 9.0 7.2 9.0Q7.0 9.0 6.9 8.8Q6.9 8.7 6.9 8.5Q6.9 8.4 6.9 8.2Q6.9 8.1 7.0 7.9Q7.0 7.5 7.2 7.3Q7.3 7.0 7.5 6.9Q7.5 6.8 7.6 6.8Q7.7 6.8 7.8 6.8Q7.9 6.8 8.0 6.8Q8.1 6.9 8.1 7.0Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.6 6.6Q16.5 6.6 16.3 6.6Q16.2 6.7 16.0 6.9Q16.2 6.1 16.4 5.3Q16.4 5.2 16.4 5.2Q16.4 5.2 16.3 5.2Q16.2 5.2 15.8 5.2Q15.7 5.2 15.7 5.2Q15.6 5.3 15.6 5.3Q15.5 5.3 15.5 5.4Q15.5 5.4 15.6 5.4Q15.6 5.5 15.7 5.5Q15.7 5.5 15.7 5.5Q15.9 5.5 15.9 5.5Q15.9 5.6 15.9 5.8Q15.9 5.8 15.9 5.9Q15.6 6.8 15.4 7.7Q15.4 7.8 15.4 8.0Q15.3 8.1 15.3 8.2Q15.3 8.6 15.5 8.9Q15.7 9.1 16.0 9.1Q16.3 9.1 16.6 9.0Q16.8 8.8 17.0 8.6Q17.2 8.3 17.3 8.0Q17.4 7.8 17.4 7.5Q17.4 7.1 17.2 6.8Q17.0 6.6 16.6 6.6ZM16.6 6.7Q16.8 6.7 16.9 6.9Q17.0 7.0 17.0 7.2Q17.0 7.4 16.9 7.5Q16.9 7.7 16.9 7.8Q16.8 8.2 16.6 8.4Q16.5 8.7 16.4 8.8Q16.3 8.9 16.2 8.9Q16.1 9.0 16.0 9.0Q15.9 9.0 15.8 8.8Q15.7 8.7 15.7 8.4Q15.7 8.3 15.7 8.2Q15.7 8.0 15.8 7.9Q15.9 7.6 15.9 7.4Q15.9 7.3 15.9 7.3Q16.0 7.2 16.0 7.2Q16.2 7.0 16.3 6.9Q16.5 6.7 16.6 6.7Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M8.2 16.9Q8.2 17.0 8.3 17.1Q8.3 17.2 8.4 17.2Q8.6 17.2 8.7 17.0Q8.8 16.9 8.8 16.8Q8.8 16.6 8.6 16.4Q8.4 16.3 8.1 16.3Q7.8 16.3 7.6 16.4Q7.3 16.5 7.1 16.8Q6.8 17.0 6.7 17.3Q6.6 17.6 6.6 17.9Q6.6 18.3 6.9 18.5Q7.1 18.8 7.5 18.8Q7.7 18.8 7.9 18.8Q8.1 18.7 8.3 18.6Q8.5 18.5 8.6 18.4Q8.7 18.3 8.7 18.2Q8.8 18.2 8.8 18.2Q8.8 18.2 8.8 18.1Q8.8 18.1 8.8 18.1Q8.7 18.0 8.7 18.0Q8.7 18.0 8.7 18.1Q8.6 18.1 8.6 18.1Q8.5 18.3 8.3 18.4Q8.1 18.5 7.9 18.6Q7.8 18.6 7.7 18.6Q7.6 18.7 7.5 18.7Q7.3 18.7 7.2 18.5Q7.1 18.4 7.1 18.1Q7.1 17.8 7.2 17.5Q7.3 17.2 7.4 17.0Q7.5 16.8 7.7 16.6Q7.9 16.4 8.1 16.4Q8.3 16.4 8.4 16.5Q8.5 16.5 8.5 16.6Q8.4 16.6 8.3 16.7Q8.2 16.8 8.2 16.9Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M17.2 15.2Q17.0 15.9 16.9 16.6Q16.8 16.4 16.6 16.3Q16.5 16.3 16.4 16.3Q16.1 16.3 15.8 16.4Q15.6 16.5 15.4 16.8Q15.2 17.1 15.1 17.4Q15.0 17.6 15.0 17.9Q15.0 18.3 15.2 18.5Q15.4 18.8 15.8 18.8Q15.9 18.8 16.1 18.7Q16.3 18.6 16.5 18.4Q16.5 18.6 16.6 18.7Q16.8 18.8 17.0 18.8Q17.2 18.8 17.4 18.5Q17.5 18.3 17.6 17.9Q17.6 17.9 17.5 17.9Q17.5 17.9 17.5 17.9Q17.4 17.9 17.4 17.9Q17.4 17.9 17.4 18.0Q17.3 18.3 17.2 18.5Q17.1 18.6 17.0 18.6Q16.9 18.6 16.9 18.6Q16.8 18.5 16.8 18.4Q16.8 18.4 16.9 18.3Q16.9 18.2 16.9 18.2Q17.3 16.6 17.7 15.0Q17.7 15.0 17.7 14.9Q17.7 14.9 17.6 14.9Q17.6 14.9 17.6 14.9Q17.5 14.9 17.3 14.9Q17.1 14.9 16.9 14.9Q16.8 14.9 16.8 15.0Q16.8 15.0 16.8 15.1Q16.8 15.1 16.8 15.1Q16.9 15.2 16.9 15.2Q16.9 15.2 17.0 15.2Q17.2 15.2 17.2 15.2ZM16.7 16.7Q16.7 16.7 16.8 16.8Q16.8 16.9 16.8 16.9Q16.8 16.9 16.8 16.9Q16.8 17.0 16.8 17.0Q16.6 17.5 16.5 18.1Q16.5 18.1 16.4 18.2Q16.4 18.2 16.4 18.3Q16.2 18.5 16.1 18.5Q15.9 18.6 15.8 18.6Q15.6 18.6 15.5 18.5Q15.4 18.4 15.4 18.1Q15.4 18.0 15.5 17.9Q15.5 17.7 15.5 17.5Q15.6 17.2 15.8 16.9Q15.9 16.7 16.0 16.6Q16.1 16.5 16.2 16.5Q16.3 16.4 16.4 16.4Q16.5 16.4 16.6 16.5Q16.6 16.5 16.7 16.7Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.7 19.8Q3.1 19.8 2.4 19.8Q2.4 12.0 2.4 4.2Q3.1 4.2 3.7 4.2Q3.8 4.2 3.8 4.1Q3.9 4.1 3.9 4.0Q3.9 3.9 3.8 3.8Q3.8 3.7 3.7 3.7Q2.8 3.7 2.0 3.7Q2.0 12.0 2.0 20.3Q2.8 20.3 3.7 20.3Q3.8 20.3 3.8 20.2Q3.9 20.1 3.9 20.0Q3.9 19.9 3.8 19.9Q3.8 19.8 3.7 19.8Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.3 20.3Q21.2 20.3 22.0 20.3Q22.0 12.0 22.0 3.7Q21.2 3.7 20.3 3.7Q20.2 3.7 20.2 3.8Q20.1 3.9 20.1 4.0Q20.1 4.1 20.2 4.1Q20.2 4.2 20.3 4.2Q20.9 4.2 21.6 4.2Q21.6 12.0 21.6 19.8Q20.9 19.8 20.3 19.8Q20.2 19.8 20.2 19.9Q20.1 19.9 20.1 20.0Q20.1 20.1 20.2 20.2Q20.2 20.3 20.3 20.3Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class MobjectMatrix(Matrix):
    def __init__(
        self,
        group: Annotated[VGroup, Example("VGroup(Square(), Circle(), Triangle(), Dot())")],
        n_rows: UnsignedInt | None = None,
        n_cols: UnsignedInt | None = None,
        height: UnsignedFloat = 4.0,
        element_alignment_corner: Vect3 = ORIGIN,
        **config,
    ):
        # Have fallback defaults of n_rows and n_cols
        n_mobs = len(group)
        if n_rows is None:
            n_rows = int(np.sqrt(n_mobs)) if n_cols is None else n_mobs // n_cols
        if n_cols is None:
            n_cols = n_mobs // n_rows

        if len(group) < n_rows * n_cols:
            raise Exception("Input to MobjectMatrix must have at least n_rows * n_cols entries")

        mob_matrix = [
            [group[n * n_cols + k] for k in range(n_cols)]
            for n in range(n_rows)
        ]
        config.update(
            height=height,
            element_alignment_corner=element_alignment_corner,
        )
        super().__init__(mob_matrix,  **config)

    @classmethod
    async def create(
        cls,
        group: VGroup,
        n_rows: UnsignedInt | None = None,
        n_cols: UnsignedInt | None = None,
        height: UnsignedFloat = 4.0,
        element_alignment_corner=ORIGIN,
        **config,
    ) -> MobjectMatrix:
        n_mobs = len(group)
        if n_rows is None:
            n_rows = int(np.sqrt(n_mobs)) if n_cols is None else n_mobs // n_cols
        if n_cols is None:
            n_cols = n_mobs // n_rows

        if len(group) < n_rows * n_cols:
            raise Exception("Input to MobjectMatrix must have at least n_rows * n_cols entries")

        mob_matrix = [
            [group[n * n_cols + k] for k in range(n_cols)]
            for n in range(n_rows)
        ]
        config.update(
            height=height,
            element_alignment_corner=element_alignment_corner,
        )
        return await super().create(mob_matrix, **config)

    def element_to_mobject(self, element: VMobject, **config) -> VMobject:
        return element

    async def element_to_mobject_async(self, element: VMobject, **config) -> VMobject:
        return element

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M11.1 5.0Q7.8 5.0 4.5 5.0Q4.5 8.3 4.5 11.6Q7.8 11.6 11.1 11.6Q11.1 8.3 11.1 5.0Z" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M19.4 8.3Q19.4 7.6 19.1 7.0Q18.9 6.4 18.4 6.0Q17.9 5.5 17.3 5.2Q16.7 5.0 16.1 5.0Q15.4 5.0 14.8 5.2Q14.2 5.5 13.7 6.0Q13.3 6.4 13.0 7.0Q12.8 7.6 12.8 8.3Q12.8 8.9 13.0 9.6Q13.3 10.2 13.7 10.6Q14.2 11.1 14.8 11.3Q15.4 11.6 16.1 11.6Q16.7 11.6 17.3 11.3Q17.9 11.1 18.4 10.6Q18.9 10.2 19.1 9.6Q19.4 8.9 19.4 8.3Z" fill="none" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M7.8 14.1Q6.4 16.5 5.0 19.0Q7.8 19.0 10.7 19.0Q9.2 16.5 7.8 14.1Z" fill="none" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.3 16.5Q16.3 16.5 16.3 16.4Q16.3 16.4 16.2 16.3Q16.2 16.3 16.2 16.3Q16.1 16.3 16.1 16.3Q16.0 16.3 16.0 16.3Q15.9 16.3 15.9 16.3Q15.8 16.4 15.8 16.4Q15.8 16.5 15.8 16.5Q15.8 16.6 15.8 16.6Q15.8 16.7 15.9 16.7Q15.9 16.8 16.0 16.8Q16.0 16.8 16.1 16.8Q16.1 16.8 16.2 16.8Q16.2 16.8 16.2 16.7Q16.3 16.7 16.3 16.6Q16.3 16.6 16.3 16.5Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M3.5 19.1Q3.0 19.1 2.4 19.1Q2.4 12.0 2.4 4.9Q3.0 4.9 3.5 4.9Q3.6 4.9 3.7 4.9Q3.7 4.8 3.7 4.7Q3.7 4.6 3.7 4.5Q3.6 4.5 3.5 4.5Q2.8 4.5 2.0 4.5Q2.0 12.0 2.0 19.5Q2.8 19.5 3.5 19.5Q3.6 19.5 3.7 19.5Q3.7 19.4 3.7 19.3Q3.7 19.2 3.7 19.2Q3.6 19.1 3.5 19.1Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.5 19.5Q21.2 19.5 22.0 19.5Q22.0 12.0 22.0 4.5Q21.2 4.5 20.5 4.5Q20.4 4.5 20.3 4.5Q20.3 4.6 20.3 4.7Q20.3 4.8 20.3 4.9Q20.4 4.9 20.5 4.9Q21.0 4.9 21.6 4.9Q21.6 12.0 21.6 19.1Q21.0 19.1 20.5 19.1Q20.4 19.1 20.3 19.1Q20.3 19.2 20.3 19.3Q20.3 19.4 20.3 19.5Q20.4 19.5 20.5 19.5Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
