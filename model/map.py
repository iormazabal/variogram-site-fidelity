"""
map.py

Representa el espacio 2D donde viven los parches de flores. Usa un diccionario
{(x, y): FlowerPatch} en vez de una grilla completa, porque solo interesan las
celdas efectivamente ocupadas por algún parche (espacio disperso/sparse).
"""

from typing import Dict, List, Optional, Tuple

from model.flower_patch import FlowerPatch


class Map:
    def __init__(self) -> None:
        self._cell_index: Dict[Tuple[int, int], FlowerPatch] = {}
        self.flower_patches: List[FlowerPatch] = []
        self.all_cells: List[Tuple[int, int]] = []   # celdas de todos los parches, en orden

    def add_flower_patch(
        self,
        center: Tuple[int, int],
        side: int,
        initial_resources: float,
        infinite: bool = False,
        reactivation_period: int = 0,
        geometria: str = "legacy",
    ) -> FlowerPatch:
        patch = FlowerPatch(
            initial_resources=initial_resources,
            center=center,
            side=side,
            infinite=infinite,
            reactivation_period=reactivation_period,
            geometria=geometria,
        )
        self.flower_patches.append(patch)
        self.all_cells.extend(patch.cells)
        for cell in patch.cells:
            self._cell_index[cell] = patch
        return patch

    def is_in_patch(self, position) -> bool:
        return tuple(int(c) for c in position) in self._cell_index

    def get_flower_patch_in_position(self, position) -> Optional[FlowerPatch]:
        return self._cell_index.get(tuple(int(c) for c in position))

    def get_patch_index(self, patch: FlowerPatch) -> int:
        return self.flower_patches.index(patch)

    def tick(self, current_step: int) -> None:
        """Se llama una vez por paso de simulación; deja que cada parche revise si
        le corresponde reactivarse."""
        for patch in self.flower_patches:
            patch.check_reactivation(current_step)
