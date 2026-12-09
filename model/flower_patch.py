"""
flower_patch.py

Representa un parche de flores: una zona cuadrada del mapa con una cantidad de
recursos que las abejas pueden extraer.

Dos modos de comida (definidos por SimulationConfig.food_mode, propagados por Map):
- infinite=True:  extract_resources() siempre entrega lo pedido, sin descontar nada.
- infinite=False: extract_resources() descuenta de verdad. Si llega a 0 y
  reactivation_period > 0, el parche se reactiva por sí solo (sin depender de un
  reloj global ni de otros parches) `reactivation_period` pasos después de haberse
  vaciado. Si reactivation_period == 0, una vez vacío queda vacío para siempre.
"""

from math import ceil, floor
from typing import List, Tuple


class FlowerPatch:
    def __init__(
        self,
        initial_resources: float,
        center: Tuple[int, int],
        side: int,
        infinite: bool = False,
        reactivation_period: int = 0,
        geometria: str = "legacy",
    ) -> None:
        self.initial_resources = initial_resources
        self.resources = initial_resources
        self.center = tuple(center)
        self.side = side
        self.infinite = infinite
        self.reactivation_period = reactivation_period
        self.depleted_at_step = None  # paso en que llegó a 0; None si no está vacío
        self.on_event = None          # registro: callback(tipo, parche); no altera la dinámica
        self.cells = self._generate_cells(center, side, geometria)

    @staticmethod
    def _axis_range(c: int, side: int, geometria: str) -> range:
        """Coordenadas del parche en un eje.

        legacy:    [c - floor((s-1)/2), c + ceil((s-1)/2)]; con lado par, [c-3, c+4] para s=8.
        simetrica: con lado par, [|c| - s/2, |c| + s/2 - 1] con el signo de c (reflejo por
                   cuadrante: los cuatro parches quedan a la misma distancia del nido);
                   con lado impar coincide con legacy, que ya es simétrico.
        """
        if geometria == "legacy" or side % 2 == 1:
            return range(c - floor((side - 1) / 2), c + ceil((side - 1) / 2) + 1)
        if c == 0:
            raise ValueError("geometria 'simetrica' con lado par requiere centros fuera de los ejes")
        lo, hi = abs(c) - side // 2, abs(c) + side // 2 - 1
        return range(lo, hi + 1) if c > 0 else range(-hi, -lo + 1)

    @classmethod
    def _generate_cells(cls, center: Tuple[int, int], side: int,
                        geometria: str = "legacy") -> List[Tuple[int, int]]:
        x, y = center
        return [(a, b) for a in cls._axis_range(x, side, geometria)
                for b in cls._axis_range(y, side, geometria)]

    def get_position(self) -> Tuple[int, int]:
        """Posición central del parche (usada por la navegación de las abejas informadas)."""
        return self.center

    def is_depleted(self) -> bool:
        """True si el parche (finito) no tiene recursos."""
        return (not self.infinite) and self.resources <= 0

    def extract_resources(self, amount: float) -> float:
        """Entrega hasta `amount` recursos. En modo infinito, siempre entrega todo lo pedido."""
        if self.infinite:
            return amount
        granted = min(amount, self.resources)
        self.resources -= granted
        if self.on_event is not None and granted > 0 and self.resources <= 0:
            self.on_event("agotamiento", self)
        return granted

    def check_reactivation(self, current_step: int) -> None:
        """Se llama una vez por paso de simulación (vía Map.tick). Si el parche está
        vacío y corresponde, lo reactiva. No hace nada en modo infinito o sin
        reactivación configurada."""
        if self.infinite or self.reactivation_period <= 0:
            return
        if self.resources <= 0:
            if self.depleted_at_step is None:
                self.depleted_at_step = current_step
            elif current_step - self.depleted_at_step >= self.reactivation_period:
                self.resources = self.initial_resources
                self.depleted_at_step = None
                if self.on_event is not None:
                    self.on_event("reactivacion", self)
        else:
            self.depleted_at_step = None
