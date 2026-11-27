"""Lógica de análise de obstáculos (YOLO) e máquina de estados de desvio."""

from dataclasses import dataclass, field
import time
from typing import Iterable, List, Literal, Optional

Zone = Literal["left", "center", "right", "clear"]
Action = Literal["forward", "left", "right", "stop"]
Phase = Literal["CRUISE", "AVOID_TURN", "AVOID_ADVANCE"]


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def xc(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True)
class AnalyzedDetection:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    zone: Literal["left", "center", "right"]
    blocking: bool
    area_ratio: float


@dataclass(frozen=True)
class FrameDecision:
    action: Action
    obstacle_zone: Zone
    reason: str
    left_score: float
    right_score: float
    detections: List[AnalyzedDetection] = field(default_factory=list)


def _overlap_length(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def classify_zone(
    det: Detection,
    frame_width: int,
    left_ratio: float = 0.35,
    right_ratio: float = 0.65,
) -> Literal["left", "center", "right"]:
    """Classifica um objeto nas zonas esquerda, centro ou direita da câmera."""
    left_end = frame_width * left_ratio
    right_start = frame_width * right_ratio
    center_span = max(1.0, right_start - left_end)

    if left_end <= det.xc <= right_start:
        return "center"

    center_overlap = _overlap_length(det.x1, det.x2, left_end, right_start)
    if (center_overlap / center_span) >= 0.35:
        return "center"

    if det.xc > right_start:
        return "right"
    return "left"


def is_blocking_obstacle(
    det: Detection,
    frame_width: int,
    frame_height: int,
    min_area_ratio: float = 0.055,
    bottom_threshold: float = 0.65,
    min_bottom_area_ratio: float = 0.02,
) -> bool:
    """Define se o objeto está próximo o suficiente na frente do robô."""
    frame_area = float(max(1, frame_width * frame_height))
    area_ratio = det.area / frame_area
    if area_ratio >= min_area_ratio:
        return True
    bottom_ratio = det.y2 / float(max(1, frame_height))
    return bottom_ratio >= bottom_threshold and area_ratio >= min_bottom_area_ratio


def analyze_detections(
    detections: Iterable[Detection],
    frame_width: int,
    frame_height: int,
    min_confidence: float = 0.35,
    min_area_ratio: float = 0.008,
    max_area_ratio: float = 0.90,
) -> FrameDecision:
    """Decide o próximo comando imediato com base nas detecções YOLO do frame."""
    frame_area = float(max(1, frame_width * frame_height))
    half_x = frame_width * 0.5

    analyzed: List[AnalyzedDetection] = []
    blocking_items: List[AnalyzedDetection] = []
    left_score = 0.0
    right_score = 0.0

    for det in detections:
        if det.confidence < min_confidence:
            continue
        area_ratio = det.area / frame_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue

        zone = classify_zone(det, frame_width)
        blocking = is_blocking_obstacle(det, frame_width, frame_height)
        item = AnalyzedDetection(
            label=det.label,
            confidence=det.confidence,
            x1=det.x1,
            y1=det.y1,
            x2=det.x2,
            y2=det.y2,
            zone=zone,
            blocking=blocking,
            area_ratio=area_ratio,
        )
        analyzed.append(item)
        if blocking:
            blocking_items.append(item)

        # Pondera ocupação lateral usando todos os objetos da imagem para decidir
        # qual lado está mais livre quando houver obstáculo no centro.
        box_w = max(1.0, det.width)
        left_part = _overlap_length(det.x1, det.x2, 0.0, half_x) / box_w
        right_part = _overlap_length(det.x1, det.x2, half_x, float(frame_width)) / box_w
        proximity_weight = area_ratio * (0.5 + (det.y2 / float(max(1, frame_height))))
        left_score += proximity_weight * left_part
        right_score += proximity_weight * right_part

    if not blocking_items:
        return FrameDecision(
            action="forward",
            obstacle_zone="clear",
            reason="Caminho livre: seguindo em frente",
            left_score=left_score,
            right_score=right_score,
            detections=analyzed,
        )

    center_blocks = [d for d in blocking_items if d.zone == "center"]
    if center_blocks:
        primary = max(center_blocks, key=lambda d: d.area_ratio)
        if abs(left_score - right_score) > 1e-4:
            turn: Action = "left" if left_score < right_score else "right"
            freer_side = "esquerda" if turn == "left" else "direita"
            reason = (
                f"Obstáculo '{primary.label}' no centro: lado {freer_side} mais livre "
                f"(E={left_score:.3f}, D={right_score:.3f})"
            )
        else:
            xc = (primary.x1 + primary.x2) * 0.5
            turn = "left" if xc >= half_x else "right"
            side_txt = "esquerda" if turn == "left" else "direita"
            reason = f"Obstáculo '{primary.label}' no centro: desviando para {side_txt}"
        return FrameDecision(
            action=turn,
            obstacle_zone="center",
            reason=reason,
            left_score=left_score,
            right_score=right_score,
            detections=analyzed,
        )

    right_blocks = [d for d in blocking_items if d.zone == "right"]
    left_blocks = [d for d in blocking_items if d.zone == "left"]
    primary_right = max(right_blocks, key=lambda d: d.area_ratio) if right_blocks else None
    primary_left = max(left_blocks, key=lambda d: d.area_ratio) if left_blocks else None

    if primary_right and (not primary_left or primary_right.area_ratio >= primary_left.area_ratio):
        return FrameDecision(
            action="left",
            obstacle_zone="right",
            reason=f"Obstáculo '{primary_right.label}' à direita: virando para esquerda",
            left_score=left_score,
            right_score=right_score,
            detections=analyzed,
        )

    assert primary_left is not None
    return FrameDecision(
        action="right",
        obstacle_zone="left",
        reason=f"Obstáculo '{primary_left.label}' à esquerda: virando para direita",
        left_score=left_score,
        right_score=right_score,
        detections=analyzed,
    )


class AvoidanceController:
    """Máquina de estados para executar o desvio e retomar o trajeto em frente."""

    def __init__(
        self,
        min_turn_s: float = 0.45,
        max_turn_s: float = 1.15,
        clear_forward_s: float = 0.55,
        advance_recheck_grace_s: float = 0.15,
    ) -> None:
        self.min_turn_s = min_turn_s
        self.max_turn_s = max_turn_s
        self.clear_forward_s = clear_forward_s
        self.advance_recheck_grace_s = advance_recheck_grace_s
        self.phase: Phase = "CRUISE"
        self.turn_dir: Action = "left"
        self.phase_started_at: float = 0.0
        self.last_reason: str = "Aguardando"

    def reset(self) -> None:
        self.phase = "CRUISE"
        self.turn_dir = "left"
        self.phase_started_at = 0.0
        self.last_reason = "Parado"

    def step(
        self,
        decision: FrameDecision,
        now: Optional[float] = None,
    ) -> tuple[Action, str, str]:
        """Retorna (ação_motor, rótulo_fase, motivo)."""
        ts = time.monotonic() if now is None else now

        if self.phase == "CRUISE":
            if decision.action == "forward":
                self.last_reason = decision.reason
                return "forward", "Avançando", self.last_reason
            self.phase = "AVOID_TURN"
            self.turn_dir = decision.action
            self.phase_started_at = ts
            self.last_reason = decision.reason
            label = "Desviando p/ Esquerda" if self.turn_dir == "left" else "Desviando p/ Direita"
            return self.turn_dir, label, self.last_reason

        if self.phase == "AVOID_TURN":
            elapsed = ts - self.phase_started_at
            clear_enough = decision.obstacle_zone == "clear"
            if elapsed >= self.min_turn_s and (clear_enough or elapsed >= self.max_turn_s):
                self.phase = "AVOID_ADVANCE"
                self.phase_started_at = ts
                self.last_reason = "Obstáculo desviado: retomando trajeto em frente"
                return "forward", "Retomando trajeto", self.last_reason
            label = "Desviando p/ Esquerda" if self.turn_dir == "left" else "Desviando p/ Direita"
            return self.turn_dir, label, self.last_reason

        # AVOID_ADVANCE
        elapsed = ts - self.phase_started_at
        if elapsed >= self.advance_recheck_grace_s and decision.obstacle_zone == "center":
            self.phase = "AVOID_TURN"
            self.turn_dir = decision.action
            self.phase_started_at = ts
            self.last_reason = decision.reason
            label = "Desviando p/ Esquerda" if self.turn_dir == "left" else "Desviando p/ Direita"
            return self.turn_dir, label, self.last_reason

        if elapsed >= self.clear_forward_s:
            self.phase = "CRUISE"
            if decision.action != "forward":
                return self.step(decision, now=ts)
            self.last_reason = decision.reason
            return "forward", "Avançando", self.last_reason

        return "forward", "Retomando trajeto", self.last_reason
