"""Lógica de análise de obstáculos (YOLO) e máquina de estados de desvio."""

from dataclasses import dataclass, field
import time
from typing import Iterable, List, Literal, Optional

Zone = Literal["left", "center", "right", "clear"]
Action = Literal["forward", "reverse", "left", "right", "stop"]
Phase = Literal["CRUISE", "AVOID_REVERSE", "AVOID_TURN", "AVOID_ADVANCE"]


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
    min_area_ratio: float = 0.08,
    bottom_threshold: float = 0.80,
    min_bottom_area_ratio: float = 0.02,
) -> bool:
    """Define se o objeto está próximo o suficiente na frente do robô."""
    frame_area = float(max(1, frame_width * frame_height))
    area_ratio = det.area / frame_area
    if area_ratio >= min_area_ratio:
        return True
    bottom_ratio = det.y2 / float(max(1, frame_height))
    return bottom_ratio >= bottom_threshold and area_ratio >= min_bottom_area_ratio


@dataclass(frozen=True)
class WallMetrics:
    center_edge: float
    center_std: float
    left_openness: float
    right_openness: float
    center_blocked: bool


def analyze_wall_zones(
    frame,
    edge_density_thresh: float = 0.005,
    std_thresh: float = 18.0,
    grad_pixel_thresh: float = 12.0,
) -> tuple[List[Detection], WallMetrics]:
    """Analisa a faixa frontal (acima do rodapé) para detectar parede próxima e medir abertura lateral.

    Usa a faixa vertical 18%..68% no centro para evitar que o rodapé escuro no
    pé da parede esconda uma parede lisa logo à frente, enquanto em um corredor
    aberto essa mesma faixa captura profundidade, portas e iluminação ao fundo.
    """
    import numpy as np

    empty_metrics = WallMetrics(1.0, 255.0, 1.0, 1.0, False)
    if frame is None or getattr(frame, "size", 0) == 0:
        return [], empty_metrics

    if frame.ndim == 3:
        # Conversão rápida BGR -> luminância sem depender de OpenCV
        gray = (
            0.114 * frame[:, :, 0].astype(np.float32)
            + 0.587 * frame[:, :, 1].astype(np.float32)
            + 0.299 * frame[:, :, 2].astype(np.float32)
        )
    else:
        gray = frame.astype(np.float32)

    orig_h, orig_w = gray.shape[:2]
    if orig_h < 16 or orig_w < 16:
        return [], empty_metrics

    # Downsample 2x se necessário para manter < 0.5 ms na CPU
    step = 2 if orig_w >= 240 else 1
    small = gray[::step, ::step]
    sh, sw = small.shape[:2]

    # Faixa frontal acima do rodapé (18% a 68%) para a parede no centro
    y1_s = int(sh * 0.18)
    y2_s = int(sh * 0.68)
    y1_o = int(orig_h * 0.18)
    y2_o = int(orig_h * 0.68)

    # Faixa lateral mais ampla (18% a 78%) para detectar para qual lado o corredor abre na curva
    ly2_s = int(sh * 0.78)

    def _zone_stats(r1: float, r2: float, top: int, bot: int) -> tuple[float, float]:
        x1_s = int(sw * r1)
        x2_s = int(sw * r2)
        roi = small[top:bot, x1_s:x2_s]
        if roi.shape[0] < 4 or roi.shape[1] < 4:
            return 1.0, 255.0
        gx = np.abs(roi[:, 1:] - roi[:, :-1])
        gy = np.abs(roi[1:, :] - roi[:-1, :])
        grad = np.maximum(gx[:-1, :], gy[:, :-1])
        return float(np.mean(grad > grad_pixel_thresh)), float(np.std(roi))

    center_edge, center_std = _zone_stats(0.35, 0.65, y1_s, y2_s)
    left_edge, left_std = _zone_stats(0.0, 0.35, y1_s, ly2_s)
    right_edge, right_std = _zone_stats(0.65, 1.0, y1_s, ly2_s)
    left_openness = left_edge * 100.0 + (left_std / 25.0)
    right_openness = right_edge * 100.0 + (right_std / 25.0)

    center_blocked = center_edge < edge_density_thresh and center_std < std_thresh
    metrics = WallMetrics(
        center_edge=round(center_edge, 4),
        center_std=round(center_std, 1),
        left_openness=round(left_openness, 2),
        right_openness=round(right_openness, 2),
        center_blocked=center_blocked,
    )

    # Se o centro está livre (corredor aberto), ignora paredes laterais para avançar reto
    if not center_blocked:
        return [], metrics

    uniformity = max(0.0, 1.0 - (center_edge / max(1e-6, edge_density_thresh)))
    center_conf = round(0.70 + 0.25 * uniformity, 2)
    detections: List[Detection] = [
        Detection(
            label="parede",
            confidence=center_conf,
            x1=float(int(orig_w * 0.35)),
            y1=float(y1_o),
            x2=float(int(orig_w * 0.65)),
            y2=float(y2_o),
        )
    ]

    if abs(left_openness - right_openness) > 0.20:
        if right_openness < left_openness:
            # Direita mais fechada -> marca parede à direita para girar à esquerda (corredor aberto)
            detections.append(
                Detection(
                    label="parede",
                    confidence=0.75,
                    x1=float(int(orig_w * 0.65)),
                    y1=float(y1_o),
                    x2=float(orig_w),
                    y2=float(y2_o),
                )
            )
        else:
            # Esquerda mais fechada -> marca parede à esquerda para girar à direita (corredor aberto)
            detections.append(
                Detection(
                    label="parede",
                    confidence=0.75,
                    x1=0.0,
                    y1=float(y1_o),
                    x2=float(int(orig_w * 0.35)),
                    y2=float(y2_o),
                )
            )

    return detections, metrics


def detect_wall_obstacles(
    frame,
    edge_density_thresh: float = 0.005,
    std_thresh: float = 18.0,
    grad_pixel_thresh: float = 12.0,
) -> List[Detection]:
    """Detecta paredes ou superfícies planas muito próximas à frente do robô."""
    dets, _ = analyze_wall_zones(
        frame,
        edge_density_thresh=edge_density_thresh,
        std_thresh=std_thresh,
        grad_pixel_thresh=grad_pixel_thresh,
    )
    return dets


def analyze_detections(
    detections: Iterable[Detection],
    frame_width: int,
    frame_height: int,
    min_confidence: float = 0.30,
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
    """Máquina de estados para avançar em retas abertas, recuar e contornar curvas/obstáculos."""

    def __init__(
        self,
        reverse_s: float = 0.45,
        min_turn_s: float = 0.55,
        lateral_turn_s: float = 0.25,
        max_turn_s: float = 2.2,
        clear_forward_s: float = 0.65,
        advance_recheck_grace_s: float = 0.15,
        obstacle_confirm_frames: int = 2,
        clear_confirm_frames: int = 2,
        prefer_turn: Optional[Literal["left", "right"]] = None,
    ) -> None:
        self.reverse_s = max(0.0, reverse_s)
        self.min_turn_s = min_turn_s
        self.lateral_turn_s = max(0.05, lateral_turn_s)
        self.max_turn_s = max_turn_s
        self.clear_forward_s = clear_forward_s
        self.advance_recheck_grace_s = advance_recheck_grace_s
        self.obstacle_confirm_frames = max(1, obstacle_confirm_frames)
        self.clear_confirm_frames = max(1, clear_confirm_frames)
        self.prefer_turn = prefer_turn

        self.phase: Phase = "CRUISE"
        self.turn_dir: Action = prefer_turn or "left"
        self.phase_started_at: float = 0.0
        self.last_reason: str = "Aguardando"
        self._is_lateral_avoid: bool = False
        self._obstacle_streak: int = 0
        self._clear_streak: int = 0
        self._last_corner_dir: Optional[Literal["left", "right"]] = prefer_turn

    def reset(self) -> None:
        self.phase = "CRUISE"
        self.turn_dir = self.prefer_turn or "left"
        self.phase_started_at = 0.0
        self.last_reason = "Parado"
        self._is_lateral_avoid = False
        self._obstacle_streak = 0
        self._clear_streak = 0
        self._last_corner_dir = self.prefer_turn

    def _choose_turn_dir(self, decision: FrameDecision) -> Action:
        if decision.obstacle_zone == "center":
            # Quando ambos os lados estão empatados numa esquina, mantém o sentido do circuito
            if abs(decision.left_score - decision.right_score) <= 1e-4:
                if self.prefer_turn is not None:
                    return self.prefer_turn
                if self._last_corner_dir is not None:
                    return self._last_corner_dir
        return decision.action

    def _start_avoidance(self, decision: FrameDecision, ts: float) -> tuple[Action, str, str]:
        self._is_lateral_avoid = decision.obstacle_zone != "center"
        chosen = self._choose_turn_dir(decision)
        self.turn_dir = chosen
        if not self._is_lateral_avoid and chosen in ("left", "right"):
            self._last_corner_dir = chosen
        self.phase_started_at = ts
        self.last_reason = decision.reason
        self._obstacle_streak = 0
        self._clear_streak = 0
        # Só recua antes de virar quando o obstáculo está diretamente à frente (centro/curva)
        if not self._is_lateral_avoid and self.reverse_s > 0.0:
            self.phase = "AVOID_REVERSE"
            return "reverse", "Recuando", f"Recuando antes da curva/desvio: {self.last_reason}"
        self.phase = "AVOID_TURN"
        label = "Desviando p/ Esquerda" if self.turn_dir == "left" else "Desviando p/ Direita"
        return self.turn_dir, label, self.last_reason

    def step(
        self,
        decision: FrameDecision,
        now: Optional[float] = None,
    ) -> tuple[Action, str, str]:
        """Retorna (ação_motor, rótulo_fase, motivo)."""
        ts = time.monotonic() if now is None else now

        if self.phase == "CRUISE":
            if decision.action == "forward":
                self._obstacle_streak = 0
                self.last_reason = decision.reason
                return "forward", "Avançando", self.last_reason
            self._obstacle_streak += 1
            if self._obstacle_streak < self.obstacle_confirm_frames:
                # Ignora ruído/blur de 1 único frame para não interromper a reta aberta
                return "forward", "Avançando", f"Confirmando obstáculo ({self._obstacle_streak}/{self.obstacle_confirm_frames})…"
            return self._start_avoidance(decision, ts)

        if self.phase == "AVOID_REVERSE":
            elapsed = ts - self.phase_started_at
            if elapsed >= self.reverse_s:
                # Reavalia o lado aberto após recuar (campo de visão mais amplo na esquina)
                if (
                    decision.action in ("left", "right")
                    and abs(decision.left_score - decision.right_score) > 1e-4
                ):
                    self.turn_dir = decision.action
                    self._last_corner_dir = decision.action
                    self.last_reason = decision.reason
                self.phase = "AVOID_TURN"
                self.phase_started_at = ts
                self._clear_streak = 0
                label = "Desviando p/ Esquerda" if self.turn_dir == "left" else "Desviando p/ Direita"
                return self.turn_dir, label, self.last_reason
            return "reverse", "Recuando", f"Recuando antes da curva/desvio: {self.last_reason}"

        if self.phase == "AVOID_TURN":
            elapsed = ts - self.phase_started_at
            min_dur = self.lateral_turn_s if self._is_lateral_avoid else self.min_turn_s
            req_clear = 1 if self._is_lateral_avoid else self.clear_confirm_frames
            if decision.obstacle_zone != "center":
                self._clear_streak += 1
            else:
                self._clear_streak = 0

            if elapsed >= min_dur and (self._clear_streak >= req_clear or elapsed >= self.max_turn_s):
                self.phase = "AVOID_ADVANCE"
                self.phase_started_at = ts
                self._obstacle_streak = 0
                self._clear_streak = 0
                self.last_reason = "Caminho aberto à frente: avançando no percurso"
                return "forward", "Avançando", self.last_reason
            label = "Desviando p/ Esquerda" if self.turn_dir == "left" else "Desviando p/ Direita"
            return self.turn_dir, label, self.last_reason

        # AVOID_ADVANCE
        elapsed = ts - self.phase_started_at
        if elapsed >= self.advance_recheck_grace_s and decision.obstacle_zone == "center":
            self._obstacle_streak += 1
            if self._obstacle_streak >= self.obstacle_confirm_frames:
                return self._start_avoidance(decision, ts)
        else:
            self._obstacle_streak = 0

        if elapsed >= self.clear_forward_s:
            self.phase = "CRUISE"
            self._obstacle_streak = 0
            if decision.action != "forward":
                return self.step(decision, now=ts)
            self.last_reason = decision.reason
            return "forward", "Avançando", self.last_reason

        return "forward", "Avançando", self.last_reason
