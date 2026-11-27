"""Lógica de análise de obstáculos (YOLO) e máquina de estados de desvio."""

from dataclasses import dataclass, field
import math
import time
from typing import Dict, Iterable, List, Literal, Optional, Set, Tuple

Zone = Literal["left", "center", "right", "clear"]
Action = Literal["forward", "reverse", "left", "right", "stop"]
Phase = Literal["CRUISE", "AVOID_REVERSE", "AVOID_TURN", "AVOID_ADVANCE"]
BehaviorMode = Literal["explore", "follow"]
TargetPreset = Literal["person", "vehicle", "bottle", "ball", "any"]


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


# =============================================================================
# Motor Inteligente v2: LiDAR Visual (Chão Livre) + Follow-the-Gap +
# Controle Diferencial Contínuo + Anti-Travamento + Modo Seguir Alvo
# =============================================================================

TARGET_PRESETS: Dict[str, Set[str]] = {
    "person": {"person"},
    "vehicle": {"car", "truck", "bus", "motorcycle", "bicycle"},
    "bottle": {"bottle", "cup"},
    "ball": {"sports ball"},
    "any": set(),
}

TARGET_LABELS_PT: Dict[str, str] = {
    "person": "pessoa",
    "vehicle": "carro/veículo",
    "bottle": "garrafa/copo",
    "ball": "bola",
    "any": "qualquer objeto",
}


@dataclass(frozen=True)
class FreeSpaceProfile:
    """Perfil de espaço livre por coluna (LiDAR Visual monocular)."""

    num_cols: int
    clearances: List[float]          # 0.0 (bloqueado no para-choque) .. 1.0 (horizonte livre)
    horizon_y_ratios: List[float]    # y_stop / H para cada coluna (para desenhar HUD)
    center_clearance: float
    left_clearance: float
    right_clearance: float
    best_steer: float                # -1.0 (esquerda) .. +1.0 (direita)
    best_gap_width: int
    flat_wall_center: bool


@dataclass(frozen=True)
class DriveCommand:
    """Comando diferencial contínuo + metadados para HUD e telemetria."""

    left_pwm: int
    right_pwm: int
    action: Action
    throttle: float
    steer: float
    state_label: str
    reason: str
    phase: str
    behavior: BehaviorMode
    target: Optional[Detection] = None
    stuck_triggered: bool = False


def mix_differential_pwm(
    throttle: float,
    steer: float,
    max_speed: int = 180,
    min_effective_pwm: int = 92,
) -> Tuple[int, int, Action]:
    """Converte (throttle, steer) contínuos em PWM diferencial (left, right) para 4WD skid-steer.

    Evita zona morta de motores DC (onde PWM baixo só faz o motor chiar sem girar)
    e permite curvas suaves em arco enquanto acelera.
    """
    max_s = max(0, min(255, int(max_speed)))
    if max_s == 0:
        return 0, 0, "stop"

    thr = max(-1.0, min(1.0, float(throttle)))
    st = max(-1.0, min(1.0, float(steer)))

    if abs(thr) < 0.05 and abs(st) < 0.05:
        return 0, 0, "stop"

    # Giro no próprio eixo quando não há comando de avanço/ré
    if abs(thr) < 0.08:
        mag = max(0.70, abs(st))
        raw_l = mag if st > 0 else -mag
        raw_r = -raw_l
    else:
        # Curva em arco: lado externo acelera e lado interno reduz proporcionalmente ao steer
        raw_l = thr + st * 0.72
        raw_r = thr - st * 0.72
        peak = max(1.0, abs(raw_l), abs(raw_r))
        raw_l /= peak
        raw_r /= peak

    floor_pwm = min(min_effective_pwm, max_s)

    def _to_pwm(val: float) -> int:
        if abs(val) < 0.08:
            return 0
        scaled = floor_pwm + (max_s - floor_pwm) * min(1.0, abs(val))
        duty = int(round(scaled))
        duty = max(0, min(max_s, duty))
        return duty if val > 0 else -duty

    left_pwm = _to_pwm(raw_l)
    right_pwm = _to_pwm(raw_r)

    if left_pwm == 0 and right_pwm == 0:
        action: Action = "stop"
    elif left_pwm < 0 and right_pwm < 0:
        action = "reverse"
    elif left_pwm > 0 and right_pwm > 0:
        if abs(st) >= 0.45:
            action = "left" if st < 0 else "right"
        else:
            action = "forward"
    else:
        action = "left" if right_pwm > left_pwm else "right"

    return left_pwm, right_pwm, action


class VisualLidar:
    """Estima o chão navegável em 20 colunas combinando piso adaptativo, bordas e caixas YOLO."""

    def __init__(
        self,
        num_cols: int = 20,
        wall_edge_thresh: float = 0.008,
        wall_std_thresh: float = 16.0,
        wall_detect: bool = True,
    ) -> None:
        self.num_cols = max(8, num_cols)
        self.wall_edge_thresh = wall_edge_thresh
        self.wall_std_thresh = wall_std_thresh
        self.wall_detect = wall_detect
        self._floor_ref: Optional[Tuple[float, float, float]] = None
        self._floor_spread: float = 14.0
        self._ema_clearances: Optional[List[float]] = None
        self._last_steer: float = 0.0

    def reset(self) -> None:
        self._floor_ref = None
        self._floor_spread = 14.0
        self._ema_clearances = None
        self._last_steer = 0.0

    def _compute_best_gap(
        self,
        clearances: List[float],
        prefer_turn: Optional[Literal["left", "right"]] = None,
    ) -> Tuple[float, int]:
        """Follow-the-Gap com bolha de segurança ao redor de obstáculos muito próximos."""
        n = len(clearances)
        eff = list(clearances)

        # Bolha de segurança proporcional à largura física do chassi 4WD:
        # impede que as rodas dianteiras raspem/derrubem caixas e obstáculos de labirinto.
        for i, c in enumerate(clearances):
            if c < 0.32:
                for offset, pad in ((-2, 0.18), (-1, 0.08), (1, 0.08), (2, 0.18)):
                    j = i + offset
                    if 0 <= j < n:
                        eff[j] = min(eff[j], c + pad)

        gap_thresh = 0.30
        gaps: List[Tuple[int, int]] = []
        start: Optional[int] = None
        for i, c in enumerate(eff):
            if c >= gap_thresh:
                if start is None:
                    start = i
            elif start is not None:
                gaps.append((start, i - 1))
                start = None
        if start is not None:
            gaps.append((start, n - 1))

        if not gaps:
            mid = n // 2
            left_sum = sum(eff[:mid])
            right_sum = sum(eff[mid:])
            if abs(left_sum - right_sum) < 0.15:
                if prefer_turn == "left":
                    return -0.80, 0
                if prefer_turn == "right":
                    return 0.80, 0
                return (-0.80 if self._last_steer <= 0 else 0.80), 0
            return (-0.80 if left_sum > right_sum else 0.80), 0

        best_score = -1.0
        best_steer = 0.0
        best_width = 0

        for g_start, g_end in gaps:
            width = g_end - g_start + 1
            seg = eff[g_start : g_end + 1]
            # Centro do gap: em passagens estreitas (labirinto), mira exatamente no meio
            # da abertura para não encostar nas paredes laterais do corredor!
            weights = [max(0.05, v) ** 1.2 for v in seg]
            w_sum = sum(weights)
            weighted_idx = sum((g_start + k) * w for k, w in enumerate(weights)) / max(1e-6, w_sum)
            steer_norm = ((weighted_idx + 0.5) / n - 0.5) * 2.0  # -1..+1

            depth_mass = sum(v ** 1.25 for v in seg)
            # Bônus para aberturas largas o bastante para o robô passar com folga (>= 4 colunas)
            width_bonus = 1.25 if width >= 4 else (0.85 if width == 3 else 0.50)
            center_bias = 1.0 - 0.22 * abs(steer_norm)
            hysteresis = 1.0
            if abs(self._last_steer) > 0.25 and (steer_norm * self._last_steer) > 0:
                hysteresis = 1.12
            if prefer_turn == "right" and steer_norm > 0.15:
                hysteresis *= 1.05
            elif prefer_turn == "left" and steer_norm < -0.15:
                hysteresis *= 1.05

            score = depth_mass * width_bonus * center_bias * hysteresis
            if score > best_score:
                best_score = score
                best_steer = steer_norm
                best_width = width

        if abs(best_steer) < 0.08:
            best_steer = 0.0
        self._last_steer = 0.55 * best_steer + 0.45 * self._last_steer
        return max(-1.0, min(1.0, best_steer)), best_width

    def analyze(
        self,
        frame,
        detections: Iterable[Detection] = (),
        min_confidence: float = 0.30,
        ignore_box: Optional[Detection] = None,
        prefer_turn: Optional[Literal["left", "right"]] = None,
    ) -> FreeSpaceProfile:
        import numpy as np

        n = self.num_cols
        default_clear = [1.0] * n
        default_y = [0.28] * n
        if frame is None or getattr(frame, "size", 0) == 0:
            return FreeSpaceProfile(n, default_clear, default_y, 1.0, 1.0, 1.0, 0.0, n, False)

        orig_h, orig_w = frame.shape[:2]
        if orig_h < 24 or orig_w < 24:
            return FreeSpaceProfile(n, default_clear, default_y, 1.0, 1.0, 1.0, 0.0, n, False)

        # Downsample 2x para manter custo < 1.5 ms em CPU
        step = 2 if orig_w >= 240 else 1
        small = frame[::step, ::step]
        sh, sw = small.shape[:2]

        if small.ndim == 3:
            b = small[:, :, 0].astype(np.float32)
            g = small[:, :, 1].astype(np.float32)
            r = small[:, :, 2].astype(np.float32)
            lum = 0.114 * b + 0.587 * g + 0.299 * r
            rg = r - g
            yb = 0.5 * (r + g) - b
        else:
            lum = small.astype(np.float32)
            rg = np.zeros_like(lum)
            yb = np.zeros_like(lum)

        # Gradientes vertical (bordas horizontais de rodapé/base de caixas) e horizontal
        gy = np.zeros_like(lum)
        gy[1:, :] = np.abs(lum[1:, :] - lum[:-1, :])
        gx = np.zeros_like(lum)
        gx[:, 1:] = np.abs(lum[:, 1:] - lum[:, :-1])
        grad = np.maximum(gx, gy)

        # Amostra faixa inferior imediata ao para-choque (90%..98%) para calibrar o piso
        yb1, yb2 = int(sh * 0.90), int(sh * 0.98)
        xb1, xb2 = int(sw * 0.25), int(sw * 0.75)
        bot_lum = lum[yb1:yb2, xb1:xb2]
        bot_rg = rg[yb1:yb2, xb1:xb2]
        bot_yb = yb[yb1:yb2, xb1:xb2]
        bot_grad = grad[yb1:yb2, xb1:xb2]
        bot_gy = gy[yb1:yb2, xb1:xb2]

        # Checa se o robô está REALMENTE colado numa parede lisa (< 20cm):
        # exige uniformidade contínua de cima até o rodapé (32%..92%), sem piso livre visível.
        # Isso evita pânico falso com paredes brancas a 2-3 metros de distância!
        yc1, yc2 = int(sh * 0.32), int(sh * 0.92)
        xc1, xc2 = int(sw * 0.32), int(sw * 0.68)
        full_center_lum = lum[yc1:yc2, xc1:xc2]
        full_center_grad = grad[yc1:yc2, xc1:xc2]
        full_edge = float(np.mean(full_center_grad > 11.0)) if full_center_grad.size else 1.0
        full_std = float(np.std(full_center_lum)) if full_center_lum.size else 255.0

        nose_to_wall = self.wall_detect and (
            full_edge < min(0.004, self.wall_edge_thresh * 0.5)
            and full_std < min(11.0, self.wall_std_thresh * 0.7)
        )
        flat_wall_center = nose_to_wall

        cur_l = float(np.median(bot_lum))
        cur_rg = float(np.median(bot_rg))
        cur_yb = float(np.median(bot_yb))
        cur_spread = float(
            np.median(
                0.55 * np.abs(bot_lum - cur_l)
                + 0.70 * np.abs(bot_rg - cur_rg)
                + 0.70 * np.abs(bot_yb - cur_yb)
            )
        )

        if self._floor_ref is None:
            self._floor_ref = (cur_l, cur_rg, cur_yb)
            self._floor_spread = max(8.0, min(32.0, cur_spread))
        elif not nose_to_wall and cur_spread < 28.0:
            fl, frg, fyb = self._floor_ref
            # Só atualiza modelo de piso se a faixa inferior não deu um salto brusco
            # (impede que uma caixa/obstáculo colado no para-choque sobrescreva a cor do chão!)
            ref_shift = 0.55 * abs(cur_l - fl) + 0.70 * abs(cur_rg - frg) + 0.70 * abs(cur_yb - fyb)
            if ref_shift < 34.0:
                alpha_f = 0.20
                self._floor_ref = (
                    (1.0 - alpha_f) * fl + alpha_f * cur_l,
                    (1.0 - alpha_f) * frg + alpha_f * cur_rg,
                    (1.0 - alpha_f) * fyb + alpha_f * cur_yb,
                )
                self._floor_spread = max(
                    8.0, min(32.0, (1.0 - alpha_f) * self._floor_spread + alpha_f * cur_spread)
                )

        fl, frg, fyb = self._floor_ref
        color_diff = (
            0.55 * np.abs(lum - fl)
            + 0.70 * np.abs(rg - frg)
            + 0.70 * np.abs(yb - fyb)
        )
        color_thresh = max(21.0, 2.6 * self._floor_spread + 12.0)
        gy_p90 = float(np.percentile(bot_gy, 90)) if bot_gy.size else 8.0
        horiz_edge_thresh = max(15.0, 2.2 * gy_p90 + 9.0)

        non_floor = color_diff > color_thresh
        strong_horiz = gy > horiz_edge_thresh

        # Horizonte calibrado para câmera baixa no chassi (36% = longe, 95% = para-choque)
        y_top = int(sh * 0.36)
        y_bot = int(sh * 0.95)
        span = max(1, y_bot - y_top)

        raw_clearances: List[float] = []
        y_ratios: List[float] = []

        for col in range(n):
            c1 = int(sw * col / n)
            c2 = max(c1 + 1, int(sw * (col + 1) / n))

            col_nf = non_floor[y_top:y_bot, c1:c2].mean(axis=1)
            col_he = strong_horiz[y_top:y_bot, c1:c2].mean(axis=1)

            # Varre de baixo para cima: exige 3 linhas seguidas não-piso ou 2 de borda horizontal forte
            # (ignora rejuntes finos de 1px do porcelanato, mas trava em caixas, fontes, pés e rodapés)
            nf_streak = 0
            he_streak = 0
            y_stop_rel = 0
            for r_idx in range(span - 1, -1, -1):
                if col_nf[r_idx] >= 0.42:
                    nf_streak += 1
                else:
                    nf_streak = 0
                if col_he[r_idx] >= 0.36:
                    he_streak += 1
                else:
                    he_streak = 0

                if nf_streak >= 3:
                    y_stop_rel = min(span, r_idx + 2)
                    break
                if he_streak >= 2:
                    y_stop_rel = min(span, r_idx + 1)
                    break

            y_stop_s = y_top + y_stop_rel
            clearance = max(0.0, min(1.0, (y_bot - y_stop_s) / float(span)))

            if nose_to_wall and (int(n * 0.25) <= col <= int(n * 0.75)):
                clearance = min(clearance, 0.08)
                y_stop_s = max(y_stop_s, int(y_bot - clearance * span))

            raw_clearances.append(clearance)
            y_ratios.append(y_stop_s / float(sh))

        # Fusão das detecções YOLO no perfil de colunas
        y_top_px = orig_h * 0.36
        y_bot_px = orig_h * 0.95
        span_px = max(1.0, y_bot_px - y_top_px)
        frame_area = float(max(1, orig_w * orig_h))

        for det in detections:
            if det.confidence < min_confidence:
                continue
            if ignore_box is not None and det == ignore_box:
                continue
            area_ratio = det.area / frame_area
            bottom_norm = det.y2 / float(orig_h)
            if area_ratio < 0.010 and bottom_norm < 0.78:
                continue
            if area_ratio > 0.92:
                continue

            margin = orig_w * 0.04
            c1 = max(0, int(((det.x1 - margin) / orig_w) * n))
            c2 = min(n - 1, int(((det.x2 + margin) / orig_w) * n))
            det_clear = max(0.0, min(1.0, (y_bot_px - det.y2) / span_px))
            if area_ratio >= 0.30 and bottom_norm >= 0.78:
                det_clear = min(det_clear, 0.16)
            elif area_ratio >= 0.18 and bottom_norm >= 0.70:
                det_clear = min(det_clear, 0.30)

            det_y_ratio = max(0.36, min(0.95, det.y2 / float(orig_h)))
            for col in range(c1, c2 + 1):
                if det_clear < raw_clearances[col]:
                    raw_clearances[col] = det_clear
                    y_ratios[col] = max(y_ratios[col], det_y_ratio)

        # Suavização temporal assimétrica (reage rápido a obstáculos, suaviza abertura)
        if self._ema_clearances is None or len(self._ema_clearances) != n:
            smoothed = list(raw_clearances)
        else:
            smoothed = []
            for prev, curr in zip(self._ema_clearances, raw_clearances):
                alpha = 0.65 if curr < prev else 0.40
                smoothed.append((1.0 - alpha) * prev + alpha * curr)
        self._ema_clearances = smoothed

        # Métricas por zona
        c_start = int(n * 0.30)
        c_end = max(c_start + 1, int(n * 0.70))
        center_slice = sorted(smoothed[c_start:c_end])
        p25_idx = min(len(center_slice) - 1, max(0, int(len(center_slice) * 0.25)))
        center_clear = center_slice[p25_idx]

        l_end = max(1, int(n * 0.40))
        r_start = min(n - 1, int(n * 0.60))
        left_clear = sum(smoothed[:l_end]) / float(l_end)
        right_clear = sum(smoothed[r_start:]) / float(n - r_start)

        best_steer, best_gap_width = self._compute_best_gap(smoothed, prefer_turn=prefer_turn)

        smooth_y = [0.95 - c * (0.95 - 0.36) for c in smoothed]

        return FreeSpaceProfile(
            num_cols=n,
            clearances=[round(c, 3) for c in smoothed],
            horizon_y_ratios=[round(y, 3) for y in smooth_y],
            center_clearance=round(center_clear, 3),
            left_clearance=round(left_clear, 3),
            right_clearance=round(right_clear, 3),
            best_steer=round(best_steer, 3),
            best_gap_width=best_gap_width,
            flat_wall_center=flat_wall_center,
        )


class VisualOdometryStuckDetector:
    """Detecta colisão/travamento observando falta de movimento visual enquanto motores avançam."""

    def __init__(
        self,
        stuck_duration_s: float = 1.4,
        motion_thresh: float = 2.2,
        cooldown_s: float = 3.5,
    ) -> None:
        self.stuck_duration_s = max(0.4, stuck_duration_s)
        self.motion_thresh = max(0.5, motion_thresh)
        self.cooldown_s = max(1.0, cooldown_s)
        self._prev_thumb = None
        self._static_since: Optional[float] = None
        self._last_trigger_at: float = -1e9
        self.last_motion: float = 0.0

    def reset(self) -> None:
        self._prev_thumb = None
        self._static_since = None
        self.last_motion = 0.0

    def update(self, frame, is_driving_forward: bool, now: Optional[float] = None) -> Tuple[bool, float]:
        import numpy as np

        ts = time.monotonic() if now is None else now
        if frame is None or getattr(frame, "size", 0) == 0:
            self._static_since = None
            return False, 0.0

        # Miniatura 80x60 com média de blocos 2x2 para ignorar ruído JPEG da ESP32-CAM
        step_y = max(1, frame.shape[0] // 60)
        step_x = max(1, frame.shape[1] // 80)
        sub = frame[::step_y, ::step_x]
        if sub.ndim == 3:
            gray = (
                0.114 * sub[:, :, 0].astype(np.float32)
                + 0.587 * sub[:, :, 1].astype(np.float32)
                + 0.299 * sub[:, :, 2].astype(np.float32)
            )
        else:
            gray = sub.astype(np.float32)

        if self._prev_thumb is None or self._prev_thumb.shape != gray.shape:
            self._prev_thumb = gray
            self._static_since = None
            self.last_motion = 0.0
            return False, 0.0

        motion = float(np.mean(np.abs(gray - self._prev_thumb)))
        self._prev_thumb = gray
        self.last_motion = round(motion, 2)

        if not is_driving_forward or (ts - self._last_trigger_at) < self.cooldown_s:
            self._static_since = None
            return False, self.last_motion

        if motion < self.motion_thresh:
            if self._static_since is None:
                self._static_since = ts
            elif (ts - self._static_since) >= self.stuck_duration_s:
                self._static_since = None
                self._last_trigger_at = ts
                return True, self.last_motion
        else:
            self._static_since = None

        return False, self.last_motion


class SmartNavigationController:
    """Cérebro autônomo v2 com modo Explorar (LiDAR Visual + curvas suaves + escape de quinas)
    e modo Seguir Alvo (pessoa, carro, garrafa, bola ou qualquer objeto)."""

    def __init__(
        self,
        behavior: BehaviorMode = "explore",
        target_preset: TargetPreset = "person",
        search_when_lost: bool = False,
        reverse_s: float = 0.42,
        min_turn_s: float = 0.50,
        max_turn_s: float = 2.4,
        confirm_frames: int = 2,
        prefer_turn: Optional[Literal["left", "right"]] = None,
        min_effective_pwm: int = 92,
    ) -> None:
        self.behavior: BehaviorMode = behavior
        self.target_preset: TargetPreset = target_preset
        self.search_when_lost: bool = search_when_lost
        self.reverse_s = max(0.0, reverse_s)
        self.min_turn_s = max(0.15, min_turn_s)
        self.max_turn_s = max(self.min_turn_s, max_turn_s)
        self.confirm_frames = max(1, confirm_frames)
        self.prefer_turn = prefer_turn
        self.min_effective_pwm = min_effective_pwm

        self.phase: str = "CRUISE"
        self.phase_started_at: float = 0.0
        self._escape_dir: Literal["left", "right"] = prefer_turn or "left"
        self._last_escape_dir: Optional[Literal["left", "right"]] = prefer_turn
        self._last_escape_at: float = -1e9
        self._escape_streak: int = 0
        self._escape_reverse_dur: float = self.reverse_s
        self._escape_min_turn_dur: float = self.min_turn_s
        self._blocked_streak: int = 0
        self._clear_streak: int = 0
        self._escape_reason: str = ""

        # Estado do modo Seguir Alvo (com trava de alvo e filtro anti-tremor)
        self._last_target_xc: Optional[float] = None
        self._last_target_label: Optional[str] = None
        self._last_target_seen_at: float = -1e9
        self._last_target_side: float = 0.0
        self._follow_err_ema: float = 0.0
        self._switch_candidate_streak: int = 0

    def reset(self) -> None:
        self.phase = "CRUISE" if self.behavior == "explore" else "FOLLOW_WAIT"
        self.phase_started_at = 0.0
        self._blocked_streak = 0
        self._clear_streak = 0
        self._escape_streak = 0
        self._escape_reason = ""
        self._last_target_xc = None
        self._last_target_label = None
        self._last_target_seen_at = -1e9
        self._last_target_side = 0.0
        self._follow_err_ema = 0.0
        self._switch_candidate_streak = 0

    def set_config(
        self,
        behavior: Optional[BehaviorMode] = None,
        target_preset: Optional[TargetPreset] = None,
        search_when_lost: Optional[bool] = None,
    ) -> None:
        changed_behavior = behavior is not None and behavior != self.behavior
        if behavior in ("explore", "follow"):
            self.behavior = behavior
        if target_preset in TARGET_PRESETS:
            if target_preset != self.target_preset:
                self._last_target_xc = None
                self._last_target_label = None
                self._last_target_seen_at = -1e9
                self._follow_err_ema = 0.0
                self._switch_candidate_streak = 0
            self.target_preset = target_preset
        if search_when_lost is not None:
            self.search_when_lost = bool(search_when_lost)
        if changed_behavior:
            self.reset()

    def select_follow_target(
        self,
        detections: Iterable[Detection],
        frame_width: int,
        frame_height: int,
        min_confidence: float = 0.30,
    ) -> Optional[Detection]:
        """Seleciona UM único alvo estável (com trava espacial para não pular entre vários objetos)."""
        allowed = TARGET_PRESETS.get(self.target_preset, set())
        frame_area = float(max(1, frame_width * frame_height))
        candidates: List[Detection] = []
        for det in detections:
            if det.label == "parede" or det.confidence < min_confidence:
                continue
            if allowed and det.label not in allowed:
                continue
            if (det.area / frame_area) < 0.006:
                continue
            candidates.append(det)

        if not candidates:
            self._switch_candidate_streak = 0
            return None

        # Se já temos um alvo travado recentemente, prioriza fortemente quem está próximo dele
        # (evita ficar pulando entre 2-3 objetos e tremendo no lugar!)
        if self._last_target_xc is not None:
            nearby = [
                d
                for d in candidates
                if abs((d.xc / float(max(1, frame_width))) - self._last_target_xc) <= 0.28
                and (self._last_target_label is None or d.label == self._last_target_label or not allowed)
            ]
            if nearby:
                self._switch_candidate_streak = 0
                return min(
                    nearby,
                    key=lambda d: abs((d.xc / float(max(1, frame_width))) - self._last_target_xc),
                )

            # Candidato longe do alvo anterior: exige 3 frames seguidos antes de trocar de alvo
            self._switch_candidate_streak += 1
            if self._switch_candidate_streak < 3:
                return None

        self._switch_candidate_streak = 0

        def _score(det: Detection) -> float:
            area_norm = det.area / frame_area
            xc_norm = det.xc / float(max(1, frame_width))
            center_bonus = 1.0 - 0.45 * abs(xc_norm - 0.5)
            return (area_norm ** 0.75) * det.confidence * max(0.3, center_bonus)

        return max(candidates, key=_score)

    def _choose_escape_dir(self, profile: FreeSpaceProfile, ts: float) -> Literal["left", "right"]:
        # Se acabou de tentar escapar recentemente (quina/beco), mantém o mesmo lado para girar até sair!
        if (ts - self._last_escape_at) < 4.5 and self._last_escape_dir is not None:
            self._escape_streak = min(4, self._escape_streak + 1)
            return self._last_escape_dir

        self._escape_streak = 0
        diff = profile.left_clearance - profile.right_clearance
        if abs(diff) > 0.07:
            return "left" if diff > 0 else "right"
        if self.prefer_turn is not None:
            return self.prefer_turn
        if self._last_escape_dir is not None:
            return self._last_escape_dir
        return "left" if profile.best_steer <= 0 else "right"

    def _start_escape(
        self,
        profile: FreeSpaceProfile,
        ts: float,
        max_speed: int,
        reason: str,
        stuck: bool = False,
    ) -> DriveCommand:
        self._escape_dir = self._choose_escape_dir(profile, ts)
        self._last_escape_dir = self._escape_dir
        self._last_escape_at = ts
        self._escape_reason = reason
        self._blocked_streak = 0
        self._clear_streak = 0
        self.phase_started_at = ts

        # Ré curta e controlada (não foge para longe no labirinto!)
        self._escape_reverse_dur = max(self.reverse_s, 0.45) if stuck else min(self.reverse_s, 0.34)
        extra_turn = 0.28 * self._escape_streak + (0.30 if stuck else 0.0)
        self._escape_min_turn_dur = min(1.3, self.min_turn_s + extra_turn)

        if self._escape_reverse_dur > 0.0:
            self.phase = "ESCAPE_REVERSE"
            l_pwm, r_pwm, act = mix_differential_pwm(
                -0.62, 0.0, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
            )
            label = "Destravando (Ré)" if stuck else "Recuando"
            return DriveCommand(
                l_pwm, r_pwm, act, -0.62, 0.0, label, reason, self.phase, "explore", stuck_triggered=stuck
            )

        self.phase = "ESCAPE_TURN"
        steer = -0.74 if self._escape_dir == "left" else 0.74
        l_pwm, r_pwm, act = mix_differential_pwm(
            0.0, steer, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
        )
        side_txt = "Esquerda" if self._escape_dir == "left" else "Direita"
        return DriveCommand(
            l_pwm, r_pwm, act, 0.0, steer, f"Girando p/ {side_txt}", reason, self.phase, "explore", stuck_triggered=stuck
        )

    def _step_explore(
        self,
        profile: FreeSpaceProfile,
        max_speed: int,
        ts: float,
        stuck_detected: bool,
    ) -> DriveCommand:
        if stuck_detected and self.phase == "CRUISE":
            return self._start_escape(
                profile, ts, max_speed, "Travamento detectado pela câmera: recuando e mudando rota", stuck=True
            )

        if self.phase == "ESCAPE_REVERSE":
            elapsed = ts - self.phase_started_at
            if elapsed >= self._escape_reverse_dur:
                if self._escape_streak == 0 and abs(profile.left_clearance - profile.right_clearance) > 0.08:
                    self._escape_dir = "left" if profile.left_clearance > profile.right_clearance else "right"
                    self._last_escape_dir = self._escape_dir
                self.phase = "ESCAPE_TURN"
                self.phase_started_at = ts
                self._clear_streak = 0
                steer = -0.74 if self._escape_dir == "left" else 0.74
                l_pwm, r_pwm, act = mix_differential_pwm(
                    0.0, steer, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
                )
                side_txt = "Esquerda" if self._escape_dir == "left" else "Direita"
                return DriveCommand(
                    l_pwm, r_pwm, act, 0.0, steer, f"Saindo p/ {side_txt}", self._escape_reason, self.phase, "explore"
                )
            l_pwm, r_pwm, act = mix_differential_pwm(
                -0.62, 0.0, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
            )
            return DriveCommand(
                l_pwm, r_pwm, act, -0.62, 0.0, "Recuando", self._escape_reason, self.phase, "explore"
            )

        if self.phase == "ESCAPE_TURN":
            elapsed = ts - self.phase_started_at
            if profile.center_clearance >= 0.42 and profile.best_gap_width >= 4:
                self._clear_streak += 1
            else:
                self._clear_streak = 0

            if elapsed >= self._escape_min_turn_dur and (
                self._clear_streak >= self.confirm_frames or elapsed >= self.max_turn_s
            ):
                self.phase = "CRUISE"
                self.phase_started_at = ts
                self._blocked_streak = 0
                self._clear_streak = 0
                steer = profile.best_steer * 0.50
                l_pwm, r_pwm, act = mix_differential_pwm(
                    0.62, steer, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
                )
                return DriveCommand(
                    l_pwm,
                    r_pwm,
                    act,
                    0.62,
                    steer,
                    "Corredor Aberto",
                    "Saída livre encontrada: avançando no percurso",
                    self.phase,
                    "explore",
                )

            steer = -0.74 if self._escape_dir == "left" else 0.74
            l_pwm, r_pwm, act = mix_differential_pwm(
                0.0, steer, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
            )
            side_txt = "Esquerda" if self._escape_dir == "left" else "Direita"
            return DriveCommand(
                l_pwm, r_pwm, act, 0.0, steer, f"Saindo p/ {side_txt}", self._escape_reason, self.phase, "explore"
            )

        # Fase CRUISE: só recua quando o obstáculo está REALMENTE próximo (< 18% livre ou sem passagem)!
        # Antes disso, reduz a velocidade e contorna em arco suave pelo maior corredor livre (ideal p/ labirinto).
        blocked_front = (
            profile.center_clearance < 0.18
            or profile.best_gap_width < 2
            or profile.flat_wall_center
        )
        if blocked_front:
            self._blocked_streak += 1
            if self._blocked_streak >= self.confirm_frames:
                reason = (
                    "Parede colada à frente: recuando curto e girando"
                    if profile.flat_wall_center
                    else f"Obstáculo bem próximo (livre={profile.center_clearance:.0%}): manobra de escape"
                )
                return self._start_escape(profile, ts, max_speed, reason, stuck=False)
            l_pwm, r_pwm, act = mix_differential_pwm(
                0.30, profile.best_steer * 0.75, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
            )
            return DriveCommand(
                l_pwm,
                r_pwm,
                act,
                0.30,
                profile.best_steer * 0.75,
                "Reduzindo",
                f"Confirmando obstáculo próximo ({self._blocked_streak}/{self.confirm_frames})…",
                self.phase,
                "explore",
            )

        self._blocked_streak = 0
        steer = profile.best_steer

        # Velocidade controlada para labirintos/obstáculos: desacelera ao se aproximar e faz arco preciso
        if profile.center_clearance < 0.38:
            # Obstáculo a ~30-50cm, mas existe passagem lateral: reduz bem e contorna sem derrubar!
            throttle = 0.42
            steer_cmd = max(-0.95, min(0.95, steer * 1.25))
            side_txt = "esquerda" if steer_cmd < -0.12 else ("direita" if steer_cmd > 0.12 else "frente")
            label = f"Contornando ({side_txt})"
            reason = f"Contornando obstáculo pela {side_txt} (centro={profile.center_clearance:.0%})"
        elif profile.center_clearance < 0.62:
            # Obstáculo/parede a ~60-120cm: começa a alinhar suavemente para a abertura mais limpa
            throttle = 0.64 - 0.15 * abs(steer)
            steer_cmd = max(-0.75, min(0.75, steer * 0.90))
            side_txt = "esquerda" if steer_cmd < -0.14 else ("direita" if steer_cmd > 0.14 else "frente")
            label = "Alinhando" if side_txt != "frente" else "Navegando"
            reason = f"Alinhando para passagem à {side_txt} (centro={profile.center_clearance:.0%})"
        else:
            # Pista aberta (> 1,2m livres): segue reto firme e estável, sem medo de paredes distantes!
            throttle = max(0.68, min(0.92, 0.85 - 0.18 * abs(steer)))
            steer_cmd = 0.0 if abs(steer) < 0.18 else max(-0.45, min(0.45, steer * 0.55))
            if abs(steer_cmd) < 0.12:
                label = "Navegando"
                reason = f"Caminho livre ({profile.center_clearance:.0%}): seguindo em frente"
            else:
                side_txt = "esquerda" if steer_cmd < 0 else "direita"
                label = f"Guiando {side_txt}"
                reason = f"Ajuste suave à {side_txt} (E={profile.left_clearance:.0%}, D={profile.right_clearance:.0%})"

        l_pwm, r_pwm, act = mix_differential_pwm(
            throttle, steer_cmd, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
        )
        return DriveCommand(l_pwm, r_pwm, act, throttle, steer_cmd, label, reason, self.phase, "explore")

    def _step_follow(
        self,
        profile: FreeSpaceProfile,
        target: Optional[Detection],
        frame_width: int,
        frame_height: int,
        max_speed: int,
        ts: float,
    ) -> DriveCommand:
        target_name = TARGET_LABELS_PT.get(self.target_preset, self.target_preset)

        if target is not None:
            xc_norm = target.xc / float(max(1, frame_width))
            self._last_target_xc = xc_norm
            self._last_target_label = target.label
            self._last_target_seen_at = ts

            raw_err_x = (xc_norm - 0.5) * 2.0  # -1 (esquerda) .. +1 (direita)
            # Filtro EMA no erro horizontal -> elimina 100% do tremor esquerda/direita!
            self._follow_err_ema = 0.45 * raw_err_x + 0.55 * self._follow_err_ema
            err_x = self._follow_err_ema
            self._last_target_side = err_x

            # Distância real para câmera baixa no chão:
            # usa base do objeto no piso (y2/H) e largura relativa (w/W), NÃO altura (pernas cortadas no topo!)
            bottom_norm = target.y2 / float(max(1, frame_height))
            width_ratio = target.width / float(max(1, frame_width))
            area_ratio = target.area / float(max(1, frame_width * frame_height))

            # Só recua se o alvo estiver literalmente encostado no para-choque
            if bottom_norm >= 0.96 and width_ratio >= 0.62:
                self.phase = "FOLLOW_TOO_CLOSE"
                l_pwm, r_pwm, act = mix_differential_pwm(
                    -0.42, 0.0, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
                )
                return DriveCommand(
                    l_pwm,
                    r_pwm,
                    act,
                    -0.42,
                    0.0,
                    "Alvo Colado",
                    f"{target.label} colado na lente: recuando levemente",
                    self.phase,
                    "follow",
                    target=target,
                )

            # Distância segura alcançada (pés/base muito perto da borda inferior ou objeto largo na tela)
            is_close = bottom_norm >= 0.90 or width_ratio >= 0.52 or area_ratio >= 0.42
            if is_close:
                self.phase = "FOLLOW_HOLD"
                # Deadband largo (0.26) quando parado: não fica tremendo no lugar!
                if abs(err_x) > 0.26:
                    turn = max(-0.62, min(0.62, err_x * 0.78))
                    l_pwm, r_pwm, act = mix_differential_pwm(
                        0.0, turn, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
                    )
                    side_txt = "esquerda" if turn < 0 else "direita"
                    return DriveCommand(
                        l_pwm,
                        r_pwm,
                        act,
                        0.0,
                        turn,
                        "Alinhando Alvo",
                        f"Alvo '{target.label}' próximo: alinhando à {side_txt}",
                        self.phase,
                        "follow",
                        target=target,
                    )
                return DriveCommand(
                    0,
                    0,
                    "stop",
                    0.0,
                    0.0,
                    "Alvo Alcançado",
                    f"Alvo '{target.label}' em distância segura: parado",
                    self.phase,
                    "follow",
                    target=target,
                )

            # Segurança contra obstáculo REAL colado no para-choque (não parede ao fundo!)
            if profile.center_clearance < 0.14 and not profile.flat_wall_center:
                self.phase = "FOLLOW_AVOID"
                avoid_steer = profile.best_steer if abs(profile.best_steer) > 0.2 else (-0.70 if err_x <= 0 else 0.70)
                l_pwm, r_pwm, act = mix_differential_pwm(
                    0.0, avoid_steer, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
                )
                return DriveCommand(
                    l_pwm,
                    r_pwm,
                    act,
                    0.0,
                    avoid_steer,
                    "Desviando Obstáculo",
                    f"Obstáculo colado à frente até '{target.label}': contornando",
                    self.phase,
                    "follow",
                    target=target,
                )

            # Seguimento proporcional suave em curva (avança confiante até o alvo!)
            self.phase = "FOLLOW_TRACK"
            steer = 0.0 if abs(err_x) < 0.14 else max(-0.78, min(0.78, err_x * 1.05))
            # Quanto mais perto (bottom_norm perto de 0.90), mais suave a velocidade
            dist_factor = max(0.0, min(1.0, (0.90 - bottom_norm) / 0.45))
            throttle = max(0.48, min(0.85, 0.50 + 0.35 * dist_factor - 0.16 * abs(steer)))
            l_pwm, r_pwm, act = mix_differential_pwm(
                throttle, steer, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
            )
            dir_txt = "centro" if abs(steer) < 0.14 else ("esquerda" if steer < 0 else "direita")
            return DriveCommand(
                l_pwm,
                r_pwm,
                act,
                throttle,
                steer,
                f"Seguindo {target.label}",
                f"Seguindo '{target.label}' ({dir_txt}, base={bottom_norm:.0%})",
                self.phase,
                "follow",
                target=target,
            )

        # Alvo não detectado neste frame: fica quieto durante breve oscilação (sem tremer!)
        lost_for = ts - self._last_target_seen_at
        if self._last_target_seen_at > 0 and lost_for < 0.70:
            self.phase = "FOLLOW_COAST"
            return DriveCommand(
                0,
                0,
                "stop",
                0.0,
                0.0,
                "Estabilizando",
                f"Alvo ({target_name}) oscilou: aguardando confirmação…",
                self.phase,
                "follow",
            )

        if self.search_when_lost and self._last_target_seen_at > 0 and lost_for < 3.5:
            self.phase = "FOLLOW_SEARCH"
            search_steer = -0.60 if self._last_target_side < 0 else 0.60
            l_pwm, r_pwm, act = mix_differential_pwm(
                0.0, search_steer, max_speed=max_speed, min_effective_pwm=self.min_effective_pwm
            )
            return DriveCommand(
                l_pwm,
                r_pwm,
                act,
                0.0,
                search_steer,
                "Procurando Alvo",
                f"Procurando {target_name} no ambiente…",
                self.phase,
                "follow",
            )

        # Limpa trava se o alvo sumiu por mais de 2.5s
        if lost_for >= 2.5:
            self._last_target_xc = None
            self._last_target_label = None
            self._follow_err_ema = 0.0

        self.phase = "FOLLOW_WAIT"
        return DriveCommand(
            0,
            0,
            "stop",
            0.0,
            0.0,
            "Aguardando Alvo",
            f"Parado aguardando {target_name} entrar na câmera",
            self.phase,
            "follow",
        )

    def step(
        self,
        profile: FreeSpaceProfile,
        detections: Iterable[Detection],
        frame_width: int,
        frame_height: int,
        max_speed: int = 180,
        stuck_detected: bool = False,
        target_override: Optional[Detection] = None,
        now: Optional[float] = None,
    ) -> DriveCommand:
        ts = time.monotonic() if now is None else now
        if self.behavior == "follow":
            target = (
                target_override
                if target_override is not None
                else self.select_follow_target(detections, frame_width, frame_height)
            )
            return self._step_follow(profile, target, frame_width, frame_height, max_speed, ts)
        return self._step_explore(profile, max_speed, ts, stuck_detected)
