import time
import unittest

from avoidance import (
    AvoidanceController,
    Detection,
    analyze_detections,
    detect_wall_obstacles,
)


class AvoidanceLogicTests(unittest.TestCase):
    W = 320
    H = 240

    def test_clear_path_goes_forward(self):
        decision = analyze_detections([], self.W, self.H)
        self.assertEqual(decision.action, "forward")
        self.assertEqual(decision.obstacle_zone, "clear")

    def test_distant_small_object_is_ignored(self):
        # 10x10 px no topo da imagem (< 1% da área) não bloqueia o trajeto
        far_obj = Detection("person", 0.9, 150, 10, 160, 20)
        decision = analyze_detections([far_obj], self.W, self.H)
        self.assertEqual(decision.action, "forward")
        self.assertEqual(decision.obstacle_zone, "clear")

    def test_right_obstacle_turns_left(self):
        right_box = Detection("chair", 0.85, 225, 80, 310, 220)
        decision = analyze_detections([right_box], self.W, self.H)
        self.assertEqual(decision.obstacle_zone, "right")
        self.assertEqual(decision.action, "left")

    def test_left_obstacle_turns_right(self):
        left_box = Detection("chair", 0.85, 10, 80, 95, 220)
        decision = analyze_detections([left_box], self.W, self.H)
        self.assertEqual(decision.obstacle_zone, "left")
        self.assertEqual(decision.action, "right")

    def test_center_obstacle_picks_freer_side_from_image_objects(self):
        # Obstáculo no centro + outro objeto ocupando o lado direito -> deve virar à esquerda
        center_obj = Detection("bottle", 0.8, 120, 90, 200, 210)
        right_clutter = Detection("couch", 0.8, 220, 60, 315, 220)
        decision = analyze_detections([center_obj, right_clutter], self.W, self.H)
        self.assertEqual(decision.obstacle_zone, "center")
        self.assertEqual(decision.action, "left")

        # Obstáculo no centro + objeto ocupando o lado esquerdo -> deve virar à direita
        left_clutter = Detection("couch", 0.8, 5, 60, 100, 220)
        decision2 = analyze_detections([center_obj, left_clutter], self.W, self.H)
        self.assertEqual(decision2.obstacle_zone, "center")
        self.assertEqual(decision2.action, "right")

    def test_maneuver_reverses_on_center_then_turns_and_follows_path(self):
        ctrl = AvoidanceController(
            reverse_s=0.4,
            min_turn_s=0.5,
            max_turn_s=2.0,
            clear_forward_s=0.5,
            obstacle_confirm_frames=2,
            clear_confirm_frames=2,
        )
        center_obs = analyze_detections(
            [
                Detection("chair", 0.9, 110, 90, 210, 220),
                Detection("couch", 0.8, 220, 80, 310, 220),
            ],
            self.W,
            self.H,
        )
        clear = analyze_detections([], self.W, self.H)

        t = 100.0
        # 1 frame isolado de obstáculo (blur/ruído) NÃO interrompe a reta aberta
        action, _, _ = ctrl.step(center_obs, now=t)
        self.assertEqual(action, "forward")
        self.assertEqual(ctrl.phase, "CRUISE")

        # 2º frame consecutivo confirma obstáculo no centro -> recua (ré)
        action, _, _ = ctrl.step(center_obs, now=t + 0.08)
        self.assertEqual(action, "reverse")
        self.assertEqual(ctrl.phase, "AVOID_REVERSE")

        # Continua dando ré durante reverse_s
        action, _, _ = ctrl.step(center_obs, now=t + 0.28)
        self.assertEqual(action, "reverse")

        # Após reverse_s, inicia o giro de desvio (esquerda, lado mais livre)
        t_turn = t + 0.55
        action, _, _ = ctrl.step(center_obs, now=t_turn)
        self.assertEqual(action, "left")
        self.assertEqual(ctrl.phase, "AVOID_TURN")

        # Enquanto centro ainda bloqueado após min_turn_s, continua girando (até max_turn_s)
        action, _, _ = ctrl.step(center_obs, now=t_turn + 0.6)
        self.assertEqual(action, "left")
        self.assertEqual(ctrl.phase, "AVOID_TURN")

        # 1º frame livre confirma início de abertura, mas aguarda 2º frame para alinhar na reta
        action, _, _ = ctrl.step(clear, now=t_turn + 0.7)
        self.assertEqual(action, "left")
        self.assertEqual(ctrl.phase, "AVOID_TURN")

        # 2º frame consecutivo livre -> sai da curva e avança reto pelo percurso
        action, _, _ = ctrl.step(clear, now=t_turn + 0.8)
        self.assertEqual(action, "forward")
        self.assertEqual(ctrl.phase, "AVOID_ADVANCE")

        # Após clear_forward_s, volta para CRUISE avançando
        action, _, _ = ctrl.step(clear, now=t_turn + 1.4)
        self.assertEqual(action, "forward")
        self.assertEqual(ctrl.phase, "CRUISE")

    def test_single_blur_frame_does_not_interrupt_open_straightaway(self):
        ctrl = AvoidanceController(obstacle_confirm_frames=2)
        clear = analyze_detections([], self.W, self.H)
        wall = analyze_detections([Detection("parede", 0.9, 112, 43, 208, 163)], self.W, self.H)

        self.assertEqual(ctrl.step(clear, now=1.0)[0], "forward")
        # 1 frame de ruído
        self.assertEqual(ctrl.step(wall, now=1.08)[0], "forward")
        # Volta a ver corredor livre -> zera contador e segue em frente
        self.assertEqual(ctrl.step(clear, now=1.16)[0], "forward")
        self.assertEqual(ctrl.phase, "CRUISE")

    def test_lateral_obstacle_steers_briefly_without_reverse(self):
        ctrl = AvoidanceController(
            reverse_s=0.4,
            lateral_turn_s=0.25,
            min_turn_s=0.55,
            obstacle_confirm_frames=1,
        )
        right_obs = analyze_detections(
            [Detection("chair", 0.9, 220, 90, 310, 220)], self.W, self.H
        )
        clear = analyze_detections([], self.W, self.H)
        action, _, _ = ctrl.step(right_obs, now=10.0)
        self.assertEqual(action, "left")
        self.assertEqual(ctrl.phase, "AVOID_TURN")
        # Após lateral_turn_s (0.25s) e caminho livre, já volta a avançar sem girar demais
        action, _, _ = ctrl.step(clear, now=10.30)
        self.assertEqual(action, "forward")

    def test_square_circuit_keeps_consistent_turn_direction_on_tie(self):
        ctrl = AvoidanceController(
            reverse_s=0.0, obstacle_confirm_frames=1, prefer_turn="right"
        )
        # Parede exatamente centralizada (empate esquerda/direita) -> usa prefer_turn="right"
        symmetric_wall = analyze_detections(
            [Detection("parede", 0.9, 112, 43, 208, 163)], self.W, self.H
        )
        action, _, _ = ctrl.step(symmetric_wall, now=1.0)
        self.assertEqual(action, "right")

    def test_wall_detector_ignores_corridor_side_walls_and_detects_front_wall(self):
        import numpy as np

        rng = np.random.default_rng(42)
        textured = rng.integers(0, 256, size=(self.H, self.W, 3), dtype=np.uint8)

        # Parede lisa APENAS na lateral direita (corredor aberto no centro) -> deve seguir em frente!
        corridor = textured.copy()
        corridor[:, int(self.W * 0.65) :] = 210
        self.assertEqual(detect_wall_obstacles(corridor), [])

        # Parede lisa no centro e na direita (esquerda aberta) + rodapé escuro embaixo -> ainda detecta parede!
        front_and_right_wall = textured.copy()
        front_and_right_wall[:, int(self.W * 0.35) :] = 210
        front_and_right_wall[int(self.H * 0.72) : int(self.H * 0.78), :] = 40  # rodapé escuro
        wall_dets = detect_wall_obstacles(front_and_right_wall)
        self.assertGreaterEqual(len(wall_dets), 1)
        self.assertEqual(wall_dets[0].label, "parede")
        decision = analyze_detections(wall_dets, self.W, self.H)
        self.assertEqual(decision.obstacle_zone, "center")
        self.assertEqual(decision.action, "left")


if __name__ == "__main__":
    unittest.main()
