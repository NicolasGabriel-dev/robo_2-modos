import time
import unittest

from avoidance import AvoidanceController, Detection, analyze_detections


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

    def test_maneuver_turns_then_continues_forward(self):
        ctrl = AvoidanceController(min_turn_s=0.4, max_turn_s=1.0, clear_forward_s=0.5)
        right_obs = analyze_detections(
            [Detection("chair", 0.9, 220, 90, 310, 220)], self.W, self.H
        )
        clear = analyze_detections([], self.W, self.H)

        t = 100.0
        action, _, _ = ctrl.step(right_obs, now=t)
        self.assertEqual(action, "left")

        # Durante o giro mínimo, continua virando para a esquerda mesmo já livre
        action, _, _ = ctrl.step(clear, now=t + 0.2)
        self.assertEqual(action, "left")

        # Após min_turn_s e caminho livre, retoma trajeto em frente
        action, _, _ = ctrl.step(clear, now=t + 0.45)
        self.assertEqual(action, "forward")

        # Após clear_forward_s, volta para CRUISE avançando
        action, _, _ = ctrl.step(clear, now=t + 1.0)
        self.assertEqual(action, "forward")
        self.assertEqual(ctrl.phase, "CRUISE")


if __name__ == "__main__":
    unittest.main()
