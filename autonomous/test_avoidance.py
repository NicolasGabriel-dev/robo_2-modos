import time
import unittest

from avoidance import (
    AvoidanceController,
    Detection,
    FreeSpaceProfile,
    SmartNavigationController,
    VisualLidar,
    VisualOdometryStuckDetector,
    analyze_detections,
    detect_wall_obstacles,
    mix_differential_pwm,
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


class SmartNavigationTests(unittest.TestCase):
    W = 320
    H = 240

    def _make_floor_frame(self):
        import numpy as np

        # Piso claro realista com rejuntes finos (linhas de 1 px)
        frame = np.full((self.H, self.W, 3), (185, 190, 195), dtype=np.uint8)
        for y in range(60, self.H, 40):
            frame[y, :] = (165, 170, 175)
        for x in range(0, self.W, 48):
            frame[:, x] = (165, 170, 175)
        return frame

    def test_mix_differential_pwm_arcs_pivots_and_stop(self):
        l0, r0, a0 = mix_differential_pwm(0.0, 0.0, max_speed=180)
        self.assertEqual((l0, r0, a0), (0, 0, "stop"))

        # Curva suave frente + direita -> motor esquerdo mais rápido que o direito, ambos positivos
        lr_l, lr_r, _ = mix_differential_pwm(0.85, 0.45, max_speed=180)
        self.assertGreater(lr_l, lr_r)
        self.assertGreater(lr_r, 0)

        # Curva suave frente + esquerda -> motor direito mais rápido que o esquerdo
        ll_l, ll_r, _ = mix_differential_pwm(0.85, -0.45, max_speed=180)
        self.assertGreater(ll_r, ll_l)
        self.assertGreater(ll_l, 0)

        # Giro no eixo para direita -> lados opostos
        pl, pr, pa = mix_differential_pwm(0.0, 0.9, max_speed=180)
        self.assertGreater(pl, 0)
        self.assertLess(pr, 0)
        self.assertEqual(pa, "right")

    def test_visual_lidar_steers_around_box_and_detects_corner_with_edge(self):
        lidar = VisualLidar(num_cols=20)
        # 1) Caixa escura ocupando o lado direito (até perto do robô) -> deve apontar para esquerda
        box_frame = self._make_floor_frame()
        box_frame[55:225, 175:315] = (45, 70, 110)  # caixa de papelão à direita
        prof_box = lidar.analyze(box_frame)
        self.assertLess(prof_box.best_steer, -0.15)
        self.assertGreater(prof_box.left_clearance, prof_box.right_clearance + 0.2)

        # 2) Quina frontal próxima (duas paredes chegando até 88% do frame + linha vertical da quina)
        lidar.reset()
        corner = self._make_floor_frame()
        corner[0:215, 0:160] = (95, 105, 120)    # parede esquerda próxima
        corner[0:215, 160:320] = (60, 68, 82)    # parede direita com sombra forte na quina
        corner[0:215, 158:162] = (20, 20, 20)    # aresta vertical da quina no meio
        prof_corner = lidar.analyze(corner)
        self.assertLess(prof_corner.center_clearance, 0.25)

        # 3) Parede branca lisa DISTANTE (rodapé lá no meio y=48%, piso livre abaixo) NÃO entra em pânico!
        lidar.reset()
        distant_wall = self._make_floor_frame()
        distant_wall[0:115, :] = (232, 234, 236)   # parede branca lisa a ~2.5m
        distant_wall[112:118, :] = (145, 148, 150) # linha do rodapé
        prof_far = lidar.analyze(distant_wall)
        self.assertFalse(prof_far.flat_wall_center)
        self.assertGreater(prof_far.center_clearance, 0.55)

    def test_visual_lidar_fuses_yolo_and_ignores_follow_target(self):
        lidar = VisualLidar(num_cols=20)
        open_floor = self._make_floor_frame()
        person = Detection("person", 0.92, 115, 50, 205, 225)

        # Sem ignore_box (modo explorar): pessoa bloqueia o centro no LiDAR
        prof_block = lidar.analyze(open_floor, detections=[person])
        self.assertLess(prof_block.center_clearance, 0.20)

        # Com ignore_box=person (modo seguir): pessoa não é tratada como parede no caminho dela mesma
        lidar.reset()
        prof_follow = lidar.analyze(open_floor, detections=[person], ignore_box=person)
        self.assertGreater(prof_follow.center_clearance, 0.70)

    def test_corner_escape_locks_direction_without_ping_pong(self):
        ctrl = SmartNavigationController(
            behavior="explore",
            reverse_s=0.4,
            min_turn_s=0.5,
            max_turn_s=2.0,
            confirm_frames=1,
        )
        blocked_left_better = FreeSpaceProfile(
            20, [0.15] * 20, [0.85] * 20, 0.12, 0.35, 0.15, -0.8, 0, False
        )
        blocked_right_better = FreeSpaceProfile(
            20, [0.15] * 20, [0.85] * 20, 0.12, 0.15, 0.35, 0.8, 0, False
        )
        open_prof = FreeSpaceProfile(
            20, [0.85] * 20, [0.35] * 20, 0.85, 0.85, 0.85, 0.0, 20, False
        )

        # 1º bloqueio -> recua e gira para esquerda
        cmd1 = ctrl.step(blocked_left_better, [], self.W, self.H, now=10.0)
        self.assertEqual(cmd1.phase, "ESCAPE_REVERSE")
        cmd2 = ctrl.step(blocked_left_better, [], self.W, self.H, now=10.45)
        self.assertEqual(cmd2.phase, "ESCAPE_TURN")
        self.assertLess(cmd2.steer, 0)  # esquerda

        # Sai brevemente para CRUISE e encontra nova parede na quina < 4.5s depois
        ctrl.step(open_prof, [], self.W, self.H, now=11.05)
        # Mesmo que a direita pareça ligeiramente mais clara na quina, mantém esquerda para evitar ping-pong!
        ctrl.step(blocked_right_better, [], self.W, self.H, now=11.5)
        cmd_turn2 = ctrl.step(blocked_right_better, [], self.W, self.H, now=11.95)
        self.assertEqual(cmd_turn2.phase, "ESCAPE_TURN")
        self.assertLess(cmd_turn2.steer, 0)

    def test_stuck_detector_triggers_on_static_scene_and_resets_on_motion(self):
        import numpy as np

        det = VisualOdometryStuckDetector(stuck_duration_s=1.0, motion_thresh=2.0, cooldown_s=2.0)
        f1 = np.full((self.H, self.W, 3), 100, dtype=np.uint8)
        f2 = np.full((self.H, self.W, 3), 101, dtype=np.uint8)
        f_moved = np.full((self.H, self.W, 3), 140, dtype=np.uint8)

        self.assertFalse(det.update(f1, True, now=1.0)[0])
        self.assertFalse(det.update(f2, True, now=1.5)[0])
        # Após 1.0s sem movimento visual enquanto acelera -> dispara travamento!
        triggered, _ = det.update(f1, True, now=2.6)
        self.assertTrue(triggered)
        # Quando a cena volta a se mover, não dispara
        self.assertFalse(det.update(f_moved, True, now=5.5)[0])

    def test_follow_mode_waits_safely_then_tracks_and_stops_close(self):
        ctrl = SmartNavigationController(behavior="follow", target_preset="person", search_when_lost=False)
        open_prof = FreeSpaceProfile(
            20, [0.85] * 20, [0.35] * 20, 0.85, 0.85, 0.85, 0.0, 20, False
        )

        # 1) Sem pessoa na câmera -> fica PARADO (nunca sai andando sozinho)
        cmd_wait = ctrl.step(open_prof, [], self.W, self.H, max_speed=180, now=1.0)
        self.assertEqual((cmd_wait.left_pwm, cmd_wait.right_pwm), (0, 0))
        self.assertEqual(cmd_wait.phase, "FOLLOW_WAIT")

        # 2) Pessoa alta (1,82m -> pernas cortadas no topo y1=0..y2=175, base em 73%) à direita -> AVANÇA em curva!
        person_right = Detection("person", 0.90, 195, 0, 275, 175)
        cmd_track = ctrl.step(open_prof, [person_right], self.W, self.H, max_speed=160, now=1.2)
        self.assertEqual(cmd_track.phase, "FOLLOW_TRACK")
        self.assertGreater(cmd_track.left_pwm, cmd_track.right_pwm)
        self.assertGreater(cmd_track.right_pwm, 0)

        # 2b) Segunda pessoa aparece subitamente na esquerda -> trava de alvo NÃO pula no 1º frame!
        person_left_distractor = Detection("person", 0.95, 15, 10, 95, 180)
        cmd_locked = ctrl.step(open_prof, [person_right, person_left_distractor], self.W, self.H, max_speed=160, now=1.3)
        self.assertEqual(cmd_locked.target, person_right)

        # 3) Pessoa chegou perto (tênis/base >= 90% da altura) e centralizada -> PARA automaticamente
        person_close = Detection("person", 0.92, 110, 10, 210, 220)
        cmd_hold = ctrl.step(open_prof, [person_close], self.W, self.H, max_speed=160, now=1.5)
        self.assertEqual(cmd_hold.phase, "FOLLOW_HOLD")
        self.assertEqual((cmd_hold.left_pwm, cmd_hold.right_pwm), (0, 0))

        # 4) Pessoa literalmente colada no para-choque (base >= 96% e largura >= 62%) -> ré leve
        person_too_close = Detection("person", 0.95, 50, 0, 270, 234)
        cmd_rev = ctrl.step(open_prof, [person_too_close], self.W, self.H, max_speed=160, now=1.8)
        self.assertEqual(cmd_rev.phase, "FOLLOW_TOO_CLOSE")
        self.assertLess(cmd_rev.left_pwm, 0)
        self.assertLess(cmd_rev.right_pwm, 0)

        # 5) Troca de alvo para carro/veículo ignora pessoa e trava no carro
        ctrl.set_config(target_preset="vehicle")
        car = Detection("car", 0.88, 30, 80, 110, 165)
        cmd_car = ctrl.step(open_prof, [person_close, car], self.W, self.H, max_speed=160, now=2.0)
        self.assertIsNotNone(cmd_car.target)
        self.assertEqual(cmd_car.target.label, "car")
        self.assertGreater(cmd_car.right_pwm, cmd_car.left_pwm)


if __name__ == "__main__":
    unittest.main()
