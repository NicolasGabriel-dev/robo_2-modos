"""Servidor local de visão computacional (YOLO + LiDAR Visual) para o modo autônomo do robô."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen

try:
    import cv2
    import numpy as np
    from ultralytics import YOLO
except ImportError as exc:
    print(
        "Dependências ausentes para o modo autônomo YOLO.\n"
        "Instale com: python -m pip install -r autonomous/requirements.txt\n"
        f"Detalhe: {exc}",
        file=sys.stderr,
    )
    sys.exit(1)

from avoidance import (
    BehaviorMode,
    Detection,
    DriveCommand,
    FrameDecision,
    FreeSpaceProfile,
    SmartNavigationController,
    TARGET_PRESETS,
    TargetPreset,
    VisualLidar,
    VisualOdometryStuckDetector,
    analyze_detections,
)


STANDALONE_HTML = """<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Modo Autônomo YOLO · Robô ESP32</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, sans-serif; background: #10141b; color: #eef2f8; }
    * { box-sizing: border-box; }
    body { margin: 0; background: #10141b; }
    header { position: sticky; top: 0; padding: 14px 16px; background: #10141bf2; border-bottom: 1px solid #29313d; z-index: 2; }
    .emergency { display: block; width: 100%; max-width: 900px; margin: auto; min-height: 52px; border: 0; border-radius: 12px; background: #df3548; color: #fff; font-size: 1rem; font-weight: 800; cursor: pointer; }
    main { width: min(100% - 28px, 900px); margin: 20px auto 40px; }
    .panel { padding: 17px; border: 1px solid #29313d; border-radius: 15px; background: #171d26; margin-bottom: 16px; }
    .row { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
    .camera-box { margin-top: 12px; aspect-ratio: 4/3; border-radius: 12px; overflow: hidden; border: 1px solid #29313d; background: #0c1016; display: grid; place-items: center; }
    .camera-box img { width: 100%; height: 100%; object-fit: contain; }
    .btn { min-height: 44px; padding: 0 16px; border-radius: 10px; border: 1px solid #364253; background: #222b37; color: #eef2f8; font-weight: 700; cursor: pointer; }
    .btn.primary { border-color: #3576d1; background: #1f4c8d; }
    .meta { margin-top: 12px; display: grid; gap: 6px; color: #bac5d3; font-size: .9rem; }
    .controls { margin-top: 12px; display: grid; gap: 8px; }
    .controls label { display: grid; gap: 4px; font-size: .82rem; color: #9da9b9; }
    .controls select { padding: 9px 11px; border-radius: 8px; border: 1px solid #364253; background: #10141b; color: #eef2f8; font-weight: 600; }
    .check { display: flex !important; flex-direction: row; align-items: center; gap: 8px; color: #bac5d3 !important; cursor: pointer; }
    [hidden] { display: none !important; }
  </style>
</head>
<body>
  <header><button class="emergency" id="stop-all">PARAR TODOS OS MOTORES</button></header>
  <main>
    <section class="panel">
      <div class="row">
        <h2 style="margin:0">Modo Autônomo · YOLO + LiDAR Visual</h2>
        <span id="badge">Parado</span>
      </div>
      <div class="camera-box"><img id="frame" src="/stream" alt="Captura da câmera"></div>
      <div class="meta">
        <div id="decision">Decisão: aguardando…</div>
        <div id="objects">Objetos: nenhum</div>
        <div id="motors">Motores: Esq 0 · Dir 0</div>
      </div>
      <div class="controls">
        <label>
          Comportamento
          <select id="behavior">
            <option value="explore">Explorar (LiDAR Visual + Desvio Inteligente)</option>
            <option value="follow">Seguir Alvo (Follow Me)</option>
          </select>
        </label>
        <label id="target-wrap" hidden>
          Alvo para seguir
          <select id="target">
            <option value="person">Pessoa</option>
            <option value="vehicle">Carro / Veículo</option>
            <option value="bottle">Garrafa / Copo</option>
            <option value="ball">Bola</option>
            <option value="any">Qualquer objeto</option>
          </select>
        </label>
        <label id="search-wrap" class="check" hidden>
          <input type="checkbox" id="search-lost">
          Girar devagar para procurar alvo se sair da câmera
        </label>
      </div>
      <div class="row" style="margin-top:14px">
        <button class="btn primary" id="start-btn">Ativar Autônomo</button>
        <button class="btn" id="stop-btn">Pausar Autônomo</button>
      </div>
    </section>
  </main>
  <script>
    const badge = document.getElementById('badge');
    const decision = document.getElementById('decision');
    const objects = document.getElementById('objects');
    const motors = document.getElementById('motors');
    const behaviorSel = document.getElementById('behavior');
    const targetSel = document.getElementById('target');
    const targetWrap = document.getElementById('target-wrap');
    const searchWrap = document.getElementById('search-wrap');
    const searchChk = document.getElementById('search-lost');

    function syncVisibility() {
      const f = behaviorSel.value === 'follow';
      targetWrap.hidden = !f;
      searchWrap.hidden = !f;
    }
    function cfgQuery() {
      return new URLSearchParams({
        behavior: behaviorSel.value,
        target: targetSel.value,
        search_lost: searchChk.checked ? '1' : '0'
      }).toString();
    }
    function pushConfig() {
      syncVisibility();
      fetch('/config?' + cfgQuery(), { method: 'POST' }).catch(() => {});
    }
    behaviorSel.onchange = pushConfig;
    targetSel.onchange = pushConfig;
    searchChk.onchange = pushConfig;
    syncVisibility();

    async function poll() {
      try {
        const res = await fetch('/status', { cache: 'no-store' });
        const d = await res.json();
        badge.textContent = d.running ? d.state_label : 'Parado';
        decision.textContent = 'Decisão: ' + (d.reason || d.action || '—');
        objects.textContent = 'Objetos: ' + (d.detections.length ? d.detections.map(o => o.label + ' (' + o.zone + ')').join(', ') : 'nenhum');
        motors.textContent = 'Motores: Esq ' + (d.motor_left || 0) + ' · Dir ' + (d.motor_right || 0) + ' · ' + (d.fps || 0) + ' FPS';
      } catch (_) {}
    }
    setInterval(poll, 400);
    poll();
    document.getElementById('start-btn').onclick = () => fetch('/start?' + cfgQuery(), { method: 'POST' });
    document.getElementById('stop-btn').onclick = () => fetch('/stop', { method: 'POST' });
    document.getElementById('stop-all').onclick = () => fetch('/stop', { method: 'POST' });
  </script>
</body>
</html>
"""


class AutonomousEngine:
    """Gerencia captura da ESP32-CAM, inferência YOLO + LiDAR Visual e comandos diferenciais ao ESP32."""

    def __init__(
        self,
        robot_url: str,
        cam_url: str,
        model_path: str,
        port: int,
        speed: int,
        conf: float,
        imgsz: int = 320,
        wall_detect: bool = True,
        wall_edge_thresh: float = 0.008,
        wall_std_thresh: float = 16.0,
        reverse_s: float = 0.42,
        min_turn_s: float = 0.50,
        max_turn_s: float = 2.4,
        confirm_frames: int = 2,
        prefer_turn: Optional[str] = None,
        behavior: BehaviorMode = "explore",
        target_preset: TargetPreset = "person",
        search_when_lost: bool = False,
        stuck_detect: bool = True,
    ) -> None:
        self.robot_url = robot_url.rstrip("/")
        self.cam_url = cam_url.rstrip("/")
        self.port = port
        self.speed = max(0, min(255, speed))
        self.conf = conf
        self.imgsz = imgsz
        self.wall_detect = wall_detect
        self.stuck_detect = stuck_detect

        print(
            f"[YOLO] Carregando modelo '{model_path}' "
            f"(imgsz={imgsz}, behavior={behavior}, target={target_preset}, wall_detect={wall_detect})..."
        )
        self.model = YOLO(model_path)
        print("[YOLO] Modelo carregado.")

        pref = prefer_turn if prefer_turn in ("left", "right") else None
        self.lidar = VisualLidar(
            num_cols=20,
            wall_edge_thresh=wall_edge_thresh,
            wall_std_thresh=wall_std_thresh,
            wall_detect=wall_detect,
        )
        self.stuck_detector = VisualOdometryStuckDetector()
        self.controller = SmartNavigationController(
            behavior=behavior,
            target_preset=target_preset,
            search_when_lost=search_when_lost,
            reverse_s=reverse_s,
            min_turn_s=min_turn_s,
            max_turn_s=max_turn_s,
            confirm_frames=confirm_frames,
            prefer_turn=pref,
        )

        self.lock = threading.Lock()
        self.frame_cond = threading.Condition()
        self.frame_seq = 0
        self.stop_event = threading.Event()
        self.wake_event = threading.Event()

        self.running = False
        self.action = "stop"
        self.motor_left = 0
        self.motor_right = 0
        self.state_label = "Parado"
        self.reason = "Aguardando ativação"
        self.detections: List[Dict[str, Any]] = []
        self.fps = 0.0
        self.timing_ms: Dict[str, float] = {
            "capture": 0.0,
            "yolo": 0.0,
            "decision": 0.0,
            "motor": 0.0,
            "reaction_total": 0.0,
            "annotate": 0.0,
            "cycle_total": 0.0,
        }
        self.lidar_metrics: Optional[Dict[str, Any]] = None
        self.visual_motion = 0.0
        self.error = ""
        self.latest_jpeg: Optional[bytes] = None
        self._raw_cond = threading.Condition()
        self._latest_raw_jpeg: Optional[bytes] = None
        self._latest_raw_ts = 0.0
        self._raw_seq = 0
        self._last_processed_raw_seq = 0

        # Controle de envio ao ESP32 (/drive com fallback automático para /group)
        self._drive_endpoint_supported: Optional[bool] = None
        self._last_sent_pwm: Optional[Tuple[int, int]] = None
        self._last_sent_action: Optional[str] = None
        self._last_motor_sent_at = 0.0
        self.last_register_at = 0.0
        self._last_cam_probe_at = 0.0

    def _is_robot_host(self, url: str) -> bool:
        if not url:
            return False
        try:
            u_cam = urlparse(url if "://" in url else f"http://{url}")
            u_rob = urlparse(self.robot_url)
            host = (u_cam.hostname or "").strip()
            return host in ("192.168.4.1", (u_rob.hostname or "").strip())
        except ValueError:
            return "192.168.4.1" in url

    def _probe_camera_on_subnet(self) -> Optional[str]:
        """Varre IPs comuns do AP (192.168.4.2..8) procurando uma ESP32-CAM (/status com framesize)."""
        now = time.monotonic()
        if now - self._last_cam_probe_at < 6.0:
            return None
        self._last_cam_probe_at = now
        local_ip = _get_local_ip()
        for last_octet in range(2, 9):
            cand_ip = f"192.168.4.{last_octet}"
            if cand_ip == local_ip:
                continue
            cand_url = f"http://{cand_ip}"
            try:
                code, data = self._http_get_json(f"{cand_url}/status", timeout=0.45)
                if code == 200 and isinstance(data, dict) and "framesize" in data:
                    print(f"[CAM] ESP32-CAM descoberta automaticamente em {cand_url}")
                    with self.lock:
                        self.cam_url = cand_url
                        self.cam_url_explicit = False
                    try:
                        self._http_get_json(f"{self.robot_url}/camera/register?ip={cand_ip}", timeout=0.8)
                    except (URLError, OSError):
                        pass
                    return cand_url
            except (URLError, OSError, ValueError):
                continue
        return None

    def _make_status_jpeg(self, title: str, detail: str) -> bytes:
        """Gera um frame de diagnóstico para o /stream nunca ficar preso numa tela preta sem explicação."""
        canvas = np.full((240, 320, 3), (22, 18, 14), dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (320, 30), (35, 42, 55), -1)
        cv2.putText(canvas, "ROBO YOLO · DIAGNOSTICO", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 248), 1)
        cv2.putText(canvas, title[:38], (12, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (90, 205, 255), 2)
        # Quebra detalhe em até 3 linhas curtas
        words = detail.split()
        lines: List[str] = []
        cur = ""
        for w in words:
            if len(cur) + len(w) + 1 <= 40:
                cur = f"{cur} {w}".strip()
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        for idx, line in enumerate(lines[:3]):
            cv2.putText(canvas, line, (12, 130 + idx * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (195, 205, 220), 1)
        cam_txt = self.cam_url or "(nao detectada)"
        cv2.putText(canvas, f"CAM: {cam_txt}"[:42], (12, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 160, 195), 1)
        ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return enc.tobytes() if ok else b""

    def _http_get_json(self, url: str, timeout: float = 1.5) -> tuple[int, Dict[str, Any]]:
        req = Request(url, method="GET")
        try:
            with urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(raw) if raw else {}
        except HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                data = {"error": raw}
            return err.code, data

    def register_with_robot(self) -> None:
        now = time.monotonic()
        if now - self.last_register_at < 15.0:
            return
        self.last_register_at = now
        try:
            self._http_get_json(f"{self.robot_url}/yolo/register?port={self.port}", timeout=1.2)
            status, data = self._http_get_json(f"{self.robot_url}/status", timeout=1.2)
            if status == 200:
                if "driveSupported" in data:
                    self._drive_endpoint_supported = bool(data["driveSupported"])
                cam_ip = data.get("cameraIp", "")
                if cam_ip and cam_ip != "192.168.4.1" and (not self.cam_url_explicit or self._is_robot_host(self.cam_url)):
                    with self.lock:
                        self.cam_url = f"http://{cam_ip}"
        except (URLError, OSError, ValueError):
            pass
        if not self.cam_url or self._is_robot_host(self.cam_url):
            self._probe_camera_on_subnet()

    @property
    def cam_url_explicit(self) -> bool:
        return getattr(self, "_cam_explicit", False)

    @cam_url_explicit.setter
    def cam_url_explicit(self, value: bool) -> None:
        self._cam_explicit = value

    def configure(
        self,
        speed: Optional[int] = None,
        cam_url: Optional[str] = None,
        behavior: Optional[str] = None,
        target: Optional[str] = None,
        search_lost: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if speed is not None:
                self.speed = max(0, min(255, speed))
            if cam_url:
                cleaned = cam_url.rstrip("/")
                if not self._is_robot_host(cleaned):
                    self.cam_url = cleaned
                    self.cam_url_explicit = True
                else:
                    print(f"[CAM] Ignorando cam_url '{cleaned}' (e o IP do ESP32 de motores, nao da camera!)")
            beh: Optional[BehaviorMode] = behavior if behavior in ("explore", "follow") else None  # type: ignore[assignment]
            tgt: Optional[TargetPreset] = target if target in TARGET_PRESETS else None  # type: ignore[assignment]
            prev_beh = self.controller.behavior
            self.controller.set_config(behavior=beh, target_preset=tgt, search_when_lost=search_lost)
            if beh is not None and beh != prev_beh:
                self.stuck_detector.reset()
                self._last_sent_pwm = None
                self._last_sent_action = None
        return self.get_status()

    def start(
        self,
        speed: Optional[int] = None,
        cam_url: Optional[str] = None,
        behavior: Optional[str] = None,
        target: Optional[str] = None,
        search_lost: Optional[bool] = None,
    ) -> Dict[str, Any]:
        self.configure(
            speed=speed,
            cam_url=cam_url,
            behavior=behavior,
            target=target,
            search_lost=search_lost,
        )
        with self.lock:
            self.lidar.reset()
            self.stuck_detector.reset()
            self.controller.reset()
            self.running = True
            self.error = ""
            self.state_label = "Iniciando"
            self.reason = "Ativando modo autônomo…"
            self.motor_left = 0
            self.motor_right = 0
            self._last_sent_pwm = None
            self._last_sent_action = None
            self._last_motor_sent_at = 0.0

        try:
            self._http_get_json(f"{self.robot_url}/autonomous?active=1", timeout=1.5)
        except (URLError, OSError) as exc:
            with self.lock:
                self.error = f"Sem conexão com ESP32 motor: {exc}"
        self.wake_event.set()
        return self.get_status()

    def stop(self, notify_robot: bool = True) -> Dict[str, Any]:
        with self.lock:
            self.running = False
            self.controller.reset()
            self.stuck_detector.reset()
            self.action = "stop"
            self.motor_left = 0
            self.motor_right = 0
            self.state_label = "Parado"
            self.reason = "Modo autônomo parado"
            self._last_sent_pwm = None
            self._last_sent_action = None

        if notify_robot:
            try:
                self._http_get_json(f"{self.robot_url}/stop-all", timeout=1.5)
            except (URLError, OSError):
                pass
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "running": self.running,
                "behavior": self.controller.behavior,
                "target": self.controller.target_preset,
                "search_lost": self.controller.search_when_lost,
                "action": self.action,
                "motor_left": self.motor_left,
                "motor_right": self.motor_right,
                "state_label": self.state_label,
                "reason": self.reason,
                "detections": list(self.detections),
                "camera_url": self.cam_url,
                "robot_url": self.robot_url,
                "speed": self.speed,
                "fps": round(self.fps, 1),
                "visual_motion": self.visual_motion,
                "timing_ms": dict(self.timing_ms),
                "lidar_metrics": dict(self.lidar_metrics) if self.lidar_metrics else None,
                "drive_supported": self._drive_endpoint_supported,
                "error": self.error,
            }

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self.lock:
            if self.latest_jpeg is not None:
                return self.latest_jpeg
        with self._raw_cond:
            return self._latest_raw_jpeg

    def _notify_new_frame(self) -> None:
        with self.frame_cond:
            self.frame_seq += 1
            self.frame_cond.notify_all()

    @staticmethod
    def _build_stream_url(cam_url: str) -> str:
        parsed = urlparse(cam_url)
        host = parsed.hostname or ""
        if not host:
            return f"{cam_url.rstrip('/')}:81/stream"
        port = parsed.port
        if port is None or port == 80:
            port = 81
        scheme = parsed.scheme or "http"
        return f"{scheme}://{host}:{port}/stream"

    def camera_reader_loop(self) -> None:
        """Lê o stream MJPEG contínuo (:81/stream) da ESP32-CAM em background."""
        while not self.stop_event.is_set():
            with self.lock:
                cam_url = self.cam_url
            if not cam_url or self._is_robot_host(cam_url):
                time.sleep(0.4)
                continue

            stream_url = self._build_stream_url(cam_url)
            try:
                req = Request(stream_url, method="GET")
                with urlopen(req, timeout=4.0) as resp:
                    buf = bytearray()
                    while not self.stop_event.is_set():
                        with self.lock:
                            if self.cam_url != cam_url:
                                break
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        last_end = buf.rfind(b"\xff\xd9")
                        if last_end != -1:
                            start = buf.rfind(b"\xff\xd8", 0, last_end)
                            if start != -1:
                                jpg = bytes(buf[start : last_end + 2])
                                with self._raw_cond:
                                    self._latest_raw_jpeg = jpg
                                    self._latest_raw_ts = time.monotonic()
                                    self._raw_seq += 1
                                    self._raw_cond.notify_all()
                                with self.lock:
                                    is_running = self.running
                                if not is_running:
                                    self._notify_new_frame()
                            del buf[: last_end + 2]
                        elif len(buf) > 250_000:
                            buf.clear()
            except (URLError, OSError, ValueError):
                time.sleep(0.5)

    def _fetch_camera_frame(self) -> np.ndarray:
        if not self.cam_url or self._is_robot_host(self.cam_url):
            self._probe_camera_on_subnet()
        if not self.cam_url or self._is_robot_host(self.cam_url):
            raise RuntimeError("ESP32-CAM nao encontrada na rede (verifique se a camera ligou no Wi-Fi Teste-Motores-ESP32)")

        # Aguarda um NOVO frame real do stream MJPEG (evita reprocessar o mesmo JPEG a 90 FPS,
        # que zerava Mov=0.0 e disparava falsos escapes de travamento!)
        raw_jpeg: Optional[bytes] = None
        with self._raw_cond:
            if self._raw_seq == self._last_processed_raw_seq:
                self._raw_cond.wait(timeout=0.35)
            if (
                self._latest_raw_jpeg is not None
                and self._raw_seq > self._last_processed_raw_seq
                and (time.monotonic() - self._latest_raw_ts) < 1.2
            ):
                raw_jpeg = self._latest_raw_jpeg
                self._last_processed_raw_seq = self._raw_seq

        if raw_jpeg is None:
            url = f"{self.cam_url}/capture"
            req = Request(url, method="GET")
            try:
                with urlopen(req, timeout=2.5) as resp:
                    raw_jpeg = resp.read()
            except (URLError, OSError) as exc:
                self._probe_camera_on_subnet()
                raise RuntimeError(f"Sem resposta da ESP32-CAM em {self.cam_url}: {exc}") from exc

        arr = np.frombuffer(raw_jpeg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Frame JPEG invalido da ESP32-CAM")
        return frame

    def _run_yolo(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            frame,
            verbose=False,
            conf=self.conf,
            imgsz=self.imgsz,
        )
        detections: List[Detection] = []
        if not results:
            return detections
        res = results[0]
        names = res.names or {}
        if res.boxes is None:
            return detections
        for box in res.boxes:
            coords = box.xyxy[0].tolist()
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = str(names.get(cls_id, cls_id))
            detections.append(
                Detection(
                    label=label,
                    confidence=conf,
                    x1=float(coords[0]),
                    y1=float(coords[1]),
                    x2=float(coords[2]),
                    y2=float(coords[3]),
                )
            )
        return detections

    def _annotate_frame(
        self,
        frame: np.ndarray,
        decision: FrameDecision,
        profile: FreeSpaceProfile,
        cmd: DriveCommand,
        visual_motion: float,
    ) -> bytes:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        n = profile.num_cols

        # 1) Polígono verde translúcido do chão livre (LiDAR Visual estilo carro autônomo)
        overlay = canvas.copy()
        pts = [(0, h - 1)]
        for i, y_ratio in enumerate(profile.horizon_y_ratios):
            x_mid = int((i + 0.5) * w / n)
            y_px = max(28, min(h - 24, int(y_ratio * h)))
            pts.append((x_mid, y_px))
        pts.append((w - 1, h - 1))
        poly = np.array(pts, dtype=np.int32)
        cv2.fillPoly(overlay, [poly], (36, 175, 85))
        cv2.addWeighted(overlay, 0.24, canvas, 0.76, 0.0, canvas)

        # 2) Linha de contorno do LiDAR Visual com cor por risco em cada coluna
        for i, (clr, y_ratio) in enumerate(zip(profile.clearances, profile.horizon_y_ratios)):
            x1 = int(i * w / n)
            x2 = int((i + 1) * w / n)
            y_px = max(28, min(h - 24, int(y_ratio * h)))
            if clr < 0.28:
                col_color = (50, 65, 255)    # vermelho: bloqueado
            elif clr < 0.50:
                col_color = (40, 200, 255)   # amarelo: atenção
            else:
                col_color = (70, 235, 130)   # verde: livre
            cv2.line(canvas, (x1, y_px), (x2, y_px), col_color, 2)

        # 3) Seta vetorial de direção projetada a partir da base do robô
        base_x = w // 2
        base_y = h - 26
        if cmd.left_pwm != 0 or cmd.right_pwm != 0:
            if cmd.throttle < -0.1:
                # Seta para baixo em ré
                cv2.arrowedLine(canvas, (base_x, base_y - 36), (base_x, base_y), (60, 140, 255), 3, tipLength=0.35)
            else:
                angle = cmd.steer * (math.pi * 0.42)
                length = 42 + int(32 * max(0.25, abs(cmd.throttle)))
                tip_x = max(12, min(w - 12, int(base_x + math.sin(angle) * length)))
                tip_y = max(34, int(base_y - math.cos(angle) * length))
                arrow_col = (255, 225, 40) if cmd.behavior == "follow" else (255, 210, 80)
                cv2.arrowedLine(canvas, (base_x, base_y), (tip_x, tip_y), arrow_col, 3, tipLength=0.32)

        # 4) Caixas YOLO + destaque especial no ALVO do modo Follow Me
        target_box = cmd.target
        for det in decision.detections:
            is_target = (
                target_box is not None
                and det.label == target_box.label
                and abs(det.x1 - target_box.x1) < 2.0
                and abs(det.y1 - target_box.y1) < 2.0
            )
            if is_target:
                color = (0, 230, 255)  # dourado/ciano vivo para o alvo
                thickness = 3
                text = f"ALVO: {det.label} {det.confidence:.0%}"
            else:
                color = (40, 70, 255) if det.blocking else (0, 210, 120)
                thickness = 2
                text = f"{det.label} {det.confidence:.0%}"
            p1 = (int(det.x1), int(det.y1))
            p2 = (int(det.x2), int(det.y2))
            cv2.rectangle(canvas, p1, p2, color, thickness)
            cv2.putText(
                canvas,
                text,
                (p1[0], max(42, p1[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                2,
            )

        # Se o alvo do Follow Me não estava na lista filtrada de decision.detections, desenha mesmo assim
        if target_box is not None:
            p1 = (int(target_box.x1), int(target_box.y1))
            p2 = (int(target_box.x2), int(target_box.y2))
            cx, cy = int(target_box.xc), int((target_box.y1 + target_box.y2) * 0.5)
            cv2.rectangle(canvas, p1, p2, (0, 230, 255), 3)
            cv2.drawMarker(canvas, (cx, cy), (0, 230, 255), cv2.MARKER_CROSS, 14, 2)

        # 5) Barra superior: modo, fase, PWM diferencial e FPS
        cv2.rectangle(canvas, (0, 0), (w, 26), (16, 20, 27), -1)
        mode_tag = "SEGUIR" if cmd.behavior == "follow" else "AUTO"
        hud_top = f"{mode_tag}: {cmd.state_label} | E:{cmd.left_pwm} D:{cmd.right_pwm}"
        cv2.putText(canvas, hud_top, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 244, 248), 1)

        # 6) Barra inferior: telemetria do LiDAR Visual + fluxo visual (anti-travamento)
        cv2.rectangle(canvas, (0, h - 22), (w, h), (16, 20, 27), -1)
        bar = (
            f"Livre C:{profile.center_clearance:.0%} E:{profile.left_clearance:.0%} D:{profile.right_clearance:.0%}"
            f" | Mov:{visual_motion:.1f} | {self.fps:.0f}fps"
        )
        bar_color = (70, 110, 255) if profile.center_clearance < 0.28 else (120, 230, 155)
        cv2.putText(canvas, bar, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.39, bar_color, 1)

        ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise RuntimeError("Falha ao codificar JPEG anotado")
        return encoded.tobytes()

    def _send_motor_command(self, cmd: DriveCommand) -> None:
        now = time.monotonic()
        left_pwm = int(cmd.left_pwm)
        right_pwm = int(cmd.right_pwm)

        # Stop imediato sempre envia se ainda não estávamos parados
        if left_pwm == 0 and right_pwm == 0:
            if self._last_sent_pwm == (0, 0) and (now - self._last_motor_sent_at) < 1.5:
                return
            code, data = self._http_get_json(f"{self.robot_url}/stop-all", timeout=1.2)
            # /stop-all no ESP32 desativa autonomousActive; no modo Follow em espera,
            # preferimos enviar /drive?left=0&right=0&source=auto para NÃO desligar o modo autônomo!
            # (só usamos /stop-all se /drive não existir ou ao encerrar de fato)
            if code >= 400 and code != 409:
                raise RuntimeError(data.get("error", f"HTTP {code}"))
            self._last_sent_pwm = (0, 0)
            self._last_sent_action = "stop"
            self._last_motor_sent_at = now
            return

        # Decide se usa /drive (curvas suaves) ou fallback /group (firmware antigo)
        use_drive = self._drive_endpoint_supported is not False

        if use_drive:
            if self._last_sent_pwm is not None and (now - self._last_motor_sent_at) < 1.5:
                prev_l, prev_r = self._last_sent_pwm
                same_sign = (prev_l * left_pwm >= 0) and (prev_r * right_pwm >= 0)
                if same_sign and abs(left_pwm - prev_l) < 12 and abs(right_pwm - prev_r) < 12:
                    return

            query = urlencode({"left": left_pwm, "right": right_pwm, "source": "auto"})
            code, data = self._http_get_json(f"{self.robot_url}/drive?{query}", timeout=1.2)
            if code == 404:
                # ESP32 está com firmware anterior sem /drive -> fallback transparente para /group
                self._drive_endpoint_supported = False
            elif code == 409:
                self.stop(notify_robot=False)
                with self.lock:
                    self.reason = data.get("error", "Modo autônomo interrompido pelo ESP32")
                return
            elif code >= 400:
                raise RuntimeError(data.get("error", f"HTTP {code}"))
            else:
                self._drive_endpoint_supported = True
                self._last_sent_pwm = (left_pwm, right_pwm)
                self._last_sent_action = cmd.action
                self._last_motor_sent_at = now
                return

        # Fallback para /group (firmware legado sem /drive)
        action = cmd.action
        if action == self._last_sent_action and (now - self._last_motor_sent_at) < 1.5:
            return
        spd = max(abs(left_pwm), abs(right_pwm))
        query = urlencode({"mode": action, "speed": spd, "source": "auto"})
        code, data = self._http_get_json(f"{self.robot_url}/group?{query}", timeout=1.2)
        if code == 409:
            self.stop(notify_robot=False)
            with self.lock:
                self.reason = data.get("error", "Modo autônomo interrompido pelo ESP32")
            return
        if code >= 400:
            raise RuntimeError(data.get("error", f"HTTP {code}"))
        self._last_sent_pwm = (left_pwm, right_pwm)
        self._last_sent_action = action
        self._last_motor_sent_at = now

    def _send_zero_hold(self) -> None:
        """Mantém motores parados sem desativar autonomousActive (usado no Follow Me aguardando alvo)."""
        now = time.monotonic()
        if self._last_sent_pwm == (0, 0) and (now - self._last_motor_sent_at) < 1.5:
            return

        if self._drive_endpoint_supported is not False:
            query = urlencode({"left": 0, "right": 0, "source": "auto"})
            code, data = self._http_get_json(f"{self.robot_url}/drive?{query}", timeout=1.2)
            if code == 404:
                self._drive_endpoint_supported = False
            elif code == 409:
                self.stop(notify_robot=False)
                with self.lock:
                    self.reason = data.get("error", "Modo autônomo interrompido pelo ESP32")
                return
            elif code >= 400:
                raise RuntimeError(data.get("error", f"HTTP {code}"))
            else:
                self._drive_endpoint_supported = True
                self._last_sent_pwm = (0, 0)
                self._last_sent_action = "stop"
                self._last_motor_sent_at = now
                return

        # Fallback legado sem /drive: /group com speed=0 para os motores sem derrubar autonomousActive!
        query = urlencode({"mode": "forward", "speed": 0, "source": "auto"})
        code, data = self._http_get_json(f"{self.robot_url}/group?{query}", timeout=1.2)
        if code == 409:
            self.stop(notify_robot=False)
            with self.lock:
                self.reason = data.get("error", "Modo autônomo interrompido pelo ESP32")
            return
        if code >= 400:
            raise RuntimeError(data.get("error", f"HTTP {code}"))
        self._last_sent_pwm = (0, 0)
        self._last_sent_action = "stop"
        self._last_motor_sent_at = now

    def process_once(self) -> None:
        t0 = time.perf_counter()
        frame = self._fetch_camera_frame()
        t_cap = time.perf_counter()
        h, w = frame.shape[:2]

        raw_dets = self._run_yolo(frame)
        t_yolo = time.perf_counter()

        with self.lock:
            is_running = self.running
            behavior = self.controller.behavior
            speed = self.speed
            pref_turn = self.controller.prefer_turn
            was_forward = is_running and self.motor_left > 0 and self.motor_right > 0 and behavior == "explore"

        follow_target = (
            self.controller.select_follow_target(raw_dets, w, h, min_confidence=max(0.25, self.conf))
            if behavior == "follow"
            else None
        )
        profile = self.lidar.analyze(
            frame,
            detections=raw_dets,
            min_confidence=self.conf,
            ignore_box=follow_target,
            prefer_turn=pref_turn,
        )
        decision = analyze_detections(raw_dets, w, h, min_confidence=self.conf)

        stuck_triggered = False
        visual_motion = 0.0
        if self.stuck_detect:
            stuck_triggered, visual_motion = self.stuck_detector.update(frame, is_driving_forward=was_forward)

        with self.lock:
            is_running = self.running
            if is_running:
                cmd = self.controller.step(
                    profile=profile,
                    detections=raw_dets,
                    frame_width=w,
                    frame_height=h,
                    max_speed=speed,
                    stuck_detected=stuck_triggered,
                    target_override=follow_target,
                )
            else:
                cmd = DriveCommand(
                    0, 0, "stop", 0.0, 0.0, "Parado", decision.reason, "IDLE", behavior, target=follow_target
                )
        t_dec = time.perf_counter()

        # Envia o comando aos motores ANTES de gerar o JPEG anotado (prioriza baixa latência)
        if is_running:
            if cmd.left_pwm == 0 and cmd.right_pwm == 0:
                self._send_zero_hold()
            else:
                self._send_motor_command(cmd)
        t_mot = time.perf_counter()

        jpeg = self._annotate_frame(frame, decision, profile, cmd, visual_motion)
        t_ann = time.perf_counter()
        dt = max(1e-3, t_ann - t0)

        timing = {
            "capture": round((t_cap - t0) * 1000.0, 2),
            "yolo": round((t_yolo - t_cap) * 1000.0, 2),
            "decision": round((t_dec - t_yolo) * 1000.0, 2),
            "motor": round((t_mot - t_dec) * 1000.0, 2),
            "reaction_total": round((t_mot - t0) * 1000.0, 2),
            "annotate": round((t_ann - t_mot) * 1000.0, 2),
            "cycle_total": round(dt * 1000.0, 2),
        }

        # Mede FPS real de frames processados (suavizado para não oscilar no HUD)
        now_fps = time.perf_counter()
        prev_fps_ts = getattr(self, "_last_frame_done_at", 0.0)
        self._last_frame_done_at = now_fps
        inst_fps = (1.0 / max(1e-3, now_fps - prev_fps_ts)) if prev_fps_ts > 0 else (1.0 / dt)

        with self.lock:
            self.latest_jpeg = jpeg
            self.fps = inst_fps if self.fps <= 0.1 else (0.35 * inst_fps + 0.65 * self.fps)
            self.visual_motion = visual_motion
            self.timing_ms = timing
            self.lidar_metrics = {
                "center": profile.center_clearance,
                "left": profile.left_clearance,
                "right": profile.right_clearance,
                "best_steer": profile.best_steer,
                "gap_width": profile.best_gap_width,
                "flat_wall": profile.flat_wall_center,
            }
            self.detections = [asdict(d) for d in decision.detections]
            self.error = ""
            if self.running:
                self.action = cmd.action
                self.motor_left = cmd.left_pwm
                self.motor_right = cmd.right_pwm
                self.state_label = cmd.state_label
                self.reason = cmd.reason
        self._notify_new_frame()

    def run_loop(self) -> None:
        while not self.stop_event.is_set():
            self.register_with_robot()
            with self.lock:
                active = self.running
            if not active:
                self.wake_event.wait(timeout=0.25)
                self.wake_event.clear()
                continue
            try:
                self.process_once()
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc)
                diag_jpg = self._make_status_jpeg("Aguardando ESP32-CAM", err_msg)
                with self.lock:
                    self.error = err_msg
                    if diag_jpg:
                        self.latest_jpeg = diag_jpg
                self._notify_new_frame()
                time.sleep(0.5)


def _parse_qs_config(qs: Dict[str, List[str]]) -> Dict[str, Any]:
    speed = int(qs["speed"][0]) if "speed" in qs else None
    cam_url = qs["cam_url"][0] if "cam_url" in qs else None
    behavior = qs["behavior"][0] if "behavior" in qs else None
    target = qs["target"][0] if "target" in qs else None
    search_lost: Optional[bool] = None
    if "search_lost" in qs:
        search_lost = qs["search_lost"][0].lower() in ("1", "true", "yes", "on")
    return {
        "speed": speed,
        "cam_url": cam_url,
        "behavior": behavior,
        "target": target,
        "search_lost": search_lost,
    }


def make_handler(engine: AutonomousEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Cache-Control", "no-store")

        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/start":
                self._send_json(engine.start(**_parse_qs_config(qs)))
                return
            if parsed.path == "/config":
                self._send_json(engine.configure(**_parse_qs_config(qs)))
                return
            if parsed.path == "/stop":
                self._send_json(engine.stop(notify_robot=True))
                return
            self._send_json({"error": "Rota nao encontrada"}, status=HTTPStatus.NOT_FOUND)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/":
                body = STANDALONE_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/status":
                self._send_json(engine.get_status())
                return

            if parsed.path == "/start":
                self._send_json(engine.start(**_parse_qs_config(qs)))
                return

            if parsed.path == "/config":
                self._send_json(engine.configure(**_parse_qs_config(qs)))
                return

            if parsed.path == "/stop":
                self._send_json(engine.stop(notify_robot=True))
                return

            if parsed.path == "/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self._send_cors_headers()
                self.end_headers()
                last_seq = -1
                try:
                    while not engine.stop_event.is_set():
                        with engine.frame_cond:
                            if engine.frame_seq == last_seq:
                                engine.frame_cond.wait(timeout=0.5)
                            last_seq = engine.frame_seq
                        jpeg = engine.get_latest_jpeg()
                        if not jpeg:
                            continue
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header)
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                return

            if parsed.path == "/capture.jpg":
                jpeg = engine.get_latest_jpeg()
                if jpeg is None:
                    try:
                        engine.process_once()
                        jpeg = engine.get_latest_jpeg()
                    except Exception as exc:  # noqa: BLE001
                        self._send_json({"error": str(exc)}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                        return
                if jpeg is None:
                    self._send_json({"error": "Sem frame disponivel"}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(jpeg)
                return

            self._send_json({"error": "Rota nao encontrada"}, status=HTTPStatus.NOT_FOUND)

    return Handler


def _get_local_ip() -> str:
    """Retorna o IP real do PC na rede do robô (melhor esforço)."""
    import socket as _socket

    try:
        with _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM) as s:
            s.connect(("192.168.4.1", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Servidor YOLO + LiDAR Visual para modo autônomo do robô ESP32")
    parser.add_argument(
        "--robot",
        "--robot-url",
        dest="robot_url",
        default="http://192.168.4.1",
        help="URL do ESP32 dos motores",
    )
    parser.add_argument("--cam-url", default="", help="URL da ESP32-CAM (opcional; descoberta automática)")
    parser.add_argument("--model", default="yolov8n.pt", help="Modelo YOLO (ex.: autonomous/yolov8n.pt)")
    parser.add_argument("--port", type=int, default=8000, help="Porta HTTP do servidor YOLO")
    parser.add_argument("--speed", type=int, default=155, help="Velocidade PWM padrão (0-255)")
    parser.add_argument("--conf", type=float, default=0.35, help="Confiança mínima das detecções YOLO")
    parser.add_argument("--imgsz", type=int, default=320, help="Resolução de entrada do YOLO (padrão 320 para QVGA)")
    parser.add_argument(
        "--behavior",
        choices=["explore", "follow"],
        default="explore",
        help="Comportamento inicial: explore (desvio inteligente) ou follow (seguir alvo)",
    )
    parser.add_argument(
        "--target",
        choices=list(TARGET_PRESETS.keys()),
        default="person",
        help="Alvo padrão do modo follow: person, vehicle, bottle, ball ou any",
    )
    parser.add_argument(
        "--search-lost",
        action="store_true",
        help="No modo follow, gira devagar procurando o alvo caso saia da câmera",
    )
    parser.add_argument("--no-wall-detect", action="store_true", help="Desativa guarda auxiliar de parede lisa")
    parser.add_argument("--no-stuck-detect", action="store_true", help="Desativa detector visual de travamento")
    parser.add_argument("--wall-edge-thresh", type=float, default=0.008, help="Limiar de bordas para parede lisa")
    parser.add_argument("--wall-std-thresh", type=float, default=16.0, help="Limiar de contraste para parede lisa")
    parser.add_argument("--reverse-s", type=float, default=0.42, help="Tempo de ré (s) em escape de quina/obstáculo")
    parser.add_argument("--min-turn-s", type=float, default=0.50, help="Tempo mínimo de giro (s) em escape")
    parser.add_argument("--max-turn-s", type=float, default=2.4, help="Tempo máximo de giro (s) até liberar o corredor")
    parser.add_argument("--confirm-frames", type=int, default=2, help="Frames consecutivos para confirmar bloqueio/saída")
    parser.add_argument(
        "--prefer-turn",
        choices=["auto", "left", "right"],
        default="auto",
        help="Direção de desempate em curvas simétricas (auto, left ou right)",
    )
    args = parser.parse_args()

    engine = AutonomousEngine(
        robot_url=args.robot_url,
        cam_url=args.cam_url,
        model_path=args.model,
        port=args.port,
        speed=args.speed,
        conf=args.conf,
        imgsz=args.imgsz,
        wall_detect=not args.no_wall_detect,
        wall_edge_thresh=args.wall_edge_thresh,
        wall_std_thresh=args.wall_std_thresh,
        reverse_s=args.reverse_s,
        min_turn_s=args.min_turn_s,
        max_turn_s=args.max_turn_s,
        confirm_frames=args.confirm_frames,
        prefer_turn=None if args.prefer_turn == "auto" else args.prefer_turn,
        behavior=args.behavior,
        target_preset=args.target,
        search_when_lost=args.search_lost,
        stuck_detect=not args.no_stuck_detect,
    )
    if args.cam_url:
        engine.cam_url_explicit = True

    cam_reader = threading.Thread(target=engine.camera_reader_loop, daemon=True)
    cam_reader.start()

    worker = threading.Thread(target=engine.run_loop, daemon=True)
    worker.start()

    local_ip = _get_local_ip()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(engine))
    print("[HTTP] Servidor autônomo YOLO + LiDAR Visual pronto!")
    print(f"[HTTP] ► Cole na interface web  : http://{local_ip}:{args.port}  (campo 'Servidor YOLO')")
    print(f"[HTTP] ► Conectando ao robô em  : {args.robot_url}")
    print(f"[HTTP] ► Modo inicial           : {args.behavior} (alvo={args.target})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrando modo autônomo...")
        engine.stop_event.set()
        engine.stop(notify_robot=True)
        server.shutdown()


if __name__ == "__main__":
    main()
