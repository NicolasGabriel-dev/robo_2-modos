"""Servidor local de visão computacional (YOLO) para o modo autônomo do robô."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
import time
from typing import Any, Dict, List, Optional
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
    AvoidanceController,
    Detection,
    FrameDecision,
    WallMetrics,
    analyze_detections,
    analyze_wall_zones,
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
    header { position: sticky; top: 0; padding: 14px 16px; background: #10141bf2; border-bottom: 1px solid #29313d; }
    .emergency { display: block; width: 100%; max-width: 900px; margin: auto; min-height: 52px; border: 0; border-radius: 12px; background: #df3548; color: #fff; font-size: 1rem; font-weight: 800; cursor: pointer; }
    main { width: min(100% - 28px, 900px); margin: 20px auto 40px; }
    .panel { padding: 17px; border: 1px solid #29313d; border-radius: 15px; background: #171d26; margin-bottom: 16px; }
    .row { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
    .camera-box { margin-top: 12px; aspect-ratio: 4/3; border-radius: 12px; overflow: hidden; border: 1px solid #29313d; background: #0c1016; display: grid; place-items: center; }
    .camera-box img { width: 100%; height: 100%; object-fit: contain; }
    .btn { min-height: 44px; padding: 0 16px; border-radius: 10px; border: 1px solid #364253; background: #222b37; color: #eef2f8; font-weight: 700; cursor: pointer; }
    .btn.primary { border-color: #3576d1; background: #1f4c8d; }
    .meta { margin-top: 12px; display: grid; gap: 6px; color: #bac5d3; font-size: .9rem; }
  </style>
</head>
<body>
  <header><button class="emergency" id="stop-all">PARAR TODOS OS MOTORES</button></header>
  <main>
    <section class="panel">
      <div class="row">
        <h2 style="margin:0">Modo Autônomo · YOLO</h2>
        <span id="badge">Parado</span>
      </div>
      <div class="camera-box"><img id="frame" src="/stream" alt="Captura da câmera"></div>
      <div class="meta">
        <div id="decision">Decisão: aguardando…</div>
        <div id="objects">Objetos: nenhum</div>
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
    async function poll() {
      try {
        const res = await fetch('/status', { cache: 'no-store' });
        const d = await res.json();
        badge.textContent = d.running ? d.state_label : 'Parado';
        decision.textContent = 'Decisão: ' + (d.reason || d.action || '—');
        objects.textContent = 'Objetos: ' + (d.detections.length ? d.detections.map(o => o.label + ' (' + o.zone + ')').join(', ') : 'nenhum');
      } catch (_) {}
    }
    setInterval(poll, 400);
    poll();
    document.getElementById('start-btn').onclick = () => fetch('/start', { method: 'POST' });
    document.getElementById('stop-btn').onclick = () => fetch('/stop', { method: 'POST' });
    document.getElementById('stop-all').onclick = () => fetch('/stop', { method: 'POST' });
  </script>
</body>
</html>
"""


class AutonomousEngine:
    """Gerencia captura da ESP32-CAM, inferência YOLO e comandos ao ESP32."""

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
        wall_edge_thresh: float = 0.005,
        wall_std_thresh: float = 18.0,
        reverse_s: float = 0.45,
        min_turn_s: float = 0.55,
        max_turn_s: float = 2.2,
        confirm_frames: int = 2,
        prefer_turn: Optional[str] = None,
    ) -> None:
        self.robot_url = robot_url.rstrip("/")
        self.cam_url = cam_url.rstrip("/")
        self.port = port
        self.speed = max(0, min(255, speed))
        self.conf = conf
        self.imgsz = imgsz
        self.wall_detect = wall_detect
        self.wall_edge_thresh = wall_edge_thresh
        self.wall_std_thresh = wall_std_thresh

        print(f"[YOLO] Carregando modelo '{model_path}' (imgsz={imgsz}, wall_detect={wall_detect})...")
        self.model = YOLO(model_path)
        print("[YOLO] Modelo carregado.")

        pref = prefer_turn if prefer_turn in ("left", "right") else None
        self.controller = AvoidanceController(
            reverse_s=reverse_s,
            min_turn_s=min_turn_s,
            max_turn_s=max_turn_s,
            obstacle_confirm_frames=confirm_frames,
            clear_confirm_frames=confirm_frames,
            prefer_turn=pref,
        )
        self.wall_metrics: Optional[Dict[str, Any]] = None
        self.lock = threading.Lock()
        self.frame_cond = threading.Condition()
        self.frame_seq = 0
        self.stop_event = threading.Event()
        self.wake_event = threading.Event()

        self.running = False
        self.action = "stop"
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
        self.error = ""
        self.latest_jpeg: Optional[bytes] = None
        self._raw_lock = threading.Lock()
        self._latest_raw_jpeg: Optional[bytes] = None
        self._latest_raw_ts = 0.0
        self.last_motor_action: Optional[str] = None
        self.last_motor_sent_at = 0.0
        self.last_register_at = 0.0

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
            if status == 200 and data.get("cameraIp") and not self.cam_url_explicit:
                with self.lock:
                    self.cam_url = f"http://{data['cameraIp']}"
        except (URLError, OSError, ValueError):
            pass

    @property
    def cam_url_explicit(self) -> bool:
        return getattr(self, "_cam_explicit", False)

    @cam_url_explicit.setter
    def cam_url_explicit(self, value: bool) -> None:
        self._cam_explicit = value

    def start(self, speed: Optional[int] = None, cam_url: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            if speed is not None:
                self.speed = max(0, min(255, speed))
            if cam_url:
                self.cam_url = cam_url.rstrip("/")
                self.cam_url_explicit = True
            self.controller.reset()
            self.running = True
            self.error = ""
            self.state_label = "Iniciando"
            self.reason = "Ativando modo autônomo…"
            self.last_motor_action = None
            self.last_motor_sent_at = 0.0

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
            self.action = "stop"
            self.state_label = "Parado"
            self.reason = "Modo autônomo parado"
            self.last_motor_action = None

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
                "action": self.action,
                "state_label": self.state_label,
                "reason": self.reason,
                "detections": list(self.detections),
                "camera_url": self.cam_url,
                "robot_url": self.robot_url,
                "speed": self.speed,
                "fps": round(self.fps, 1),
                "timing_ms": dict(self.timing_ms),
                "wall_metrics": dict(self.wall_metrics) if self.wall_metrics else None,
                "error": self.error,
            }

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self.lock:
            if self.latest_jpeg is not None:
                return self.latest_jpeg
        with self._raw_lock:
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
        """Lê o stream MJPEG contínuo (:81/stream) da ESP32-CAM em background.

        Mantém sempre o frame mais recente em memória, eliminando o handshake HTTP
        por frame e reduzindo drasticamente a latência da captura.
        """
        while not self.stop_event.is_set():
            with self.lock:
                cam_url = self.cam_url
            if not cam_url:
                time.sleep(0.3)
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
                        # Extrai o JPEG mais recente presente no buffer
                        last_end = buf.rfind(b"\xff\xd9")
                        if last_end != -1:
                            start = buf.rfind(b"\xff\xd8", 0, last_end)
                            if start != -1:
                                jpg = bytes(buf[start : last_end + 2])
                                with self._raw_lock:
                                    self._latest_raw_jpeg = jpg
                                    self._latest_raw_ts = time.monotonic()
                                # Se o modo autônomo estiver pausado, exibe o vídeo ao vivo no /stream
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
        if not self.cam_url:
            raise RuntimeError("ESP32-CAM ainda não registrada no robô")

        # Usa o frame mais recente do stream MJPEG contínuo se estiver fresco (< 1.0s)
        raw_jpeg: Optional[bytes] = None
        with self._raw_lock:
            if self._latest_raw_jpeg is not None and (time.monotonic() - self._latest_raw_ts) < 1.0:
                raw_jpeg = self._latest_raw_jpeg

        if raw_jpeg is None:
            url = f"{self.cam_url}/capture"
            req = Request(url, method="GET")
            with urlopen(req, timeout=2.5) as resp:
                raw_jpeg = resp.read()

        arr = np.frombuffer(raw_jpeg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Frame JPEG inválido da ESP32-CAM")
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
        action: str,
        state_label: str,
    ) -> bytes:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        x_left = int(w * 0.35)
        x_right = int(w * 0.65)

        cv2.line(canvas, (x_left, 0), (x_left, h), (90, 120, 160), 1)
        cv2.line(canvas, (x_right, 0), (x_right, h), (90, 120, 160), 1)

        for det in decision.detections:
            color = (0, 60, 255) if det.blocking else (0, 210, 120)
            p1 = (int(det.x1), int(det.y1))
            p2 = (int(det.x2), int(det.y2))
            cv2.rectangle(canvas, p1, p2, color, 2)
            text = f"{det.label} {det.confidence:.0%} [{det.zone}]"
            cv2.putText(
                canvas,
                text,
                (p1[0], max(18, p1[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
            )

        cv2.rectangle(canvas, (0, 0), (w, 28), (16, 20, 27), -1)
        hud = f"YOLO: {state_label} ({action})"
        cv2.putText(canvas, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 244, 248), 2)

        if self.wall_metrics:
            wm = self.wall_metrics
            cv2.rectangle(canvas, (0, h - 22), (w, h), (16, 20, 27), -1)
            bar = (
                f"C:e={wm['center_edge']:.4f} std={wm['center_std']:.0f} "
                f"| E={wm['left_openness']:.1f} D={wm['right_openness']:.1f}"
            )
            bar_color = (80, 120, 255) if wm["center_blocked"] else (120, 220, 150)
            cv2.putText(canvas, bar, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, bar_color, 1)

        ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise RuntimeError("Falha ao codificar JPEG anotado")
        return encoded.tobytes()

    def _send_motor_command(self, action: str) -> None:
        now = time.monotonic()
        if action == self.last_motor_action and (now - self.last_motor_sent_at) < 1.5:
            return

        if action == "stop":
            url = f"{self.robot_url}/stop-all"
        else:
            query = urlencode({"mode": action, "speed": self.speed, "source": "auto"})
            url = f"{self.robot_url}/group?{query}"

        code, data = self._http_get_json(url, timeout=1.2)
        if code == 409:
            # Parada de emergência ou retorno ao manual aconteceu no ESP32
            self.stop(notify_robot=False)
            with self.lock:
                self.reason = data.get("error", "Modo autônomo interrompido pelo ESP32")
            return
        if code >= 400:
            raise RuntimeError(data.get("error", f"HTTP {code}"))

        self.last_motor_action = action
        self.last_motor_sent_at = now

    def process_once(self) -> None:
        t0 = time.perf_counter()
        frame = self._fetch_camera_frame()
        t_cap = time.perf_counter()
        h, w = frame.shape[:2]
        raw_dets = self._run_yolo(frame)
        if self.wall_detect:
            wall_dets, wm = analyze_wall_zones(
                frame,
                edge_density_thresh=self.wall_edge_thresh,
                std_thresh=self.wall_std_thresh,
            )
            raw_dets.extend(wall_dets)
            with self.lock:
                self.wall_metrics = asdict(wm)
        else:
            with self.lock:
                self.wall_metrics = None
        t_yolo = time.perf_counter()
        decision = analyze_detections(raw_dets, w, h, min_confidence=self.conf)

        with self.lock:
            is_running = self.running
            if is_running:
                action, state_label, reason = self.controller.step(decision)
            else:
                action, state_label, reason = "stop", "Parado", decision.reason
        t_dec = time.perf_counter()

        # Envia o comando de desvio aos motores antes de gerar a imagem anotada da interface
        if is_running:
            self._send_motor_command(action)
        t_mot = time.perf_counter()

        jpeg = self._annotate_frame(frame, decision, action, state_label)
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

        with self.lock:
            self.latest_jpeg = jpeg
            self.fps = 1.0 / dt
            self.timing_ms = timing
            self.detections = [asdict(d) for d in decision.detections]
            self.error = ""
            if self.running:
                self.action = action
                self.state_label = state_label
                self.reason = reason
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
                with self.lock:
                    self.error = str(exc)
                time.sleep(0.4)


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
                speed = int(qs["speed"][0]) if "speed" in qs else None
                cam_url = qs["cam_url"][0] if "cam_url" in qs else None
                self._send_json(engine.start(speed=speed, cam_url=cam_url))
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
                speed = int(qs["speed"][0]) if "speed" in qs else None
                cam_url = qs["cam_url"][0] if "cam_url" in qs else None
                self._send_json(engine.start(speed=speed, cam_url=cam_url))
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
    parser = argparse.ArgumentParser(description="Servidor YOLO para modo autônomo do robô ESP32")
    # Aceita tanto --robot quanto --robot-url por compatibilidade
    parser.add_argument("--robot", "--robot-url", dest="robot_url",
                        default="http://192.168.4.1", help="URL do ESP32 dos motores")
    parser.add_argument("--cam-url", default="", help="URL da ESP32-CAM (opcional; descoberta automática)")
    parser.add_argument("--model", default="yolov8n.pt", help="Modelo YOLO (ex.: yolov8n.pt)")
    parser.add_argument("--port", type=int, default=8000, help="Porta HTTP do servidor YOLO")
    parser.add_argument("--speed", type=int, default=180, help="Velocidade PWM padrão (0-255)")
    parser.add_argument("--conf", type=float, default=0.30, help="Confiança mínima das detecções YOLO")
    parser.add_argument("--imgsz", type=int, default=320, help="Resolução de entrada do YOLO (padrão 320 para QVGA)")
    parser.add_argument("--no-wall-detect", action="store_true", help="Desativa o detector auxiliar de paredes/superfícies planas")
    parser.add_argument("--wall-edge-thresh", type=float, default=0.005, help="Limiar de densidade de bordas para detectar parede frontal (padrão 0.005)")
    parser.add_argument("--wall-std-thresh", type=float, default=18.0, help="Limiar de contraste (desvio-padrão) para parede frontal (padrão 18.0)")
    parser.add_argument("--reverse-s", type=float, default=0.45, help="Tempo de ré em segundos antes de virar no desvio (padrão 0.45)")
    parser.add_argument("--min-turn-s", type=float, default=0.55, help="Tempo mínimo de giro em curvas/obstáculos centrais (padrão 0.55)")
    parser.add_argument("--max-turn-s", type=float, default=2.2, help="Tempo máximo de giro até liberar o corredor (padrão 2.2)")
    parser.add_argument("--confirm-frames", type=int, default=2, help="Frames consecutivos para confirmar obstáculo ou saída de curva (padrão 2)")
    parser.add_argument("--prefer-turn", choices=["auto", "left", "right"], default="auto", help="Direção de desempate nas curvas do circuito (auto, left ou right)")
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
    )
    if args.cam_url:
        engine.cam_url_explicit = True

    cam_reader = threading.Thread(target=engine.camera_reader_loop, daemon=True)
    cam_reader.start()

    worker = threading.Thread(target=engine.run_loop, daemon=True)
    worker.start()

    local_ip = _get_local_ip()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(engine))
    print(f"[HTTP] Servidor autônomo YOLO pronto!")
    print(f"[HTTP] ► Cole na interface web  : http://{local_ip}:{args.port}  (campo 'Servidor YOLO')")
    print(f"[HTTP] ► Conectando ao robô em  : {args.robot_url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrando modo autônomo...")
        engine.stop_event.set()
        engine.stop(notify_robot=True)
        server.shutdown()


if __name__ == "__main__":
    main()
