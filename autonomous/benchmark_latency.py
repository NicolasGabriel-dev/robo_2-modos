"""Benchmark de tempo de resposta e atraso na decisão do modo autônomo."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import statistics
import threading
import time
from typing import Callable, Dict, List
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw
import torch
import torchvision

from avoidance import AvoidanceController, Detection, analyze_detections


def percentile(values: List[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def summarize(name: str, samples_ms: List[float]) -> Dict[str, float]:
    return {
        "name": name,
        "count": len(samples_ms),
        "min_ms": min(samples_ms),
        "avg_ms": statistics.mean(samples_ms),
        "p95_ms": percentile(samples_ms, 95),
        "max_ms": max(samples_ms),
    }


def make_synthetic_jpeg(width: int = 320, height: int = 240, quality: int = 80) -> bytes:
    img = Image.new("RGB", (width, height), (28, 36, 48))
    draw = ImageDraw.Draw(img)
    draw.rectangle([210, 80, 305, 225], fill=(210, 70, 60))
    draw.rectangle([125, 100, 195, 210], fill=(80, 160, 220))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def bench_decision_logic(iterations: int = 5000) -> List[Dict[str, float]]:
    scenarios = {
        "caminho_livre_0_objs": [],
        "obstaculo_direita_1_obj": [Detection("chair", 0.85, 225, 80, 310, 220)],
        "obstaculo_centro_5_objs": [
            Detection("bottle", 0.82, 120, 90, 200, 210),
            Detection("couch", 0.78, 220, 60, 315, 220),
            Detection("person", 0.65, 20, 40, 65, 140),
            Detection("cup", 0.50, 145, 20, 160, 40),
            Detection("book", 0.42, 260, 30, 290, 70),
        ],
    }

    results: List[Dict[str, float]] = []
    for name, dets in scenarios.items():
        ctrl = AvoidanceController()
        samples_ms: List[float] = []
        t_sim = 100.0
        for _ in range(iterations):
            t0 = time.perf_counter()
            decision = analyze_detections(dets, 320, 240)
            ctrl.step(decision, now=t_sim)
            t1 = time.perf_counter()
            samples_ms.append((t1 - t0) * 1000.0)
            t_sim += 0.05
        results.append(summarize(name, samples_ms))
    return results


def bench_state_machine_reaction_delay() -> Dict[str, object]:
    """Verifica quantos ciclos/ms levam entre aparição do obstáculo e mudança de comando."""
    ctrl = AvoidanceController(min_turn_s=0.45, max_turn_s=1.15, clear_forward_s=0.55, advance_recheck_grace_s=0.15)
    clear = analyze_detections([], 320, 240)
    right_obs = analyze_detections([Detection("chair", 0.9, 220, 85, 310, 220)], 320, 240)
    center_obs = analyze_detections([Detection("person", 0.9, 115, 70, 205, 225)], 320, 240)

    # 1) Em CRUISE, obstáculo aparece no frame 1 -> atraso = 0 frames extras
    t0 = 10.0
    a0, _, _ = ctrl.step(clear, now=t0)
    t_detect = 10.125
    a1, phase1, _ = ctrl.step(right_obs, now=t_detect)

    # 2) Durante AVOID_TURN -> retoma AVOID_ADVANCE ao completar min_turn_s (0.45s) e caminho livre
    a2, phase2, _ = ctrl.step(clear, now=t_detect + 0.46)

    # 3) Em AVOID_ADVANCE, novo obstáculo central dentro da janela de graça (0.15s) aguarda até >= 0.15s
    a3_early, phase3_early, _ = ctrl.step(center_obs, now=t_detect + 0.46 + 0.05)
    a3_after_grace, phase3_after, _ = ctrl.step(center_obs, now=t_detect + 0.46 + 0.16)

    return {
        "cruise_initial": a0,
        "cruise_on_obstacle_frame": (a1, phase1),
        "cruise_extra_frames_delay": 0 if a1 == "left" else 1,
        "after_min_turn": (a2, phase2),
        "during_advance_grace_0.05s": (a3_early, phase3_early),
        "after_advance_grace_0.16s": (a3_after_grace, phase3_after),
        "advance_recheck_grace_ms": ctrl.advance_recheck_grace_s * 1000.0,
    }


def bench_end_to_end_pipeline(frames: int = 30) -> Dict[str, object]:
    sample_jpeg = make_synthetic_jpeg(320, 240)
    has_ultralytics = bool(importlib.util.find_spec("ultralytics")) and bool(importlib.util.find_spec("cv2"))
    detector_mode = "ultralytics_yolo" if has_ultralytics else "torchvision_mobilenet_v3_small_proxy"

    if has_ultralytics:
        from ultralytics import YOLO  # type: ignore

        model = YOLO("yolov8n.pt")
        _ = model.predict(Image.open(io.BytesIO(sample_jpeg)), verbose=False)
        infer_fn: Callable[[Image.Image], List[Detection]] = lambda im: [
            Detection(
                str(r.names.get(int(b.cls[0].item()), "obj")),
                float(b.conf[0].item()),
                *[float(v) for v in b.xyxy[0].tolist()],
            )
            for r in model.predict(im, verbose=False, conf=0.35)
            for b in (r.boxes or [])
        ]
    else:
        import numpy as np

        torch.set_num_threads(min(4, torch.get_num_threads()))
        backbone = torchvision.models.mobilenet_v3_small(weights=None).eval()
        with torch.no_grad():
            _ = backbone(torch.zeros(1, 3, 240, 320))

        def infer_fn(im: Image.Image) -> List[Detection]:
            arr = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            with torch.no_grad():
                _ = backbone(arr)
            return [Detection("obstacle", 0.88, 210.0, 80.0, 305.0, 225.0)]

    # Tenta loopback HTTP local; se bloqueado por sandbox, mede em memória sem socket
    srv = None
    port = 0
    use_http = False
    try:
        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path.startswith("/capture"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(sample_jpeg)))
                    self.end_headers()
                    self.wfile.write(sample_jpeg)
                    return
                if self.path.startswith("/group"):
                    body = b'{"ok":true}'
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with urlopen(Request(f"http://127.0.0.1:{port}/capture"), timeout=1.0) as resp:
            _ = resp.read()
        use_http = True
    except OSError:
        use_http = False
        if srv is not None:
            srv.shutdown()
            srv.server_close()
            srv = None

    cap_ms: List[float] = []
    inf_ms: List[float] = []
    dec_ms: List[float] = []
    mot_ms: List[float] = []
    tot_ms: List[float] = []

    try:
        ctrl = AvoidanceController()
        for idx in range(frames):
            t0 = time.perf_counter()
            if use_http:
                with urlopen(Request(f"http://127.0.0.1:{port}/capture"), timeout=2.0) as resp:
                    raw = resp.read()
            else:
                raw = sample_jpeg
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            t1 = time.perf_counter()

            dets = infer_fn(im)
            t2 = time.perf_counter()

            decision = analyze_detections(dets, im.width, im.height)
            action, _, _ = ctrl.step(decision, now=100.0 + idx * 0.05)
            t3 = time.perf_counter()

            if use_http:
                with urlopen(Request(f"http://127.0.0.1:{port}/group?mode={action}&speed=180&source=auto"), timeout=2.0) as resp:
                    _ = resp.read()
            else:
                _ = f"/group?mode={action}&speed=180&source=auto".encode("ascii")
            t4 = time.perf_counter()

            cap_ms.append((t1 - t0) * 1000.0)
            inf_ms.append((t2 - t1) * 1000.0)
            dec_ms.append((t3 - t2) * 1000.0)
            mot_ms.append((t4 - t3) * 1000.0)
            tot_ms.append((t4 - t0) * 1000.0)
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()

    return {
        "detector_mode": detector_mode,
        "transport": "http_loopback" if use_http else "in_memory_no_socket",
        "jpeg_bytes": len(sample_jpeg),
        "stages": [
            summarize("capture_plus_jpeg_decode", cap_ms),
            summarize("vision_inference", inf_ms),
            summarize("avoidance_decision", dec_ms),
            summarize("motor_command_dispatch", mot_ms),
            summarize("end_to_end_reaction", tot_ms),
        ],
    }


def main() -> None:
    print("=== 1. Latencia pura da logica de decisao (5000 iteracoes) ===")
    for s in bench_decision_logic(5000):
        print(
            f"  {s['name']}: min={s['min_ms']:.4f} ms | avg={s['avg_ms']:.4f} ms | "
            f"p95={s['p95_ms']:.4f} ms | max={s['max_ms']:.4f} ms"
        )

    print("\n=== 2. Atraso de transicao na maquina de estados ===")
    sm = bench_state_machine_reaction_delay()
    for k, v in sm.items():
        print(f"  {k}: {v}")

    print("\n=== 3. Latencia do pipeline (JPEG QVGA + inferencia CPU + decisao + comando) ===")
    e2e = bench_end_to_end_pipeline(30)
    print(f"  detector_mode: {e2e['detector_mode']} | transport: {e2e['transport']} | frame_jpeg: {e2e['jpeg_bytes']} B")
    for s in e2e["stages"]:
        print(
            f"  {s['name']}: min={s['min_ms']:.2f} ms | avg={s['avg_ms']:.2f} ms | "
            f"p95={s['p95_ms']:.2f} ms | max={s['max_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()
