#include <Arduino.h>
#include <WiFi.h>
#include <ESPAsyncWebServer.h>

#if __has_include(<esp_arduino_version.h>)
#include <esp_arduino_version.h>
#else
#define ESP_ARDUINO_VERSION_MAJOR 2
#endif

namespace {

constexpr uint8_t PIN_STBY = 14;
constexpr uint32_t PWM_FREQUENCY = 1000;
constexpr uint8_t PWM_RESOLUTION = 8;
constexpr uint32_t FAILSAFE_TIMEOUT_MS = 5000;
constexpr uint32_t MIN_COMMAND_TTL_MS = 150;
constexpr uint32_t BRAKE_PULSE_MS = 120;
constexpr char AP_SSID[] = "Teste-Motores-ESP32";
constexpr char AP_PASSWORD[] = "12345678";

enum class MotorSide : uint8_t { Left, Right };

struct Motor {
  char id;
  const char *name;
  uint8_t pwmPin;
  uint8_t in1Pin;
  uint8_t in2Pin;
  uint8_t pwmChannel;
  bool inverted;
  MotorSide side;
};

Motor motors[] = {
    {'A', "Traseiro Direito", 25, 26, 27, 0, false, MotorSide::Right},
    {'B', "Traseiro Esquerdo", 33, 32, 13, 1, false, MotorSide::Left},
    {'C', "Dianteiro Direito", 18, 19, 21, 2, true, MotorSide::Right},
    {'D', "Dianteiro Esquerdo", 4, 22, 23, 3, false, MotorSide::Left},
};
constexpr size_t MOTOR_COUNT = sizeof(motors) / sizeof(motors[0]);

AsyncWebServer server(80);
SemaphoreHandle_t motorMutex = nullptr;
bool motorActive[MOTOR_COUNT] = {};
bool pwmReady = true;
bool autonomousActive = false;
bool brakeEngaged = false;
uint32_t brakeStartedAt = 0;
uint32_t lastMotorCommandAt = 0;
uint32_t activeCommandTimeoutMs = FAILSAFE_TIMEOUT_MS;
String cameraIp;
String yoloUrl;

const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no, viewport-fit=cover">
  <meta name="theme-color" content="#070b10">
  <title>Cockpit FPV · Robô ESP32</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #070b10;
      --surface: #0f1621;
      --glass: rgba(10, 15, 23, 0.76);
      --glass-strong: rgba(10, 15, 23, 0.92);
      --border: rgba(148, 178, 214, 0.22);
      --border-hi: rgba(56, 189, 248, 0.65);
      --cyan: #38bdf8;
      --cyan-soft: rgba(56, 189, 248, 0.20);
      --emerald: #10b981;
      --amber: #f59e0b;
      --crimson: #e11d48;
      --text: #edf3fa;
      --muted: #93a4bc;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    html, body {
      margin: 0; padding: 0; width: 100%; height: 100dvh; overflow: hidden;
      background: var(--bg); color: var(--text);
      user-select: none; -webkit-user-select: none; touch-action: none;
    }
    [hidden] { display: none !important; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }

    /* ===== FULL-SCREEN FPV STAGE ===== */
    .cockpit {
      position: relative; width: 100%; height: 100dvh; overflow: hidden;
      background: radial-gradient(circle at 50% 45%, #111927 0%, #06090e 100%);
    }
    .stage {
      position: absolute; inset: 0; display: grid; place-items: center; overflow: hidden;
    }
    #fpv-feed {
      width: 100%; height: 100%; object-fit: contain; display: block;
      background: #06090e;
    }
    .fpv-placeholder {
      position: absolute; inset: 0; display: flex; flex-direction: column;
      align-items: center; justify-content: center; gap: 10px; padding: 70px 24px 110px;
      text-align: center; color: var(--muted); pointer-events: auto;
    }
    .fpv-placeholder svg { width: 38px; height: 38px; opacity: .55; color: var(--cyan); }
    .fpv-placeholder-title { font-size: .95rem; font-weight: 700; color: var(--text); }
    .fpv-placeholder-sub { font-size: .78rem; max-width: 360px; line-height: 1.45; }
    .ghost-btn {
      padding: 7px 14px; border-radius: 999px; border: 1px solid var(--border);
      background: var(--glass); color: var(--text); font-size: .78rem; font-weight: 600;
      cursor: pointer; backdrop-filter: blur(8px);
    }
    .ghost-btn:active { border-color: var(--cyan); color: var(--cyan); }

    /* ===== DRONE RETICLE OVERLAY ===== */
    .fpv-reticle {
      position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 2;
    }
    .fpv-reticle .manual-only { transition: opacity .2s ease; }
    .cockpit.is-auto .fpv-reticle .manual-only { opacity: 0; }

    /* ===== TOP TACTICAL BAR ===== */
    .topbar {
      position: absolute; top: 0; left: 0; right: 0; z-index: 10;
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      padding: max(6px, env(safe-area-inset-top)) max(10px, env(safe-area-inset-right)) 6px max(10px, env(safe-area-inset-left));
      background: linear-gradient(180deg, rgba(6, 10, 16, 0.90) 0%, rgba(6, 10, 16, 0.62) 78%, rgba(6, 10, 16, 0) 100%);
    }
    .bar-group { display: flex; align-items: center; gap: 6px; min-width: 0; }
    .telemetry-chip {
      display: inline-flex; align-items: center; gap: 5px; height: 30px; padding: 0 9px;
      border-radius: 999px; border: 1px solid var(--border); background: var(--glass);
      backdrop-filter: blur(10px); font-size: .73rem; font-weight: 700; color: var(--text);
      white-space: nowrap;
    }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: #64748b; flex-shrink: 0; }
    .dot.online { background: var(--emerald); box-shadow: 0 0 8px rgba(16, 185, 129, .7); }
    .dot.offline { background: var(--crimson); }
    .dot.live { background: #f43f5e; box-shadow: 0 0 8px rgba(244, 63, 94, .8); }

    .mode-switch {
      display: inline-flex; padding: 3px; border-radius: 999px;
      border: 1px solid var(--border); background: var(--glass-strong);
      backdrop-filter: blur(12px);
    }
    .mode-tab {
      border: 0; border-radius: 999px; padding: 5px 12px; background: transparent;
      color: var(--muted); font-size: .74rem; font-weight: 800; letter-spacing: .04em;
      cursor: pointer; white-space: nowrap; transition: background .15s ease, color .15s ease;
    }
    .mode-tab.active {
      background: var(--cyan-soft); color: #e0f6ff; box-shadow: inset 0 0 0 1px var(--border-hi);
    }

    .icon-btn {
      width: 32px; height: 32px; display: grid; place-items: center; padding: 0;
      border-radius: 9px; border: 1px solid var(--border); background: var(--glass);
      color: var(--text); cursor: pointer; backdrop-filter: blur(10px);
    }
    .icon-btn svg { width: 17px; height: 17px; }
    .icon-btn.is-off { opacity: .5; }
    .icon-btn:active { border-color: var(--cyan); color: var(--cyan); }

    .stop-kill {
      height: 32px; padding: 0 14px; border: 0; border-radius: 9px;
      background: var(--crimson); color: #fff; font-size: .76rem; font-weight: 900;
      letter-spacing: .06em; cursor: pointer; box-shadow: 0 4px 14px rgba(225, 29, 72, .38);
      white-space: nowrap;
    }
    .stop-kill:active { background: #be123c; transform: scale(.96); }

    /* ===== PORTRAIT ROTATE HINT (NON-BLOCKING) ===== */
    .rotate-hint {
      display: none; position: absolute; top: 48px; left: 10px; right: 10px; z-index: 9;
      align-items: center; justify-content: space-between; gap: 8px;
      padding: 7px 12px; border-radius: 11px; border: 1px solid rgba(56, 189, 248, .35);
      background: rgba(11, 22, 36, 0.88); backdrop-filter: blur(10px);
      font-size: .75rem; color: #bae6fd;
    }
    .rotate-hint button {
      border: 1px solid var(--border-hi); background: var(--cyan-soft); color: #e0f6ff;
      border-radius: 7px; padding: 4px 9px; font-size: .72rem; font-weight: 700; cursor: pointer;
      white-space: nowrap;
    }
    @media (orientation: portrait) and (max-width: 720px) {
      .rotate-hint { display: flex; }
      .telemetry-chip.hide-sm { display: none; }
    }

    /* ===== MANUAL FPV DUAL-THUMB COCKPIT ===== */
    #manual-hud { position: absolute; inset: 0; pointer-events: none; z-index: 6; }

    .thumb-left {
      position: absolute;
      left: max(14px, env(safe-area-inset-left));
      bottom: max(14px, env(safe-area-inset-bottom));
      display: flex; align-items: stretch; gap: 10px; pointer-events: auto;
    }
    .throttle-col { display: flex; flex-direction: column; gap: 8px; }

    .thumb-right {
      position: absolute;
      right: max(14px, env(safe-area-inset-right));
      bottom: max(14px, env(safe-area-inset-bottom));
      display: flex; align-items: center; gap: 8px; pointer-events: auto;
    }

    .flight-btn {
      width: clamp(72px, 11vw, 94px);
      height: clamp(58px, 14dvh, 76px);
      display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 3px;
      border-radius: 16px; border: 1px solid var(--border);
      background: var(--glass); backdrop-filter: blur(10px);
      color: var(--text); font-size: .72rem; font-weight: 800; letter-spacing: .05em;
      cursor: pointer; touch-action: none;
      transition: transform .07s ease, background .1s ease, border-color .1s ease, box-shadow .1s ease;
    }
    .flight-btn svg { width: 20px; height: 20px; pointer-events: none; }
    .flight-btn.steer-btn {
      height: clamp(66px, 17dvh, 88px);
      width: clamp(68px, 10.5vw, 90px);
    }
    .flight-btn.is-active, .flight-btn:active {
      background: rgba(56, 189, 248, 0.28);
      border-color: var(--cyan);
      color: #ffffff;
      box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.28);
      transform: scale(.96);
    }

    /* Vertical PWM Gauge next to Left Thumb */
    .pwm-gauge {
      width: 14px; border-radius: 999px; border: 1px solid var(--border);
      background: var(--glass); padding: 2px; display: flex; flex-direction: column;
      justify-content: flex-end; overflow: hidden; cursor: pointer;
    }
    .pwm-gauge-fill {
      width: 100%; border-radius: 999px;
      background: linear-gradient(180deg, var(--cyan) 0%, #0284c7 100%);
      transition: height .12s ease;
    }

    /* Bottom-Center Manual Dock (Presets + Telemetry) */
    .center-dock {
      position: absolute; left: 50%; transform: translateX(-50%);
      bottom: max(12px, env(safe-area-inset-bottom));
      display: flex; flex-direction: column; align-items: center; gap: 5px;
      padding: 7px 12px; border-radius: 14px; border: 1px solid var(--border);
      background: var(--glass-strong); backdrop-filter: blur(12px);
      pointer-events: auto; max-width: calc(100vw - 340px);
    }
    .preset-row { display: flex; align-items: center; gap: 5px; }
    .preset-btn {
      border: 1px solid var(--border); border-radius: 999px; padding: 3px 10px;
      background: rgba(255, 255, 255, 0.04); color: var(--muted);
      font-size: .72rem; font-weight: 800; cursor: pointer;
    }
    .preset-btn.active {
      background: var(--cyan); border-color: var(--cyan); color: #04131f;
    }
    .drive-readout {
      font-size: .72rem; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 100%;
    }
    .drive-readout strong { color: var(--text); }

    @media (orientation: portrait) and (max-width: 720px) {
      .center-dock { bottom: auto; top: 96px; max-width: calc(100vw - 24px); }
      .flight-btn { width: 74px; height: 58px; }
      .flight-btn.steer-btn { width: 66px; height: 74px; }
    }

    /* ===== AUTONOMOUS COCKPIT OVERLAY ===== */
    #auto-hud { position: absolute; inset: 0; pointer-events: none; z-index: 6; }

    .auto-pill {
      position: absolute; top: max(48px, calc(env(safe-area-inset-top) + 42px));
      left: 50%; transform: translateX(-50%);
      display: inline-flex; align-items: center; gap: 8px;
      padding: 5px 12px; border-radius: 999px; border: 1px solid var(--border);
      background: var(--glass-strong); backdrop-filter: blur(12px);
      max-width: calc(100vw - 28px); pointer-events: auto;
    }
    .phase-badge {
      padding: 2px 9px; border-radius: 999px; font-size: .70rem; font-weight: 900;
      letter-spacing: .04em; text-transform: uppercase;
      background: rgba(16, 185, 129, 0.22); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, .5);
      white-space: nowrap;
    }
    .phase-badge.warn { background: rgba(245, 158, 11, 0.22); color: #fcd34d; border-color: rgba(245, 158, 11, .55); }
    .phase-badge.danger { background: rgba(225, 29, 72, 0.25); color: #fda4af; border-color: rgba(225, 29, 72, .55); }
    .auto-pill-text {
      font-size: .74rem; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }

    .auto-dock {
      position: absolute; left: 50%; transform: translateX(-50%);
      bottom: max(10px, env(safe-area-inset-bottom));
      display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 8px;
      padding: 7px 11px; border-radius: 15px; border: 1px solid var(--border);
      background: var(--glass-strong); backdrop-filter: blur(14px);
      max-width: calc(100vw - 24px); pointer-events: auto;
    }
    .beh-switch {
      display: inline-flex; padding: 2px; border-radius: 999px;
      border: 1px solid var(--border); background: rgba(255, 255, 255, 0.04);
    }
    .beh-btn {
      border: 0; border-radius: 999px; padding: 5px 11px; background: transparent;
      color: var(--muted); font-size: .74rem; font-weight: 800; cursor: pointer; white-space: nowrap;
    }
    .beh-btn.active { background: var(--cyan); color: #04131f; }

    .chip-row { display: flex; align-items: center; flex-wrap: wrap; gap: 5px; }
    .target-chip {
      border: 1px solid var(--border); border-radius: 999px; padding: 4px 10px;
      background: rgba(255, 255, 255, 0.04); color: var(--text);
      font-size: .73rem; font-weight: 700; cursor: pointer; white-space: nowrap;
    }
    .target-chip.active {
      background: var(--amber); border-color: var(--amber); color: #1a1002; font-weight: 800;
    }
    .search-toggle {
      display: inline-flex; align-items: center; gap: 6px; padding: 4px 9px;
      border-radius: 999px; border: 1px solid var(--border); background: rgba(255, 255, 255, 0.03);
      font-size: .72rem; color: var(--muted); cursor: pointer; white-space: nowrap;
    }
    .search-toggle input { accent-color: var(--cyan); width: 14px; height: 14px; margin: 0; }
    .auto-objs-inline { font-size: .72rem; color: var(--muted); white-space: nowrap; max-width: 240px; overflow: hidden; text-overflow: ellipsis; }

    /* ===== SLIDE-OVER DIAGNOSTICS & SETTINGS DRAWER ===== */
    .drawer-backdrop {
      position: fixed; inset: 0; z-index: 20; background: rgba(3, 6, 11, 0.65);
      backdrop-filter: blur(4px);
    }
    .drawer {
      position: fixed; top: 0; right: 0; bottom: 0; z-index: 21;
      width: min(360px, 92vw); background: #0c121c; border-left: 1px solid var(--border);
      display: flex; flex-direction: column; overflow: hidden;
      box-shadow: -12px 0 36px rgba(0, 0, 0, 0.55);
    }
    .drawer-head {
      display: flex; align-items: center; justify-content: space-between;
      padding: max(12px, env(safe-area-inset-top)) 14px 12px;
      border-bottom: 1px solid var(--border);
    }
    .drawer-head h2 { margin: 0; font-size: .95rem; font-weight: 800; }
    .drawer-body {
      flex: 1; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 14px;
      touch-action: pan-y;
    }
    .card {
      padding: 12px; border-radius: 12px; border: 1px solid var(--border); background: var(--surface);
    }
    .card h3 {
      margin: 0 0 8px; font-size: .78rem; font-weight: 800; letter-spacing: .04em;
      text-transform: uppercase; color: var(--muted);
    }
    .slider-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
    input[type="range"] { width: 100%; accent-color: var(--cyan); margin: 4px 0; }
    .field { display: grid; gap: 4px; margin-bottom: 8px; font-size: .75rem; color: var(--muted); }
    .field:last-child { margin-bottom: 0; }
    .field input {
      width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
      background: #070b10; color: var(--text); font-size: .8rem;
      user-select: text; -webkit-user-select: text;
    }
    .motor-list { display: grid; gap: 8px; }
    .motor-row {
      padding: 9px; border-radius: 10px; border: 1px solid rgba(148, 178, 214, 0.14);
      background: #0a1019;
    }
    .motor-row-top {
      display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 7px;
      font-size: .8rem; font-weight: 700;
    }
    .motor-row-top span { font-size: .7rem; color: var(--muted); font-weight: 500; }
    .actions { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }
    .actions button, .group-grid button {
      min-height: 36px; border-radius: 8px; border: 1px solid var(--border);
      background: #162030; color: var(--text); font-size: .76rem; font-weight: 700; cursor: pointer;
    }
    .actions button.fwd { border-color: rgba(16, 185, 129, .45); background: rgba(16, 185, 129, .14); }
    .actions button.rev { border-color: rgba(245, 158, 11, .45); background: rgba(245, 158, 11, .14); }
    .actions button.stp { color: #fda4af; }
    .group-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
    .drawer-foot {
      padding: 10px 14px max(10px, env(safe-area-inset-bottom));
      border-top: 1px solid var(--border); font-size: .72rem; color: var(--muted); line-height: 1.4;
    }
  </style>
</head>
<body>
  <div class="cockpit" id="cockpit">
    <!-- TOP TACTICAL BAR -->
    <header class="topbar">
      <div class="bar-group">
        <span class="telemetry-chip" title="Conexão ESP32 Motores">
          <span id="status-dot" class="dot"></span>
          <span id="connection">ESP32</span>
        </span>
        <span class="telemetry-chip hide-sm" id="cam-chip">
          <span id="cam-dot" class="dot"></span>
          <span id="cam-label" class="mono">SEM CAM</span>
        </span>
        <span class="telemetry-chip mono hide-sm">PWM <span id="pwm-top">155</span></span>
      </div>

      <nav class="mode-switch" aria-label="Modo de operação">
        <button type="button" class="mode-tab active" id="tab-manual">MANUAL FPV</button>
        <button type="button" class="mode-tab" id="tab-auto">AUTÔNOMO</button>
      </nav>

      <div class="bar-group">
        <button type="button" class="icon-btn" id="toggle-cam" title="Ligar/pausar vídeo FPV" aria-label="Alternar vídeo">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
        </button>
        <button type="button" class="icon-btn" id="btn-fullscreen" title="Tela cheia horizontal" aria-label="Tela cheia">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"/></svg>
        </button>
        <button type="button" class="icon-btn" id="open-drawer" title="Configurações e Diagnóstico" aria-label="Configurações">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.01a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.01a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.01a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
        </button>
        <button type="button" class="stop-kill" id="stop-all">PARAR</button>
      </div>
    </header>

    <!-- PORTRAIT HINT (ONLY ON VERTICAL PHONE) -->
    <div class="rotate-hint" id="rotate-hint">
      <span>Deite o celular para o modo Cockpit FPV</span>
      <button type="button" id="btn-landscape">Tela cheia</button>
    </div>

    <!-- FULL-BLEED FPV CAMERA STAGE -->
    <main class="stage">
      <img id="fpv-feed" alt="Visão da câmera FPV do robô" hidden>
      <div class="fpv-placeholder" id="fpv-placeholder">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
        <div class="fpv-placeholder-title" id="fpv-title">Aguardando sinal FPV</div>
        <div class="fpv-placeholder-sub" id="fpv-sub">Conectando à ESP32-CAM automaticamente… Você já pode pilotar normalmente.</div>
        <button type="button" class="ghost-btn" id="open-net-btn">Configurar Câmera / YOLO</button>
      </div>

      <!-- CRISP DRONE HUD RETICLE SVG -->
      <svg class="fpv-reticle" viewBox="0 0 1000 562" preserveAspectRatio="none" aria-hidden="true">
        <!-- Corner viewfinder brackets -->
        <g stroke="rgba(237,243,250,0.45)" stroke-width="2" fill="none">
          <path d="M26 78 L26 56 L52 56"/>
          <path d="M974 78 L974 56 L948 56"/>
          <path d="M26 484 L26 506 L52 506"/>
          <path d="M974 484 L974 506 L948 506"/>
        </g>
        <!-- Manual FPV perspective floor guide + crosshair -->
        <g class="manual-only">
          <g stroke="rgba(56,189,248,0.42)" stroke-width="1.6" fill="none">
            <path d="M315 538 L425 322"/>
            <path d="M685 538 L575 322"/>
            <line x1="355" y1="460" x2="645" y2="460" stroke-opacity="0.32" stroke-dasharray="8 8"/>
            <line x1="392" y1="388" x2="608" y2="388" stroke-opacity="0.28" stroke-dasharray="6 8"/>
          </g>
          <g stroke="rgba(237,243,250,0.62)" stroke-width="1.5">
            <line x1="485" y1="281" x2="495" y2="281"/>
            <line x1="505" y1="281" x2="515" y2="281"/>
            <line x1="500" y1="266" x2="500" y2="276"/>
            <line x1="500" y1="286" x2="500" y2="296"/>
          </g>
        </g>
      </svg>
    </main>

    <!-- MANUAL FPV DUAL-THUMB OVERLAY -->
    <section id="manual-hud" aria-label="Controle manual FPV">
      <div class="thumb-left">
        <div class="throttle-col">
          <button type="button" class="flight-btn" data-axis="up" aria-label="Frente" title="Frente (W ou ↑)">
            <svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 5l-7 8h4.5v6h5v-6H19z"/></svg>
            <span>FRENTE</span>
          </button>
          <button type="button" class="flight-btn" data-axis="down" aria-label="Ré" title="Ré (S ou ↓)">
            <svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 19l7-8h-4.5V5h-5v6H5z"/></svg>
            <span>RÉ</span>
          </button>
        </div>
        <div class="pwm-gauge" id="pwm-gauge" title="Toque para ajustar potência">
          <div class="pwm-gauge-fill" id="pwm-gauge-fill" style="height: 61%;"></div>
        </div>
      </div>

      <div class="center-dock">
        <div class="preset-row" role="group" aria-label="Potência rápida">
          <button type="button" class="preset-btn mono" data-preset="120">120</button>
          <button type="button" class="preset-btn mono active" data-preset="155">155</button>
          <button type="button" class="preset-btn mono" data-preset="210">210</button>
        </div>
        <div class="drive-readout mono" id="manual-readout">E: 0 · D: 0 · <strong>Parado</strong></div>
      </div>

      <div class="thumb-right">
        <button type="button" class="flight-btn steer-btn" data-axis="left" aria-label="Esquerda" title="Esquerda (A ou ←)">
          <svg viewBox="0 0 24 24" fill="currentColor"><path d="M5 12l8-7v4.5h6v5h-6V19z"/></svg>
          <span>ESQ</span>
        </button>
        <button type="button" class="flight-btn steer-btn" data-axis="right" aria-label="Direita" title="Direita (D ou →)">
          <svg viewBox="0 0 24 24" fill="currentColor"><path d="M19 12l-8 7v-4.5H5v-5h6V5z"/></svg>
          <span>DIR</span>
        </button>
      </div>
    </section>

    <!-- AUTONOMOUS COCKPIT OVERLAY -->
    <section id="auto-hud" aria-label="Controle autônomo IA" hidden>
      <div class="auto-pill">
        <span class="phase-badge" id="auto-badge">INICIANDO</span>
        <span class="auto-pill-text mono" id="auto-decision">Ativando visão autônoma…</span>
      </div>

      <div class="auto-dock">
        <div class="beh-switch" role="group" aria-label="Comportamento">
          <button type="button" class="beh-btn active" data-beh="explore">Explorar</button>
          <button type="button" class="beh-btn" data-beh="follow">Seguir Alvo</button>
        </div>

        <div class="chip-row" id="target-chips" hidden>
          <button type="button" class="target-chip active" data-target="person">Pessoa</button>
          <button type="button" class="target-chip" data-target="vehicle">Carro</button>
          <button type="button" class="target-chip" data-target="bottle">Garrafa</button>
          <button type="button" class="target-chip" data-target="ball">Bola</button>
          <button type="button" class="target-chip" data-target="any">Qualquer</button>
          <label class="search-toggle">
            <input type="checkbox" id="live-search-lost">
            Buscar
          </label>
        </div>

        <span class="auto-objs-inline mono" id="auto-objects">Objetos: nenhum</span>
      </div>
    </section>

    <!-- SLIDE-OVER SETTINGS & MOTOR DIAGNOSTICS DRAWER -->
    <div class="drawer-backdrop" id="drawer-backdrop" hidden></div>
    <aside class="drawer" id="drawer" aria-label="Configurações e diagnóstico" hidden>
      <div class="drawer-head">
        <h2>Configurações &amp; Motores</h2>
        <button type="button" class="icon-btn" id="close-drawer" aria-label="Fechar">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
        </button>
      </div>
      <div class="drawer-body">
        <div class="card">
          <div class="slider-head">
            <h3 style="margin:0">Potência global (PWM)</h3>
            <output class="mono" id="speed-value" style="color:var(--cyan);font-weight:800;">155</output>
          </div>
          <input id="speed" type="range" min="0" max="255" value="155">
        </div>

        <div class="card">
          <h3>Conexão (YOLO &amp; Câmera)</h3>
          <label class="field">
            Servidor YOLO (PC)
            <input id="yolo-url-input" class="mono" type="url" placeholder="http://192.168.4.3:8000">
          </label>
          <label class="field">
            ESP32-CAM (deixe em branco p/ auto)
            <input id="cam-url-input" class="mono" type="url" placeholder="http://192.168.4.2">
          </label>
          <div id="auto-ready-hint" class="mono" style="font-size:.72rem;color:var(--muted);margin-top:6px;">Verificando dispositivos…</div>
        </div>

        <div class="card">
          <h3>Diagnóstico Individual (A–D)</h3>
          <div class="motor-list">
            <div class="motor-row">
              <div class="motor-row-top">Motor A · Traseiro Dir. <span class="mono">25/26/27</span></div>
              <div class="actions">
                <button type="button" class="fwd" data-motor="A" data-dir="1">Frente</button>
                <button type="button" class="stp" data-motor="A" data-dir="0">Parar</button>
                <button type="button" class="rev" data-motor="A" data-dir="-1">Ré</button>
              </div>
            </div>
            <div class="motor-row">
              <div class="motor-row-top">Motor B · Traseiro Esq. <span class="mono">33/32/13</span></div>
              <div class="actions">
                <button type="button" class="fwd" data-motor="B" data-dir="1">Frente</button>
                <button type="button" class="stp" data-motor="B" data-dir="0">Parar</button>
                <button type="button" class="rev" data-motor="B" data-dir="-1">Ré</button>
              </div>
            </div>
            <div class="motor-row">
              <div class="motor-row-top">Motor C · Dianteiro Dir. <span class="mono">18/19/21</span></div>
              <div class="actions">
                <button type="button" class="fwd" data-motor="C" data-dir="1">Frente</button>
                <button type="button" class="stp" data-motor="C" data-dir="0">Parar</button>
                <button type="button" class="rev" data-motor="C" data-dir="-1">Ré</button>
              </div>
            </div>
            <div class="motor-row">
              <div class="motor-row-top">Motor D · Dianteiro Esq. <span class="mono">4/22/23</span></div>
              <div class="actions">
                <button type="button" class="fwd" data-motor="D" data-dir="1">Frente</button>
                <button type="button" class="stp" data-motor="D" data-dir="0">Parar</button>
                <button type="button" class="rev" data-motor="D" data-dir="-1">Ré</button>
              </div>
            </div>
          </div>
        </div>

        <div class="card">
          <h3>Teste de Tração</h3>
          <div class="group-grid">
            <button type="button" data-mode="forward">Todos Frente</button>
            <button type="button" data-mode="reverse">Todos Ré</button>
            <button type="button" data-mode="left">Girar Esquerda</button>
            <button type="button" data-mode="right">Girar Direita</button>
          </div>
        </div>
      </div>
      <div class="drawer-foot">
        <div id="last-request" class="mono">Pronto</div>
        <div>Fail-safe ativo: freio automático por inatividade. Teclado PC: W A S D ou ↑ ↓ ← → (combine duas teclas para curvas).</div>
      </div>
    </aside>
  </div>

  <script>
    const cockpit = document.getElementById('cockpit');
    const speedSlider = document.getElementById('speed');
    const speedValue = document.getElementById('speed-value');
    const pwmTop = document.getElementById('pwm-top');
    const pwmGaugeFill = document.getElementById('pwm-gauge-fill');
    const lastRequest = document.getElementById('last-request');
    const connection = document.getElementById('connection');
    const statusDot = document.getElementById('status-dot');
    const camDot = document.getElementById('cam-dot');
    const camLabel = document.getElementById('cam-label');
    const fpvFeed = document.getElementById('fpv-feed');
    const fpvPlaceholder = document.getElementById('fpv-placeholder');
    const fpvTitle = document.getElementById('fpv-title');
    const fpvSub = document.getElementById('fpv-sub');
    const manualHud = document.getElementById('manual-hud');
    const autoHud = document.getElementById('auto-hud');
    const tabManual = document.getElementById('tab-manual');
    const tabAuto = document.getElementById('tab-auto');
    const manualReadout = document.getElementById('manual-readout');
    const autoBadge = document.getElementById('auto-badge');
    const autoDecision = document.getElementById('auto-decision');
    const autoObjects = document.getElementById('auto-objects');
    const targetChips = document.getElementById('target-chips');
    const liveSearchLost = document.getElementById('live-search-lost');
    const yoloUrlInput = document.getElementById('yolo-url-input');
    const camUrlInput = document.getElementById('cam-url-input');
    const autoReadyHint = document.getElementById('auto-ready-hint');
    const drawer = document.getElementById('drawer');
    const drawerBackdrop = document.getElementById('drawer-backdrop');
    const toggleCamBtn = document.getElementById('toggle-cam');

    let inFlight = false;
    let queuedCommand = null;
    let activeDrive = null;
    let keepAliveTimer = null;
    let autonomousMode = false;
    let manualVideoEnabled = true;
    let frameTimer = null;
    let autoStatusTimer = null;
    let detectedCameraIp = '';
    let detectedYoloUrl = '';
    let currentStreamSrc = '';
    let videoMode = 'stream';
    let currentBehavior = 'explore';
    let currentTarget = 'person';

    // Multi-touch verdadeiro (polegar esquerdo + polegar direito simultâneos) + teclado
    const activePointers = new Map();
    const heldKeys = new Set();

    const DRIVE_VECTORS = {
      forward: { label: 'Frente', l: 1, r: 1 },
      reverse: { label: 'Ré', l: -0.78, r: -0.78 },
      left: { label: 'Esquerda', l: -0.68, r: 0.68 },
      right: { label: 'Direita', l: 0.68, r: -0.68 },
      'forward-left': { label: 'Frente + Esq', l: 0.30, r: 1 },
      'forward-right': { label: 'Frente + Dir', l: 1, r: 0.30 },
      'reverse-left': { label: 'Ré + Esq', l: -0.25, r: -0.78 },
      'reverse-right': { label: 'Ré + Dir', l: -0.78, r: -0.25 }
    };
    const KEY_TO_AXIS = {
      arrowup: 'up', w: 'up',
      arrowdown: 'down', s: 'down',
      arrowleft: 'left', a: 'left',
      arrowright: 'right', d: 'right'
    };

    function setSpeed(val) {
      const clamped = Math.max(0, Math.min(255, parseInt(val, 10) || 0));
      speedSlider.value = String(clamped);
      speedValue.value = String(clamped);
      pwmTop.textContent = String(clamped);
      pwmGaugeFill.style.height = Math.round((clamped / 255) * 100) + '%';
      document.querySelectorAll('[data-preset]').forEach(btn => {
        btn.classList.toggle('active', parseInt(btn.dataset.preset, 10) === clamped);
      });
    }
    setSpeed(155);

    speedSlider.addEventListener('input', () => setSpeed(speedSlider.value));
    speedSlider.addEventListener('change', () => {
      speedSlider.blur();
      if (autonomousMode) pushLiveAutoConfig();
    });

    document.querySelectorAll('[data-preset]').forEach(btn => {
      btn.addEventListener('click', () => {
        setSpeed(btn.dataset.preset);
        if (autonomousMode) pushLiveAutoConfig();
      });
    });

    document.getElementById('pwm-gauge').addEventListener('click', () => {
      const cur = parseInt(speedSlider.value, 10) || 155;
      const next = cur < 140 ? 155 : (cur < 190 ? 210 : 120);
      setSpeed(next);
    });

    function openDrawer() {
      drawer.hidden = false;
      drawerBackdrop.hidden = false;
    }
    function closeDrawer() {
      drawer.hidden = true;
      drawerBackdrop.hidden = true;
    }
    document.getElementById('open-drawer').addEventListener('click', openDrawer);
    document.getElementById('open-net-btn').addEventListener('click', openDrawer);
    document.getElementById('close-drawer').addEventListener('click', closeDrawer);
    drawerBackdrop.addEventListener('click', closeDrawer);

    async function requestLandscapeFullscreen() {
      try {
        if (!document.fullscreenElement && document.documentElement.requestFullscreen) {
          await document.documentElement.requestFullscreen();
        } else if (document.fullscreenElement && document.exitFullscreen) {
          await document.exitFullscreen();
          return;
        }
        if (screen.orientation && screen.orientation.lock) {
          await screen.orientation.lock('landscape');
        }
      } catch (_) {}
    }
    document.getElementById('btn-fullscreen').addEventListener('click', requestLandscapeFullscreen);
    document.getElementById('btn-landscape').addEventListener('click', requestLandscapeFullscreen);

    async function sendUrgentStop(label) {
      queuedCommand = null;
      lastRequest.textContent = 'Enviando: ' + label + '…';
      try {
        const res = await fetch('/stop-all', { cache: 'no-store' });
        if (!res.ok) throw new Error('HTTP ' + res.status);
        lastRequest.textContent = label + ' — OK';
        setConnection(true);
      } catch (err) {
        lastRequest.textContent = 'Falha: ' + label + ' (' + err.message + ')';
        setConnection(false);
      }
    }

    async function sendCommand(url, label) {
      if (url === '/stop-all') return sendUrgentStop(label);
      if (inFlight) {
        queuedCommand = { url, label };
        return;
      }
      inFlight = true;
      lastRequest.textContent = 'Enviando: ' + label + '…';
      try {
        const res = await fetch(url, { cache: 'no-store' });
        const result = await res.json();
        if (!res.ok) throw new Error(result.error || ('HTTP ' + res.status));
        lastRequest.textContent = label + ' — OK';
        setConnection(true);
      } catch (err) {
        lastRequest.textContent = 'Falha: ' + label + ' (' + err.message + ')';
        setConnection(false);
      } finally {
        inFlight = false;
        if (queuedCommand) {
          const next = queuedCommand;
          queuedCommand = null;
          sendCommand(next.url, next.label);
        }
      }
    }

    function setConnection(online) {
      connection.textContent = online ? 'ESP32' : 'OFFLINE';
      statusDot.className = 'dot ' + (online ? 'online' : 'offline');
    }

    function setCamIndicator(live, text) {
      camDot.className = 'dot ' + (live ? 'live' : '');
      camLabel.textContent = text;
    }

    function getActiveAxes() {
      const axes = new Set(heldKeys);
      activePointers.forEach(axis => axes.add(axis));
      return axes;
    }

    function computeCombinedDrive() {
      const axes = getActiveAxes();
      let throttle = 0;
      let steer = 0;
      if (axes.has('up') && !axes.has('down')) throttle = 1;
      else if (axes.has('down') && !axes.has('up')) throttle = -1;
      if (axes.has('right') && !axes.has('left')) steer = 1;
      else if (axes.has('left') && !axes.has('right')) steer = -1;

      if (throttle > 0 && steer < 0) return 'forward-left';
      if (throttle > 0 && steer > 0) return 'forward-right';
      if (throttle < 0 && steer < 0) return 'reverse-left';
      if (throttle < 0 && steer > 0) return 'reverse-right';
      if (throttle > 0) return 'forward';
      if (throttle < 0) return 'reverse';
      if (steer < 0) return 'left';
      if (steer > 0) return 'right';
      return null;
    }

    function buildDriveRequest(mode) {
      const vec = DRIVE_VECTORS[mode];
      if (!vec) return null;
      const spd = parseInt(speedSlider.value, 10) || 0;
      const left = Math.round(spd * vec.l);
      const right = Math.round(spd * vec.r);
      const query = new URLSearchParams({ left: String(left), right: String(right), ttl: '500' });
      return { url: '/drive?' + query.toString(), label: vec.label, left, right };
    }

    function updateFlightHighlights() {
      const axes = getActiveAxes();
      document.querySelectorAll('[data-axis]').forEach(btn => {
        btn.classList.toggle('is-active', axes.has(btn.dataset.axis));
      });
      if (!activeDrive) {
        manualReadout.innerHTML = 'E: 0 · D: 0 · <strong>Parado</strong>';
      } else {
        const req = buildDriveRequest(activeDrive);
        if (req) {
          manualReadout.innerHTML = 'E: ' + req.left + ' · D: ' + req.right + ' · <strong>' + req.label + '</strong>';
        }
      }
    }

    function startKeepAlive() {
      stopKeepAlive();
      keepAliveTimer = setInterval(() => {
        if (!activeDrive || inFlight || queuedCommand) return;
        const req = buildDriveRequest(activeDrive);
        if (req) sendCommand(req.url, 'Manual: ' + req.label);
      }, 220);
    }

    function stopKeepAlive() {
      if (keepAliveTimer !== null) {
        clearInterval(keepAliveTimer);
        keepAliveTimer = null;
      }
    }

    function applyManualInputs() {
      if (autonomousMode) return;
      const mode = computeCombinedDrive();
      if (mode === activeDrive) {
        updateFlightHighlights();
        return;
      }
      activeDrive = mode;
      updateFlightHighlights();
      if (mode) {
        const req = buildDriveRequest(mode);
        if (req) {
          sendCommand(req.url, 'Manual: ' + req.label);
          startKeepAlive();
        }
      } else {
        stopKeepAlive();
        sendCommand('/stop-all', 'Parar');
      }
    }

    function clearManualState() {
      stopKeepAlive();
      activeDrive = null;
      activePointers.clear();
      heldKeys.clear();
      updateFlightHighlights();
    }

    function forceStopAll() {
      clearManualState();
      if (autonomousMode) {
        stopYoloService();
        autoBadge.textContent = 'PARADO';
        autoBadge.className = 'phase-badge danger';
        autoDecision.textContent = 'Parada de emergência acionada';
      }
      sendCommand('/stop-all', 'Parar todos os motores');
    }

    function isMotorHost(url) {
      if (!url) return false;
      try {
        const u = new URL(url.includes('://') ? url : ('http://' + url));
        return u.hostname === window.location.hostname || u.hostname === '192.168.4.1';
      } catch (_) {
        return url.includes('192.168.4.1');
      }
    }

    function resolvedYoloUrl() {
      return (yoloUrlInput.value || detectedYoloUrl || '').trim().replace(/\/+$/, '');
    }

    function resolvedCamUrl() {
      const fallback = detectedCameraIp ? ('http://' + detectedCameraIp) : '';
      let raw = (camUrlInput.value || '').trim();
      if (!raw || isMotorHost(raw)) raw = fallback;
      return raw.replace(/\/+$/, '');
    }

    function resolvedEspStreamUrl(camUrl) {
      if (!camUrl) return '';
      try {
        const u = new URL(camUrl);
        if (!u.port || u.port === '80') u.port = '81';
        u.pathname = '/stream';
        u.search = '';
        return u.toString();
      } catch (_) {
        return camUrl + ':81/stream';
      }
    }

    function stopVideoFeed() {
      if (frameTimer !== null) {
        clearTimeout(frameTimer);
        frameTimer = null;
      }
      fpvFeed.onload = null;
      fpvFeed.onerror = null;
      fpvFeed.hidden = true;
      fpvFeed.removeAttribute('src');
      currentStreamSrc = '';
    }

    function desiredStreamUrl() {
      const yoloUrl = resolvedYoloUrl();
      const camUrl = resolvedCamUrl();
      if (autonomousMode) {
        return yoloUrl ? (yoloUrl + '/stream') : resolvedEspStreamUrl(camUrl);
      }
      if (!manualVideoEnabled) return '';
      // Em Manual FPV: usa stream direto da ESP32-CAM (:81/stream) ou proxy ao vivo do servidor YOLO
      return camUrl ? resolvedEspStreamUrl(camUrl) : (yoloUrl ? (yoloUrl + '/stream') : '');
    }

    function startFpvStream(force) {
      const src = desiredStreamUrl();
      if (!src) {
        stopVideoFeed();
        fpvPlaceholder.hidden = false;
        if (!autonomousMode && !manualVideoEnabled) {
          fpvTitle.textContent = 'Vídeo FPV pausado';
          fpvSub.textContent = 'Toque no ícone de câmera no topo para reativar a visão ao vivo.';
          setCamIndicator(false, 'PAUSADO');
        } else {
          fpvTitle.textContent = 'Aguardando sinal FPV';
          fpvSub.textContent = autonomousMode
            ? 'Inicie autonomous_server.py no PC e ligue a ESP32-CAM.'
            : 'Ligue a ESP32-CAM ou configure o IP em ⚙. Você já pode pilotar normalmente.';
          setCamIndicator(false, 'SEM CAM');
        }
        return;
      }
      if (!force && currentStreamSrc === src && videoMode === 'stream' && !fpvFeed.hidden) return;

      stopVideoFeed();
      currentStreamSrc = src;
      videoMode = 'stream';
      fpvFeed.onload = () => {
        fpvFeed.hidden = false;
        fpvPlaceholder.hidden = true;
        setCamIndicator(true, autonomousMode ? 'IA · LIVE' : 'LIVE · FPV');
      };
      fpvFeed.onerror = () => {
        fpvFeed.onload = null;
        fpvFeed.onerror = null;
        videoMode = 'capture';
        scheduleCapturePoll();
      };
      fpvFeed.src = src;
    }

    function scheduleCapturePoll() {
      if (videoMode !== 'capture') return;
      if (!autonomousMode && !manualVideoEnabled) return;
      frameTimer = setTimeout(loadCaptureFrame, 180);
    }

    function loadCaptureFrame() {
      if (videoMode !== 'capture') return;
      const yoloUrl = resolvedYoloUrl();
      const camUrl = resolvedCamUrl();
      const src = autonomousMode
        ? (yoloUrl ? (yoloUrl + '/capture.jpg?t=' + Date.now()) : (camUrl ? (camUrl + '/capture?t=' + Date.now()) : ''))
        : (camUrl ? (camUrl + '/capture?t=' + Date.now()) : (yoloUrl ? (yoloUrl + '/capture.jpg?t=' + Date.now()) : ''));
      if (!src) {
        setCamIndicator(false, 'SEM CAM');
        return;
      }
      fpvFeed.onload = () => {
        fpvFeed.hidden = false;
        fpvPlaceholder.hidden = true;
        setCamIndicator(true, autonomousMode ? 'IA · POLL' : 'CAM · POLL');
        scheduleCapturePoll();
      };
      fpvFeed.onerror = () => {
        fpvFeed.hidden = true;
        fpvPlaceholder.hidden = false;
        fpvTitle.textContent = 'Sem resposta de vídeo';
        fpvSub.textContent = 'Tentando reconectar automaticamente…';
        setCamIndicator(false, 'OFFLINE');
        frameTimer = setTimeout(() => startFpvStream(true), 2000);
      };
      fpvFeed.src = src;
    }

    toggleCamBtn.addEventListener('click', () => {
      if (autonomousMode) {
        startFpvStream(true);
        return;
      }
      manualVideoEnabled = !manualVideoEnabled;
      toggleCamBtn.classList.toggle('is-off', !manualVideoEnabled);
      startFpvStream(true);
    });

    function autoConfigParams() {
      const params = new URLSearchParams({
        speed: speedSlider.value,
        behavior: currentBehavior,
        target: currentTarget,
        search_lost: liveSearchLost.checked ? '1' : '0'
      });
      const camUrl = resolvedCamUrl();
      if (camUrl) params.set('cam_url', camUrl);
      return params;
    }

    function syncBehaviorChips() {
      document.querySelectorAll('[data-beh]').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.beh === currentBehavior);
      });
      document.querySelectorAll('[data-target]').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.target === currentTarget);
      });
      const isFollow = currentBehavior === 'follow';
      targetChips.hidden = !isFollow;
      autoObjects.hidden = isFollow;
    }
    syncBehaviorChips();

    async function pushLiveAutoConfig() {
      if (!autonomousMode) return;
      const yoloUrl = resolvedYoloUrl();
      if (!yoloUrl) return;
      try {
        await fetch(yoloUrl + '/config?' + autoConfigParams().toString(), { method: 'POST' });
      } catch (_) {}
    }

    async function startYoloService() {
      const yoloUrl = resolvedYoloUrl();
      if (!yoloUrl) {
        autoBadge.textContent = 'SEM YOLO';
        autoBadge.className = 'phase-badge warn';
        autoDecision.textContent = 'Inicie autonomous_server.py no PC';
        return;
      }
      try {
        await fetch(yoloUrl + '/start?' + autoConfigParams().toString(), { method: 'POST' });
      } catch (_) {}
    }

    async function stopYoloService() {
      const yoloUrl = resolvedYoloUrl();
      if (!yoloUrl) return;
      try {
        await fetch(yoloUrl + '/stop', { method: 'POST' });
      } catch (_) {}
    }

    async function pollYoloStatus() {
      if (!autonomousMode) return;
      const yoloUrl = resolvedYoloUrl();
      if (!yoloUrl) {
        autoBadge.textContent = 'SEM YOLO';
        autoBadge.className = 'phase-badge warn';
        autoDecision.textContent = 'Servidor Python YOLO não detectado';
        return;
      }
      try {
        const res = await fetch(yoloUrl + '/status', { cache: 'no-store' });
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const data = await res.json();
        const label = data.running ? (data.state_label || 'ATIVO') : 'PARADO';
        autoBadge.textContent = label;
        const low = label.toLowerCase();
        if (!data.running || data.error) autoBadge.className = 'phase-badge danger';
        else if (low.includes('recu') || low.includes('saindo') || low.includes('aguard') || low.includes('desvi')) autoBadge.className = 'phase-badge warn';
        else autoBadge.className = 'phase-badge';

        const mL = data.motor_left !== undefined ? data.motor_left : 0;
        const mR = data.motor_right !== undefined ? data.motor_right : 0;
        const lat = data.timing_ms ? (Math.round(data.timing_ms.reaction_total) + 'ms') : '';
        const fps = data.fps !== undefined ? (Math.round(data.fps) + ' FPS') : '';
        setCamIndicator(true, fps ? ('IA · ' + fps) : 'IA · LIVE');

        if (data.error) {
          autoDecision.textContent = 'Erro: ' + data.error;
        } else {
          autoDecision.textContent = 'E:' + mL + ' D:' + mR + (lat ? (' · ' + lat) : '') + ' · ' + (data.reason || '');
        }
        const objs = Array.isArray(data.detections) && data.detections.length
          ? data.detections.map(d => d.label).slice(0, 4).join(', ')
          : 'nenhum';
        autoObjects.textContent = 'Detecções: ' + objs;
        if (data.camera_url && (!camUrlInput.value || isMotorHost(camUrlInput.value))) {
          camUrlInput.value = data.camera_url;
        }
      } catch (_) {
        autoBadge.textContent = 'OFFLINE';
        autoBadge.className = 'phase-badge danger';
        autoDecision.textContent = 'Inicie autonomous_server.py no PC';
      }
    }

    async function enterAutonomousMode() {
      if (autonomousMode) return;
      clearManualState();
      autonomousMode = true;
      cockpit.classList.add('is-auto');
      tabManual.classList.remove('active');
      tabAuto.classList.add('active');
      manualHud.hidden = true;
      autoHud.hidden = false;
      autoBadge.textContent = 'INICIANDO';
      autoBadge.className = 'phase-badge warn';
      autoDecision.textContent = 'Ativando modo autônomo…';
      await sendCommand('/autonomous?active=1', 'Ativar modo autônomo');
      await startYoloService();
      startFpvStream(true);
      pollYoloStatus();
      if (autoStatusTimer !== null) clearInterval(autoStatusTimer);
      autoStatusTimer = setInterval(pollYoloStatus, 450);
    }

    async function exitAutonomousMode() {
      if (!autonomousMode) return;
      autonomousMode = false;
      if (autoStatusTimer !== null) {
        clearInterval(autoStatusTimer);
        autoStatusTimer = null;
      }
      await stopYoloService();
      await sendCommand('/autonomous?active=0', 'Voltar ao manual');
      cockpit.classList.remove('is-auto');
      tabAuto.classList.remove('active');
      tabManual.classList.add('active');
      autoHud.hidden = true;
      manualHud.hidden = false;
      startFpvStream(true);
    }

    tabManual.addEventListener('click', exitAutonomousMode);
    tabAuto.addEventListener('click', enterAutonomousMode);
    document.getElementById('stop-all').addEventListener('click', forceStopAll);

    document.querySelectorAll('[data-beh]').forEach(btn => {
      btn.addEventListener('click', () => {
        currentBehavior = btn.dataset.beh;
        syncBehaviorChips();
        pushLiveAutoConfig();
      });
    });

    document.querySelectorAll('[data-target]').forEach(btn => {
      btn.addEventListener('click', () => {
        currentTarget = btn.dataset.target;
        syncBehaviorChips();
        pushLiveAutoConfig();
      });
    });

    liveSearchLost.addEventListener('change', pushLiveAutoConfig);

    camUrlInput.addEventListener('change', () => {
      if (isMotorHost(camUrlInput.value)) {
        camUrlInput.value = detectedCameraIp ? ('http://' + detectedCameraIp) : '';
      }
      if (autonomousMode) pushLiveAutoConfig();
      startFpvStream(true);
    });
    yoloUrlInput.addEventListener('change', () => {
      if (autonomousMode) startYoloService();
      startFpvStream(true);
    });

    // Multi-touch nos botões esquerdo (FRENTE/RÉ) e direito (ESQ/DIR)
    document.querySelectorAll('[data-axis]').forEach(btn => {
      btn.addEventListener('contextmenu', e => e.preventDefault());
      btn.addEventListener('pointerdown', e => {
        if (e.pointerType === 'mouse' && e.button !== 0) return;
        e.preventDefault();
        activePointers.set(e.pointerId, btn.dataset.axis);
        if (btn.setPointerCapture) {
          try { btn.setPointerCapture(e.pointerId); } catch (_) {}
        }
        applyManualInputs();
      });
      const endPointer = e => {
        if (!activePointers.has(e.pointerId)) return;
        activePointers.delete(e.pointerId);
        applyManualInputs();
      };
      btn.addEventListener('pointerup', endPointer);
      btn.addEventListener('pointercancel', endPointer);
      btn.addEventListener('lostpointercapture', endPointer);
    });

    function isEditableFocus() {
      const el = document.activeElement;
      return !!(el && (el.tagName === 'INPUT' || el.tagName === 'SELECT' || el.tagName === 'TEXTAREA'));
    }

    window.addEventListener('keydown', e => {
      if (e.key === 'Escape') { closeDrawer(); return; }
      if (autonomousMode || isEditableFocus()) return;
      if (e.key === ' ') { e.preventDefault(); forceStopAll(); return; }
      const axis = KEY_TO_AXIS[e.key.toLowerCase()];
      if (!axis) return;
      e.preventDefault();
      if (heldKeys.has(axis)) return;
      heldKeys.add(axis);
      applyManualInputs();
    });

    window.addEventListener('keyup', e => {
      const axis = KEY_TO_AXIS[e.key.toLowerCase()];
      if (!axis) return;
      e.preventDefault();
      if (!heldKeys.has(axis)) return;
      heldKeys.delete(axis);
      applyManualInputs();
    });

    window.addEventListener('blur', () => {
      if (activeDrive !== null) forceStopAll();
      else clearManualState();
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        if (activeDrive !== null) forceStopAll();
        else clearManualState();
      }
    });

    document.querySelectorAll('[data-motor]').forEach(btn => {
      btn.addEventListener('click', () => {
        clearManualState();
        const q = new URLSearchParams({ id: btn.dataset.motor, dir: btn.dataset.dir, speed: speedSlider.value });
        sendCommand('/motor?' + q.toString(), 'Motor ' + btn.dataset.motor);
      });
    });

    document.querySelectorAll('[data-mode]').forEach(btn => {
      btn.addEventListener('click', () => {
        clearManualState();
        const q = new URLSearchParams({ mode: btn.dataset.mode, speed: speedSlider.value });
        sendCommand('/group?' + q.toString(), btn.textContent);
      });
    });

    async function checkStatus() {
      if (inFlight || activeDrive !== null) return;
      try {
        const res = await fetch('/status', { cache: 'no-store' });
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const data = await res.json();
        let sourceChanged = false;
        if (data.cameraIp && data.cameraIp !== '192.168.4.1') {
          if (detectedCameraIp !== data.cameraIp) sourceChanged = true;
          detectedCameraIp = data.cameraIp;
          if (!camUrlInput.value || isMotorHost(camUrlInput.value)) {
            camUrlInput.value = 'http://' + data.cameraIp;
          }
        }
        if (data.yoloUrl) {
          if (detectedYoloUrl !== data.yoloUrl) sourceChanged = true;
          detectedYoloUrl = data.yoloUrl;
          if (!yoloUrlInput.value) yoloUrlInput.value = data.yoloUrl;
        }
        autoReadyHint.textContent =
          (data.cameraIp ? ('CAM ' + data.cameraIp) : 'CAM pendente') +
          ' · ' +
          (data.yoloUrl ? 'YOLO OK' : 'YOLO pendente');
        setConnection(true);
        if (sourceChanged || (fpvFeed.hidden && desiredStreamUrl())) {
          startFpvStream(false);
        }
      } catch (_) {
        setConnection(false);
      }
    }
    checkStatus();
    setInterval(checkStatus, 3000);
  </script>
</body>
</html>
)rawliteral";

void writePwm(const Motor &motor, uint8_t duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(motor.pwmPin, duty);
#else
  ledcWrite(motor.pwmChannel, duty);
#endif
}

bool attachPwm(const Motor &motor) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  return ledcAttach(motor.pwmPin, PWM_FREQUENCY, PWM_RESOLUTION);
#else
  if (ledcSetup(motor.pwmChannel, PWM_FREQUENCY, PWM_RESOLUTION) == 0) {
    return false;
  }
  ledcAttachPin(motor.pwmPin, motor.pwmChannel);
  return true;
#endif
}

void releaseBrakeLocked() {
  for (size_t i = 0; i < MOTOR_COUNT; ++i) {
    writePwm(motors[i], 0);
    digitalWrite(motors[i].in1Pin, LOW);
    digitalWrite(motors[i].in2Pin, LOW);
  }
  brakeEngaged = false;
}

void stopAllMotorsLocked(bool activeBrake = false) {
  bool wasMoving = false;
  for (size_t i = 0; i < MOTOR_COUNT; ++i) {
    wasMoving = wasMoving || motorActive[i];
    motorActive[i] = false;
  }
  if (activeBrake && wasMoving) {
    // TB6612FNG Short Brake: IN1=HIGH, IN2=HIGH trava as rodas por 120ms sem inércia
    for (size_t i = 0; i < MOTOR_COUNT; ++i) {
      writePwm(motors[i], 0);
      digitalWrite(motors[i].in1Pin, HIGH);
      digitalWrite(motors[i].in2Pin, HIGH);
    }
    brakeEngaged = true;
    brakeStartedAt = millis();
  } else {
    releaseBrakeLocked();
  }
}

void setMotorLocked(size_t index, int direction, uint8_t speed) {
  const Motor &motor = motors[index];
  brakeEngaged = false;
  if (direction == 0 || speed == 0) {
    writePwm(motor, 0);
    digitalWrite(motor.in1Pin, LOW);
    digitalWrite(motor.in2Pin, LOW);
    motorActive[index] = false;
    return;
  }

  writePwm(motor, 0);
  const bool forward = motor.inverted ? (direction < 0) : (direction > 0);
  digitalWrite(motor.in1Pin, forward ? HIGH : LOW);
  digitalWrite(motor.in2Pin, forward ? LOW : HIGH);
  writePwm(motor, speed);
  motorActive[index] = true;
}

void recordCommandLocked(uint32_t timeoutMs = FAILSAFE_TIMEOUT_MS) {
  lastMotorCommandAt = millis();
  if (timeoutMs < MIN_COMMAND_TTL_MS) {
    timeoutMs = MIN_COMMAND_TTL_MS;
  } else if (timeoutMs > FAILSAFE_TIMEOUT_MS) {
    timeoutMs = FAILSAFE_TIMEOUT_MS;
  }
  activeCommandTimeoutMs = timeoutMs;
}

bool parseIntegerParameter(AsyncWebServerRequest *request, const char *name,
                           long minimum, long maximum, long &value) {
  if (!request->hasParam(name)) {
    return false;
  }

  const String text = request->getParam(name)->value();
  if (text.isEmpty()) {
    return false;
  }
  char *end = nullptr;
  const long parsed = strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0' || parsed < minimum ||
      parsed > maximum) {
    return false;
  }
  value = parsed;
  return true;
}

void sendJsonError(AsyncWebServerRequest *request, int status,
                  const char *message) {
  String body = "{\"error\":\"";
  body += message;
  body += "\"}";
  request->send(status, "application/json", body);
}

void setupRoutes() {
  DefaultHeaders::Instance().addHeader("Access-Control-Allow-Origin", "*");

  server.on("/", HTTP_GET, [](AsyncWebServerRequest *request) {
    request->send(200, "text/html; charset=utf-8", INDEX_HTML);
  });

  server.on("/status", HTTP_GET, [](AsyncWebServerRequest *request) {
    String json = "{\"ok\":true,\"pwmReady\":";
    json += pwmReady ? "true" : "false";
    json += ",\"driveSupported\":true";
    json += ",\"autonomous\":";
    json += autonomousActive ? "true" : "false";
    json += ",\"cameraIp\":\"";
    json += cameraIp;
    json += "\",\"yoloUrl\":\"";
    json += yoloUrl;
    json += "\"}";
    request->send(200, "application/json", json);
  });

  server.on("/camera/register", HTTP_GET, [](AsyncWebServerRequest *request) {
    String ip = request->hasParam("ip") ? request->getParam("ip")->value()
                                        : request->client()->remoteIP().toString();
    ip.trim();
    if (ip.isEmpty() || ip == WiFi.softAPIP().toString() || ip == "192.168.4.1") {
      sendJsonError(request, 400, "IP invalido para camera");
      return;
    }
    cameraIp = ip;
    Serial.printf("ESP32-CAM registrada: %s\n", cameraIp.c_str());
    request->send(200, "application/json",
                  "{\"ok\":true,\"cameraIp\":\"" + cameraIp + "\"}");
  });

  server.on("/yolo/register", HTTP_GET, [](AsyncWebServerRequest *request) {
    long port = 8000;
    if (request->hasParam("port")) {
      parseIntegerParameter(request, "port", 1, 65535, port);
    }
    const String ip = request->client()->remoteIP().toString();
    yoloUrl = "http://" + ip + ":" + String(port);
    Serial.printf("Servidor YOLO registrado: %s\n", yoloUrl.c_str());
    request->send(200, "application/json",
                  "{\"ok\":true,\"yoloUrl\":\"" + yoloUrl + "\"}");
  });

  server.on("/autonomous", HTTP_GET, [](AsyncWebServerRequest *request) {
    long active = 0;
    if (!parseIntegerParameter(request, "active", 0, 1, active)) {
      sendJsonError(request, 400, "Parametro active invalido (use 0 ou 1)");
      return;
    }
    xSemaphoreTake(motorMutex, portMAX_DELAY);
    autonomousActive = (active == 1);
    if (!autonomousActive) {
      stopAllMotorsLocked();
    }
    recordCommandLocked();
    xSemaphoreGive(motorMutex);
    request->send(200, "application/json",
                  String("{\"ok\":true,\"autonomous\":") +
                      (autonomousActive ? "true" : "false") + "}");
  });

  server.on("/motor", HTTP_GET, [](AsyncWebServerRequest *request) {
    if (!pwmReady) {
      sendJsonError(request, 503, "PWM indisponivel");
      return;
    }
    if (!request->hasParam("id")) {
      sendJsonError(request, 400, "Parametro id obrigatorio");
      return;
    }

    String id = request->getParam("id")->value();
    if (id.length() != 1) {
      sendJsonError(request, 400, "Motor invalido");
      return;
    }
    const char motorId = static_cast<char>(toupper(id[0]));
    size_t index = MOTOR_COUNT;
    for (size_t i = 0; i < MOTOR_COUNT; ++i) {
      if (motors[i].id == motorId) {
        index = i;
        break;
      }
    }
    if (index == MOTOR_COUNT) {
      sendJsonError(request, 400, "Motor invalido");
      return;
    }

    long direction = 0;
    long speed = 0;
    if (!parseIntegerParameter(request, "dir", -1, 1, direction) ||
        !parseIntegerParameter(request, "speed", 0, 255, speed)) {
      sendJsonError(request, 400, "Parametros dir ou speed invalidos");
      return;
    }

    xSemaphoreTake(motorMutex, portMAX_DELAY);
    autonomousActive = false;
    setMotorLocked(index, static_cast<int>(direction),
                   static_cast<uint8_t>(speed));
    recordCommandLocked();
    xSemaphoreGive(motorMutex);
    request->send(200, "application/json", "{\"ok\":true}");
  });

  server.on("/group", HTTP_GET, [](AsyncWebServerRequest *request) {
    if (!pwmReady) {
      sendJsonError(request, 503, "PWM indisponivel");
      return;
    }
    if (!request->hasParam("mode")) {
      sendJsonError(request, 400, "Parametro mode obrigatorio");
      return;
    }
    const String mode = request->getParam("mode")->value();
    long speed = 0;
    if (!parseIntegerParameter(request, "speed", 0, 255, speed)) {
      sendJsonError(request, 400, "Parametro speed invalido");
      return;
    }

    int directions[MOTOR_COUNT];
    if (mode == "forward") {
      for (int &direction : directions) direction = 1;
    } else if (mode == "reverse") {
      for (int &direction : directions) direction = -1;
    } else if (mode == "left") {
      for (size_t i = 0; i < MOTOR_COUNT; ++i) {
        directions[i] = motors[i].side == MotorSide::Left ? -1 : 1;
      }
    } else if (mode == "right") {
      for (size_t i = 0; i < MOTOR_COUNT; ++i) {
        directions[i] = motors[i].side == MotorSide::Left ? 1 : -1;
      }
    } else {
      sendJsonError(request, 400, "Modo invalido");
      return;
    }

    const bool fromAuto =
        request->hasParam("source") &&
        request->getParam("source")->value() == "auto";

    xSemaphoreTake(motorMutex, portMAX_DELAY);
    if (fromAuto && !autonomousActive) {
      xSemaphoreGive(motorMutex);
      sendJsonError(request, 409, "Modo autonomo desativado");
      return;
    }
    if (!fromAuto) {
      autonomousActive = false;
    }
    for (size_t i = 0; i < MOTOR_COUNT; ++i) {
      setMotorLocked(i, directions[i], static_cast<uint8_t>(speed));
    }
    recordCommandLocked();
    xSemaphoreGive(motorMutex);
    request->send(200, "application/json", "{\"ok\":true}");
  });

  server.on("/drive", HTTP_GET, [](AsyncWebServerRequest *request) {
    if (!pwmReady) {
      sendJsonError(request, 503, "PWM indisponivel");
      return;
    }
    long leftSpeed = 0;
    long rightSpeed = 0;
    if (!parseIntegerParameter(request, "left", -255, 255, leftSpeed) ||
        !parseIntegerParameter(request, "right", -255, 255, rightSpeed)) {
      sendJsonError(request, 400, "Parametros left ou right invalidos (-255..255)");
      return;
    }

    long ttlMs = FAILSAFE_TIMEOUT_MS;
    if (request->hasParam("ttl")) {
      parseIntegerParameter(request, "ttl", MIN_COMMAND_TTL_MS,
                            FAILSAFE_TIMEOUT_MS, ttlMs);
    }

    const bool fromAuto =
        request->hasParam("source") &&
        request->getParam("source")->value() == "auto";

    xSemaphoreTake(motorMutex, portMAX_DELAY);
    if (fromAuto && !autonomousActive) {
      xSemaphoreGive(motorMutex);
      sendJsonError(request, 409, "Modo autonomo desativado");
      return;
    }
    if (!fromAuto) {
      autonomousActive = false;
    }
    if (leftSpeed == 0 && rightSpeed == 0) {
      stopAllMotorsLocked(true);
    } else {
      for (size_t i = 0; i < MOTOR_COUNT; ++i) {
        const long sideSpeed =
            (motors[i].side == MotorSide::Left) ? leftSpeed : rightSpeed;
        const int dir = sideSpeed > 0 ? 1 : (sideSpeed < 0 ? -1 : 0);
        const uint8_t duty =
            static_cast<uint8_t>(sideSpeed < 0 ? -sideSpeed : sideSpeed);
        setMotorLocked(i, dir, duty);
      }
    }
    recordCommandLocked(static_cast<uint32_t>(ttlMs));
    xSemaphoreGive(motorMutex);
    String resp = "{\"ok\":true,\"left\":";
    resp += String(leftSpeed);
    resp += ",\"right\":";
    resp += String(rightSpeed);
    resp += "}";
    request->send(200, "application/json", resp);
  });

  server.on("/stop-all", HTTP_GET, [](AsyncWebServerRequest *request) {
    xSemaphoreTake(motorMutex, portMAX_DELAY);
    autonomousActive = false;
    stopAllMotorsLocked(true);
    recordCommandLocked();
    xSemaphoreGive(motorMutex);
    request->send(200, "application/json", "{\"ok\":true,\"stopped\":true}");
  });

  server.onNotFound([](AsyncWebServerRequest *request) {
    sendJsonError(request, 404, "Rota nao encontrada");
  });
}

}  // namespace

void setup() {
  Serial.begin(115200);
  delay(100);

  pinMode(PIN_STBY, OUTPUT);
  digitalWrite(PIN_STBY, HIGH);

  for (const Motor &motor : motors) {
    pinMode(motor.pwmPin, OUTPUT);
    pinMode(motor.in1Pin, OUTPUT);
    pinMode(motor.in2Pin, OUTPUT);
    digitalWrite(motor.in1Pin, LOW);
    digitalWrite(motor.in2Pin, LOW);
    if (!attachPwm(motor)) {
      pwmReady = false;
      Serial.printf("Falha ao configurar PWM no GPIO %u\n", motor.pwmPin);
    }
  }

  motorMutex = xSemaphoreCreateMutex();
  if (motorMutex == nullptr) {
    Serial.println("Erro: nao foi possivel criar mutex dos motores.");
    while (true) {
      delay(1000);
    }
  }

  xSemaphoreTake(motorMutex, portMAX_DELAY);
  stopAllMotorsLocked();
  xSemaphoreGive(motorMutex);

  WiFi.mode(WIFI_AP);
  if (!WiFi.softAP(AP_SSID, AP_PASSWORD)) {
    Serial.println("Erro: nao foi possivel iniciar o Access Point.");
    return;
  }
  Serial.printf("Access Point: %s\n", AP_SSID);
  Serial.printf("IP do servidor: %s\n", WiFi.softAPIP().toString().c_str());
  if (!pwmReady) {
    Serial.println("Aviso: PWM indisponivel; comandos de movimento retornarao HTTP 503.");
  }

  setupRoutes();
  server.begin();
}

void loop() {
  if (motorMutex != nullptr) {
    xSemaphoreTake(motorMutex, portMAX_DELAY);
    const uint32_t now = millis();
    if (brakeEngaged &&
        static_cast<uint32_t>(now - brakeStartedAt) >= BRAKE_PULSE_MS) {
      releaseBrakeLocked();
    }
    bool anyMotorActive = false;
    for (bool active : motorActive) {
      anyMotorActive = anyMotorActive || active;
    }
    if (anyMotorActive &&
        static_cast<uint32_t>(now - lastMotorCommandAt) >=
            activeCommandTimeoutMs) {
      autonomousActive = false;
      stopAllMotorsLocked(true);
      Serial.println("Fail-safe: motores parados por inatividade.");
    }
    xSemaphoreGive(motorMutex);
  }
  delay(10);
}
