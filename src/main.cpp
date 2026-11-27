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
uint32_t lastMotorCommandAt = 0;
String cameraIp;
String yoloUrl;

const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#10141b">
  <title>Teste de motores ESP32</title>
  <style>
    :root {
      color-scheme: dark;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #10141b;
      color: #eef2f8;
      font-synthesis: none;
    }
    * { box-sizing: border-box; }
    body { margin: 0; min-width: 320px; background: #10141b; }
    header {
      position: sticky; top: 0; z-index: 2; padding: 14px 16px;
      background: #10141bf2; border-bottom: 1px solid #29313d;
      backdrop-filter: blur(12px);
    }
    .emergency {
      display: block; width: 100%; max-width: 900px; margin: auto;
      min-height: 52px; border: 0; border-radius: 12px;
      background: #df3548; color: white; font-size: 1rem;
      font-weight: 800; letter-spacing: .03em; cursor: pointer;
    }
    .emergency:active { background: #b92134; }
    main { width: min(100% - 28px, 900px); margin: 22px auto 40px; }
    h1 { margin: 0 0 5px; font-size: clamp(1.45rem, 5vw, 2rem); }
    .subtitle { margin: 0 0 20px; color: #9da9b9; }
    .panel, .motor-card {
      padding: 17px; border: 1px solid #29313d; border-radius: 15px;
      background: #171d26;
    }
    .panel { margin-bottom: 16px; }
    .panel-heading, .motor-heading, .status-line {
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
    }
    h2 { margin: 0; font-size: 1.05rem; }
    .speed-value { color: #7cb9ff; font-variant-numeric: tabular-nums; font-weight: 800; }
    input[type="range"] { width: 100%; margin: 18px 0 4px; accent-color: #5da8ff; }
    .range-labels { display: flex; justify-content: space-between; color: #8491a2; font-size: .78rem; }
    .motor-grid { display: grid; grid-template-columns: 1fr; gap: 12px; }
    .motor-heading { align-items: flex-start; margin-bottom: 15px; }
    .motor-heading h2 { margin-bottom: 4px; }
    .motor-name { color: #9da9b9; font-size: .84rem; }
    .pins {
      color: #8794a5; font: .72rem/1.6 ui-monospace, SFMono-Regular, Menlo, monospace;
      text-align: right; white-space: nowrap;
    }
    .actions { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
    button.action, .group-button {
      min-height: 43px; border: 1px solid #364253; border-radius: 10px;
      background: #222b37; color: #eef2f8; font-weight: 700; cursor: pointer;
    }
    button.action.forward { border-color: #286d52; background: #193d31; }
    button.action.reverse { border-color: #76572c; background: #44351f; }
    button.action.stop { color: #ffc1c8; }
    button:disabled { opacity: .55; cursor: wait; }
    .group-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin-top: 13px; }
    .group-button { min-height: 48px; }
    .auto-launch-btn {
      width: 100%; min-height: 52px; border: 1px solid #3576d1; border-radius: 12px;
      background: linear-gradient(135deg, #1b3d70, #235399); color: #eef2f8;
      font-size: 1rem; font-weight: 800; cursor: pointer;
    }
    .auto-launch-btn:active { background: #193764; }
    .secondary-btn {
      width: 100%; min-height: 46px; border: 1px solid #364253; border-radius: 10px;
      background: #222b37; color: #eef2f8; font-weight: 700; cursor: pointer;
    }
    .auto-badge {
      padding: 4px 10px; border-radius: 999px; font-size: .78rem; font-weight: 700;
      background: #222b37; color: #9ecbff; border: 1px solid #364253;
    }
    .camera-box {
      position: relative; width: 100%; aspect-ratio: 4 / 3; margin-top: 12px;
      border: 1px solid #29313d; border-radius: 12px; background: #0c1016;
      overflow: hidden; display: grid; place-items: center;
    }
    .camera-box img {
      width: 100%; height: 100%; object-fit: contain; display: block;
    }
    /* Stream MJPEG direto — baixa latência */
    .camera-box img.stream-src {
      width: 100%; height: 100%; object-fit: contain; display: block;
    }
    .camera-placeholder {
      position: absolute; inset: 0; display: grid; place-items: center;
      padding: 16px; text-align: center; color: #8794a5; font-size: .88rem;
    }
    .auto-meta {
      margin-top: 12px; display: grid; gap: 6px; font-size: .86rem; color: #bac5d3;
    }
    .config-grid {
      margin-top: 12px; display: grid; gap: 8px;
    }
    .config-row {
      display: grid; gap: 4px; font-size: .78rem; color: #9da9b9;
    }
    .config-row input {
      width: 100%; padding: 9px 11px; border: 1px solid #364253; border-radius: 8px;
      background: #10141b; color: #eef2f8; font: .82rem ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    [hidden] { display: none !important; }
    .dpad-wrap {
      display: flex; flex-direction: column; align-items: center; gap: 12px;
      margin-top: 14px;
    }
    .dpad {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: clamp(8px, 2.5vw, 12px);
      width: min(100%, 288px);
      touch-action: none;
      user-select: none;
      -webkit-user-select: none;
    }
    .dpad-spacer { pointer-events: none; }
    .dpad-btn {
      aspect-ratio: 1;
      min-height: 64px;
      display: grid;
      place-items: center;
      padding: 0;
      border: 1px solid #3c4a5e;
      border-radius: 16px;
      background: #222b37;
      color: #eef2f8;
      cursor: pointer;
      touch-action: none;
      user-select: none;
      -webkit-user-select: none;
      -webkit-tap-highlight-color: transparent;
      transition: transform .08s ease, background-color .12s ease, border-color .12s ease, box-shadow .12s ease;
    }
    .dpad-btn svg { width: clamp(26px, 7vw, 34px); height: clamp(26px, 7vw, 34px); pointer-events: none; }
    .dpad-btn.is-active, .dpad-btn:active {
      background: #2b4c78;
      border-color: #6bb2ff;
      box-shadow: 0 0 0 2px #5da8ff44;
      transform: scale(.96);
    }
    .dpad-btn.dpad-stop {
      border-color: #6b2e37;
      background: #331d24;
      color: #ffc1c8;
    }
    .dpad-btn.dpad-stop.is-active, .dpad-btn.dpad-stop:active {
      background: #7b2532;
      border-color: #f05b6b;
      box-shadow: 0 0 0 2px #f05b6b44;
    }
    .kbd-hint {
      margin: 0;
      color: #8794a5;
      font-size: .8rem;
      text-align: center;
      line-height: 1.45;
    }
    .kbd {
      display: inline-block;
      padding: 1px 6px;
      border: 1px solid #364253;
      border-radius: 5px;
      background: #10141b;
      color: #c7d2e0;
      font: .75rem/1.4 ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .status-line { justify-content: flex-start; flex-wrap: wrap; font-size: .85rem; }
    .status-pill { display: inline-flex; align-items: center; gap: 7px; color: #9da9b9; }
    .dot { width: 9px; height: 9px; border-radius: 50%; background: #8993a1; }
    .dot.online { background: #41d392; box-shadow: 0 0 10px #41d39270; }
    .dot.offline { background: #f05b6b; }
    #last-request { color: #bac5d3; }
    .hint { margin: 12px 0 0; color: #8794a5; font-size: .78rem; line-height: 1.5; }
    @media (min-width: 620px) {
      header { padding-inline: 24px; }
      main { width: min(100% - 48px, 900px); margin-top: 28px; }
      .motor-grid { grid-template-columns: 1fr 1fr; }
      .panel, .motor-card { padding: 20px; }
    }
  </style>
</head>
<body>
  <header>
    <button class="emergency" id="stop-all">PARAR TODOS OS MOTORES</button>
  </header>
  <main>
    <h1>Controle do robô</h1>
    <p class="subtitle">Controle manual e modo autônomo (YOLO) · TB6612FNG</p>

    <div id="manual-view">
      <section class="panel" aria-labelledby="auto-entry-title">
        <div class="panel-heading" style="margin-bottom: 12px;">
          <h2 id="auto-entry-title">Modo autônomo</h2>
          <span class="motor-name" id="auto-ready-hint">Aguardando câmera/YOLO…</span>
        </div>
        <button type="button" class="auto-launch-btn" id="enter-autonomous">ATIVAR MODO AUTÔNOMO</button>
      </section>

      <section class="panel" aria-labelledby="speed-title">
      <div class="panel-heading">
        <h2 id="speed-title">Velocidade global (PWM)</h2>
        <output class="speed-value" id="speed-value" for="speed">180</output>
      </div>
      <input id="speed" type="range" min="0" max="255" value="180">
      <div class="range-labels"><span>0</span><span>255</span></div>
    </section>

    <section class="panel" aria-labelledby="dpad-title">
      <div class="panel-heading">
        <h2 id="dpad-title">Controle manual</h2>
        <span class="motor-name" id="drive-state">Parado</span>
      </div>
      <div class="dpad-wrap">
        <div class="dpad" role="group" aria-label="Setas de direção">
          <div class="dpad-spacer" aria-hidden="true"></div>
          <button type="button" class="dpad-btn" data-drive="forward" aria-label="Frente" title="Frente (Seta para cima)">
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 4l-7 8h4.5v8h5v-8H19z"/></svg>
          </button>
          <div class="dpad-spacer" aria-hidden="true"></div>

          <button type="button" class="dpad-btn" data-drive="left" aria-label="Girar esquerda" title="Esquerda (Seta para esquerda)">
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M4 12l8-7v4.5h8v5h-8V19z"/></svg>
          </button>
          <button type="button" class="dpad-btn dpad-stop" id="dpad-stop" aria-label="Parar" title="Parar">
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>
          </button>
          <button type="button" class="dpad-btn" data-drive="right" aria-label="Girar direita" title="Direita (Seta para direita)">
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M20 12l-8 7v-4.5H4v-5h8V5z"/></svg>
          </button>

          <div class="dpad-spacer" aria-hidden="true"></div>
          <button type="button" class="dpad-btn" data-drive="reverse" aria-label="Ré" title="Ré (Seta para baixo)">
            <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 20l7-8h-4.5V4h-5v8H5z"/></svg>
          </button>
          <div class="dpad-spacer" aria-hidden="true"></div>
        </div>
        <p class="kbd-hint">Segure uma seta na tela ou use <span class="kbd">↑</span> <span class="kbd">↓</span> <span class="kbd">←</span> <span class="kbd">→</span> no teclado; solte para parar.</p>
      </div>
    </section>

    <section aria-label="Controles individuais" class="motor-grid">
      <article class="motor-card">
        <div class="motor-heading"><div><h2>Motor A</h2><div class="motor-name">Traseiro Direito</div></div><div class="pins">PWM 25<br>IN1 26 · IN2 27</div></div>
        <div class="actions">
          <button class="action forward" data-motor="A" data-dir="1">Frente</button>
          <button class="action stop" data-motor="A" data-dir="0">Parar</button>
          <button class="action reverse" data-motor="A" data-dir="-1">Ré</button>
        </div>
      </article>
      <article class="motor-card">
        <div class="motor-heading"><div><h2>Motor B</h2><div class="motor-name">Traseiro Esquerdo</div></div><div class="pins">PWM 33<br>IN1 32 · IN2 13</div></div>
        <div class="actions">
          <button class="action forward" data-motor="B" data-dir="1">Frente</button>
          <button class="action stop" data-motor="B" data-dir="0">Parar</button>
          <button class="action reverse" data-motor="B" data-dir="-1">Ré</button>
        </div>
      </article>
      <article class="motor-card">
        <div class="motor-heading"><div><h2>Motor C</h2><div class="motor-name">Dianteiro Direito</div></div><div class="pins">PWM 18<br>IN1 19 · IN2 21</div></div>
        <div class="actions">
          <button class="action forward" data-motor="C" data-dir="1">Frente</button>
          <button class="action stop" data-motor="C" data-dir="0">Parar</button>
          <button class="action reverse" data-motor="C" data-dir="-1">Ré</button>
        </div>
      </article>
      <article class="motor-card">
        <div class="motor-heading"><div><h2>Motor D</h2><div class="motor-name">Dianteiro Esquerdo</div></div><div class="pins">PWM 4<br>IN1 22 · IN2 23</div></div>
        <div class="actions">
          <button class="action forward" data-motor="D" data-dir="1">Frente</button>
          <button class="action stop" data-motor="D" data-dir="0">Parar</button>
          <button class="action reverse" data-motor="D" data-dir="-1">Ré</button>
        </div>
      </article>
    </section>

    <section class="panel" style="margin-top:16px" aria-labelledby="traction-title">
      <h2 id="traction-title">Teste de tração</h2>
      <div class="group-grid">
        <button class="group-button" data-mode="forward">Todos Frente</button>
        <button class="group-button" data-mode="reverse">Todos Ré</button>
        <button class="group-button" data-mode="left">Girar Esquerda</button>
        <button class="group-button" data-mode="right">Girar Direita</button>
      </div>
    </section>
    </div>

    <div id="autonomous-view" hidden>
      <section class="panel" aria-labelledby="auto-view-title">
        <div class="panel-heading">
          <h2 id="auto-view-title">Modo autônomo · Visão YOLO</h2>
          <span class="auto-badge" id="auto-badge">Iniciando…</span>
        </div>
        <div class="camera-box">
          <img id="auto-frame" alt="Captura da câmera do robô" hidden>
          <div class="camera-placeholder" id="auto-placeholder">Conectando à captura da câmera…</div>
        </div>
        <div class="auto-meta">
          <div id="auto-decision">Decisão: aguardando análise…</div>
          <div id="auto-objects">Objetos: nenhum detectado</div>
        </div>
        <div class="config-grid">
          <label class="config-row">
            Servidor YOLO (PC)
            <input id="yolo-url-input" type="url" placeholder="http://192.168.4.2:8000">
          </label>
          <label class="config-row">
            ESP32-CAM
            <input id="cam-url-input" type="url" placeholder="http://192.168.4.3">
          </label>
        </div>
        <div style="margin-top: 14px;">
          <button type="button" class="secondary-btn" id="exit-autonomous">Voltar para Modo Manual</button>
        </div>
      </section>
    </div>

    <section class="panel status-line" aria-live="polite">
      <span class="status-pill"><span id="status-dot" class="dot"></span><span id="connection">Verificando ESP32…</span></span>
      <span id="last-request">Última requisição: nenhuma</span>
    </section>
    <p class="hint">Por segurança, os motores param automaticamente após 5 segundos sem um novo comando. A velocidade selecionada é aplicada ao próximo comando.</p>
  </main>
  <script>
    const speedSlider = document.getElementById('speed');
    const speedValue = document.getElementById('speed-value');
    const lastRequest = document.getElementById('last-request');
    const connection = document.getElementById('connection');
    const statusDot = document.getElementById('status-dot');
    const driveState = document.getElementById('drive-state');
    const manualView = document.getElementById('manual-view');
    const autonomousView = document.getElementById('autonomous-view');
    const autoReadyHint = document.getElementById('auto-ready-hint');
    const autoBadge = document.getElementById('auto-badge');
    const autoFrame = document.getElementById('auto-frame');
    const autoPlaceholder = document.getElementById('auto-placeholder');
    const autoDecision = document.getElementById('auto-decision');
    const autoObjects = document.getElementById('auto-objects');
    const yoloUrlInput = document.getElementById('yolo-url-input');
    const camUrlInput = document.getElementById('cam-url-input');

    let inFlight = false;
    let queuedCommand = null;
    let activeDrive = null;
    let activePointerId = null;
    let keepAliveTimer = null;
    let autonomousMode = false;
    let frameTimer = null;
    let autoStatusTimer = null;
    let detectedCameraIp = '';
    let detectedYoloUrl = '';
    const heldKeys = [];

    const DRIVE_LABELS = {
      forward: 'Frente',
      reverse: 'Ré',
      left: 'Esquerda',
      right: 'Direita'
    };
    const KEY_TO_DRIVE = {
      ArrowUp: 'forward',
      ArrowDown: 'reverse',
      ArrowLeft: 'left',
      ArrowRight: 'right'
    };

    speedSlider.addEventListener('input', () => {
      speedValue.value = speedSlider.value;
    });
    speedSlider.addEventListener('change', () => {
      speedSlider.blur();
    });

    async function sendCommand(url, label) {
      if (inFlight) {
        queuedCommand = { url, label };
        return;
      }
      inFlight = true;
      lastRequest.textContent = 'Enviando: ' + label + '…';
      try {
        const response = await fetch(url, { cache: 'no-store' });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || ('HTTP ' + response.status));
        lastRequest.textContent = 'Última requisição: ' + label + ' — OK';
        setConnection(true);
      } catch (error) {
        lastRequest.textContent = 'Falha: ' + label + ' (' + error.message + ')';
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
      connection.textContent = online ? 'ESP32 respondendo' : 'ESP32 sem resposta';
      statusDot.className = 'dot ' + (online ? 'online' : 'offline');
    }

    function updateDpadHighlight(mode) {
      document.querySelectorAll('[data-drive]').forEach(btn => {
        btn.classList.toggle('is-active', btn.dataset.drive === mode);
      });
      driveState.textContent = mode ? DRIVE_LABELS[mode] : 'Parado';
    }

    function startKeepAlive() {
      stopKeepAlive();
      keepAliveTimer = setInterval(() => {
        if (!activeDrive || inFlight || queuedCommand) return;
        const query = new URLSearchParams({ mode: activeDrive, speed: speedSlider.value });
        sendCommand('/group?' + query.toString(), 'Manual: ' + DRIVE_LABELS[activeDrive]);
      }, 2000);
    }

    function stopKeepAlive() {
      if (keepAliveTimer !== null) {
        clearInterval(keepAliveTimer);
        keepAliveTimer = null;
      }
    }

    function setManualDrive(mode) {
      if (mode === activeDrive) return;
      activeDrive = mode;
      updateDpadHighlight(mode);
      if (mode) {
        const query = new URLSearchParams({ mode, speed: speedSlider.value });
        sendCommand('/group?' + query.toString(), 'Manual: ' + DRIVE_LABELS[mode]);
        startKeepAlive();
      } else {
        stopKeepAlive();
        sendCommand('/stop-all', 'Parar');
      }
    }

    function clearManualState() {
      stopKeepAlive();
      activeDrive = null;
      activePointerId = null;
      heldKeys.length = 0;
      updateDpadHighlight(null);
    }

    function releaseManualAll() {
      heldKeys.length = 0;
      activePointerId = null;
      setManualDrive(null);
    }

    function forceStopAll() {
      clearManualState();
      if (autonomousMode) {
        stopYoloService();
        autoBadge.textContent = 'Parado por emergência';
        autoDecision.textContent = 'Decisão: parada de emergência acionada';
      }
      sendCommand('/stop-all', 'Parar todos os motores');
    }

    function resolvedYoloUrl() {
      const raw = (yoloUrlInput.value || detectedYoloUrl || '').trim();
      return raw.replace(/\/+$/, '');
    }

    function resolvedCamUrl() {
      const fallback = detectedCameraIp ? ('http://' + detectedCameraIp) : '';
      const raw = (camUrlInput.value || fallback).trim();
      return raw.replace(/\/+$/, '');
    }

    function stopAutonomousTimers() {
      if (frameTimer !== null) {
        clearTimeout(frameTimer);
        frameTimer = null;
      }
      if (autoStatusTimer !== null) {
        clearInterval(autoStatusTimer);
        autoStatusTimer = null;
      }
      autoFrame.onload = null;
      autoFrame.onerror = null;
      autoFrame.hidden = true;
      autoFrame.removeAttribute('src');
    }

    function resolvedStreamUrl(camUrl) {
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

    // Modos de exibição do vídeo:
    //   'stream'  → MJPEG contínuo (baixa latência, sem polling)
    //   'capture' → JPEG polling (fallback)
    let videoMode = 'stream';

    function startCameraStream() {
      const yoloUrl = resolvedYoloUrl();
      const camUrl = resolvedCamUrl();
      // Prioriza o stream MJPEG contínuo do servidor YOLO (baixa latência + caixas YOLO/parede).
      // Sem servidor YOLO, conecta direto no stream MJPEG da ESP32-CAM (porta 81).
      const streamSrc = yoloUrl ? (yoloUrl + '/stream') : resolvedStreamUrl(camUrl);
      if (!streamSrc) {
        autoFrame.hidden = true;
        autoPlaceholder.hidden = false;
        autoPlaceholder.textContent = 'Informe o endereço do servidor YOLO ou aguarde a ESP32-CAM conectar.';
        return;
      }
      videoMode = 'stream';
      autoFrame.classList.add('stream-src');
      autoFrame.onload = () => {
        if (!autonomousMode) return;
        autoFrame.hidden = false;
        autoPlaceholder.hidden = true;
      };
      autoFrame.onerror = () => {
        if (!autonomousMode) return;
        autoFrame.classList.remove('stream-src');
        autoFrame.onerror = null;
        autoFrame.onload = null;
        videoMode = 'capture';
        scheduleNextFrame();
      };
      autoFrame.src = streamSrc;
    }

    function scheduleNextFrame() {
      if (!autonomousMode || videoMode !== 'capture') return;
      frameTimer = setTimeout(loadNextFrame, 120);
    }

    function loadNextFrame() {
      if (!autonomousMode || videoMode !== 'capture') return;
      const yoloUrl = resolvedYoloUrl();
      const camUrl = resolvedCamUrl();
      const src = yoloUrl
        ? (yoloUrl + '/capture.jpg?t=' + Date.now())
        : (camUrl ? (camUrl + '/capture?t=' + Date.now()) : '');
      if (!src) {
        autoFrame.hidden = true;
        autoPlaceholder.hidden = false;
        autoPlaceholder.textContent = 'Informe o endereço do servidor YOLO ou aguarde a ESP32-CAM conectar.';
        scheduleNextFrame();
        return;
      }
      autoFrame.onload = () => {
        if (!autonomousMode) return;
        autoFrame.hidden = false;
        autoPlaceholder.hidden = true;
        scheduleNextFrame();
      };
      autoFrame.onerror = () => {
        if (!autonomousMode) return;
        autoFrame.hidden = true;
        autoPlaceholder.hidden = false;
        autoPlaceholder.textContent = yoloUrl
          ? 'Sem resposta do servidor YOLO em ' + yoloUrl
          : 'Sem resposta da câmera em ' + camUrl;
        scheduleNextFrame();
      };
      autoFrame.src = src;
    }

    async function pollYoloStatus() {
      if (!autonomousMode) return;
      const yoloUrl = resolvedYoloUrl();
      if (!yoloUrl) {
        autoBadge.textContent = 'Aguardando servidor YOLO';
        autoDecision.textContent = 'Decisão: servidor Python YOLO não detectado';
        return;
      }
      try {
        const res = await fetch(yoloUrl + '/status', { cache: 'no-store' });
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const data = await res.json();
        autoBadge.textContent = data.running ? (data.state_label || 'Ativo') : 'Parado';
        const lat = data.timing_ms ? (' (' + data.timing_ms.reaction_total + ' ms)') : '';
        autoDecision.textContent = 'Decisão: ' + (data.reason || data.action || 'aguardando') + lat;
        const objs = Array.isArray(data.detections) && data.detections.length
          ? data.detections.map(d => d.label + ' (' + d.zone + ')').join(', ')
          : 'nenhum detectado';
        autoObjects.textContent = 'Objetos: ' + objs;
        if (!data.running && data.error) {
          autoDecision.textContent = 'Erro: ' + data.error;
        }
      } catch (_) {
        autoBadge.textContent = 'YOLO offline';
        autoDecision.textContent = 'Decisão: inicie autonomous_server.py no PC';
      }
    }

    async function startYoloService() {
      const yoloUrl = resolvedYoloUrl();
      if (!yoloUrl) {
        autoBadge.textContent = 'Aguardando servidor YOLO';
        return;
      }
      const camUrl = resolvedCamUrl();
      const params = new URLSearchParams({ speed: speedSlider.value });
      if (camUrl) params.set('cam_url', camUrl);
      try {
        await fetch(yoloUrl + '/start?' + params.toString(), { method: 'POST' });
      } catch (_) {}
    }

    async function stopYoloService() {
      const yoloUrl = resolvedYoloUrl();
      if (!yoloUrl) return;
      try {
        await fetch(yoloUrl + '/stop', { method: 'POST' });
      } catch (_) {}
    }

    async function enterAutonomousMode() {
      clearManualState();
      autonomousMode = true;
      manualView.hidden = true;
      autonomousView.hidden = false;
      autoPlaceholder.hidden = false;
      autoPlaceholder.textContent = 'Conectando à captura da câmera…';
      autoBadge.textContent = 'Iniciando…';
      await sendCommand('/autonomous?active=1', 'Ativar modo autônomo');
      await startYoloService();
      startCameraStream();
      pollYoloStatus();
      autoStatusTimer = setInterval(pollYoloStatus, 500);
    }

    async function exitAutonomousMode() {
      autonomousMode = false;
      stopAutonomousTimers();
      await stopYoloService();
      await sendCommand('/autonomous?active=0', 'Voltar ao modo manual');
      autonomousView.hidden = true;
      manualView.hidden = false;
    }

    document.getElementById('enter-autonomous').addEventListener('click', enterAutonomousMode);
    document.getElementById('exit-autonomous').addEventListener('click', exitAutonomousMode);

    document.querySelectorAll('[data-drive]').forEach(button => {
      button.addEventListener('contextmenu', e => e.preventDefault());
      button.addEventListener('pointerdown', e => {
        if (e.pointerType === 'mouse' && e.button !== 0) return;
        e.preventDefault();
        activePointerId = e.pointerId;
        if (button.setPointerCapture) {
          try { button.setPointerCapture(e.pointerId); } catch (_) {}
        }
        setManualDrive(button.dataset.drive);
      });
      const endPointer = e => {
        if (activePointerId !== e.pointerId) return;
        activePointerId = null;
        const fallbackKey = heldKeys.length ? KEY_TO_DRIVE[heldKeys[heldKeys.length - 1]] : null;
        setManualDrive(fallbackKey);
      };
      button.addEventListener('pointerup', endPointer);
      button.addEventListener('pointercancel', endPointer);
      button.addEventListener('lostpointercapture', endPointer);
    });

    document.getElementById('dpad-stop').addEventListener('click', forceStopAll);

    window.addEventListener('keydown', e => {
      if (autonomousMode) return;
      const mode = KEY_TO_DRIVE[e.key];
      if (!mode) return;
      e.preventDefault();
      if (e.repeat) return;
      if (!heldKeys.includes(e.key)) heldKeys.push(e.key);
      if (activePointerId === null) setManualDrive(mode);
    });

    window.addEventListener('keyup', e => {
      const mode = KEY_TO_DRIVE[e.key];
      if (!mode) return;
      e.preventDefault();
      const idx = heldKeys.indexOf(e.key);
      if (idx !== -1) heldKeys.splice(idx, 1);
      if (activePointerId === null) {
        const nextMode = heldKeys.length ? KEY_TO_DRIVE[heldKeys[heldKeys.length - 1]] : null;
        setManualDrive(nextMode);
      }
    });

    window.addEventListener('blur', releaseManualAll);
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) releaseManualAll();
    });

    document.querySelectorAll('[data-motor]').forEach(button => {
      button.addEventListener('click', () => {
        clearManualState();
        const query = new URLSearchParams({
          id: button.dataset.motor,
          dir: button.dataset.dir,
          speed: speedSlider.value
        });
        sendCommand('/motor?' + query.toString(), 'Motor ' + button.dataset.motor);
      });
    });

    document.querySelectorAll('[data-mode]').forEach(button => {
      button.addEventListener('click', () => {
        clearManualState();
        const query = new URLSearchParams({ mode: button.dataset.mode, speed: speedSlider.value });
        sendCommand('/group?' + query.toString(), button.textContent);
      });
    });

    document.getElementById('stop-all').addEventListener('click', forceStopAll);

    async function checkStatus() {
      if (inFlight || activeDrive !== null) return;
      try {
        const response = await fetch('/status', { cache: 'no-store' });
        if (!response.ok) throw new Error('HTTP ' + response.status);
        const data = await response.json();
        if (data.cameraIp) {
          detectedCameraIp = data.cameraIp;
          if (!camUrlInput.value) camUrlInput.value = 'http://' + data.cameraIp;
        }
        if (data.yoloUrl) {
          detectedYoloUrl = data.yoloUrl;
          if (!yoloUrlInput.value) yoloUrlInput.value = data.yoloUrl;
        }
        const parts = [];
        parts.push(data.cameraIp ? ('Câmera: ' + data.cameraIp) : 'Câmera pendente');
        parts.push(data.yoloUrl ? 'YOLO pronto' : 'YOLO pendente');
        autoReadyHint.textContent = parts.join(' · ');
        setConnection(true);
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

void stopAllMotorsLocked() {
  for (size_t i = 0; i < MOTOR_COUNT; ++i) {
    writePwm(motors[i], 0);
    digitalWrite(motors[i].in1Pin, LOW);
    digitalWrite(motors[i].in2Pin, LOW);
    motorActive[i] = false;
  }
}

void setMotorLocked(size_t index, int direction, uint8_t speed) {
  const Motor &motor = motors[index];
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

void recordCommandLocked() {
  lastMotorCommandAt = millis();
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
    if (ip.isEmpty()) {
      sendJsonError(request, 400, "IP invalido");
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

  server.on("/stop-all", HTTP_GET, [](AsyncWebServerRequest *request) {
    xSemaphoreTake(motorMutex, portMAX_DELAY);
    autonomousActive = false;
    stopAllMotorsLocked();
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
    bool anyMotorActive = false;
    for (bool active : motorActive) {
      anyMotorActive = anyMotorActive || active;
    }
    if (anyMotorActive &&
        static_cast<uint32_t>(millis() - lastMotorCommandAt) >=
            FAILSAFE_TIMEOUT_MS) {
      autonomousActive = false;
      stopAllMotorsLocked();
      Serial.println("Fail-safe: motores parados por inatividade.");
    }
    xSemaphoreGive(motorMutex);
  }
  delay(10);
}
