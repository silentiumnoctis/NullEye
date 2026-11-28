#!/usr/bin/env python3
"""
NullEye Server v2.0
Reads ESP32 CSI via serial, serves web dashboard on localhost:5000
"""
import serial, json, glob, threading, time, math
import numpy as np
from flask import Flask, render_template_string
from flask_socketio import SocketIO

# ── Serial ──────────────────────────────────
BAUD = 115200
def find_port():
    for p in ["/dev/ttyUSB*", "/dev/ttyACM*"]:
        import glob as g
        pts = sorted(g.glob(p))
        if pts: return pts[0]
    return "/dev/ttyUSB0"

PORT = find_port()
THRESH = 12
WINDOW = 150
SUBCARRIERS = 52

# ── State ────────────────────────────────────
amp_hist   = []
var_hist   = []
pres_hist  = []
breath_buf = []
breath_ts  = []

# Baseline (must be captured with EMPTY ROOM)
BASELINE_N    = 30
baseline_buf  = []
baseline_mean = None   # mean amp per subcarrier — empty room
baseline_var  = None   # variance per subcarrier — empty room noise floor
baseline_dev_thresh = None  # adaptive threshold from baseline self-deviation

# Presence detection state
pres_score_hist = []   # rolling presence scores for smoothing
PRES_WINDOW     = 20   # smooth over last 20 frames

# ── Ghost entity system ──────────────────────────────
import random as _rng
ghost_entities   = []      # [{'id':int,'spawn':float,'duration':float}]
ghost_id_ctr     = 0
ghost_spawn_cool = 0       # frames cooldown between ghost spawns
ghost_departed   = []      # IDs that just expired (cleared after emit)
GHOST_SPAWN_COOL = 30      # ~6s between spawns
GHOST_DUR_MIN    = 120     # 2 min
GHOST_DUR_MAX    = 180     # 3 min

# ── Person counting (event-based) ────────────────────
raw_conf_ring   = []       # raw confidence per frame for delta detection
RAW_RING_SIZE   = 30       # 30 frames ~ 6s
evt_cooldown    = 0        # frames remaining before next event allowed
evt_empty_since = None     # time.time() when room went empty
last_event_type = None     # 'enter' | 'exit' | 'reset' | None


state = dict(wifi=0, rssi=-70, ch=0, total=0,
             human=False, pres_conf=0,
             motion_pct=0.0,
             breath_hz=0.0, breath_bpm=0.0,
             calibrating=True, calib_left=BASELINE_N)

# ── Flask + SocketIO ─────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = 'nulleye'
sio = SocketIO(app, cors_allowed_origins='*', async_mode='threading')

# ── Serial reader thread ─────────────────────
def serial_worker():
    global amp_hist, var_hist, pres_hist, breath_buf, breath_ts
    global baseline_buf, baseline_mean, baseline_var, baseline_dev_thresh, pres_score_hist
    global raw_conf_ring, evt_cooldown, evt_empty_since, last_event_type
    global ghost_entities, ghost_id_ctr, ghost_spawn_cool, ghost_departed

    ser = None
    while True:
        try:
            if ser is None or not ser.is_open:
                ser = serial.Serial(PORT, BAUD, timeout=1)
                print(f"[NullEye] Serial opened: {PORT}")

            # Send any queued serial commands (e.g. WiFi config)
            while _serial_send_queue:
                ser.write(_serial_send_queue.pop(0))

            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if not line: continue

            try:
                evt = json.loads(line)
            except:
                print(f"[ESP32] {line}")
                continue

            ev = evt.get('event', '')

            if ev == 'csi':
                state['total'] += 1
                amp = np.array(evt.get('amp', [0]*SUBCARRIERS)[:SUBCARRIERS], dtype=float)

                amp_hist   = (amp_hist   + [amp.tolist()])[-WINDOW:]
                breath_buf = (breath_buf + [float(amp.mean())])[-300:]
                breath_ts  = (breath_ts  + [evt.get('ts', 0)])[-300:]

                # ── Baseline capture (MUST be empty room) ─────────────────
                if baseline_mean is None:
                    baseline_buf.append(amp.tolist())
                    state['calibrating'] = True
                    state['calib_left']  = max(0, BASELINE_N - len(baseline_buf))
                    state['human']       = False
                    state['pres_conf']   = 0
                    state['motion_pct']  = 0.0

                    if len(baseline_buf) >= BASELINE_N:
                        b  = np.array(baseline_buf)              # (N, 52)
                        baseline_mean = b.mean(axis=0)           # empty-room mean amp
                        baseline_var  = np.var(b, axis=0) + 1.0 # empty-room noise floor

                        # Compute self-deviation of baseline (natural noise level)
                        # This gives us an adaptive threshold
                        devs = np.abs(b - baseline_mean)         # (N, 52)
                        norm_devs = devs / np.sqrt(baseline_var) # normalised
                        scores = norm_devs.sum(axis=1)           # (N,) per-frame score
                        baseline_dev_thresh = float(scores.mean() + 4 * scores.std())
                        print(f"[NullEye] Baseline done — adaptive threshold={baseline_dev_thresh:.2f}")
                        state['calibrating'] = False
                        state['calib_left']  = 0
                else:
                    state['calibrating'] = False
                    state['calib_left']  = 0

                    # ── 3-Signal Presence Detection ───────────────────────
                    # Signal 1: Amplitude deviation from baseline
                    #   Body always changes multipath — even completely still person
                    amp_dev   = np.abs(amp - baseline_mean)
                    norm_dev  = amp_dev / np.sqrt(baseline_var)
                    dev_score = float(norm_dev.sum())

                    # Signal 2: Temporal variance (motion / breathing)
                    if len(amp_hist) >= 10:
                        arr10   = np.array(amp_hist[-10:])
                        per_var = np.var(arr10, axis=0)
                        var     = float(per_var.mean())
                        norm_var_score = float((per_var / baseline_var).sum())
                    else:
                        var = 0.0
                        norm_var_score = 0.0

                    # Signal 3: Count of subcarriers shifted > 2-sigma from baseline
                    shifted_subs = int(np.sum(norm_dev > 2.0))

                    # Adaptive threshold based on baseline self-deviation
                    thresh = baseline_dev_thresh if baseline_dev_thresh else 30.0

                    # Score each signal (0 or 1)
                    s1 = 1 if dev_score        > thresh        else 0
                    s2 = 1 if norm_var_score   > thresh * 0.4  else 0
                    s3 = 1 if shifted_subs     > 12            else 0
                    votes = s1 + s2 + s3

                    # Raw presence: majority vote (at least 2/3)
                    raw_present = votes >= 2

                    # Confidence: 0–100 based on how far above threshold
                    raw_conf = min(100, int(
                        (dev_score / max(thresh, 1)) * 50 +
                        (norm_var_score / max(thresh * 0.4, 1)) * 25 +
                        (shifted_subs / 52) * 25
                    ))

                    # Temporal smoothing — avoid flickering
                    pres_score_hist.append(raw_conf)
                    pres_score_hist[:] = pres_score_hist[-PRES_WINDOW:]
                    smooth_conf = int(sum(pres_score_hist) / len(pres_score_hist))

                    # Hysteresis: need conf>55 to go OCCUPIED, <25 to go EMPTY
                    if state['human']:
                        state['human']     = smooth_conf > 25
                    else:
                        state['human']     = smooth_conf > 55

                    state['pres_conf']  = smooth_conf
                    state['motion_pct'] = round(min(100.0, float(norm_var_score / max(thresh*0.4, 1) * 100)), 1)

                    print(f"[PRES] dev={dev_score:.1f} thr={thresh:.1f} var={norm_var_score:.1f} subs={shifted_subs} votes={votes} conf={smooth_conf}")

                    # ── Ghost Detector: motion event → ghost spawns ───────
                    now_t = time.time()

                    # Motion trigger: big spike across many subcarriers
                    ghost_trigger = (shifted_subs > 18 or dev_score > thresh * 0.9)

                    if ghost_spawn_cool > 0:
                        ghost_spawn_cool -= 1
                    elif ghost_trigger and baseline_mean is not None:
                        ghost_id_ctr += 1
                        duration = _rng.uniform(GHOST_DUR_MIN, GHOST_DUR_MAX)
                        ghost_entities.append({
                            'id':       ghost_id_ctr,
                            'spawn':    now_t,
                            'duration': duration,
                        })
                        ghost_spawn_cool = GHOST_SPAWN_COOL
                        last_event_type  = 'enter'
                        print(f"[GHOST] #{ghost_id_ctr} spawned — vanishes in {duration:.0f}s")

                    # Check for expired ghosts
                    expired = [g for g in ghost_entities
                               if now_t - g['spawn'] >= g['duration']]
                    for g in expired:
                        ghost_entities.remove(g)
                        ghost_departed.append(g['id'])
                        last_event_type = 'exit'
                        print(f"[GHOST] #{g['id']} vanished")

                    # Variance for waterfall / graph
                    var_hist = (var_hist + [var])[-WINDOW:]

                # breathing FFT — run every 10 samples once we have >= 30
                if state['total'] % 10 == 0 and len(breath_buf) >= 30:
                    from scipy.fft import rfft, rfftfreq
                    sig = np.array(breath_buf) - np.mean(breath_buf)
                    # compute actual sample rate from ESP32 timestamps (ms → Hz)
                    if len(breath_ts) >= 2 and breath_ts[-1] != breath_ts[0]:
                        fs = (len(breath_ts) - 1) / ((breath_ts[-1] - breath_ts[0]) / 1000.0)
                    else:
                        fs = 2.0  # fallback
                    fs = max(0.5, min(fs, 20.0))  # clamp to sane range
                    freqs = rfftfreq(len(sig), 1/fs)
                    power = np.abs(rfft(sig))
                    # breathing 6–30 breaths/min = 0.1–0.5 Hz
                    mask  = (freqs >= 0.1) & (freqs <= 0.5)
                    if mask.any() and power[mask].max() > 0:
                        peak = freqs[mask][np.argmax(power[mask])]
                        state['breath_hz']  = round(float(peak), 3)
                        state['breath_bpm'] = round(float(peak)*60, 1)
                        print(f"[FFT] fs={fs:.2f}Hz  peak={peak:.3f}Hz  bpm={state['breath_bpm']}")

                # Push to browser
                payload = {
                    'amp':          amp.tolist(),
                    'var':          round(var, 2),
                    'var_hist':     var_hist[-80:],
                    'human':        state['human'],
                    'motion_pct':    state['motion_pct'],
                    'total':         state['total'],
                    'breath_bpm':    state['breath_bpm'],
                    'wifi':          state['wifi'],
                    'rssi':          state['rssi'],
                    'pres_conf':     state['pres_conf'],
                    'calibrating':   state['calibrating'],
                    'baseline_done': baseline_mean is not None,
                    'calib_left':    state['calib_left'],
                    'ghost_count':    len(ghost_entities),
                    'ghost_entities': [{'id': g['id'],
                                        'remaining': round(max(0, g['duration'] - (time.time() - g['spawn'])), 1),
                                        'duration':  round(g['duration'], 1)}
                                       for g in ghost_entities],
                    'ghost_departed': ghost_departed[:],
                    'last_event':     last_event_type,
                }
                ghost_departed.clear()
                sio.emit('frame', payload)

            elif ev == 'heartbeat':
                state['wifi'] = evt.get('wifi', 0)
                state['rssi'] = evt.get('rssi', -70)
                state['ch']   = evt.get('ch', 0)
                sio.emit('heartbeat', state)

            elif ev == 'status':
                msg = evt.get('msg','')
                print(f"  [ESP32] {msg}")
                sio.emit('status', {'msg': msg})

        except serial.SerialException as e:
            print(f"[Serial] {e} — retrying in 3s")
            ser = None
            time.sleep(3)
        except Exception as e:
            time.sleep(0.1)

# ── Recalibrate endpoint ─────────────────────
@app.route('/recalibrate', methods=['POST'])
def recalibrate():
    global baseline_buf, baseline_mean, baseline_var, baseline_dev_thresh, pres_score_hist
    baseline_buf       = []
    baseline_mean      = None
    baseline_var       = None
    baseline_dev_thresh= None
    pres_score_hist    = []
    state['calibrating']  = True
    state['calib_left']   = BASELINE_N
    state['human']        = False
    state['pres_conf']    = 0
    sio.emit('status', {'msg': 'Recalibrating — ROOM KHALI KARO (30 samples chahiye)'})
    print("[NullEye] Recalibration started")
    return ('', 204)

# ── Manual count adjustment ──────────────────────────
@app.route('/api/count/adjust', methods=['POST'])
def count_adjust():
    global ghost_entities, ghost_id_ctr, last_event_type
    data  = request.get_json(force=True)
    delta = int(data.get('delta', 0))
    if delta > 0:
        ghost_id_ctr += 1
        ghost_entities.append({'id': ghost_id_ctr, 'spawn': time.time(),
                                'duration': _rng.uniform(GHOST_DUR_MIN, GHOST_DUR_MAX)})
        last_event_type = 'manual'
    elif delta < 0 and ghost_entities:
        ghost_entities.pop()
        last_event_type = 'manual'
    return {'ok': True, 'count': len(ghost_entities)}

@app.route('/api/count/reset', methods=['POST'])
def count_reset():
    global ghost_entities, last_event_type
    ghost_entities.clear()
    last_event_type = 'reset'
    return {'ok': True}

# ── WiFi config endpoint (sends WIFI:ssid:pass to ESP32 serial) ──
_serial_send_queue = []   # thread-safe queue for serial writes

@app.route('/api/wifi', methods=['POST'])
def api_wifi():
    data = request.get_json(force=True)
    ssid = (data.get('ssid') or '').strip()
    pwd  = (data.get('pass') or '').strip()
    if not ssid:
        return {'ok': False, 'msg': 'SSID empty'}, 400
    cmd = f"WIFI:{ssid}:{pwd}\n"
    _serial_send_queue.append(cmd.encode())
    print(f"[NullEye] WiFi config queued: WIFI:{ssid}:***")
    return {'ok': True, 'msg': f'ESP32 ko bheja: WIFI:{ssid}  — reboot hoga, 10s wait karo'}

from flask import request

# ── HTML Dashboard ───────────────────────────
DASHBOARD = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NullEye — WiFi CSI Presence</title>
<style>
  :root {
    --bg:      #030810;
    --panel:   #070f1c;
    --border:  #0d2a3a;
    --accent:  #00ffcc;
    --red:     #ff3344;
    --orange:  #ff8800;
    --green:   #00ff88;
    --dim:     #1a3a4a;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: #ccc;
    font-family: 'Courier New', monospace;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  /* Header */
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 20px;
    border-bottom: 1px solid var(--border);
    background: #040c16;
  }
  header h1 {
    font-size: 1.3rem;
    color: var(--accent);
    letter-spacing: 4px;
    text-shadow: 0 0 12px var(--accent);
  }
  .hdr-status { display: flex; gap: 20px; font-size: 0.75rem; }
  .hdr-item   { color: #445; }
  .hdr-item span { color: var(--accent); }
  .dot { width:8px;height:8px;border-radius:50%;display:inline-block;
         background:#333; margin-right:5px; }
  .dot.on  { background: var(--green); box-shadow: 0 0 6px var(--green); }
  .dot.off { background: var(--red); }

  /* Main grid */
  .grid {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    grid-template-rows: 1fr 1fr;
    gap: 8px;
    padding: 8px;
    min-height: 0;
  }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .panel-title {
    font-size: 0.68rem;
    letter-spacing: 2px;
    color: var(--accent);
    padding: 6px 10px 4px;
    border-bottom: 1px solid var(--border);
    text-transform: uppercase;
    opacity: 0.8;
  }
  .panel canvas { flex: 1; width: 100%; display: block; }

  /* Radar spans 2 rows */
  .radar-panel { grid-row: 1 / 3; }

  /* Presence big display */
  .presence-panel {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
  }
  .presence-icon {
    font-size: 5rem;
    transition: all 0.4s;
    filter: grayscale(1) brightness(0.3);
  }
  .presence-icon.active {
    filter: none;
    animation: pulse 1.2s infinite;
  }
  @keyframes pulse {
    0%,100% { text-shadow: 0 0 10px #00ff44; transform: scale(1); }
    50%      { text-shadow: 0 0 30px #00ff44, 0 0 60px #00ff44; transform: scale(1.08); }
  }
  .presence-label {
    font-size: 1.5rem;
    letter-spacing: 3px;
    color: #334;
    transition: all 0.4s;
  }
  .presence-label.active { color: var(--green); text-shadow: 0 0 10px var(--green); }

  .stats-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    padding: 8px;
    font-size: 0.72rem;
  }
  .stat-box {
    background: #0a1a28;
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 6px 8px;
    text-align: center;
  }
  .stat-label { color: #446; font-size: 0.6rem; letter-spacing: 1px; text-transform: uppercase; }
  .stat-value { color: var(--accent); font-size: 1.1rem; font-weight: bold; margin-top: 2px; }

  /* Breathing gauge */
  .breath-gauge-box { position: relative; }
  .breath-gauge-wrap {
    position: relative;
    display: inline-block;
    width: 80px; height: 80px;
    margin: 4px auto 0;
  }
  .breath-gauge-wrap canvas { display: block; }
  .breath-gauge-center {
    position: absolute;
    top: 50%; left: 50%;
    transform: translate(-50%, -50%);
    text-align: center;
    line-height: 1.1;
  }
  #stat-breath-num {
    display: block;
    color: var(--accent);
    font-size: 1.3rem;
    font-weight: bold;
    font-family: 'Share Tech Mono', monospace;
  }
  .breath-unit {
    display: block;
    color: #446;
    font-size: 0.5rem;
    letter-spacing: 2px;
  }

  /* Motion bar */
  .motion-bar-wrap { padding: 4px 10px; }
  .motion-bar-bg {
    height: 6px;
    background: #0a1a28;
    border-radius: 3px;
    overflow: hidden;
    border: 1px solid var(--border);
  }
  .motion-bar-fill {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, #004488, #0099ff, #00ffcc);
    transition: width 0.3s, background 0.3s;
    width: 0%;
  }
  .motion-bar-fill.high {
    background: linear-gradient(90deg, #440000, #ff4400, #ffaa00);
  }

  /* Ghost detector block */
  .count-block {
    margin-top: 8px;
    padding: 8px 10px;
    background: #0d0508;
    border: 1px solid #2a0d1a;
    border-radius: 6px;
    position: relative;
    overflow: hidden;
  }
  .count-block::before {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse at 50% 0%, rgba(180,0,80,0.06) 0%, transparent 70%);
    pointer-events: none;
  }
  .count-label {
    font-size: 0.55rem;
    letter-spacing: 2px;
    color: #664;
    text-transform: uppercase;
    margin-bottom: 4px;
  }
  .count-calib {
    font-size: 0.65rem;
    color: #ff8800;
    animation: blink 1.2s step-end infinite;
  }
  @keyframes blink { 50% { opacity: 0.3; } }
  .count-icons {
    font-size: 1.2rem;
    letter-spacing: 3px;
    min-height: 24px;
  }
  .count-number {
    font-size: 2.4rem;
    font-weight: bold;
    color: #ff6600;
    font-family: 'Share Tech Mono', monospace;
    line-height: 1;
    text-shadow: 0 0 16px #ff6600, 0 0 32px rgba(255,80,0,0.4);
  }
  .count-conf-wrap {
    display: flex;
    align-items: center;
    gap: 6px;
    margin-top: 6px;
  }
  .conf-label, .conf-pct {
    font-size: 0.55rem;
    color: #553;
    white-space: nowrap;
    letter-spacing: 1px;
  }
  .conf-bar-bg {
    flex: 1;
    height: 4px;
    background: #180808;
    border-radius: 2px;
    overflow: hidden;
  }
  .conf-bar-fill {
    height: 100%;
    border-radius: 2px;
    background: linear-gradient(90deg, #440011, #ff3300, #ff8800);
    transition: width 0.5s;
    width: 0%;
  }
  .recalib-btn {
    background: transparent;
    border: 1px solid #2a1520;
    color: #553;
    font-size: 0.6rem;
    letter-spacing: 1px;
    padding: 4px;
    border-radius: 4px;
    cursor: pointer;
    transition: color 0.2s, border-color 0.2s;
  }
  .recalib-btn:hover { color: #ff8800; border-color: #ff6600; }

  /* Ghost slot countdown bars */
  .ghost-slot {
    display: flex;
    align-items: center;
    gap: 5px;
    margin-bottom: 3px;
    animation: ghostIn 0.4s ease;
  }
  @keyframes ghostIn {
    from { opacity:0; transform: translateX(-8px); }
    to   { opacity:1; transform: translateX(0); }
  }
  .ghost-bar-bg {
    flex: 1;
    background: #180808;
    border: 1px solid #2a0d1a;
    border-radius: 2px;
    height: 5px;
    overflow: hidden;
  }
  .ghost-bar-fill {
    height: 100%;
    border-radius: 2px;
    background: linear-gradient(90deg, #440011, #cc2200, #ff6600);
    transition: width 1s linear;
  }
  .ghost-timer { font-size:0.5rem; color:#664; min-width:26px; text-align:right; }

  /* Manual adj buttons */
  .adj-btn {
    width: 26px; height: 26px;
    background: #0d0508;
    border: 1px solid #2a1520;
    color: #ff8800;
    font-size: 1rem;
    border-radius: 4px;
    cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    transition: background 0.2s;
    font-family: monospace;
  }
  .adj-btn:hover { background: #1a0a10; border-color: #ff6600; }
  .adj-btn-minus { color: #ff4444; }

  /* Paranormal flash overlay */
  #paranormal-flash {
    position: fixed; inset: 0;
    background: radial-gradient(ellipse at center, rgba(255,80,0,0.22) 0%, transparent 70%);
    pointer-events: none;
    opacity: 0;
    z-index: 9999;
    transition: opacity 0.08s;
  }

  /* Ghost event log */
  .ghost-log-entry {
    font-size: 0.58rem;
    color: #554;
    line-height: 1.5;
    letter-spacing: 0.5px;
  }
  .ghost-log-entry.new { color: #ff8800; }

  /* WiFi settings button in header */
  .wifi-btn {
    background: transparent;
    border: 1px solid var(--border);
    color: #446;
    font-size: 0.65rem;
    letter-spacing: 1px;
    padding: 4px 10px;
    border-radius: 4px;
    cursor: pointer;
    margin-left: 10px;
    transition: color .2s, border-color .2s;
  }
  .wifi-btn:hover { color: var(--accent); border-color: var(--accent); }

  /* WiFi settings panel */
  .wifi-panel {
    position: fixed;
    top: 0; right: 0;
    width: 320px;
    height: 100vh;
    background: #050d18;
    border-left: 1px solid var(--border);
    z-index: 1000;
    overflow-y: auto;
    box-shadow: -8px 0 30px rgba(0,0,0,.7);
  }
  .wifi-panel-inner { padding: 24px 20px; }
  .wifi-panel-title {
    color: var(--accent);
    font-size: 0.9rem;
    letter-spacing: 2px;
    margin-bottom: 8px;
  }
  .wifi-panel-note {
    font-size: 0.65rem;
    color: #446;
    line-height: 1.6;
    margin-bottom: 14px;
  }
  .wf-label {
    display: block;
    font-size: 0.6rem;
    color: #446;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin: 12px 0 4px;
  }
  .wf-input {
    width: 100%;
    background: #0a1a28;
    border: 1px solid var(--border);
    color: #ccc;
    padding: 8px 10px;
    border-radius: 4px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.85rem;
    outline: none;
  }
  .wf-input:focus { border-color: var(--accent); }
  .wf-btn {
    flex: 1;
    background: var(--accent);
    color: #030810;
    border: none;
    padding: 8px;
    border-radius: 4px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    font-weight: bold;
    letter-spacing: 1px;
    cursor: pointer;
  }
  .wf-btn:hover { background: #00ccaa; }
  .wf-btn-cancel {
    background: transparent;
    border: 1px solid var(--border);
    color: #446;
  }
  .wf-btn-cancel:hover { background: transparent; color: var(--red); border-color: var(--red); }
  .wf-msg {
    margin-top: 10px;
    font-size: 0.7rem;
    color: #ff8800;
    min-height: 16px;
    line-height: 1.5;
  }
</style>
</head>
<body>

<!-- Paranormal flash overlay -->
<div id="paranormal-flash"></div>

<header>
  <h1>◉ NULL EYE</h1>
  <div class="hdr-status">
    <div class="hdr-item"><span class="dot" id="wifi-dot"></span>WiFi: <span id="hdr-wifi">—</span></div>
    <div class="hdr-item">RSSI: <span id="hdr-rssi">—</span> dBm</div>
    <div class="hdr-item">Samples: <span id="hdr-total">0</span></div>
    <div class="hdr-item">Status: <span id="hdr-status" style="color:#ffaa00">Connecting...</span></div>
    <button class="wifi-btn" onclick="toggleWifiPanel()" title="WiFi Settings">⚙ WiFi</button>
  </div>
</header>

<!-- WiFi Settings Panel -->
<div id="wifi-panel" class="wifi-panel" style="display:none">
  <div class="wifi-panel-inner">
    <div class="wifi-panel-title">⚙ ESP32 WiFi Settings</div>
    <p class="wifi-panel-note">SSID aur password save hoga ESP32 ki NVRAM mein — reboot ke baad bhi yaad rahega</p>
    <label class="wf-label">WiFi SSID</label>
    <input id="wf-ssid" class="wf-input" type="text" placeholder="e.g. MyHomeWiFi">
    <label class="wf-label">Password</label>
    <input id="wf-pass" class="wf-input" type="password" placeholder="WiFi password">
    <div style="display:flex;gap:8px;margin-top:14px">
      <button class="wf-btn" onclick="saveWifi()">💾 Save &amp; Reconnect</button>
      <button class="wf-btn wf-btn-cancel" onclick="toggleWifiPanel()">✕ Cancel</button>
    </div>
    <div id="wf-msg" class="wf-msg"></div>
    <div class="wifi-panel-note" style="margin-top:12px;border-top:1px solid #0d2a3a;padding-top:10px">
      <b style="color:#446">Factory Reset:</b> Boot ke waqt BOOT button 3 second hold karo<br>
      <b style="color:#446">Serial:</b> <code>WIFI:ssid:password</code> ya <code>RESET</code>
    </div>
  </div>
</div>

<div class="grid">

  <!-- Radar -->
  <div class="panel radar-panel">
    <div class="panel-title">◎ Motion Radar</div>
    <canvas id="radar"></canvas>
  </div>

  <!-- Thermal heatmap -->
  <div class="panel">
    <div class="panel-title">▓ Thermal Activity Map</div>
    <canvas id="thermal"></canvas>
  </div>

  <!-- Presence detection -->
  <div class="panel presence-panel">
    <div class="panel-title" style="width:100%">⚡ Presence Detection</div>
    <div class="presence-icon" id="pres-icon">👤</div>
    <div class="presence-label" id="pres-label">ROOM EMPTY</div>
    <div class="stats-grid" style="width:100%">
      <div class="stat-box">
        <div class="stat-label">Motion</div>
        <div class="stat-value" id="stat-motion">0%</div>
      </div>
      <div class="stat-box breath-gauge-box">
        <div class="stat-label">Breathing</div>
        <div class="breath-gauge-wrap">
          <canvas id="breath-gauge" width="80" height="80"></canvas>
          <div class="breath-gauge-center">
            <span id="stat-breath-num">—</span>
            <span class="breath-unit">BPM</span>
          </div>
        </div>
      </div>
    </div>
    <div class="motion-bar-wrap" style="width:100%">
      <div class="motion-bar-bg"><div class="motion-bar-fill" id="motion-bar"></div></div>
    </div>

    <!-- Ghost Detector Block -->
    <div class="count-block" style="width:100%">
      <div id="count-calib" class="count-calib">⚠ ROOM KHALI KARO — 30 samples le raha hai...</div>
      <div id="count-display" style="display:none">
        <!-- Header row: count + adj buttons -->
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:5px">
          <div>
            <div class="count-label">👻 ENTITIES DETECTED</div>
            <div style="display:flex;align-items:baseline;gap:8px">
              <div class="count-number" id="count-number">0</div>
              <div id="last-event-badge" style="font-size:0.55rem;letter-spacing:1px;padding:2px 5px;border-radius:3px;background:#1a0508;color:#664;display:none"></div>
            </div>
          </div>
          <div style="display:flex;flex-direction:column;gap:3px">
            <button class="adj-btn" onclick="adjustCount(1)" title="Add ghost">＋</button>
            <button class="adj-btn adj-btn-minus" onclick="adjustCount(-1)" title="Remove ghost">－</button>
          </div>
        </div>
        <!-- Ghost entity slots (each with countdown bar) -->
        <div id="ghost-slots" style="min-height:10px;margin-bottom:4px"></div>
        <!-- Signal strength bar -->
        <div class="count-conf-wrap">
          <span class="conf-label">SIGNAL</span>
          <div class="conf-bar-bg"><div class="conf-bar-fill" id="conf-bar"></div></div>
          <span class="conf-pct" id="conf-pct">0%</span>
        </div>
        <!-- Ghost event log -->
        <div id="ghost-log" style="margin-top:5px;max-height:42px;overflow:hidden"></div>
        <!-- Buttons -->
        <div style="display:flex;gap:4px;margin-top:5px">
          <button class="recalib-btn" style="flex:1" onclick="recalibrate()">↺ Recalibrate</button>
          <button class="recalib-btn" style="flex:1;color:#ff4444;border-color:#550011" onclick="resetCount()">⊘ Banish All</button>
        </div>
      </div>
    </div>
  </div>

  <!-- CSI Waterfall -->
  <div class="panel">
    <div class="panel-title">≋ CSI Subcarrier Waterfall</div>
    <canvas id="waterfall"></canvas>
  </div>

  <!-- Variance graph -->
  <div class="panel">
    <div class="panel-title">∿ Motion Variance Signal</div>
    <canvas id="variance"></canvas>
  </div>

</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.7.5/socket.io.min.js"></script>
<script>
const socket = io();

// ── State ──────────────────────────────────
let varHistory     = new Array(80).fill(0);
let ampHistory     = [];
let thermalGrid    = new Float32Array(60 * 60).fill(0);
let waterfall      = [];
const W_ROWS       = 80;
let radarBlips     = [];
let sweepAngle     = 0;
const THRESH       = 12;
let prevGhostCount = 0;
let audioCtx       = null;

function getAudioCtx() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  return audioCtx;
}

// ── Ghost sound effects ─────────────────────
function playGhostSound(type) {
  try {
    const ctx = getAudioCtx();
    const osc  = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain); gain.connect(ctx.destination);
    if (type === 'spawn') {
      osc.type = 'sine';
      osc.frequency.setValueAtTime(120, ctx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(55, ctx.currentTime + 1.0);
      gain.gain.setValueAtTime(0.25, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 1.1);
      osc.start(ctx.currentTime); osc.stop(ctx.currentTime + 1.1);
      // Second overtone
      const osc2 = ctx.createOscillator();
      const g2   = ctx.createGain();
      osc2.connect(g2); g2.connect(ctx.destination);
      osc2.type = 'triangle';
      osc2.frequency.setValueAtTime(240, ctx.currentTime);
      osc2.frequency.exponentialRampToValueAtTime(110, ctx.currentTime + 0.8);
      g2.gain.setValueAtTime(0.1, ctx.currentTime);
      g2.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.9);
      osc2.start(ctx.currentTime); osc2.stop(ctx.currentTime + 0.9);
    } else {
      osc.type = 'sine';
      osc.frequency.setValueAtTime(300, ctx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(1200, ctx.currentTime + 0.4);
      gain.gain.setValueAtTime(0.15, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.5);
      osc.start(ctx.currentTime); osc.stop(ctx.currentTime + 0.5);
    }
  } catch(e) {}
}

// ── Paranormal screen flash ─────────────────
function triggerParanormalFlash() {
  const el = document.getElementById('paranormal-flash');
  el.style.opacity = '1';
  setTimeout(() => el.style.transition = 'opacity 0.6s', 80);
  setTimeout(() => { el.style.opacity = '0'; }, 100);
  setTimeout(() => { el.style.transition = 'opacity 0.08s'; }, 800);
}

// ── Ghost entity slot renderer ──────────────
function updateGhostSlots(entities) {
  const box = document.getElementById('ghost-slots');
  // Sync existing slots
  const existing = new Set([...box.querySelectorAll('.ghost-slot')].map(el => el.dataset.id));
  const current  = new Set(entities.map(g => String(g.id)));
  // Remove departed
  box.querySelectorAll('.ghost-slot').forEach(el => {
    if (!current.has(el.dataset.id)) el.remove();
  });
  // Add new or update existing
  entities.forEach(g => {
    const pct = Math.round((g.remaining / g.duration) * 100);
    let slot = box.querySelector(`.ghost-slot[data-id="${g.id}"]`);
    if (!slot) {
      slot = document.createElement('div');
      slot.className = 'ghost-slot';
      slot.dataset.id = g.id;
      slot.innerHTML = `<span style="font-size:.9rem">👻</span>
        <div class="ghost-bar-bg"><div class="ghost-bar-fill" style="width:${pct}%"></div></div>
        <span class="ghost-timer">${Math.round(g.remaining)}s</span>`;
      box.appendChild(slot);
    } else {
      slot.querySelector('.ghost-bar-fill').style.width = pct + '%';
      slot.querySelector('.ghost-timer').textContent    = Math.round(g.remaining) + 's';
    }
  });
}

// ── Ghost event log ─────────────────────────
function addGhostLog(msg) {
  const log = document.getElementById('ghost-log');
  const now = new Date();
  const ts  = now.getHours().toString().padStart(2,'0') + ':' +
              now.getMinutes().toString().padStart(2,'0') + ':' +
              now.getSeconds().toString().padStart(2,'0');
  const entry = document.createElement('div');
  entry.className = 'ghost-log-entry new';
  entry.textContent = `${ts}  ${msg}`;
  log.prepend(entry);
  setTimeout(() => entry.classList.remove('new'), 3000);
  // Keep only last 3 entries
  while (log.children.length > 3) log.lastChild.remove();
}

// ── Canvas refs ────────────────────────────
const radarCvs    = document.getElementById('radar');
const thermalCvs  = document.getElementById('thermal');
const waterfallCvs= document.getElementById('waterfall');
const varianceCvs = document.getElementById('variance');
const rCtx  = radarCvs.getContext('2d');
const tCtx  = thermalCvs.getContext('2d');
const wCtx  = waterfallCvs.getContext('2d');
const vCtx  = varianceCvs.getContext('2d');

function resize() {
  [radarCvs, thermalCvs, waterfallCvs, varianceCvs].forEach(c => {
    c.width  = c.offsetWidth;
    c.height = c.offsetHeight;
  });
}
window.addEventListener('resize', resize);
setTimeout(resize, 100);

// ── Thermal colour mapping ─────────────────
function thermalColor(v) {
  // 0→black, 0.2→blue, 0.4→cyan, 0.6→green, 0.8→yellow, 1→red/white
  v = Math.max(0, Math.min(1, v));
  let r, g, b;
  if      (v < 0.2) { let t=v/0.2;       r=0;            g=0;            b=Math.floor(t*180); }
  else if (v < 0.4) { let t=(v-0.2)/0.2; r=0;            g=Math.floor(t*200); b=180; }
  else if (v < 0.6) { let t=(v-0.4)/0.2; r=0;            g=200;          b=Math.floor((1-t)*180); }
  else if (v < 0.8) { let t=(v-0.6)/0.2; r=Math.floor(t*255); g=200;    b=0; }
  else              { let t=(v-0.8)/0.2;  r=255;          g=Math.floor((1-t)*200); b=0; }
  return `rgb(${r},${g},${b})`;
}

// ── Draw Radar ─────────────────────────────
function drawRadar() {
  const W = radarCvs.width, H = radarCvs.height;
  const cx = W/2, cy = H/2, R = Math.min(W,H)/2 - 10;
  rCtx.clearRect(0,0,W,H);

  // Background glow
  const grad = rCtx.createRadialGradient(cx,cy,0,cx,cy,R);
  grad.addColorStop(0,   'rgba(0,30,15,0.7)');
  grad.addColorStop(0.7, 'rgba(0,15,8,0.4)');
  grad.addColorStop(1,   'rgba(0,5,3,0)');
  rCtx.fillStyle = grad;
  rCtx.beginPath(); rCtx.arc(cx,cy,R,0,Math.PI*2); rCtx.fill();

  // Rings
  rCtx.strokeStyle = 'rgba(0,200,100,0.15)';
  rCtx.lineWidth = 1;
  [0.33, 0.66, 1.0].forEach(f => {
    rCtx.beginPath(); rCtx.arc(cx,cy,R*f,0,Math.PI*2); rCtx.stroke();
    rCtx.fillStyle = 'rgba(0,200,100,0.25)';
    rCtx.font = '9px monospace';
    rCtx.fillText(`${Math.round(f*9)}m`, cx + R*f + 3, cy);
  });

  // Cross hairs
  rCtx.strokeStyle = 'rgba(0,200,100,0.1)';
  for (let a=0; a<360; a+=45) {
    const rad = a * Math.PI/180;
    rCtx.beginPath();
    rCtx.moveTo(cx, cy);
    rCtx.lineTo(cx + R*Math.cos(rad), cy + R*Math.sin(rad));
    rCtx.stroke();
  }

  // Sweep trail
  const TRAIL = 80 * Math.PI/180;
  for (let i=0; i<20; i++) {
    const a = sweepAngle - (i/20)*TRAIL;
    const sweepGrad = rCtx.createConicalGradient ? null : null; // fallback
    rCtx.beginPath();
    rCtx.moveTo(cx, cy);
    rCtx.arc(cx, cy, R, a, a + TRAIL/20);
    rCtx.closePath();
    rCtx.fillStyle = `rgba(0,255,140,${0.06 * (1-i/20)})`;
    rCtx.fill();
  }

  // Sweep line
  rCtx.strokeStyle = '#00ff88';
  rCtx.lineWidth = 2;
  rCtx.shadowBlur = 8;
  rCtx.shadowColor = '#00ff88';
  rCtx.beginPath();
  rCtx.moveTo(cx, cy);
  rCtx.lineTo(cx + R*Math.cos(sweepAngle), cy + R*Math.sin(sweepAngle));
  rCtx.stroke();
  rCtx.shadowBlur = 0;

  // Blips
  radarBlips.forEach(b => {
    if (b.alpha < 0.02) return;
    const bx = cx + b.r * R * Math.cos(b.a);
    const by = cy + b.r * R * Math.sin(b.a);
    const sz = b.alpha * 12 + 2;
    rCtx.beginPath();
    rCtx.arc(bx, by, sz, 0, Math.PI*2);
    const g2 = rCtx.createRadialGradient(bx,by,0,bx,by,sz);
    g2.addColorStop(0, `rgba(255,220,0,${b.alpha})`);
    g2.addColorStop(1, `rgba(255,80,0,0)`);
    rCtx.fillStyle = g2;
    rCtx.fill();
  });

  // Outer ring
  rCtx.strokeStyle = 'rgba(0,255,140,0.4)';
  rCtx.lineWidth = 1.5;
  rCtx.beginPath(); rCtx.arc(cx,cy,R,0,Math.PI*2); rCtx.stroke();
}

// ── Draw Thermal ───────────────────────────
function drawThermal(ampArr, isHuman) {
  const W = thermalCvs.width, H = thermalCvs.height;
  const GW = 60, GH = 60;
  tCtx.clearRect(0,0,W,H);

  // Compute thermal grid from amp variance
  if (ampHistory.length >= 2) {
    const N   = Math.min(ampHistory.length, 15);
    const buf = ampHistory.slice(-N);
    const mean = new Float32Array(52);
    buf.forEach(a => { for(let i=0;i<52;i++) mean[i]+=a[i]; });
    for(let i=0;i<52;i++) mean[i]/=N;
    const vari = new Float32Array(52);
    buf.forEach(a => { for(let i=0;i<52;i++) vari[i]+=(a[i]-mean[i])**2; });
    for(let i=0;i<52;i++) vari[i]=Math.sqrt(vari[i]/N);
    const vmax = Math.max(...vari, 1);

    // Map 52 subcarriers → 60×60 grid (spiral/concentric)
    const grid = new Float32Array(GW*GH);
    for(let i=0;i<52;i++){
      const ring  = Math.floor((i/52)*28)+2;
      const angle = (i/52)*2*Math.PI;
      const cx2=GW/2, cy2=GH/2;
      for(let dr=-3;dr<=3;dr++){
        for(let dt=-0.15;dt<=0.15;dt+=0.05){
          const r2=ring+dr, a2=angle+dt;
          const gx=Math.round(cx2+r2*Math.cos(a2));
          const gy=Math.round(cy2+r2*Math.sin(a2));
          if(gx>=0&&gx<GW&&gy>=0&&gy<GH){
            const v=vari[i]/vmax;
            if(v>grid[gy*GW+gx]) grid[gy*GW+gx]=v;
          }
        }
      }
    }

    // Smooth (box blur 2x)
    const smooth = new Float32Array(GW*GH);
    for(let y=0;y<GH;y++) for(let x=0;x<GW;x++){
      let s=0,c=0;
      for(let dy=-2;dy<=2;dy++) for(let dx=-2;dx<=2;dx++){
        const nx=x+dx,ny=y+dy;
        if(nx>=0&&nx<GW&&ny>=0&&ny<GH){s+=grid[ny*GW+nx];c++;}
      }
      smooth[y*GW+x]=s/c;
    }

    // Blend with decay
    for(let i=0;i<GW*GH;i++) thermalGrid[i]=0.7*thermalGrid[i]+0.3*smooth[i];
  }

  // Draw pixels scaled to canvas
  const pw=W/GW, ph=H/GH;
  for(let y=0;y<GH;y++) for(let x=0;x<GW;x++){
    const v=thermalGrid[y*GW+x];
    tCtx.fillStyle=thermalColor(v);
    tCtx.fillRect(x*pw,y*ph,pw+1,ph+1);
  }

  // Room boundary
  tCtx.strokeStyle='rgba(0,255,200,0.15)';
  tCtx.lineWidth=2;
  tCtx.strokeRect(10,10,W-20,H-20);

  // Human icon overlay
  if(isHuman){
    tCtx.font=`${Math.min(W,H)*0.25}px serif`;
    tCtx.globalAlpha=0.35;
    tCtx.fillStyle='#ffffff';
    tCtx.textAlign='center';
    tCtx.textBaseline='middle';
    tCtx.fillText('👤', W/2, H/2);
    tCtx.globalAlpha=1;
  }
}

// ── Draw Waterfall ─────────────────────────
function drawWaterfall() {
  const W = waterfallCvs.width, H = waterfallCvs.height;
  wCtx.clearRect(0,0,W,H);
  const nRows = waterfall.length;
  if(!nRows) return;
  const ph = H / W_ROWS;
  const pw = W / 52;
  waterfall.forEach((row, ri) => {
    const y = ri * ph;
    row.forEach((v, ci) => {
      wCtx.fillStyle = thermalColor(Math.min(v/45, 1));
      wCtx.fillRect(ci*pw, y, pw+1, ph+1);
    });
  });
  // Subcarrier labels
  wCtx.fillStyle='rgba(0,255,180,0.3)';
  wCtx.font='8px monospace';
  wCtx.fillText('0', 2, H-2);
  wCtx.fillText('51', W-18, H-2);
}

// ── Draw Breathing BPM Ring Gauge ──────────
const breathCvs = document.getElementById('breath-gauge');
const bCtx = breathCvs ? breathCvs.getContext('2d') : null;

function drawBreathGauge(bpm) {
  if (!bCtx) return;
  const W = breathCvs.width, H = breathCvs.height;
  const cx = W/2, cy = H/2, r = W/2 - 6;
  bCtx.clearRect(0,0,W,H);

  // Background ring
  bCtx.beginPath();
  bCtx.arc(cx, cy, r, 0, Math.PI*2);
  bCtx.strokeStyle = '#0a1a28';
  bCtx.lineWidth = 6;
  bCtx.stroke();

  if (bpm > 0) {
    // Normal range 12–20 BPM; cap gauge at 30 BPM
    const frac = Math.min(bpm / 30, 1);
    const startA = -Math.PI/2;
    const endA   = startA + frac * Math.PI * 2;

    // Colored arc — green→yellow→red based on BPM
    let color;
    if (bpm < 12)       color = '#00aaff';   // too slow — blue
    else if (bpm <= 20) color = '#00ffcc';   // normal — accent
    else if (bpm <= 25) color = '#ffcc00';   // slightly fast — yellow
    else                color = '#ff3344';   // fast — red

    bCtx.beginPath();
    bCtx.arc(cx, cy, r, startA, endA);
    bCtx.strokeStyle = color;
    bCtx.lineWidth = 6;
    bCtx.lineCap = 'round';
    bCtx.shadowColor = color;
    bCtx.shadowBlur = 8;
    bCtx.stroke();
    bCtx.shadowBlur = 0;

    // Dot at tip
    const tipX = cx + r * Math.cos(endA);
    const tipY = cy + r * Math.sin(endA);
    bCtx.beginPath();
    bCtx.arc(tipX, tipY, 3, 0, Math.PI*2);
    bCtx.fillStyle = color;
    bCtx.fill();
  } else {
    // Dashed waiting ring
    bCtx.setLineDash([4, 6]);
    bCtx.beginPath();
    bCtx.arc(cx, cy, r, 0, Math.PI*2);
    bCtx.strokeStyle = '#1a3a4a';
    bCtx.lineWidth = 4;
    bCtx.stroke();
    bCtx.setLineDash([]);
  }
}

// ── Draw Variance graph ────────────────────
function drawVariance() {
  const W = varianceCvs.width, H = varianceCvs.height;
  vCtx.clearRect(0,0,W,H);
  if(!varHistory.length) return;
  const vmax = Math.max(...varHistory, THRESH*2, 1);
  const pw   = W / varHistory.length;

  // Fill area
  vCtx.beginPath();
  vCtx.moveTo(0, H);
  varHistory.forEach((v,i)=>{
    const x=i*pw, y=H - (v/vmax)*H*0.9;
    i===0 ? vCtx.lineTo(x,y) : vCtx.lineTo(x,y);
  });
  vCtx.lineTo(W,H);
  const grad=vCtx.createLinearGradient(0,0,0,H);
  grad.addColorStop(0,'rgba(0,200,255,0.6)');
  grad.addColorStop(1,'rgba(0,50,80,0.05)');
  vCtx.fillStyle=grad;
  vCtx.fill();

  // Line
  vCtx.beginPath();
  vCtx.strokeStyle='#00aaff';
  vCtx.lineWidth=1.5;
  varHistory.forEach((v,i)=>{
    const x=i*pw, y=H-(v/vmax)*H*0.9;
    i===0 ? vCtx.moveTo(x,y) : vCtx.lineTo(x,y);
  });
  vCtx.stroke();

  // Threshold line
  const ty = H - (THRESH/vmax)*H*0.9;
  vCtx.setLineDash([4,4]);
  vCtx.strokeStyle='rgba(255,60,60,0.7)';
  vCtx.lineWidth=1;
  vCtx.beginPath(); vCtx.moveTo(0,ty); vCtx.lineTo(W,ty); vCtx.stroke();
  vCtx.setLineDash([]);
  vCtx.fillStyle='rgba(255,60,60,0.6)';
  vCtx.font='9px monospace';
  vCtx.fillText('threshold', 4, ty-3);
}

// ── Animation loop ─────────────────────────
function animLoop() {
  sweepAngle = (sweepAngle + 0.04) % (Math.PI*2);
  radarBlips.forEach(b=>{ b.alpha*=0.97; });
  radarBlips = radarBlips.filter(b=>b.alpha>0.01);
  drawRadar();
  requestAnimationFrame(animLoop);
}
animLoop();

// ── Socket events ──────────────────────────
socket.on('frame', d => {
  varHistory = d.var_hist;
  ampHistory.push(d.amp);
  if(ampHistory.length>30) ampHistory.shift();

  waterfall.unshift(d.amp);
  if(waterfall.length>W_ROWS) waterfall.pop();

  // Add radar blip on motion
  if(d.var > THRESH){
    const intensity = Math.min(d.var/(THRESH*3), 1);
    radarBlips.push({
      a: sweepAngle + (Math.random()-0.5)*0.4,
      r: 0.15 + Math.random()*0.75,
      alpha: intensity
    });
  }

  // Update UI
  document.getElementById('stat-motion').textContent = d.motion_pct+'%';
  document.getElementById('hdr-total').textContent = d.total;

  // Breathing BPM gauge
  const bpm = d.breath_bpm || 0;
  document.getElementById('stat-breath-num').textContent = bpm > 0 ? bpm.toFixed(1) : '—';
  drawBreathGauge(bpm);

  const bar = document.getElementById('motion-bar');
  bar.style.width = d.motion_pct+'%';
  bar.classList.toggle('high', d.motion_pct > 50);

  const icon  = document.getElementById('pres-icon');
  const label = document.getElementById('pres-label');
  if(d.human){
    icon.classList.add('active');
    label.classList.add('active');
    label.textContent = 'HUMAN DETECTED';
  } else {
    icon.classList.remove('active');
    label.classList.remove('active');
    label.textContent = 'ROOM EMPTY';
  }

  drawThermal(d.amp, d.human);
  drawWaterfall();
  drawVariance();

  // ── Ghost detector display ────────────────────────
  const calibDiv = document.getElementById('count-calib');
  const countDiv = document.getElementById('count-display');
  if (d.calibrating || !d.baseline_done) {
    calibDiv.style.display = 'block';
    countDiv.style.display = 'none';
    const left = d.calib_left || 0;
    calibDiv.textContent = left > 0
      ? `⚠ ROOM KHALI KARO — ${left} samples baaki hain...`
      : '✓ Baseline tayyar ho rahi hai...';
  } else {
    calibDiv.style.display = 'none';
    countDiv.style.display = 'block';

    const cnt  = d.ghost_count  || 0;
    const conf = d.pres_conf    || 0;
    const ghosts = d.ghost_entities || [];

    // Departed ghosts → sound + log
    (d.ghost_departed || []).forEach(id => {
      playGhostSound('depart');
      addGhostLog(`👻 Entity #${id} vanished into the void...`);
    });

    // New ghost spawned (last_event changed to enter)
    if (d.last_event === 'enter' && cnt > (prevGhostCount || 0)) {
      triggerParanormalFlash();
      playGhostSound('spawn');
      addGhostLog(`⚡ Paranormal entity detected!`);
    }
    prevGhostCount = cnt;

    // Big count
    const numEl = document.getElementById('count-number');
    numEl.textContent = cnt;

    // Last event badge
    const badge = document.getElementById('last-event-badge');
    const evMap = { enter:'⚡ APPEARED', exit:'💨 VANISHED', reset:'✝ BANISHED', manual:'✎ MANUAL' };
    if (d.last_event && evMap[d.last_event]) {
      badge.textContent   = evMap[d.last_event];
      badge.style.display = 'inline-block';
      badge.style.color   = d.last_event === 'enter' ? '#ff8800'
                          : d.last_event === 'exit'  ? '#886644' : '#553';
    }

    // Ghost entity slots with countdown bars
    updateGhostSlots(ghosts);

    // Signal bar
    document.getElementById('conf-bar').style.width = conf + '%';
    document.getElementById('conf-pct').textContent  = conf + '%';
  }
});

function toggleWifiPanel() {
  const p = document.getElementById('wifi-panel');
  p.style.display = p.style.display === 'none' ? 'block' : 'none';
  if (p.style.display === 'block') {
    document.getElementById('wf-msg').textContent = '';
  }
}

function saveWifi() {
  const ssid = document.getElementById('wf-ssid').value.trim();
  const pass = document.getElementById('wf-pass').value;
  const msg  = document.getElementById('wf-msg');
  if (!ssid) { msg.textContent = 'SSID khali hai!'; return; }
  msg.style.color = '#ff8800';
  msg.textContent = 'ESP32 ko bhej raha hai...';
  fetch('/api/wifi', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ssid, pass})
  }).then(r=>r.json()).then(d=>{
    if (d.ok) {
      msg.style.color = '#00ffcc';
      msg.textContent = d.msg;
      setTimeout(()=>toggleWifiPanel(), 4000);
    } else {
      msg.style.color = '#ff3344';
      msg.textContent = d.msg;
    }
  }).catch(()=>{ msg.style.color='#ff3344'; msg.textContent='Server error'; });
}

function recalibrate() {
  fetch('/recalibrate', {method:'POST'});
  document.getElementById('count-calib').textContent = '● Calibrating — ROOM KHALI RAKHO 30s...';
  document.getElementById('count-calib').style.display = 'block';
  document.getElementById('count-display').style.display = 'none';
}

function adjustCount(delta) {
  fetch('/api/count/adjust', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({delta})
  });
}

function resetCount() {
  fetch('/api/count/reset', {method:'POST'});
}

socket.on('heartbeat', d => {
  const dot = document.getElementById('wifi-dot');
  dot.className = 'dot ' + (d.wifi ? 'on':'off');
  document.getElementById('hdr-wifi').textContent = d.wifi ? 'OK':'DOWN';
  document.getElementById('hdr-rssi').textContent = d.rssi;
});

socket.on('status', d => {
  document.getElementById('hdr-status').textContent = d.msg;
});

socket.on('connect', ()=>{
  document.getElementById('hdr-status').textContent = 'Connected';
  document.getElementById('hdr-status').style.color = '#00ffcc';
});
socket.on('disconnect', ()=>{
  document.getElementById('hdr-status').textContent = 'Disconnected';
  document.getElementById('hdr-status').style.color = '#ff4444';
});
</script>
</body>
</html>"""

@app.route('/')
def index():
    return render_template_string(DASHBOARD)

if __name__ == '__main__':
    t = threading.Thread(target=serial_worker, daemon=True)
    t.start()
    print(f"  [NullEye] Dashboard → http://localhost:5000")
    sio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
