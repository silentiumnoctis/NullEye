#!/usr/bin/env python3
"""
NullEye Host v2.0 — WiFi CSI Human Presence Visualizer
Radar + Thermal heatmap + Breathing detector
"""

import serial, json, glob, argparse, sys, time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from collections import deque
from scipy.signal import butter, filtfilt
from scipy.fft import rfft, rfftfreq

# ── Args ──────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--port",      default=None)
parser.add_argument("--baud",      default=115200, type=int)
parser.add_argument("--threshold", default=12,     type=float)
parser.add_argument("--window",    default=200,    type=int)
args = parser.parse_args()

SUBCARRIERS   = 52
THRESH        = args.threshold
WINDOW        = args.window
RADAR_SIZE    = 60     # radar grid NxN
SAMPLE_RATE   = 5      # approx CSI samples per second

# ── Port ──────────────────────────────────────
def find_port():
    for p in ["/dev/ttyUSB*", "/dev/ttyACM*"]:
        pts = sorted(glob.glob(p))
        if pts: return pts[0]
    return "/dev/ttyUSB0"

PORT = args.port or find_port()
print(f"\n  ◉ NullEye v2.0 — WiFi CSI Presence Detector")
print(f"  Port: {PORT}  |  Threshold: {THRESH}\n")

try:
    ser = serial.Serial(PORT, args.baud, timeout=0.05)
except Exception as e:
    print(f"[ERROR] {e}"); sys.exit(1)

# ── Buffers ───────────────────────────────────
amp_hist      = deque(maxlen=WINDOW)     # (WINDOW, 52)
var_hist      = deque(maxlen=WINDOW)     # float
presence_hist = deque(maxlen=WINDOW)     # 0/1
radar_decay   = np.zeros((RADAR_SIZE, RADAR_SIZE))  # fades over time
thermal_grid  = np.zeros((RADAR_SIZE, RADAR_SIZE))  # current frame
breath_buf    = deque(maxlen=SAMPLE_RATE * 30)       # 30s for FFT

# ── Thermal colormap (black→blue→cyan→green→yellow→red→white) ──
thermal_colors = [
    (0.0,  (0.0,  0.0,  0.0)),
    (0.15, (0.0,  0.0,  0.6)),
    (0.35, (0.0,  0.6,  0.8)),
    (0.55, (0.0,  0.8,  0.3)),
    (0.75, (1.0,  0.8,  0.0)),
    (0.9,  (1.0,  0.2,  0.0)),
    (1.0,  (1.0,  1.0,  1.0)),
]
cmap_thermal = LinearSegmentedColormap.from_list(
    "thermal",
    [(v, c) for v, c in thermal_colors]
)

# ── Figure ────────────────────────────────────
plt.style.use('dark_background')
fig = plt.figure(figsize=(16, 9), facecolor='#050505')
fig.suptitle('◉  N U L L E Y E  —  WiFi CSI Room Presence',
             color='#00ffcc', fontsize=16, fontweight='bold', y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig,
                       hspace=0.38, wspace=0.32,
                       left=0.05, right=0.97, top=0.92, bottom=0.07)

ax_radar  = fig.add_subplot(gs[:, 0])       # full left column — radar
ax_therm  = fig.add_subplot(gs[0, 1])       # thermal activity map
ax_breath = fig.add_subplot(gs[1, 1])       # breathing FFT
ax_csi    = fig.add_subplot(gs[0, 2])       # raw CSI waterfall
ax_status = fig.add_subplot(gs[1, 2])       # status / info

for ax in [ax_radar, ax_therm, ax_breath, ax_csi, ax_status]:
    ax.set_facecolor('#0a0a0a')

# ─────────────────────────────────────────────
#  RADAR (polar)
# ─────────────────────────────────────────────
ax_radar.remove()
ax_radar = fig.add_subplot(gs[:, 0], projection='polar')
ax_radar.set_facecolor('#050505')
ax_radar.set_title('Motion Radar', color='#00ffcc', fontsize=11, pad=12)
ax_radar.set_theta_zero_location('N')
ax_radar.set_theta_direction(-1)
ax_radar.tick_params(colors='#333')
ax_radar.set_ylim(0, 1)
ax_radar.yaxis.set_visible(False)
ax_radar.grid(color='#1a3a2a', linewidth=0.5)

# Radar rings labels
for r, lbl in [(0.33, '3m'), (0.66, '6m'), (1.0, '9m')]:
    ax_radar.text(np.pi/4, r, lbl, color='#336655', fontsize=7, ha='center')

# Blip history on radar
BLIP_COUNT = 80
radar_angles = np.zeros(BLIP_COUNT)
radar_radii  = np.zeros(BLIP_COUNT)
radar_alphas = np.zeros(BLIP_COUNT)
blip_idx = 0

radar_scatter = ax_radar.scatter([], [], s=[], c=[], cmap='hot', alpha=0.7,
                                  vmin=0, vmax=1)
sweep_line, = ax_radar.plot([0, 0], [0, 1], color='#00ff88', lw=1.5, alpha=0.8)
sweep_angle = [0.0]

# ─────────────────────────────────────────────
#  THERMAL MAP
# ─────────────────────────────────────────────
ax_therm.set_title('Thermal Activity Map', color='#00ffcc', fontsize=10)
therm_im = ax_therm.imshow(thermal_grid, cmap=cmap_thermal,
                            vmin=0, vmax=1, aspect='auto', interpolation='bicubic')
ax_therm.set_xticks([])
ax_therm.set_yticks([])
plt.colorbar(therm_im, ax=ax_therm, label='Activity', shrink=0.8)

# Room overlay — static reference points (chairs / table)
room_objects = [
    (15, 15, '🪑'), (15, 45, '🪑'),
    (45, 15, '🪑'), (45, 45, '🪑'),
    (30, 30, '🪞'),
]
for y, x, icon in room_objects:
    ax_therm.text(x, y, icon, ha='center', va='center',
                  fontsize=9, alpha=0.35, color='white')

presence_overlay = ax_therm.text(30, 30, '', ha='center', va='center',
                                  fontsize=26, fontweight='bold', color='#00ff44',
                                  alpha=0)

# ─────────────────────────────────────────────
#  BREATHING FFT
# ─────────────────────────────────────────────
ax_breath.set_title('Breathing Rate Detection', color='#00ffcc', fontsize=10)
breath_line, = ax_breath.plot([], [], color='#00aaff', lw=1.5)
breath_peak  = ax_breath.axvline(0, color='#ff4444', ls='--', alpha=0, lw=1.5)
ax_breath.set_xlabel('Hz', color='#555', fontsize=8)
ax_breath.set_ylabel('Power', color='#555', fontsize=8)
ax_breath.set_xlim(0.1, 1.0)
ax_breath.set_ylim(0, 1)
ax_breath.tick_params(colors='#444', labelsize=7)
ax_breath.axvspan(0.1, 0.5, alpha=0.06, color='blue', label='Breathing 6-30/min')
ax_breath.axvspan(0.5, 1.0, alpha=0.06, color='red', label='Activity')
ax_breath.legend(fontsize=7, loc='upper right')
breath_rate_text = ax_breath.text(0.05, 0.88, '', transform=ax_breath.transAxes,
                                   color='#00ff88', fontsize=9)

# ─────────────────────────────────────────────
#  CSI WATERFALL
# ─────────────────────────────────────────────
ax_csi.set_title('CSI Subcarrier Waterfall', color='#00ffcc', fontsize=10)
csi_waterfall = np.zeros((80, SUBCARRIERS))
csi_im = ax_csi.imshow(csi_waterfall, aspect='auto', cmap='inferno',
                        vmin=0, vmax=45, origin='upper', interpolation='nearest')
ax_csi.set_xlabel('Subcarrier (0–51)', color='#555', fontsize=8)
ax_csi.set_ylabel('Time →', color='#555', fontsize=8)
ax_csi.tick_params(colors='#444', labelsize=7)

# ─────────────────────────────────────────────
#  STATUS PANEL
# ─────────────────────────────────────────────
ax_status.axis('off')
status_lines = [
    ax_status.text(0.05, 0.92, '◉ NullEye v2.0',
                   color='#00ffcc', fontsize=12, fontweight='bold',
                   transform=ax_status.transAxes),
    ax_status.text(0.05, 0.74, 'WiFi: connecting...',
                   color='#888', fontsize=9, transform=ax_status.transAxes),
    ax_status.text(0.05, 0.58, 'RSSI: —',
                   color='#888', fontsize=9, transform=ax_status.transAxes),
    ax_status.text(0.05, 0.42, 'CSI samples: 0',
                   color='#888', fontsize=9, transform=ax_status.transAxes),
    ax_status.text(0.05, 0.26, 'Motion: —',
                   color='#888', fontsize=9, transform=ax_status.transAxes),
]
pres_big = ax_status.text(0.5, 0.08, 'Calibrating...',
                           ha='center', color='#555', fontsize=14,
                           fontweight='bold', transform=ax_status.transAxes)

# ─────────────────────────────────────────────
#  State
# ─────────────────────────────────────────────
state = dict(wifi=0, rssi=-70, ch=0, total=0, motion_pct=0.0,
             breath_hz=0.0, human=False)

def read_events():
    evts = []
    try:
        while ser.in_waiting:
            raw = ser.readline()
            if not raw: break
            line = raw.decode('utf-8', errors='ignore').strip()
            if not line: continue
            try:    evts.append(json.loads(line))
            except: print(f"[ESP32] {line}")
    except: pass
    return evts

# ── Bandpass filter for breathing (0.1–0.5 Hz) ──
def butter_bandpass(lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    return butter(order, [lowcut/nyq, highcut/nyq], btype='band')

# ─────────────────────────────────────────────
#  Update
# ─────────────────────────────────────────────
frame_count = [0]

def update(_):
    global radar_angles, radar_radii, radar_alphas, blip_idx, csi_waterfall

    frame_count[0] += 1

    # ── Read serial ───────────────────────────
    for evt in read_events():
        ev = evt.get('event', '')

        if ev == 'csi':
            state['total'] += 1
            amp = np.array(evt.get('amp', [0]*SUBCARRIERS)[:SUBCARRIERS], dtype=float)
            amp_hist.append(amp)

            # mean amplitude for breathing buffer
            breath_buf.append(float(amp.mean()))

            # variance
            if len(amp_hist) >= 5:
                var = float(np.var(list(amp_hist), axis=0).mean())
            else:
                var = 0.0
            var_hist.append(var)

            presence = 1 if var > THRESH else 0
            presence_hist.append(presence)

            # CSI waterfall — roll up
            csi_waterfall = np.roll(csi_waterfall, 1, axis=0)
            csi_waterfall[0, :] = amp

        elif ev == 'heartbeat':
            state['wifi'] = evt.get('wifi', 0)
            state['rssi'] = evt.get('rssi', -70)
            state['ch']   = evt.get('ch', 0)

        elif ev == 'status':
            print(f"  [ESP32] {evt.get('msg','')}")

    # ── Presence score ────────────────────────
    if presence_hist:
        recent = list(presence_hist)[-30:]
        score  = sum(recent) / len(recent)
        state['human'] = score > 0.35
        state['motion_pct'] = score * 100

    # ── Breathing FFT ─────────────────────────
    if len(breath_buf) >= SAMPLE_RATE * 10:
        sig = np.array(breath_buf)
        sig = sig - sig.mean()
        if sig.std() > 0.01:
            try:
                b, a = butter_bandpass(0.1, 0.9, SAMPLE_RATE)
                sig = filtfilt(b, a, sig)
            except: pass
            freqs = rfftfreq(len(sig), 1.0/SAMPLE_RATE)
            power = np.abs(rfft(sig))
            mask  = (freqs >= 0.1) & (freqs <= 1.0)
            f_sub = freqs[mask]
            p_sub = power[mask]
            if p_sub.max() > 0:
                p_norm = p_sub / p_sub.max()
                breath_line.set_data(f_sub, p_norm)
                peak_hz = f_sub[np.argmax(p_sub)]
                state['breath_hz'] = peak_hz
                breath_peak.set_xdata([peak_hz])
                breath_peak.set_alpha(0.8)
                bpm = peak_hz * 60
                breath_rate_text.set_text(f'Peak: {peak_hz:.2f} Hz  ({bpm:.0f} breaths/min)')

    # ── Thermal map ───────────────────────────
    if len(amp_hist) >= 2:
        amp_arr  = np.array(list(amp_hist)[-20:])  # last 20 frames
        var_map  = np.var(amp_arr, axis=0)           # (52,)
        norm_var = var_map / (var_map.max() + 1e-6)

        # Map 52 subcarriers → 60×60 grid (radial + angular)
        new_grid = np.zeros((RADAR_SIZE, RADAR_SIZE))
        for i, v in enumerate(norm_var):
            # each subcarrier → ring + sector in grid
            ring = int((i / SUBCARRIERS) * (RADAR_SIZE//2))
            angle_step = 2 * np.pi / SUBCARRIERS
            cx, cy = RADAR_SIZE//2, RADAR_SIZE//2
            for r in range(max(0, ring-2), min(RADAR_SIZE//2, ring+3)):
                theta = i * angle_step
                gx = int(cx + r * np.cos(theta))
                gy = int(cy + r * np.sin(theta))
                if 0 <= gx < RADAR_SIZE and 0 <= gy < RADAR_SIZE:
                    new_grid[gy, gx] = max(new_grid[gy, gx], v)

        # Smooth + blend with decay
        from scipy.ndimage import gaussian_filter
        new_grid = gaussian_filter(new_grid, sigma=3)
        thermal_grid[:] = 0.75 * thermal_grid + 0.25 * new_grid
        therm_im.set_array(thermal_grid)
        therm_im.set_clim(0, max(thermal_grid.max(), 0.01))

    # Presence overlay on thermal
    if state['human']:
        presence_overlay.set_text('👤')
        presence_overlay.set_alpha(0.7)
    else:
        presence_overlay.set_alpha(0)

    # ── Radar sweep ───────────────────────────
    sweep_angle[0] = (sweep_angle[0] + 0.08) % (2 * np.pi)
    sweep_line.set_data([sweep_angle[0], sweep_angle[0]], [0, 1])

    # Add blip on motion
    if var_hist and list(var_hist)[-1] > THRESH:
        v  = min(list(var_hist)[-1] / (THRESH * 3), 1.0)
        # random-ish angle near sweep
        jitter = np.random.uniform(-0.3, 0.3)
        ang = sweep_angle[0] + jitter
        rad = np.random.uniform(0.1, 0.9)

        radar_angles[blip_idx] = ang
        radar_radii [blip_idx] = rad
        radar_alphas[blip_idx] = v
        blip_idx = (blip_idx + 1) % BLIP_COUNT

    # Decay blip alphas
    radar_alphas *= 0.97

    # Draw active blips
    mask = radar_alphas > 0.05
    if mask.any():
        color_vals = radar_alphas[mask]
        radar_scatter.set_offsets(np.c_[radar_angles[mask], radar_radii[mask]])
        radar_scatter.set_array(color_vals)
        radar_scatter.set_sizes(color_vals * 60 + 5)
    else:
        radar_scatter.set_offsets(np.empty((0, 2)))

    # ── CSI waterfall ─────────────────────────
    csi_im.set_array(csi_waterfall)

    # ── Status ───────────────────────────────
    wifi_str = f"WiFi: ✓ OK  (ch {state['ch']})" if state['wifi'] else "WiFi: ✗ DOWN"
    status_lines[1].set_text(wifi_str)
    status_lines[1].set_color('#00ff88' if state['wifi'] else '#ff4444')
    status_lines[2].set_text(f"RSSI: {state['rssi']} dBm")
    status_lines[3].set_text(f"CSI samples: {state['total']}")
    status_lines[4].set_text(f"Motion: {state['motion_pct']:.0f}%")

    if state['human']:
        pres_big.set_text('⚠ HUMAN\nDETECTED')
        pres_big.set_color('#00ff44')
    else:
        pres_big.set_text('Room Empty')
        pres_big.set_color('#334433')

    return (radar_scatter, sweep_line, therm_im, csi_im,
            breath_line, breath_peak, presence_overlay)

# ─────────────────────────────────────────────
#  Run
# ─────────────────────────────────────────────
try:
    from scipy.ndimage import gaussian_filter
    ani = animation.FuncAnimation(fig, update, interval=100,
                                  blit=False, cache_frame_data=False)
    plt.show()
except KeyboardInterrupt:
    pass
finally:
    ser.close()
    print("\n  [NullEye] Closed.")
