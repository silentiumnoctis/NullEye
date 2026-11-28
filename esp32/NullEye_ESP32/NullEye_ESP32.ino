/*
 * NullEye ESP32 Firmware v2.0
 * ─────────────────────────────────────────────
 * WiFi CSI-based human presence & motion detection
 * Dynamic WiFi config — credentials saved in NVRAM
 * No Bluetooth — WiFi only
 * ─────────────────────────────────────────────
 * Board     : ESP32 Dev Module (WROOM-32)
 * Port      : /dev/ttyUSB0  @ 115200
 * Partition : No OTA (2MB APP / 2MB SPIFFS)
 * ─────────────────────────────────────────────
 * First boot : No WiFi saved → AP "NullEye-Setup" starts
 *              OR send  WIFI:<ssid>:<password>  via serial
 * Reset WiFi : Hold BOOT button (GPIO0) 3 seconds on power-up
 * ─────────────────────────────────────────────
 * Author : Silentium Noctis / DefenX Solutions
 * For authorized security research only.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <Preferences.h>
#include <WebServer.h>
#include <DNSServer.h>
#include <ArduinoJson.h>
#include "esp_wifi.h"

// ─────────────────────────────────────────────
//  Constants
// ─────────────────────────────────────────────
#define SERIAL_BAUD    115200
#define HEARTBEAT_MS   3000
#define CSI_SEND_EVERY 2
#define SUBCARRIERS    52
#define BOOT_PIN       0           // GPIO0 = BOOT button
#define RESET_HOLD_MS  3000        // hold 3 s to clear WiFi

// ─────────────────────────────────────────────
//  NVRAM
// ─────────────────────────────────────────────
Preferences prefs;

// ─────────────────────────────────────────────
//  CSI state
// ─────────────────────────────────────────────
static volatile bool   g_csi_ready  = false;
static volatile int8_t g_buf[SUBCARRIERS * 2];
static portMUX_TYPE    g_mux = portMUX_INITIALIZER_UNLOCKED;
static int             g_csi_counter = 0;

// ─────────────────────────────────────────────
//  Serial JSON helpers
// ─────────────────────────────────────────────
static void serialSend(JsonDocument &doc) {
    String out;
    serializeJson(doc, out);
    Serial.println(out);
}

static void sendStatus(const char *msg) {
    JsonDocument d;
    d["event"] = "status";
    d["msg"]   = msg;
    serialSend(d);
}

static void sendEvent(const char *ev, const char *key, const char *val) {
    JsonDocument d;
    d["event"] = ev;
    d[key]     = val;
    serialSend(d);
}

// ─────────────────────────────────────────────
//  NVRAM helpers
// ─────────────────────────────────────────────
static String nvGet(const char *key) {
    prefs.begin("nulleye", true);
    String v = prefs.getString(key, "");
    prefs.end();
    return v;
}

static void nvSet(const char *key, const char *val) {
    prefs.begin("nulleye", false);
    prefs.putString(key, val);
    prefs.end();
}

static void nvClear() {
    prefs.begin("nulleye", false);
    prefs.clear();
    prefs.end();
}

// ─────────────────────────────────────────────
//  CSI callback
// ─────────────────────────────────────────────
static void IRAM_ATTR csi_callback(void *ctx, wifi_csi_info_t *info) {
    if (!info || !info->buf || info->len < 2) return;
    g_csi_counter++;
    if (g_csi_counter % CSI_SEND_EVERY != 0) return;
    int count = info->len / 2;
    if (count > SUBCARRIERS) count = SUBCARRIERS;
    portENTER_CRITICAL_ISR(&g_mux);
    memcpy((void *)g_buf, info->buf, count * 2);
    g_csi_ready = true;
    portEXIT_CRITICAL_ISR(&g_mux);
}

// ─────────────────────────────────────────────
//  WiFi connect (STA mode)
// ─────────────────────────────────────────────
static bool wifiConnect(const String &ssid, const String &pass) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(ssid.c_str(), pass.c_str());

    char msg[80];
    snprintf(msg, sizeof(msg), "Connecting to: %s", ssid.c_str());
    sendStatus(msg);

    for (int i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++)
        delay(500);

    if (WiFi.status() == WL_CONNECTED) {
        snprintf(msg, sizeof(msg), "WiFi OK — IP: %s  RSSI: %ddBm",
                 WiFi.localIP().toString().c_str(), WiFi.RSSI());
        sendStatus(msg);
        return true;
    }
    sendStatus("WiFi FAILED — wrong password or SSID not found");
    return false;
}

// ─────────────────────────────────────────────
//  Enable CSI
// ─────────────────────────────────────────────
static void csiStart() {
    wifi_csi_config_t cfg = {
        .lltf_en           = true,
        .htltf_en          = false,
        .stbc_htltf2_en    = false,
        .ltf_merge_en      = true,
        .channel_filter_en = false,
        .manu_scale        = false,
        .shift             = 0
    };
    esp_wifi_set_csi_rx_cb(csi_callback, NULL);
    esp_wifi_set_csi_config(&cfg);
    esp_wifi_set_csi(true);
    sendStatus("CSI active — NullEye ready");
}

// ─────────────────────────────────────────────
//  AP + Captive Portal (first-time setup)
// ─────────────────────────────────────────────
static const char* AP_SSID = "NullEye-Setup";
static const char* AP_PASS = "";     // open — no password

static WebServer cfgServer(80);
static DNSServer dnsServer;

static const char CONFIG_PAGE[] PROGMEM = R"RAW(<!DOCTYPE html>
<html><head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NullEye WiFi Setup</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#030810;color:#ccc;font-family:monospace;display:flex;justify-content:center;align-items:center;min-height:100vh;padding:20px}
.card{background:#070f1c;border:1px solid #0d2a3a;border-radius:10px;padding:28px;width:100%;max-width:360px}
h1{color:#00ffcc;font-size:1.3rem;letter-spacing:3px;margin-bottom:6px}
p{font-size:.7rem;color:#446;margin-bottom:20px;letter-spacing:1px}
label{display:block;font-size:.65rem;color:#446;letter-spacing:1px;text-transform:uppercase;margin-bottom:4px;margin-top:14px}
input,select{width:100%;background:#0a1a28;border:1px solid #0d2a3a;color:#ccc;padding:8px 10px;border-radius:4px;font-family:monospace;font-size:.85rem;outline:none}
input:focus,select:focus{border-color:#00ffcc}
button{margin-top:20px;width:100%;background:#00ffcc;color:#030810;border:none;padding:10px;border-radius:4px;font-family:monospace;font-size:.9rem;font-weight:bold;letter-spacing:2px;cursor:pointer}
button:hover{background:#00ccaa}
#msg{margin-top:14px;font-size:.75rem;text-align:center;min-height:18px;color:#ff8800}
</style></head><body>
<div class="card">
  <h1>◉ NULL EYE</h1>
  <p>WiFi Setup — Ek dafa karo, hamesha ke liye</p>
  <label>WiFi Network (SSID)</label>
  <select id="ssid" onchange="if(this.value=='__manual__')document.getElementById('mssid').style.display='block';else document.getElementById('mssid').style.display='none'">
    <option value="">Loading...</option>
    <option value="__manual__">Manually enter...</option>
  </select>
  <input id="mssid" placeholder="Enter SSID manually" style="display:none;margin-top:6px">
  <label>Password</label>
  <input id="pass" type="password" placeholder="WiFi password">
  <button onclick="save()">CONNECT &amp; SAVE</button>
  <div id="msg"></div>
</div>
<script>
fetch('/scan').then(r=>r.json()).then(nets=>{
  const sel=document.getElementById('ssid');
  sel.innerHTML='<option value="">Select network...</option>';
  nets.forEach(n=>{sel.innerHTML+=`<option value="${n}">${n}</option>`});
  sel.innerHTML+='<option value="__manual__">Manually enter...</option>';
}).catch(()=>{
  document.getElementById('ssid').innerHTML='<option value="__manual__">Enter manually</option>';
  document.getElementById('mssid').style.display='block';
});
function save(){
  const ssid=(document.getElementById('ssid').value==='__manual__'||document.getElementById('ssid').value==='')
    ?document.getElementById('mssid').value
    :document.getElementById('ssid').value;
  const pass=document.getElementById('pass').value;
  if(!ssid){document.getElementById('msg').textContent='SSID enter karo!';return}
  document.getElementById('msg').textContent='Saving...';
  fetch('/save',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},
    body:'ssid='+encodeURIComponent(ssid)+'&pass='+encodeURIComponent(pass)})
  .then(r=>r.text()).then(t=>{document.getElementById('msg').style.color='#00ffcc';document.getElementById('msg').textContent=t})
  .catch(()=>{document.getElementById('msg').textContent='Error — try again'});
}
</script></body></html>)RAW";

static void handleRoot() {
    cfgServer.send(200, "text/html", CONFIG_PAGE);
}

static void handleScan() {
    int n = WiFi.scanNetworks();
    JsonDocument doc;
    JsonArray arr = doc.to<JsonArray>();
    for (int i = 0; i < n; i++) arr.add(WiFi.SSID(i).c_str());
    String out;
    serializeJson(doc, out);
    cfgServer.send(200, "application/json", out);
}

static void handleSave() {
    String ssid = cfgServer.arg("ssid");
    String pass = cfgServer.arg("pass");
    if (ssid.length() == 0) {
        cfgServer.send(400, "text/plain", "SSID empty!");
        return;
    }
    nvSet("ssid", ssid.c_str());
    nvSet("pass", pass.c_str());
    cfgServer.send(200, "text/plain",
        "Saved! ESP32 ab reboot ho raha hai... USB reconnect karo aur NullEye dashboard open karo.");
    delay(1500);
    ESP.restart();
}

static void startConfigPortal() {
    sendStatus("No WiFi saved — AP mode shuru ho raha hai");
    sendEvent("wifi_setup", "ap_ssid", AP_SSID);

    WiFi.mode(WIFI_AP_STA);
    WiFi.softAP(AP_SSID, AP_PASS);
    delay(500);

    dnsServer.start(53, "*", WiFi.softAPIP());

    cfgServer.on("/",       handleRoot);
    cfgServer.on("/scan",   handleScan);
    cfgServer.on("/save",   HTTP_POST, handleSave);
    cfgServer.onNotFound(   handleRoot);
    cfgServer.begin();

    char msg[80];
    snprintf(msg, sizeof(msg),
        "AP: 'NullEye-Setup' (open) — browser mein 192.168.4.1 kholo");
    sendStatus(msg);

    // Block here — serve config portal until reboot
    while (true) {
        dnsServer.processNextRequest();
        cfgServer.handleClient();

        // Also watch serial for WIFI: command while in AP mode
        if (Serial.available()) {
            String line = Serial.readStringUntil('\n');
            line.trim();
            if (line.startsWith("WIFI:")) {
                int c1 = line.indexOf(':', 5);
                if (c1 > 0) {
                    String s = line.substring(5, c1);
                    String p = line.substring(c1 + 1);
                    nvSet("ssid", s.c_str());
                    nvSet("pass", p.c_str());
                    sendStatus("WiFi saved via serial — rebooting...");
                    delay(500);
                    ESP.restart();
                }
            }
        }
        delay(1);
    }
}

// ─────────────────────────────────────────────
//  Parse serial commands in main loop
// ─────────────────────────────────────────────
static void handleSerial() {
    if (!Serial.available()) return;
    String line = Serial.readStringUntil('\n');
    line.trim();

    // WIFI:<ssid>:<password>  — save new WiFi and reboot
    if (line.startsWith("WIFI:")) {
        int c1 = line.indexOf(':', 5);
        if (c1 < 0) { sendStatus("Bad format — use WIFI:ssid:password"); return; }
        String s = line.substring(5, c1);
        String p = line.substring(c1 + 1);
        nvSet("ssid", s.c_str());
        nvSet("pass", p.c_str());
        sendStatus("WiFi credentials saved — rebooting...");
        delay(500);
        ESP.restart();
    }

    // STATUS — print current saved SSID
    if (line == "STATUS") {
        String ssid = nvGet("ssid");
        char msg[64];
        snprintf(msg, sizeof(msg), "Saved SSID: %s", ssid.length() ? ssid.c_str() : "(none)");
        sendStatus(msg);
    }

    // RESET — clear WiFi and reboot to AP mode
    if (line == "RESET") {
        nvClear();
        sendStatus("WiFi cleared — rebooting to setup mode...");
        delay(500);
        ESP.restart();
    }
}

// ─────────────────────────────────────────────
//  setup
// ─────────────────────────────────────────────
void setup() {
    Serial.begin(SERIAL_BAUD);
    pinMode(BOOT_PIN, INPUT_PULLUP);
    delay(800);
    sendStatus("NullEye v2.0 booting...");

    // Check BOOT button hold → factory reset
    if (digitalRead(BOOT_PIN) == LOW) {
        unsigned long t = millis();
        sendStatus("BOOT held — hold 3s to reset WiFi...");
        while (digitalRead(BOOT_PIN) == LOW) {
            if (millis() - t >= RESET_HOLD_MS) {
                nvClear();
                sendStatus("WiFi reset! Rebooting to setup mode...");
                delay(500);
                ESP.restart();
            }
            delay(50);
        }
    }

    // Load saved credentials
    String ssid = nvGet("ssid");
    String pass = nvGet("pass");

    if (ssid.length() == 0) {
        // No credentials — start captive portal
        startConfigPortal();   // never returns
    }

    // Try connecting with saved credentials
    if (!wifiConnect(ssid, pass)) {
        // Connection failed — start captive portal
        sendStatus("Connect failed — starting setup portal...");
        delay(1000);
        startConfigPortal();   // never returns
    }

    csiStart();
}

// ─────────────────────────────────────────────
//  loop
// ─────────────────────────────────────────────
static unsigned long g_hb_ts = 0;

void loop() {
    // Handle serial commands (WiFi update, reset, status)
    handleSerial();

    // Send CSI data
    if (g_csi_ready) {
        int8_t local_buf[SUBCARRIERS * 2];
        portENTER_CRITICAL(&g_mux);
        memcpy(local_buf, (void *)g_buf, sizeof(local_buf));
        g_csi_ready = false;
        portEXIT_CRITICAL(&g_mux);

        JsonDocument doc;
        doc["event"] = "csi";
        doc["ts"]    = millis();
        JsonArray arr = doc["amp"].to<JsonArray>();
        for (int i = 0; i < SUBCARRIERS; i++) {
            float I = local_buf[i * 2];
            float Q = local_buf[i * 2 + 1];
            arr.add((int)sqrtf(I * I + Q * Q));
        }
        serialSend(doc);
    }

    // Heartbeat + auto-reconnect
    unsigned long now = millis();
    if (now - g_hb_ts >= HEARTBEAT_MS) {
        g_hb_ts = now;
        if (WiFi.status() != WL_CONNECTED) {
            sendStatus("WiFi lost — reconnecting...");
            String ssid = nvGet("ssid");
            String pass = nvGet("pass");
            wifiConnect(ssid, pass);
            csiStart();
        }
        JsonDocument hb;
        hb["event"] = "heartbeat";
        hb["wifi"]  = WiFi.status() == WL_CONNECTED ? 1 : 0;
        hb["rssi"]  = WiFi.RSSI();
        hb["ch"]    = WiFi.channel();
        serialSend(hb);
    }
}
