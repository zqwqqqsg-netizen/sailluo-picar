#!/usr/bin/env python3
"""赛罗奥特曼小车后台监控页（仅使用 Python 标准库）。"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

HOST = "0.0.0.0"
PORT = 8090
SERVICES = ["picar-face", "picar-voicebot", "bt-keep", "netdata", "frpc"]
SERVICE_LABELS = {
    "picar-face": "人脸识别",
    "picar-voicebot": "语音对话",
    "bt-keep": "蓝牙保活",
    "netdata": "Netdata 监控",
    "frpc": "frp 通道",
}
BRAIN_HEALTH_URL = "http://171.19.1.242:8765/health"

_cache_lock = threading.Lock()
_cache = {"at": 0.0, "data": None}
_cpu_lock = threading.Lock()
_cpu_last = None


def run(cmd, timeout=4):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as e:
        return 1, "", str(e)


def service_status(name):
    code, out, _ = run(["systemctl", "is-active", name], timeout=3)
    state = out or "unknown"
    return {"name": name, "label": SERVICE_LABELS.get(name, name),
            "state": state, "active": state == "active"}


def cpu_percent():
    global _cpu_last
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            parts = [int(x) for x in f.readline().split()[1:]]
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        total = sum(parts)
        with _cpu_lock:
            last = _cpu_last
            _cpu_last = (total, idle)
        if not last:
            return None
        dt = total - last[0]
        di = idle - last[1]
        if dt <= 0:
            return None
        return round(max(0.0, min(100.0, (1 - di / dt) * 100)), 1)
    except Exception:
        return None


def memory_status():
    vals = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                vals[k] = int(v.strip().split()[0]) * 1024
        total = vals.get("MemTotal", 0)
        avail = vals.get("MemAvailable", vals.get("MemFree", 0))
        used = max(0, total - avail)
        return {
            "total_gb": round(total / 1024**3, 2),
            "used_gb": round(used / 1024**3, 2),
            "available_gb": round(avail / 1024**3, 2),
            "percent": round(used / total * 100, 1) if total else None,
        }
    except Exception:
        return {"total_gb": None, "used_gb": None, "available_gb": None, "percent": None}


def temperature():
    code, out, _ = run(["vcgencmd", "measure_temp"], timeout=2)
    m = re.search(r"temp=([0-9.]+)", out)
    if code == 0 and m:
        return float(m.group(1))
    try:
        return round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()) / 1000, 1)
    except Exception:
        return None


def uptime_text():
    try:
        sec = int(float(Path("/proc/uptime").read_text().split()[0]))
        d, rem = divmod(sec, 86400)
        h, rem = divmod(rem, 3600)
        m = rem // 60
        if d:
            return f"{d}天 {h}小时 {m}分"
        return f"{h}小时 {m}分"
    except Exception:
        return "未知"


def journal(unit, lines=260):
    _, out, _ = run(["journalctl", "-u", unit, "--no-pager", "-n", str(lines),
                     "--output=short-iso"], timeout=5)
    return out.splitlines() if out else []


def log_time(line):
    m = re.match(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})", line)
    if m:
        return m.group(2)
    m = re.search(r"\b(\d{2}:\d{2}:\d{2})\b", line)
    return m.group(1) if m else ""


def voice_status(service_active):
    lines = journal("picar-voicebot", 320)
    person = "unknown"
    try:
        person = Path("/tmp/person.txt").read_text(encoding="utf-8").strip() or "unknown"
    except Exception:
        pass

    state = "正在监听“洛洛”" if service_active else "语音服务已停止"
    if service_active:
        for line in reversed(lines):
            low = line.lower()
            if "listening for" in low:
                state = "正在监听“洛洛”"
                break
            if "recording utterance" in low:
                state = "正在录音"
                break
            if "playing reply" in low or "kws mode: sensitive" in low:
                state = "正在播放回复（可喊洛洛打断）"
                break
            if "sending to chat" in low or "chat person" in low:
                state = "正在思考并合成回复"
                break
            if "wake detected" in low:
                state = "已唤醒"
                break

    turns = []
    current = None
    for line in lines:
        m = re.search(r"ASR:\s*(.*)$", line)
        if m:
            current = {"time": log_time(line), "asr": m.group(1).strip(), "reply": ""}
            turns.append(current)
            continue
        m = re.search(r"REPLY:\s*(.*)$", line)
        if m:
            if current is None or current.get("reply"):
                current = {"time": log_time(line), "asr": "", "reply": m.group(1).strip()}
                turns.append(current)
            else:
                current["reply"] = m.group(1).strip()
    return {"person": person, "state": state, "dialogues": turns[-8:]}


def face_status():
    lines = journal("picar-face", 360)
    events = []
    latest_person = "未识别"
    latest_score = None
    latest_greet = ""
    for line in lines:
        m = re.search(r"\bREC\s+(\S+)\s+([0-9.]+)", line)
        if m:
            name, score = m.group(1), float(m.group(2))
            if name != "None":
                latest_person, latest_score = name, score
            item = {"time": log_time(line), "type": "REC", "name": name, "score": score,
                    "text": f"REC {name} {score:.3f}"}
            if events and events[-1]["type"] == "REC" and events[-1]["name"] == name:
                events[-1] = item  # 连续同名只保留最新一条，避免刷屏
            else:
                events.append(item)
            continue
        m = re.search(r"\bGREET\s+(\S+)", line)
        if m:
            latest_greet = m.group(1)
            events.append({"time": log_time(line), "type": "GREET", "name": latest_greet,
                           "score": None, "text": f"GREET {latest_greet}"})
    return {
        "latest_person": latest_person,
        "latest_score": latest_score,
        "latest_greet": latest_greet,
        "events": events[-8:],
    }


def brain_health():
    started = time.time()
    try:
        req = urllib.request.Request(BRAIN_HEALTH_URL, headers={"User-Agent": "picar-dashboard"})
        with urllib.request.urlopen(req, timeout=2) as r:
            body = r.read(1000).decode("utf-8", "replace").strip()
            return {"online": r.status == 200, "status_code": r.status,
                    "detail": body[:300], "latency_ms": round((time.time() - started) * 1000)}
    except urllib.error.HTTPError as e:
        return {"online": False, "status_code": e.code, "detail": str(e),
                "latency_ms": round((time.time() - started) * 1000)}
    except Exception as e:
        return {"online": False, "status_code": None, "detail": str(e),
                "latency_ms": round((time.time() - started) * 1000)}


def bluetooth_status():
    """Connected + paired Bluetooth devices with roles and battery."""
    def parse_devices(out):
        devs = []
        for line in out.splitlines():
            m = re.match(r"Device\s+([0-9A-Fa-f:]{17})\s+(.*)$", line.strip())
            if m:
                devs.append({"mac": m.group(1).upper(), "name": m.group(2).strip()})
        return devs

    _, out_conn, _ = run(["bluetoothctl", "devices", "Connected"], timeout=4)
    _, out_paired, _ = run(["bluetoothctl", "devices", "Paired"], timeout=4)
    connected = {d["mac"]: d for d in parse_devices(out_conn)}
    devices = []
    for d in parse_devices(out_paired):
        mac = d["mac"]
        item = {"mac": mac, "name": d["name"], "connected": mac in connected,
                "roles": [], "battery": None, "usage": ""}
        if item["connected"]:
            _, info, _ = run(["bluetoothctl", "info", mac], timeout=4)
            uuids = re.findall(r"UUID:\s*(.+?)\s*\(([0-9a-f-]{36})\)", info)
            names = [u[0] for u in uuids]
            if any("Audio Sink" in n for n in names):
                item["roles"].append("播放 A2DP")
            if any("Handsfree" in n for n in names):
                item["roles"].append("通话 HFP")
            if any("Headset" in n for n in names):
                item["roles"].append("耳机 HSP")
            m = re.search(r"Battery Percentage:.*?\((\d+)\)", info)
            if m:
                item["battery"] = int(m.group(1))
            if mac == "90:2B:D2:AD:4A:9F":
                item["usage"] = "当前语音输出"
            elif mac == "50:88:11:1F:45:A4":
                item["usage"] = "备选麦克风（HFP 未开麦）"
        devices.append(item)
    devices.sort(key=lambda x: (not x["connected"], x["name"]))

    mic = "USB 麦克风"
    code, ps, _ = run(["ps", "-eo", "args"], timeout=3)
    if code == 0:
        if "PROFILE=sco" in ps:
            mic = "红米音箱（蓝牙 HFP）"
        elif "arecord" in ps:
            mic = "USB 麦克风"
    return {"devices": devices, "mic": mic, "speaker": "华为AI音箱（蓝牙 A2DP）"}


def collect_status():
    now = time.time()
    with _cache_lock:
        if _cache["data"] is not None and now - _cache["at"] < 2:
            return _cache["data"]

    services = [service_status(s) for s in SERVICES]
    svc_map = {s["name"]: s["active"] for s in services}
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except Exception:
        load = []
    data = {
        "ok": True,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "services": services,
        "system": {
            "cpu_percent": cpu_percent(),
            "load": load,
            "memory": memory_status(),
            "temperature_c": temperature(),
            "uptime": uptime_text(),
        },
        "voice": voice_status(svc_map.get("picar-voicebot", False)),
        "face": face_status(),
        "brain": brain_health(),
        "bluetooth": bluetooth_status(),
    }
    with _cache_lock:
        _cache["at"] = now
        _cache["data"] = data
    return data


def do_action(action):
    if action == "stop-playback":
        code, _, err = run(["sudo", "-n", "pkill", "-9", "-x", "aplay"], timeout=5)
        if code in (0, 1):  # 1 = 当前没有播放进程，也视为成功
            return True, "已停止当前播放"
        return False, err or "停止播放失败"
    if action == "restart-face":
        code, _, err = run(["sudo", "-n", "systemctl", "restart", "picar-face"], timeout=15)
        return code == 0, "人脸服务已重启" if code == 0 else (err or "重启失败")
    if action == "restart-voice":
        code, _, err = run(["sudo", "-n", "systemctl", "restart", "picar-voicebot"], timeout=15)
        return code == 0, "语音服务已重启" if code == 0 else (err or "重启失败")
    return False, "未知操作"


AUDIO_CONFIG = "/home/pi/audio_config.json"


def list_audio_options():
    outputs = []
    _, out, _ = run(["bluealsa-aplay", "-L"], timeout=5)
    lines = (out or "").splitlines()
    for i, l in enumerate(lines):
        m = re.search(r"bluealsa:SRV=org\.bluealsa,DEV=([0-9A-Fa-f:]{17}),PROFILE=a2dp", l)
        if m:
            mac = m.group(1).upper()
            name = ""
            if i + 1 < len(lines):
                name = lines[i + 1].strip().split(",")[0].strip()
            outputs.append({"value": "bluealsa:DEV=%s,PROFILE=a2dp" % mac,
                            "label": "%s [%s]" % (name or mac, mac)})
    inputs = []
    _, out, _ = run(["arecord", "-l"], timeout=5)
    for m in re.finditer(r"card (\d+): (\S+) \[([^\]]+)\], device (\d+)", out or ""):
        cid = m.group(2)
        inputs.append({"value": "plughw:CARD=%s,DEV=%s" % (cid, m.group(4)),
                       "label": "%s (%s)" % (cid, m.group(3).strip())})
    cur = {"output": "", "input": ""}
    try:
        cfg = json.loads(Path(AUDIO_CONFIG).read_text(encoding="utf-8"))
        cur["output"] = cfg.get("output", "")
        cur["input"] = cfg.get("input", "")
    except Exception:
        pass
    return {"outputs": outputs, "inputs": inputs, "current": cur}


def save_audio_config(output, inp):
    cfg = {"output": output or "", "input": inp or ""}
    Path(AUDIO_CONFIG).write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    code, _, err = run(["sudo", "-n", "systemctl", "restart", "picar-voicebot"], timeout=15)
    return code == 0, ("已保存并重启语音服务" if code == 0 else (err or "保存后重启失败"))


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>赛罗奥特曼 · 后台监控</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--card:#151d33;--card2:#10182b;--text:#edf2ff;--muted:#9fb0d0;--line:#28365c;--ok:#36d399;--bad:#fb7185;--warn:#fbbf24;--blue:#60a5fa}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at top,#17264c,#0b1020 55%);color:var(--text);font-family:system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1180px;margin:auto;padding:16px}header{display:flex;justify-content:space-between;gap:12px;align-items:end;margin:6px 0 14px}h1{font-size:24px;margin:0}h2{font-size:17px;margin:0 0 12px}.sub{color:var(--muted);font-size:13px}.grid{display:grid;grid-template-columns:1.35fr 1fr;gap:14px}.card{background:linear-gradient(180deg,var(--card),var(--card2));border:1px solid var(--line);border-radius:16px;padding:15px;box-shadow:0 10px 28px #0005}.camera{grid-row:span 2}.camwrap{background:#05070d;border-radius:12px;overflow:hidden;aspect-ratio:4/3;display:grid;place-items:center}.camwrap img{width:100%;height:100%;object-fit:contain}.metrics{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}.metric{background:#0d1528;border:1px solid var(--line);border-radius:12px;padding:10px}.metric b{display:block;font-size:22px;margin-top:4px}.label{color:var(--muted);font-size:12px}.svc{display:flex;justify-content:space-between;align-items:center;padding:9px 0;border-bottom:1px solid #223258}.svc:last-child{border:0}.pill{padding:3px 9px;border-radius:99px;font-size:12px;background:#26365f}.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}.list{display:grid;gap:9px}.item{background:#0d1528;border:1px solid var(--line);border-radius:11px;padding:9px}.time{color:var(--muted);font-size:12px}.asr{color:#bfdbfe}.reply{color:#bbf7d0}.actions{display:grid;grid-template-columns:repeat(3,1fr);gap:9px}button{border:1px solid #3b82f6;background:#1d4ed8;color:white;border-radius:11px;padding:11px 8px;font-size:14px}button.stop{background:#7f1d1d;border-color:#ef4444}button:active{transform:scale(.98)}button:disabled{opacity:.55}.wide{grid-column:1/-1}.empty{color:var(--muted)}@media(max-width:820px){.grid{grid-template-columns:1fr}.camera{grid-row:auto}header{display:block}.actions{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}}
</style>
</head>
<body><main>
<header><div><h1>赛罗奥特曼 · 后台监控</h1><div class="sub">摄像头、人脸、语音与系统状态</div></div><div class="sub" id="updated">正在加载…</div></header>
<div class="grid">
<section class="card camera"><h2>实时摄像头</h2><div class="camwrap"><img id="camera" alt="小车摄像头实时画面"></div><p class="sub">画面来自小车 8081 MJPEG 流；若黑屏，点下方按钮重连。</p><button onclick="reloadCamera()">重连摄像头画面</button></section>
<section class="card"><h2>服务状态</h2><div id="services"></div></section>
<section class="card"><h2>系统状态</h2><div class="metrics">
<div class="metric"><span class="label">CPU 使用率</span><b id="cpu">—</b></div>
<div class="metric"><span class="label">温度</span><b id="temp">—</b></div>
<div class="metric"><span class="label">内存</span><b id="mem">—</b></div>
<div class="metric"><span class="label">负载 / 运行时长</span><b id="load">—</b></div>
</div></section>
<section class="card"><h2>语音对话</h2><p>当前识别到的人：<b id="person">—</b></p><p>监听状态：<b id="voiceState">—</b></p><div class="list" id="dialogues"></div></section>
<section class="card"><h2>人脸识别</h2><p>最近识别：<b id="faceLatest">—</b></p><div class="list" id="faceEvents"></div></section>
<section class="card"><h2>5070 语音服务</h2><p id="brain">—</p><p class="sub" id="brainDetail"></p></section>
<section class="card"><h2>蓝牙设备</h2><p>麦克风输入：<b id="micSrc">—</b> · 扬声器输出：<b id="spkSrc">—</b></p><div id="btDevices"></div></section>
<section class="card"><h2>音频设备（手动选择）</h2><p class="sub">选择语音的输出（蓝牙扬声器）与输入（麦克风），保存后自动重启语音服务。</p>
<div style="display:grid;gap:10px">
<div><span class="label">输出 / 蓝牙扬声器</span><select id="audioOut" style="width:100%;padding:8px;border-radius:9px;background:#0d1528;color:var(--text);border:1px solid var(--line)"></select></div>
<div><span class="label">输入 / 麦克风</span><select id="audioIn" style="width:100%;padding:8px;border-radius:9px;background:#0d1528;color:var(--text);border:1px solid var(--line)"></select></div>
<button onclick="saveAudio()">保存并重启语音服务</button>
</div><p class="sub" id="audioMsg"></p></section>
<section class="card wide"><h2>操作</h2><div class="actions">
<button class="stop" onclick="act('stop-playback','确定停止当前播放吗？')">停止当前播放</button>
<button onclick="act('restart-face','确定重启人脸服务吗？')">重启人脸服务</button>
<button onclick="act('restart-voice','确定重启语音服务吗？')">重启语音服务</button>
</div><p class="sub" id="actionMsg"></p></section>
</div></main>
<script>
const $=id=>document.getElementById(id);
function reloadCamera(){$('camera').src=`http://${location.hostname}:8081/?t=${Date.now()}`;}
reloadCamera();
function el(tag,text,cls){const e=document.createElement(tag);e.textContent=text||'';if(cls)e.className=cls;return e;}
function personName(p){return p==='owner'?'主人':p==='zhengyi'?'郑亦':p==='waipo'?'外婆':p==='mama'?'郑亦妈妈':'未识别';}
async function refresh(){
 try{
  const r=await fetch('/api/status',{cache:'no-store'}); if(!r.ok)throw new Error(r.status);
  const d=await r.json(); $('updated').textContent='更新于 '+d.timestamp;
  const sv=$('services'); sv.replaceChildren();
  d.services.forEach(s=>{const row=el('div','','svc');row.append(el('span',s.label));const p=el('span',s.active?'运行中':s.state,'pill '+(s.active?'ok':'bad'));row.append(p);sv.append(row);});
  $('cpu').textContent=d.system.cpu_percent==null?'—':d.system.cpu_percent+'%';
  $('temp').textContent=d.system.temperature_c==null?'—':d.system.temperature_c+'°C';
  const m=d.system.memory; $('mem').textContent=m.percent==null?'—':`${m.used_gb}/${m.total_gb} GB · ${m.percent}%`;
  $('load').textContent=`${(d.system.load||[]).join(' / ')||'—'} · ${d.system.uptime}`;
  $('person').textContent=personName(d.voice.person); $('voiceState').textContent=d.voice.state;
  const dl=$('dialogues'); dl.replaceChildren();
  if(!d.voice.dialogues.length)dl.append(el('div','暂无对话记录','empty'));
  d.voice.dialogues.slice().reverse().forEach(t=>{const x=el('div','','item');x.append(el('div',t.time,'time'));if(t.asr)x.append(el('div','你：'+t.asr,'asr'));if(t.reply)x.append(el('div','赛罗：'+t.reply,'reply'));dl.append(x);});
  $('faceLatest').textContent=d.face.latest_person==='未识别'?'未识别':`${personName(d.face.latest_person)}（${d.face.latest_score}）`;
  const fl=$('faceEvents'); fl.replaceChildren();
  if(!d.face.events.length)fl.append(el('div','暂无识别记录','empty'));
  d.face.events.slice().reverse().forEach(e=>{const x=el('div','','item');x.append(el('div',e.time,'time'));x.append(el('div',e.type==='GREET'?`已向 ${personName(e.name)} 打招呼`:`识别 ${personName(e.name)} · ${e.score}`));fl.append(x);});
  $('brain').innerHTML=d.brain.online?'<span class="ok">在线</span>':'<span class="bad">离线</span>';
  $('brain').append(document.createTextNode(` · ${d.brain.latency_ms} ms${d.brain.status_code?' · HTTP '+d.brain.status_code:''}`));
  $('brainDetail').textContent=d.brain.detail||'';
  const bt=d.bluetooth||{devices:[]}; $('micSrc').textContent=bt.mic||'—'; $('spkSrc').textContent=bt.speaker||'—';
  const bl=$('btDevices'); bl.replaceChildren();
  if(!bt.devices.length)bl.append(el('div','暂无已配对蓝牙设备','empty'));
  bt.devices.forEach(dev=>{const row=el('div','','svc');const left=el('span');left.append(el('div',dev.name));const sub=el('div',dev.mac+(dev.roles&&dev.roles.length?' · '+dev.roles.join(' / '):'')+(dev.usage?' · '+dev.usage:''),'time');left.append(sub);row.append(left);const st=dev.connected?('已连接'+(dev.battery!=null?' · 电量 '+dev.battery+'%':'')):'未连接';row.append(el('span',st,'pill '+(dev.connected?'ok':'bad')));bl.append(row);});
 }catch(e){$('updated').textContent='状态读取失败：'+e.message;}
}
async function act(action,msg){
 if(!confirm(msg))return;
 document.querySelectorAll('button').forEach(b=>b.disabled=true); $('actionMsg').textContent='正在执行…';
 try{const r=await fetch('/api/action/'+action,{method:'POST'});const d=await r.json();$('actionMsg').textContent=d.message||(d.ok?'完成':'失败');}
 catch(e){$('actionMsg').textContent='执行失败：'+e.message;}
 document.querySelectorAll('button').forEach(b=>b.disabled=false); setTimeout(refresh,1200);
}
async function loadAudio(){
 try{const r=await fetch('/api/audio',{cache:'no-store'});const d=await r.json();
  const o=$('audioOut');o.replaceChildren();
  (d.outputs||[]).forEach(x=>{const op=el('option',x.label);op.value=x.value;if(x.value===d.current.output)op.selected=true;o.append(op);});
  if(!(d.outputs||[]).length){const op=el('option','(无可用蓝牙输出)');op.value='';o.append(op);}
  const i=$('audioIn');i.replaceChildren();
  (d.inputs||[]).forEach(x=>{const op=el('option',x.label);op.value=x.value;if(x.value===d.current.input)op.selected=true;i.append(op);});
 }catch(e){}
}
async function saveAudio(){
 const m=$('audioMsg');m.textContent='保存中…';
 try{const r=await fetch('/api/audio/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({output:$('audioOut').value,input:$('audioIn').value})});
  const d=await r.json();m.textContent=d.message||(d.ok?'已保存':'失败');}catch(e){m.textContent='失败：'+e.message;}
 setTimeout(refresh,1500);
}
loadAudio();
refresh(); setInterval(refresh,3000);
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "PicarDashboard/1.0"

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} - {fmt % args}", flush=True)

    def send_json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/status":
            self.send_json(collect_status())
        elif self.path == "/api/audio":
            self.send_json(list_audio_options())
        elif self.path == "/health":
            self.send_json({"ok": True, "service": "picar-dashboard"})
        else:
            self.send_json({"ok": False, "message": "not found"}, 404)

    def do_POST(self):
        if self.path.rstrip("/") == "/api/audio/save":
            try:
                n = int(self.headers.get("Content-Length", 0) or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                out = body.get("output", "")
                inp = body.get("input", "")
                ok, msg = save_audio_config(out, inp)
            except Exception as e:
                ok, msg = False, "保存失败：%s" % e
            with _cache_lock:
                _cache["at"] = 0.0
                _cache["data"] = None
            self.send_json({"ok": ok, "message": msg}, 200 if ok else 500)
            return
        prefix = "/api/action/"
        if not self.path.startswith(prefix):
            self.send_json({"ok": False, "message": "not found"}, 404)
            return
        action = self.path[len(prefix):].strip("/")
        ok, msg = do_action(action)
        with _cache_lock:
            _cache["at"] = 0.0
            _cache["data"] = None
        self.send_json({"ok": ok, "message": msg}, 200 if ok else 500)


if __name__ == "__main__":
    print(f"picar-dashboard listening on {HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
