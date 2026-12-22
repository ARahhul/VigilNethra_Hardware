#!/usr/bin/env python3
"""The rig's web page: watch and download recordings over Wi-Fi.

    python3 pi_web.py            # then open http://<pi address>:8080

Starts by itself at boot (crontab: @reboot). Python's standard library only.

  /          every recording, with a player and two download buttons
  /recordings.json   the same list for the VigilNetra website
  /board     the checkerboard for calibrating the cameras, full screen. While
             capture_calibration_pairs.py runs, it also shows what to do next
  /dots      a random pattern, a good target for checking distances

READ-ONLY, NO PASSWORD: anyone on the same Wi-Fi can watch and download. It
hands out exactly two files per recording, the video and the sensor log, and
nothing else on the Pi. It cannot change or delete anything.
"""
import argparse
import html
import json
import os
import re
import shutil
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlsplit

RECORDINGS = os.path.expanduser("~/recordings")
PORT = 8080
FILES = {"video.mp4": "video/mp4", "sensor_log.json": "application/json"}
NAME_OK = re.compile(r"[A-Za-z0-9_-]{1,80}")
CHUNK = 256 * 1024
# Written by capture_calibration_pairs.py. Not imported from there: that would load OpenCV.
BOARD_STATUS = "/dev/shm/vie_board.json"

STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#fff;color:#111;font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:760px;margin:0 auto;padding:28px 18px 60px}
h1{font-size:26px;line-height:1.2;margin:0 0 6px;letter-spacing:-.01em}
.intro{margin:0 0 28px;color:#555}
article{border-top:2px solid #111;padding:16px 0 30px}
h2{font-size:19px;margin:0 0 12px}
h2 small{font-weight:400;color:#555;font-size:15px;margin-left:6px}
video{width:100%;aspect-ratio:4/3;background:#111;display:block;border-radius:4px}
dl{display:grid;grid-template-columns:auto 1fr;gap:4px 16px;margin:14px 0 16px}
dt{color:#555}dd{margin:0}
.b{display:flex;flex-wrap:wrap;gap:10px}
.b a{flex:1 1 210px;min-height:48px;display:flex;align-items:center;justify-content:center;gap:8px;
 border:2px solid #111;border-radius:4px;color:#111;text-decoration:none;font-weight:600;padding:8px 12px}
.b a:first-child{background:#111;color:#fff}
.b a:hover{text-decoration:underline}
.b a:focus-visible,a:focus-visible,button:focus-visible{outline:3px solid #777;outline-offset:2px}
.b span{font-weight:400;opacity:.75}
.note{background:#f3f3f3;border-radius:4px;padding:12px 14px;margin:0}
code{font-family:ui-monospace,Consolas,monospace;font-size:.92em;overflow-wrap:anywhere}
footer{border-top:1px solid #ccc;padding-top:14px;color:#555}
footer a{color:#111}
"""


def size_text(n):
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{max(1, round(n / 1e3))} KB"


def clock_text(s):
    return f"{int(s // 60)}:{s % 60:04.1f}"


def recordings():
    """Newest first: (name, summary or None, {file kind: size}, being made?)"""
    out = []
    if not os.path.isdir(RECORDINGS):
        return out
    for name in sorted(os.listdir(RECORDINGS), reverse=True):
        folder = os.path.join(RECORDINGS, name)
        if not NAME_OK.fullmatch(name) or not os.path.isdir(folder):
            continue
        sizes = {k: os.path.getsize(p) for k in FILES
                 if os.path.isfile(p := os.path.join(folder, f"{name}_{k}"))}
        summary = None
        try:
            with open(os.path.join(folder, "raw", "summary.json")) as f:
                summary = json.load(f)
        except (OSError, ValueError):
            pass
        busy = False
        if summary is None:
            try:
                raw = os.path.join(folder, "raw")
                newest = max((os.path.getmtime(os.path.join(raw, f)) for f in os.listdir(raw)),
                             default=0)
                busy = time.time() - newest < 1800
            except OSError:
                pass
        out.append((name, summary, sizes, busy))
    return out


def title(name):
    stamp, _, tag = name[:15], name[15:16], name[16:]
    try:
        when = time.strptime(stamp, "%Y%m%d_%H%M%S")
    except ValueError:
        return html.escape(name)
    text = f"{when.tm_mday} {time.strftime('%B %Y, %H:%M:%S', when)}"
    return html.escape(text) + (f" <small>{html.escape(tag)}</small>" if tag else "")


def facts(s):
    rows = [("Length", clock_text(s["duration_s"]))]
    hits = s.get("hits") or []
    rows.append(("Impact switch", ", ".join(
        f"{h['switch']} at {clock_text(h['t'])}" for h in hits[:6]) if hits else "no hit"))
    rows.append(("Motion sensor", f"{s['imu_samples']:,} readings" if s.get("imu_samples")
                 else "not recorded"))
    rows.append(("GPS", f"{s['gps_samples']} positions" if s.get("gps_samples")
                 else "no position fix"))
    d = s.get("depth") or {}
    why = {"moved": "none: a webcam moved since calibration",
           "swapped": "none: left and right webcams are swapped",
           "not calibrated": "none: cameras not calibrated"}.get(d.get("status"))
    if not why:
        why = (f"{d['readings']} of {d['tried']} readings usable" if d.get("tried")
               else "not measured")
    if "knocked_at_s" in d:
        why += f"; a webcam was knocked by {clock_text(d['knocked_at_s'])}"
    rows.append(("Distance ahead", why))
    return "<dl>" + "".join(f"<dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd>"
                            for k, v in rows) + "</dl>"


def index_page():
    items = recordings()
    parts = []
    for name, s, sizes, busy in items:
        body = f"<article><h2>{title(name)}</h2>"
        q = quote(name)
        if s and "video.mp4" in sizes:
            v = int(s.get("exported_epoch", 0))
            body += (f'<video controls preload="metadata" playsinline '
                     f'src="/r/{q}/video.mp4?v={v}#t=0.1"></video>{facts(s)}<div class="b">'
                     f'<a href="/r/{q}/video.mp4?download=1">Download video '
                     f'<span>{size_text(sizes["video.mp4"])}</span></a>')
            if "sensor_log.json" in sizes:
                body += (f'<a href="/r/{q}/sensor_log.json?download=1">Download sensor log '
                         f'<span>{size_text(sizes["sensor_log.json"])}</span></a>')
            body += "</div>"
        elif busy:
            body += ('<p class="note">Recording, or still preparing the files. '
                     "This takes about as long as the drive, or a few times longer. "
                     "Reload the page in a while.</p>")
        else:
            body += ('<p class="note">The upload files were never made. On the Pi, run '
                     f"<code>python3 export_incident.py ~/recordings/{html.escape(name)}</code></p>")
        parts.append(body + "</article>")
    if not parts:
        parts.append('<article><p class="note">No recordings yet. On the Pi, run '
                     "<code>python3 record_incident.py</code></p></article>")
    os.makedirs(RECORDINGS, exist_ok=True)
    free = shutil.disk_usage(RECORDINGS).free / 1e9
    return page("Recordings", f"""<h1>VigilNetra recordings</h1>
<p class="intro">Download both files of a drive, then upload them together on the VigilNetra
website. If a switch was hit, leave the accident time empty: the site reads it from the
sensor log.</p>
{"".join(parts)}
<footer>{free:.0f} GB free on the Pi. <a href="/board">Checkerboard</a> and
<a href="/dots">distance target</a> for calibration.</footer>""")


def recordings_json():
    """The list the VigilNetra website shows under "Connect to Raspberry Pi"."""
    out = []
    for name, s, sizes, busy in recordings():
        ready = s is not None and "video.mp4" in sizes
        s = s or {}
        out.append({"name": name, "ready": ready, "busy": busy and not ready,
                    "duration_s": s.get("duration_s"), "hits": s.get("hits") or [],
                    "imu_samples": s.get("imu_samples") or 0, "gps_samples": s.get("gps_samples") or 0,
                    "depth_readings": (s.get("depth") or {}).get("readings") or 0,
                    "files": sizes})
    return json.dumps({"recordings": out}).encode()


def page(head, body):
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{head} - VigilNetra</title><style>{STYLE}</style></head>"
            f"<body><main>{body}</main></body></html>").encode()


# 10 x 7 squares = 9 x 6 inner corners, what capture_calibration_pairs.py expects.
# The side panel always takes the same room, so the squares keep their measured size.
BOARD = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Checkerboard - VigilNetra</title><style>
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:#fff;color:#111;overflow:hidden;
 font:16px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
body{display:flex}
#side{flex:0 0 clamp(210px,20vw,380px);padding:20px 0 20px 20px;display:flex;flex-direction:column;gap:14px;overflow:auto}
#main{flex:1;position:relative;min-width:0}
canvas#c{position:absolute;left:0;top:0}
h1{font-size:18px;line-height:1.25;margin:0}
ol{margin:0;padding-left:20px}li{margin-bottom:10px}li span{white-space:nowrap}
p{margin:0}
/* read from a metre away, with the rig in both hands */
#count{font-size:56px;line-height:1;font-weight:700;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
#count small{font-size:20px;font-weight:400;color:#555;letter-spacing:0}
#say{font-size:clamp(22px,1.9vw,34px);line-height:1.25;font-weight:700}
#now{font-size:clamp(19px,1.55vw,28px);line-height:1.3;min-height:3.9em}
.warn{border:2px solid #111;border-radius:4px;padding:8px 10px;font-weight:600}
.views{display:flex;gap:10px}
.views figure{margin:0;flex:1}
.views svg{display:block;width:100%;border:2px solid #111;border-radius:3px}
figcaption{font-size:13px;color:#555;margin-top:3px}
button{font:inherit;font-weight:600;min-height:44px;padding:6px 18px;background:#111;color:#fff;
 border:2px solid #111;border-radius:4px;cursor:pointer}
button:focus-visible{outline:3px solid #777;outline-offset:2px}
:fullscreen button{display:none}
[hidden]{display:none!important}
</style></head><body>
<div id="side">
 <div id="setup"><h1>Checkerboard</h1>
  <ol style="margin-top:12px"><li>Plug in the charger, turn the brightness up and go full screen.</li>
  <li>Point both webcams the same way, then fix them firmly. This shows how they point. On the Pi:<br>
   <b>python3 <span>capture_calibration_pairs.py</span> <span>--aim</span></b></li>
  <li>Measure the line under the board with a ruler, in millimetres.</li>
  <li>Start, with that number. On the Pi:<br>
   <b>python3 <span>capture_calibration_pairs.py</span> <span>--across-mm &lt;number&gt;</span></b></li></ol></div>
 <div id="live" hidden style="display:flex;flex-direction:column;gap:14px">
  <p id="count"></p><p id="say" role="status"></p><p id="now"></p>
  <div class="views" id="views">
   <figure><svg viewBox="0 0 64 48" id="v0"></svg><figcaption>Left webcam</figcaption></figure>
   <figure><svg viewBox="0 0 64 48" id="v1"></svg><figcaption>Right webcam</figcaption></figure></div>
  <p id="warn" class="warn" hidden></p></div>
 <p id="size" class="warn" hidden></p>
 <button id="f">Full screen</button>
</div>
<div id="main"><canvas id="c"></canvas></div>
<script>
const COLS=10,ROWS=7,$=id=>document.getElementById(id),c=$("c");
let side=0,measured=0,live=false,running=false,saved=0,audio=null;
function draw(){
  const r=window.devicePixelRatio||1,m=$("main"),W=Math.floor(m.clientWidth*r),H=Math.floor(m.clientHeight*r);
  c.width=W;c.height=H;c.style.width=W/r+"px";c.style.height=H/r+"px";
  const s=Math.floor(Math.min(W/(COLS+1.6),H/(ROWS+1.2)));      // white edge all around
  const x0=Math.floor((W-s*COLS)/2),y0=Math.floor((H-s*ROWS)/2),g=c.getContext("2d");
  g.fillStyle="#fff";g.fillRect(0,0,W,H);g.fillStyle="#000";
  for(let y=0;y<ROWS;y++)for(let x=0;x<COLS;x++)if((x+y)%2===0)g.fillRect(x0+x*s,y0+y*s,s,s);
  if(!live){                       // the line to measure: exactly as wide as the board. Gone during capture.
    const y=y0+Math.round(7.32*s),t=Math.round(s*.11),b=Math.max(1,Math.round(r));
    g.fillRect(x0,y,s*COLS,b);g.fillRect(x0,y-t,b,2*t);g.fillRect(x0+s*COLS-b,y-t,b,2*t);
  }
  side=s;check();
}
function check(){
  const full=document.fullscreenElement||innerHeight>=screen.height-2;
  const text=!running?"":!full?"Go full screen. In a window the squares are smaller than the ones you measured."
    :measured&&side!==measured?"The squares changed size. Measure the line again and start over.":"";
  $("size").hidden=!text;$("size").textContent=text;
}
function beep(){
  if(!audio)return;const o=audio.createOscillator(),g=audio.createGain();
  o.frequency.value=880;g.gain.value=.15;o.connect(g).connect(audio.destination);o.start();o.stop(audio.currentTime+.12);
}
function view(el,quad,todo){
  let h="";
  for(const k of todo||[])h+=`<rect x="${k%3*64/3}" y="${Math.floor(k/3)*16}" width="21.4" height="16" fill="#ddd"/>`;
  if(quad)h+=`<polygon points="${quad.map(p=>p[0]*64+","+p[1]*48).join(" ")}" fill="#111" fill-opacity=".8"/>`;
  el.innerHTML=h;
}
async function poll(){
  let d=null;
  try{const r=await fetch("/board/status",{cache:"no-store"});if(r.ok)d=await r.json()}catch(e){}
  const on=!!d&&d.state!=="idle";
  if(on&&!live)saved=d.saved||0;
  running=on&&d.state==="running";
  if(on!==live){live=on;draw()}
  if(!on)measured=0;else if(!measured&&(document.fullscreenElement||innerHeight>=screen.height-2))measured=side;
  $("setup").hidden=on;$("live").hidden=!on;
  if(on){
    $("count").hidden=d.saved==null;
    $("count").innerHTML=`${Number(d.saved)||0} <small>of ${Number(d.target)||0} saved</small>`;
    $("say").textContent=d.say||"";$("now").textContent=d.now||"";
    $("warn").hidden=!d.warn;$("warn").textContent=d.warn||"";
    $("views").hidden=d.state!=="running";
    view($("v0"),d.left,d.todo&&d.todo[0]);view($("v1"),d.right,d.todo&&d.todo[1]);
    if((d.saved||0)>saved)beep();saved=d.saved||0;
  }
  check();setTimeout(poll,on?350:1500);
}
$("f").onclick=()=>{audio=audio||new AudioContext();audio.resume();document.documentElement.requestFullscreen()};
addEventListener("resize",draw);document.addEventListener("fullscreenchange",draw);draw();poll();
</script></body></html>""".encode()

# Random patches of many sizes: every spot is unlike its neighbours, so the two
# webcams can be matched exactly. (A checkerboard repeats, which confuses them.)
DOTS = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Distance target - VigilNetra</title><style>
html,body{margin:0;height:100%;background:#888;overflow:hidden;font:16px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
canvas{display:block}
#bar{position:absolute;left:0;right:0;bottom:0;padding:10px 16px;display:flex;gap:16px;align-items:center;background:#fff;color:#111}
p{margin:0;flex:1}
button{font:inherit;font-weight:600;min-height:44px;padding:6px 18px;background:#111;color:#fff;border:2px solid #111;border-radius:4px;cursor:pointer}
:fullscreen #bar{display:none}
</style></head><body><canvas id="c"></canvas>
<div id="bar"><p>Go full screen, brightness up. Put the screen square-on to the rig, in the middle of the view,
and measure from the front of the webcams to the screen.</p><button id="f">Full screen</button></div>
<script>
const c=document.getElementById("c");
function draw(){
  const r=window.devicePixelRatio||1,W=c.width=Math.floor(innerWidth*r),H=c.height=Math.floor(innerHeight*r),g=c.getContext("2d");
  c.style.width=W/r+"px";c.style.height=H/r+"px";
  let n=7;const rnd=()=>(n=(n*1103515245+12345)&0x7fffffff)/0x7fffffff;
  g.fillStyle="#808080";g.fillRect(0,0,W,H);
  for(const [size,a] of [[96,.5],[48,.5],[24,.5],[12,.45],[6,.35]]){
    const s=Math.round(size*r);
    for(let y=0;y<H;y+=s)for(let x=0;x<W;x+=s){g.fillStyle=`rgba(${rnd()<.5?"0,0,0":"255,255,255"},${a})`;g.fillRect(x,y,s,s)}
  }
}
document.getElementById("f").onclick=()=>document.documentElement.requestFullscreen();
addEventListener("resize",draw);document.addEventListener("fullscreenchange",draw);draw();
</script></body></html>""".encode()


def board_status():
    """What the capture tool is doing, or idle when it is not running."""
    try:
        with open(BOARD_STATUS) as f:
            d = json.load(f)
        # After it finishes, the last message stays up for ten minutes.
        if time.time() - d["t"] < (600 if d.get("state") in ("done", "error") else 60):
            return json.dumps(d).encode()
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return b'{"state": "idle"}'


def parse_range(header, size):
    """(start, end) inclusive, None = send everything, False = impossible."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if not m or m.group(0) == "bytes=-":
        return None
    a, b = m.groups()
    if not a:
        n = int(b)
        return (max(0, size - n), size - 1) if n and size else False
    start, end = int(a), min(int(b), size - 1) if b else size - 1
    if b and int(b) < start:
        return None
    return (start, end) if start < size else False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60
    server_version, sys_version = "VigilNetra", ""

    def log_message(self, fmt, *args):
        pass

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlsplit(self.path)
        parts = [unquote(p) for p in url.path.split("/") if p]
        try:
            if not parts:
                return self.send_body(index_page())
            if parts == ["recordings.json"]:
                return self.send_body(recordings_json(), kind="application/json")
            if parts == ["board"]:
                return self.send_body(BOARD)
            if parts == ["board", "status"]:
                return self.send_body(board_status(), kind="application/json")
            if parts == ["dots"]:
                return self.send_body(DOTS)
            if len(parts) == 3 and parts[0] == "r":
                return self.send_file(parts[1], parts[2], "download" in parse_qs(url.query))
            self.not_found()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True         # the browser went away mid-download

    def send_body(self, body, status=200, kind="text/html; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def not_found(self):
        self.send_body(page("Not found", '<h1>Not found</h1><p><a href="/">All recordings</a></p>'),
                       404)

    def send_file(self, name, kind, download):
        # Both parts come from fixed sets, so no request can name another file.
        if kind not in FILES or not NAME_OK.fullmatch(name):
            return self.not_found()
        fname = f"{name}_{kind}"
        path = os.path.join(RECORDINGS, name, fname)
        if os.path.islink(path) or os.path.islink(os.path.dirname(path)):
            return self.not_found()
        try:
            f = open(path, "rb")
        except OSError:
            return self.not_found()
        with f:
            st = os.fstat(f.fileno())
            size, etag = st.st_size, f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
            rng = parse_range(self.headers.get("Range"), size)
            if self.headers.get("If-Range") not in (None, etag):
                rng = None
            if rng is False:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            start, end = rng or (0, size - 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", FILES[kind])
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.end_headers()
            if self.command == "HEAD":
                return
            f.seek(start)
            left = end - start + 1
            while left > 0:
                data = f.read(min(CHUNK, left))
                if not data:
                    self.close_connection = True
                    return
                self.wfile.write(data)
                left -= len(data)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], OSError):
            super().handle_error(request, client_address)


def main():
    global RECORDINGS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--folder", default=RECORDINGS)
    a = ap.parse_args()
    RECORDINGS = os.path.abspath(os.path.expanduser(a.folder))
    print(f"Serving {RECORDINGS} on port {a.port}", flush=True)
    Server(("0.0.0.0", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
