"""Tiny control page for live_run (stdlib only): buttons Go / Start / End / DAMP + live status. Opens on http://127.0.0.1:<port>."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!doctype html><meta charset=utf-8><title>g1-live</title>
<style>body{font-family:sans-serif;margin:24px;max-width:760px}button{font-size:22px;padding:18px 28px;margin:6px;border-radius:10px;border:1px solid #888;cursor:pointer}
#go{background:#e8f0ff}#start{background:#d8f5d8}#end{background:#fff1c9}#o{background:#ff5252;color:#fff;font-weight:bold}
#st{font:16px monospace;white-space:pre;background:#f4f4f4;padding:12px;border-radius:8px;margin-top:16px}#big{font-size:34px;font-weight:bold}</style>
<div id=big>...</div>
<div id=cam style="margin:10px 0"><img id=camimg style="max-width:100%;border-radius:8px;background:#222;display:none">
<div id=camst style="font:15px sans-serif;color:#888;padding:14px;background:#f4f4f4;border-radius:8px">camera preview: waiting for cam_send.py ...</div></div>
<div style="margin:6px 0;font-size:18px"><label>Start delay x <input id=dx type=number min=0 max=60 step=1 value=5 style="width:70px;font-size:18px"> s</label>
&nbsp;&nbsp;<label>Track for y <input id=dy type=number min=1 max=600 step=1 value=20 style="width:70px;font-size:18px"> s</label>
&nbsp;<small>then it returns to the standing pose and holds it</small></div>
<div><button id=go onclick="c('go')">GO (real: take joints, stand)</button><button id=start onclick="c('start&x='+dx.value+'&y='+dy.value)">START</button>
<button id=end onclick="c('end')">END</button><button onclick="c('freeze')">FREEZE</button><button onclick="c('resume')">RESUME</button><button id=o onclick="c('o')">DAMP</button><button onclick="c('quit')">quit</button></div>
<div id=st></div>
<script>(function loop(){const t=new Image(),ci=document.getElementById('camimg'),cs=document.getElementById('camst');
t.onload=()=>{ci.src=t.src;ci.style.display='';cs.style.display='none';setTimeout(loop,90)};
t.onerror=()=>{ci.style.display='none';cs.style.display='';setTimeout(loop,700)};
t.src='http://127.0.0.1:__CAM__/frame.jpg?'+Date.now()})()
function c(x){fetch('/cmd?c='+x,{method:'POST'})}
setInterval(async()=>{try{const s=await (await fetch('/status')).json();
document.getElementById('big').textContent=s.mode+' | '+s.state+(s.timer?' | '+s.timer:'');
document.getElementById('st').textContent=Object.entries(s).map(([k,v])=>k.padEnd(14)+v).join('\\n')}catch(e){document.getElementById('big').textContent='feeder not running'}},300)</script>"""


def serve(port, cmds, status, cam_port=8081):
    page = PAGE.replace("__CAM__", str(cam_port))
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype):
            self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def _local(self):
            # anything but a page served from this server (e.g. another website's fetch to 127.0.0.1) is refused
            ok = (f"127.0.0.1:{port}", f"localhost:{port}")
            org = self.headers.get("Origin")
            return self.headers.get("Host") in ok and (org is None or org in tuple("http://" + h for h in ok))

        def do_GET(self):
            if not self._local():
                return self._send(b"forbidden", "text/plain")
            if self.path == "/status":
                self._send(json.dumps(status).encode(), "application/json")
            else:
                self._send(page.encode(), "text/html")

        def do_POST(self):
            if not self._local():
                return self._send(b"forbidden", "text/plain")
            q = {k: v for k, _, v in (kv.partition("=") for kv in self.path.partition("?")[2].split("&"))}
            c = q.get("c", "")
            if c == "start":
                try:                                    # x: seconds before following starts, y: seconds of following (then the standing pose)
                    x, y = min(max(float(q.get("x", 0)), 0.0), 60.0), min(max(float(q.get("y", 20)), 1.0), 600.0)
                except ValueError:
                    return self._send(b"bad x/y", "text/plain")
                cmds.put(f"start {x:g} {y:g}")
            elif c in ("go", "end", "o", "quit", "freeze", "resume"):
                cmds.put(c)
            self._send(b"ok", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
