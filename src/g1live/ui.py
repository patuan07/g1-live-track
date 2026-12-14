"""Tiny control page for live_run (stdlib only): buttons Go / Start / End / DAMP + live status. Opens on http://127.0.0.1:<port>."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!doctype html><meta charset=utf-8><title>g1-live</title>
<style>body{font-family:sans-serif;margin:24px;max-width:760px}button{font-size:22px;padding:18px 28px;margin:6px;border-radius:10px;border:1px solid #888;cursor:pointer}
#go{background:#e8f0ff}#start{background:#d8f5d8}#end{background:#fff1c9}#o{background:#ff5252;color:#fff;font-weight:bold}
#st{font:16px monospace;white-space:pre;background:#f4f4f4;padding:12px;border-radius:8px;margin-top:16px}#big{font-size:34px;font-weight:bold}</style>
<div id=big>...</div>
<div><button id=go onclick="c('go')">GO (real: take joints, stand)</button><button id=start onclick="c('start')">START</button>
<button id=end onclick="c('end')">END</button><button id=o onclick="c('o')">DAMP</button><button onclick="c('quit')">quit</button></div>
<div id=st></div>
<script>function c(x){fetch('/cmd?c='+x,{method:'POST'})}
setInterval(async()=>{try{const s=await (await fetch('/status')).json();
document.getElementById('big').textContent=s.mode+' | '+s.state;
document.getElementById('st').textContent=Object.entries(s).map(([k,v])=>k.padEnd(14)+v).join('\\n')}catch(e){document.getElementById('big').textContent='feeder not running'}},300)</script>"""


def serve(port, cmds, status):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype):
            self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            if self.path == "/status":
                self._send(json.dumps(status).encode(), "application/json")
            else:
                self._send(PAGE.encode(), "text/html")

        def do_POST(self):
            c = self.path.split("c=")[-1]
            if c in ("go", "start", "end", "o", "quit"):
                cmds.put(c)
            self._send(b"ok", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
