#!/usr/bin/env python3
"""Local web UI for training, chatting, and terminal access."""

import argparse
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"
VENV_PYTHON = ROOT / ".venv-cu126" / "Scripts" / "python.exe"
SCRIPT = ROOT / "discrete_diffusion.py"


class Stream:
    def __init__(self):
        self.lock = threading.Lock()
        self.lines = []
        self.closed = False

    def append(self, text):
        with self.lock:
            self.lines.append(text)
            if len(self.lines) > 4000:
                del self.lines[:-4000]

    def snapshot(self):
        with self.lock:
            return list(self.lines), self.closed

    def close(self):
        with self.lock:
            self.closed = True


class ManagedProcess:
    def __init__(self, stream):
        self.stream = stream
        self.process = None
        self.lock = threading.Lock()


TRAIN = ManagedProcess(Stream())
CHAT = ManagedProcess(Stream())
TERMINALS = {}


def resolve_project_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def is_inside(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def resolve_checkpoint(value):
    path = Path(str(value).strip())
    if path.is_absolute():
        return path.resolve()
    normalized = str(path).replace("/", "\\")
    if normalized.lower().startswith("checkpoints\\") or normalized.lower() == "checkpoints":
        return (ROOT / path).resolve()
    return (CHECKPOINTS / path).resolve()


def venv_python():
    return str(VENV_PYTHON if VENV_PYTHON.is_file() else sys.executable)


def powershell_executable():
    candidates = [
        os.environ.get("SYSTEMROOT", r"C:\Windows") + r"\System32\WindowsPowerShell\v1.0\powershell.exe",
        "powershell.exe",
    ]
    for candidate in candidates:
        if candidate == "powershell.exe" or Path(candidate).is_file():
            return candidate
    return "powershell.exe"


def start_stream_process(process_key, args, stream):
    def run():
        try:
            proc = subprocess.Popen(
                args,
                cwd=str(ROOT),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                encoding="utf-8",
                errors="replace",
            )
            managed = TRAIN if process_key == "train" else CHAT
            with managed.lock:
                managed.process = proc
            assert proc.stdout is not None
            for line in proc.stdout:
                stream.append(line.rstrip("\r\n"))
            code = proc.wait()
            stream.append(f"[process exited with code {code}]")
            stream.close()
            with managed.lock:
                managed.process = None
        except Exception as error:
            stream.append(f"[error] {error}")
            stream.close()

    threading.Thread(target=run, daemon=True).start()


def stop_managed(managed):
    with managed.lock:
        process = managed.process
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()


def json_response(handler, status, payload):
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def read_json(handler):
    length = int(handler.headers.get("Content-Length", "0"))
    if not length:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


PAGE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Discrete Diffusion Studio</title>
<style>
:root { color-scheme: dark; --bg:#111318; --panel:#1a1d24; --border:#30343d; --text:#eef1f7; --muted:#9ea6b5; --accent:#78a9ff; --good:#63d69a; --danger:#ff7b7b; }
* { box-sizing:border-box; }
body { margin:0; font-family:Segoe UI,Arial,sans-serif; background:var(--bg); color:var(--text); }
.app { max-width:1100px; margin:auto; padding:18px; }
h1 { font-size:20px; margin:0 0 14px; }
.tabs { display:flex; gap:6px; border-bottom:1px solid var(--border); margin-bottom:16px; }
.tab { border:0; background:transparent; color:var(--muted); padding:10px 14px; cursor:pointer; }
.tab.active { color:var(--text); border-bottom:2px solid var(--accent); }
.view { display:none; } .view.active { display:block; }
.grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }
.panel { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }
label { display:block; color:var(--muted); font-size:12px; margin-bottom:10px; }
input,select,textarea,button { font:inherit; }
input,select,textarea { width:100%; background:#101219; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:8px; }
input[type=checkbox] { width:auto; }
button { background:#2a3040; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:8px 12px; cursor:pointer; }
button.primary { background:#315f9e; border-color:#4e82c9; }
button.danger { background:#7a3434; border-color:#a64d4d; }
.row { display:flex; gap:8px; align-items:center; margin-top:8px; }
.grow { flex:1; }
.log { height:430px; overflow:auto; white-space:pre-wrap; background:#0b0d12; border:1px solid var(--border); border-radius:6px; padding:10px; font:12px Consolas,monospace; }
.chatlog { height:480px; overflow:auto; background:#0b0d12; border:1px solid var(--border); border-radius:6px; padding:10px; }
.message { margin:7px 0; } .message.user { color:#9ec1ff; } .message.bot { color:#d8efdf; }
.preview { min-height:42px; white-space:pre-wrap; word-break:break-word; color:#b9c2d1; background:#101219; border:1px solid var(--border); border-radius:6px; padding:8px; font:12px Consolas,monospace; }
.terminal { height:430px; }
.check { display:flex; align-items:center; gap:7px; }
.preset { font-size:12px; padding:6px 8px; }
@media(max-width:800px){ .grid{grid-template-columns:1fr;} }
</style>
</head>
<body>
<div class="app">
<h1>Discrete Diffusion Studio</h1>
<div class="tabs">
<button class="tab active" data-view="train">Train</button>
<button class="tab" data-view="chat">Chat</button>
<button class="tab" data-view="terminal">Terminal</button>
</div>

<section id="train" class="view active">
<div class="grid">
<div class="panel">
<label>Data .txt<select id="train-data"></select></label>
<div class="grid">
<label>Sequence length<input id="train-seq" type="number" value="64"></label>
<label>Stride<input id="train-stride" type="number" value="16"></label>
<label>Batch size<input id="train-batch" type="number" value="32"></label>
<label>Steps<input id="train-steps" type="number" value="2500"></label>
<label>Dimension<input id="train-dim" type="number" value="128"></label>
<label>Layers<input id="train-layers" type="number" value="4"></label>
<label>Heads<input id="train-heads" type="number" value="4"></label>
<label>Output checkpoint<input id="train-output" value="chat_mem_test.pt"></label>
</div>
<label>Optional init checkpoint<select id="train-init"><option value="">None</option></select></label>
<label class="check"><input id="train-overwrite" type="checkbox"> Allow overwrite</label>
<div class="row">
<button class="primary" id="train-start">Start</button>
<button class="danger" id="train-stop">Stop</button>
</div>
</div>
<div class="panel">
<label>Exact CLI preview</label><div class="preview" id="train-preview"></div>
<label style="margin-top:12px">Live log</label><div class="log" id="train-log"></div>
</div>
</div>
</section>

<section id="chat" class="view">
<div class="grid">
<div class="panel">
<label>Checkpoint<select id="chat-checkpoint"></select></label>
<div class="grid">
<label>Reply masks<input id="chat-masks" type="number" value="32"></label>
<label>Temperature<input id="chat-temp" type="number" step="0.05" value="0.35"></label>
<label>Top-k<input id="chat-topk" type="number" value="10"></label>
<label>Strategy<select id="chat-strategy"><option>multinomial</option><option>greedy</option></select></label>
</div>
<label class="check"><input id="chat-no-remask" type="checkbox"> No remask</label>
<div class="row"><button class="primary" id="chat-start">Start Chat</button><button id="chat-clear">Clear History</button></div>
</div>
<div class="panel">
<div class="chatlog" id="chat-log"></div>
<div class="row">
<input class="grow" id="chat-input" placeholder="Type a message">
<button class="primary" id="chat-send">Send</button>
</div>
</div>
</div>
</section>

<section id="terminal" class="view">
<div class="panel">
<div class="row" style="margin:0 0 8px">
<button class="preset" data-preset=".\.venv-cu126\Scripts\python.exe --version">Python</button>
<button class="preset" data-preset=".\.venv-cu126\Scripts\python.exe .\discrete_diffusion.py --help">CLI help</button>
<button class="preset" data-preset="Get-ChildItem .\checkpoints -File">Checkpoints</button>
<button class="preset" data-preset=".\.venv-cu126\Scripts\python.exe -c &quot;import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')&quot;">CUDA check</button>
</div>
<div class="row">
<input class="grow" id="terminal-input" placeholder="PowerShell command">
<button class="primary" id="terminal-run">Run</button>
<button class="danger" id="terminal-stop">Stop</button>
</div>
<div class="log terminal" id="terminal-log" style="margin-top:8px"></div>
</div>
</section>
</div>
<script>
const $ = id => document.getElementById(id);
const escapeHtml = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
document.querySelectorAll('.tab').forEach(tab => tab.onclick = () => {
 document.querySelectorAll('.tab,.view').forEach(x => x.classList.remove('active'));
 tab.classList.add('active'); $(tab.dataset.view).classList.add('active');
});
async function api(path, options={}) {
 const response = await fetch(path, options);
 const data = await response.json();
 if (!response.ok) throw new Error(data.error || 'Request failed');
 return data;
}
async function refresh() {
 try {
  const data = await api('/api/config');
  for (const [id, values, selected] of [['train-data',data.text_files,data.text_files[0]||''],['chat-checkpoint',data.checkpoints,data.checkpoints[0]||''],['train-init',data.checkpoints,'']]) {
   const el=$(id); const current=el.value;
    el.innerHTML=(id==='train-init'?'<option value="">None</option>':'')+values.map(v=>`<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join('');
   if ([...el.options].some(o=>o.value===current)) el.value=current;
  }
 } catch(error) { console.error(error); }
}
function trainPreview() {
 const py='.\\.venv-cu126\\Scripts\\python.exe';
 const checkpoint=$('train-output').value || 'chat_mem_test.pt';
 let parts=[py,'.\\discrete_diffusion.py','--mode train','--data','"'+$('train-data').value+'"'];
 parts.push('--device cuda','--sequence-length',$('train-seq').value,'--stride',$('train-stride').value,'--batch-size',$('train-batch').value,'--steps',$('train-steps').value,'--dimension',$('train-dim').value,'--layers',$('train-layers').value,'--heads',$('train-heads').value,'--checkpoint','"'+'.\\checkpoints\\'+checkpoint+'"');
 if ($('train-init').value) parts.push('--init-checkpoint','"'+'checkpoints\\'+$('train-init').value+'"');
 $('train-preview').textContent=parts.join(' ');
}
document.querySelectorAll('#train input,#train select').forEach(el=>el.addEventListener('input',trainPreview));
$('train-start').onclick=async()=>{
 $('train-log').textContent='';
 try { await api('/api/train/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
 data:$('train-data').value,sequence_length:+$('train-seq').value,stride:+$('train-stride').value,batch_size:+$('train-batch').value,
 steps:+$('train-steps').value,dimension:+$('train-dim').value,layers:+$('train-layers').value,heads:+$('train-heads').value,
 checkpoint:$('train-output').value,init_checkpoint:$('train-init').value,allow_overwrite:$('train-overwrite').checked
})}); listenTrain(); } catch(error){ $('train-log').textContent='Error: '+error.message; }
};
$('train-stop').onclick=()=>api('/api/train/stop',{method:'POST'});
function listenTrain(){
 const source=new EventSource('/api/train/log');
 source.onmessage=e=>{ const log=$('train-log'); log.textContent+=e.data+'\n'; log.scrollTop=log.scrollHeight; };
}
$('chat-start').onclick=async()=>{
 try { await api('/api/chat/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
 checkpoint:$('chat-checkpoint').value,reply_masks:+$('chat-masks').value,temperature:+$('chat-temp').value,top_k:+$('chat-topk').value,
 strategy:$('chat-strategy').value,no_remask:$('chat-no-remask').checked
})}); $('chat-log').textContent='Chat ready.\n'; } catch(error){ $('chat-log').textContent='Error: '+error.message; }
};
$('chat-clear').onclick=async()=>{ $('chat-log').textContent=''; try{await api('/api/chat/clear',{method:'POST'});}catch(e){console.error(e);} };
$('chat-send').onclick=sendChat;
$('chat-input').addEventListener('keydown',e=>{if(e.key==='Enter')sendChat();});
async function sendChat(){
 const input=$('chat-input'); const message=input.value.trim(); if(!message)return;
 $('chat-log').insertAdjacentHTML('beforeend','<div class="message user">You: '+escapeHtml(message)+'</div>');
 input.value='';
 try { const data=await api('/api/chat/send',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message})});
 $('chat-log').insertAdjacentHTML('beforeend','<div class="message bot">Bot: '+escapeHtml(data.reply)+'</div>');
 $('chat-log').scrollTop=$('chat-log').scrollHeight;
 } catch(error){ $('chat-log').insertAdjacentHTML('beforeend','<div class="message bot">Error: '+escapeHtml(error.message)+'</div>'); }
}
document.querySelectorAll('.preset').forEach(b=>b.onclick=()=>{$('terminal-input').value=b.dataset.preset});
let terminalSource=null;
$('terminal-run').onclick=async()=>{
 try {
  const command=$('terminal-input').value;
  const data=await api('/api/terminal/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({command})});
  $('terminal-log').textContent='';
  if(terminalSource)terminalSource.close();
  terminalSource=new EventSource('/api/terminal/log/'+encodeURIComponent(data.id));
  terminalSource.onmessage=e=>{const log=$('terminal-log');log.textContent+=e.data+'\n';log.scrollTop=log.scrollHeight;};
 } catch(error){$('terminal-log').textContent='Error: '+error.message;}
};
$('terminal-stop').onclick=()=>api('/api/terminal/stop',{method:'POST'});
refresh().then(trainPreview);
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "DiscreteDiffusionUI/1.0"

    def log_message(self, format, *args):
        return

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/config":
            text_files = sorted(str(path.relative_to(ROOT)) for path in ROOT.glob("*.txt") if path.is_file())
            checkpoint_names = sorted(path.name for path in CHECKPOINTS.glob("*") if path.is_file())
            json_response(self, 200, {"text_files": text_files, "checkpoints": checkpoint_names})
            return
        if parsed.path == "/api/train/log":
            self.serve_log(TRAIN.stream)
            return
        if parsed.path.startswith("/api/terminal/log/"):
            terminal_id = parsed.path.rsplit("/", 1)[-1]
            terminal = TERMINALS.get(terminal_id)
            if terminal:
                self.serve_log(terminal["stream"])
            else:
                json_response(self, 404, {"error": "Terminal session not found"})
            return
        json_response(self, 404, {"error": "Not found"})

    def serve_log(self, stream):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        last = 0
        while True:
            lines, closed = stream.snapshot()
            while last < len(lines):
                line = lines[last]
                last += 1
                payload = json.dumps(line)
                try:
                    self.wfile.write(("data: " + payload + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
            if closed:
                return
            time.sleep(0.15)

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/train/start":
                self.start_train(read_json(self))
            elif parsed.path == "/api/train/stop":
                stop_managed(TRAIN)
                json_response(self, 200, {"ok": True})
            elif parsed.path == "/api/chat/start":
                self.start_chat(read_json(self))
            elif parsed.path == "/api/chat/send":
                self.send_chat(read_json(self))
            elif parsed.path == "/api/chat/clear":
                stop_managed(CHAT)
                CHAT.stream = Stream()
                json_response(self, 200, {"ok": True})
            elif parsed.path == "/api/terminal/run":
                self.run_terminal(read_json(self))
            elif parsed.path == "/api/terminal/stop":
                for terminal in TERMINALS.values():
                    stop_managed(terminal["managed"])
                json_response(self, 200, {"ok": True})
            else:
                json_response(self, 404, {"error": "Not found"})
        except Exception as error:
            json_response(self, 400, {"error": str(error)})

    def start_train(self, data):
        stop_managed(TRAIN)
        output = data["checkpoint"].strip()
        if not output:
            raise ValueError("Checkpoint name is required")
        if not output.lower().endswith(".pt"):
            output += ".pt"
        output_path = resolve_checkpoint(output)
        if not is_inside(output_path, CHECKPOINTS):
            raise ValueError("Output checkpoint must be inside checkpoints/")
        if output_path.exists() and not data.get("allow_overwrite"):
            raise ValueError("Checkpoint exists. Check Allow overwrite to replace it.")

        data_path = resolve_project_path(data["data"])
        if not is_inside(data_path, ROOT) or not data_path.is_file():
            raise ValueError("Data file must be an existing .txt file in the project")

        init_path = data.get("init_checkpoint")
        args = [
            venv_python(), str(SCRIPT),
            "--mode", "train",
            "--data", str(data_path),
            "--device", "cuda",
            "--sequence-length", str(int(data["sequence_length"])),
            "--stride", str(int(data["stride"])),
            "--batch-size", str(int(data["batch_size"])),
            "--steps", str(int(data["steps"])),
            "--dimension", str(int(data["dimension"])),
            "--layers", str(int(data["layers"])),
            "--heads", str(int(data["heads"])),
            "--checkpoint", str(output_path),
        ]
        if init_path:
            init_path = resolve_checkpoint(init_path)
            if not is_inside(init_path, CHECKPOINTS) or not init_path.is_file():
                raise ValueError("Init checkpoint must be a file in checkpoints/")
            args += ["--init-checkpoint", str(init_path)]

        TRAIN.stream = Stream()
        start_stream_process("train", args, TRAIN.stream)
        json_response(self, 200, {"ok": True})

    def start_chat(self, data):
        stop_managed(CHAT)
        checkpoint = resolve_checkpoint(data["checkpoint"])
        if not is_inside(checkpoint, CHECKPOINTS) or not checkpoint.is_file():
            raise ValueError("Checkpoint must be a file in checkpoints/")
        args = [
            venv_python(), str(SCRIPT),
            "--mode", "chat",
            "--checkpoint", str(checkpoint),
            "--device", "cuda",
            "--reply-masks", str(int(data["reply_masks"])),
            "--temperature", str(float(data["temperature"])),
            "--top-k", str(int(data["top_k"])),
            "--strategy", data["strategy"],
        ]
        if data.get("no_remask"):
            args.append("--no-remask")
        CHAT.stream = Stream()
        start_stream_process("chat", args, CHAT.stream)
        json_response(self, 200, {"ok": True})

    def send_chat(self, data):
        message = data["message"].strip()
        if not message:
            raise ValueError("Message is required")
        with CHAT.lock:
            process = CHAT.process
        if not process or process.poll() is not None or process.stdin is None:
            raise ValueError("Chat is not running. Start Chat first.")

        process.stdin.write(message + "\n")
        process.stdin.flush()
        deadline = time.time() + 120
        start = len(CHAT.stream.snapshot()[0])
        while time.time() < deadline:
            lines, closed = CHAT.stream.snapshot()
            for line in lines[start:]:
                if line.startswith("Bot:"):
                    return json_response(self, 200, {"reply": line[4:].strip()})
            if closed:
                break
            time.sleep(0.1)
        raise ValueError("Timed out waiting for the model reply")

    def run_terminal(self, data):
        command = data["command"].strip()
        if not command:
            raise ValueError("Command is required")
        terminal_id = str(time.time_ns())
        stream = Stream()
        managed = ManagedProcess(stream)
        TERMINALS[terminal_id] = {"managed": managed, "stream": stream}

        def run():
            try:
                proc = subprocess.Popen(
                    [powershell_executable(), "-NoProfile", "-NonInteractive", "-Command", command],
                    cwd=str(ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    encoding="utf-8",
                    errors="replace",
                )
                with managed.lock:
                    managed.process = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    stream.append(line.rstrip("\r\n"))
                code = proc.wait()
                stream.append(f"[process exited with code {code}]")
            except Exception as error:
                stream.append(f"[error] {error}")
            finally:
                stream.close()
                with managed.lock:
                    managed.process = None

        threading.Thread(target=run, daemon=True).start()
        json_response(self, 200, {"id": terminal_id})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Discrete Diffusion UI: {url}")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
