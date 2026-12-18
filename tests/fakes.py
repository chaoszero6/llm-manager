#!/usr/bin/env python3
"""Stand-ins for the tests: an engine, ComfyUI, an OpenAI-compatible cloud, `claude`, `systemctl` and `nvidia-smi`.
One file, run under different names (links made by test_manager.py). FAKE_DIR holds their state files."""
import json
import os
import signal
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

D = Path(os.environ.get("FAKE_DIR", "/nonexistent"))


def log(line: str) -> None:
    with open(D / "log", "a") as f:
        f.write(line + "\n")


class H(BaseHTTPRequestHandler):
    role = "engine"

    def log_message(self, *a):
        pass

    def send(self, d, status=200, ctype="application/json"):
        b = d if isinstance(d, bytes) else json.dumps(d).encode()
        self.send_response(status)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/queue"):
            busy = (D / "comfy_job").exists()
            return self.send({"queue_running": [1] if busy else [], "queue_pending": []})
        if self.path.startswith("/history"):
            # the newest job ended just now: a start through the manager no longer holds the card for its first job
            return self.send({"x": {"status": {"messages": [["done", {"timestamp": (time.time() + 1) * 1000}]]}}}
                             if (D / "comfy_ran").exists() else {})
        self.send({"data": [{"id": "m"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        if self.path == "/free":                            # ComfyUI: unload the models
            log("comfyui free")
            (D / "comfy_vram").unlink(missing_ok=True)
            return self.send({})
        text = json.dumps(body.get("messages"))
        if "You sort requests" in text:                     # the router's classifier
            f = D / "classify"
            return self.send(self.reply(f.read_text() if f.exists() else "no idea"))
        if self.role == "cloud":
            log(f"cloud {body['model']} effort={body.get('reasoning_effort')}")
            st = int((D / "cloud_status").read_text()) if (D / "cloud_status").exists() else 200
            return self.send(self.reply("from the cloud") if st == 200 else {"error": "no"}, st)
        if "ping" not in text:
            log("engine answers")
        # KVFULL: never any room; KVCOMFY: none until ComfyUI gives its memory back
        if "KVFULL" in text or ("KVCOMFY" in text and (D / "comfy_vram").exists()):
            err = {"error": {"message": "the KV pool has no room for this prompt (no running slot to preempt)"}}
            return self.stream(err) if body.get("stream") else self.send(err, 503)
        if body.get("stream"):
            return self.stream({"choices": [{"index": 0, "delta": {"content": "streamed"}}]})
        if "SLOW" in text:
            time.sleep(float(text.split("SLOW")[1].split()[0]))
            log("engine done")
        self.send(self.reply("from the local model"))

    def stream(self, ev):
        head = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}
        self.send(b": keep-alive\n\n" + b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in (head, ev)) + b"data: [DONE]\n\n",
                  ctype="text/event-stream")

    def reply(self, text):
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def serve(role: str, port: int):
    H.role = role
    signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def claude():
    a = sys.argv
    model, sysfile = a[a.index("--model") + 1], a[a.index("--system-prompt-file") + 1]
    msg = json.loads(sys.stdin.readline())
    text = "\n".join(b.get("text", "") for b in msg["message"]["content"])
    (D / "claude_last.json").write_text(json.dumps({"argv": a, "prompt": text, "system": open(sysfile).read(), "cwd": os.getcwd(),
                                                    "env": sorted(k for k in os.environ if k.startswith(("ANTHROPIC", "CLAUDE")))}))
    log(f"claude {model}")

    def out(**d):
        print(json.dumps(d), flush=True)
    mode = (D / "claude_mode").read_text() if (D / "claude_mode").exists() else ""
    used = float((D / "claude_used").read_text()) if (D / "claude_used").exists() else 0.1
    win = {"five_hour": {"utilization": used, "resetsAt": time.time() + 3600}}
    if mode.startswith("limit"):                           # "limit", or "limit <seconds until it resets>"
        out(type="rate_limit_event", rate_limit_info={"status": "rejected", "resetsAt": time.time() + float(mode[5:] or 3600), "unifiedWindows": win})
        out(type="result", subtype="success", is_error=True, result="You've hit your limit · resets 5pm")
        sys.exit(1)

    def ev(**e):
        out(type="stream_event", event=e, parent_tool_use_id=None)
    ev(type="message_start", message={"usage": {"input_tokens": 7, "output_tokens": 1}})
    ev(type="content_block_delta", index=0, delta={"type": "text_delta", "text": "Claude "})
    if mode == "hang":
        (D / "claude_pid").write_text(str(os.getpid()))
        time.sleep(60)
    if mode == "break":
        sys.exit(3)
    ev(type="content_block_delta", index=0, delta={"type": "text_delta", "text": "says hi"})
    ev(type="message_delta", delta={"stop_reason": "end_turn"}, usage={"output_tokens": 4})
    out(type="rate_limit_event", rate_limit_info={"status": "allowed", "unifiedWindows": win})
    out(type="result", subtype="success", is_error=False, result="Claude says hi")


def systemctl():
    """Only the fake comfyui.service exists: its state is a pid file."""
    verb, unit = sys.argv[1], sys.argv[-1]
    pidf = D / "comfy.pid"
    pid = int(pidf.read_text()) if pidf.exists() else 0
    alive = bool(pid and os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z")
    if verb == "is-active":
        print("active" if unit == "comfyui.service" and alive else "inactive")
    elif verb == "show" and unit == "comfyui.service" and alive:       # its cgroup: a folder of ours, seen from /sys/fs/cgroup
        (D / "cg").mkdir(exist_ok=True)
        (D / "cg" / "cgroup.procs").write_text(str(pid))
        print(f"/../../..{D}/cg")
    elif verb == "start" and unit == "comfyui.service" and not alive:
        log("comfyui start")
        p = subprocess.Popen([sys.executable, __file__, "comfy", os.environ["FAKE_COMFY_PORT"]], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pidf.write_text(str(p.pid))
    elif verb == "stop" and unit == "comfyui.service" and alive:
        log("comfyui stop")
        os.kill(pid, signal.SIGTERM)


if __name__ == "__main__":
    me = os.path.basename(sys.argv[0])
    if sys.argv[1:2] in (["comfy"], ["cloud"]):
        serve(sys.argv[1], int(sys.argv[2]))
    elif me == "systemctl":
        systemctl()
    elif me == "claude":
        claude()
    elif me == "nvidia-smi":
        if any("name" in a for a in sys.argv):
            print("Fake GPU, 100, 32000, 0, 30, 20")
        elif any("compute-apps" in a for a in sys.argv) and (D / "comfy_vram").exists() and (D / "comfy.pid").exists():
            print(f"{(D / 'comfy.pid').read_text()}, 14000")
    elif me == "aria2c":
        pass
    elif me == "engine":
        (D / "engine_limit").write_text(os.environ.get("BASALT_VRAM_LIMIT_MIB", ""))
        serve("engine", int(sys.argv[sys.argv.index("--port") + 1]))
