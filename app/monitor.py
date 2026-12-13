"""Request monitor: every /v1 call through the proxy is kept in memory (last 100) with its input, output, timings and
token speeds, plus a rolling GPU / throughput history. Nothing is written to disk; a manager restart clears it."""
import asyncio
import collections
import itertools
import json
import re
import time

from . import system

KEEP = 100                 # requests retained
CAPTURE = 128 * 1024       # characters kept per text field (input, output, reasoning, response)
PARSE_LIMIT = 8 * 2**20    # bytes of a non-streamed body kept for parsing
SAMPLE_S = 2.0
SAMPLES = 450              # 15 minutes of history
DONE = ("completed", "error", "disconnected", "aborted")
DATA_URL = re.compile(r'(data:[\w/+.-]+;base64,)[A-Za-z0-9+/=]{200,}')
_ids = itertools.count(1)


def _clip(s: str) -> tuple[str, bool]:
    return (s[:CAPTURE], True) if len(s) > CAPTURE else (s, False)


class Record:
    def __init__(self, path: str, body: dict, model_name: str):
        self.id = f"r{next(_ids)}"
        self.path = "/v1/" + path
        self.model_name = model_name
        self.profile = ""
        self.route = ""                            # how it was served, e.g. "cloud fallback: GPU busy"
        self.stream = bool(body.get("stream"))
        self.started_at = time.time()
        self.state = "queued"
        self.http_status: int | None = None
        self.error = ""
        self.load_s: float | None = None
        self.upstream_at: float | None = None     # response headers arrived
        self.first_token_at: float | None = None
        self.ended_at: float | None = None
        self.chunks = 0                           # content-bearing stream events (≈ tokens)
        self.usage: dict = {}
        self.timings: dict = {}
        self.finish_reason = ""
        self.audio: dict | None = None             # audio clips transcribed for a model that cannot hear
        self.abort_event = asyncio.Event()         # set from the page: the request is rejected (see abort())
        self.abort_reason = ""
        self.gone = False                          # the caller hung up while waiting (abort_event is set then too)
        self._out: list[str] = []
        self._reason: list[str] = []
        self._tools: list[str] = []
        self._out_len = self._reason_len = 0
        self._buf = b""
        self._raw = bytearray()
        raw = json.dumps(body, ensure_ascii=False, indent=2)
        self.input, self.input_truncated = _clip(DATA_URL.sub(lambda m: f"{m.group(1)}<{len(m.group(0))} chars>", raw))

    # ---------- feeding ----------
    def _text(self, kind: str, s) -> None:
        if not isinstance(s, str) or not s:
            return
        if self.first_token_at is None:
            self.first_token_at = time.time()
        if kind == "out":
            if self._out_len < CAPTURE:
                self._out.append(s)
            self._out_len += len(s)
        elif kind == "reason":
            if self._reason_len < CAPTURE:
                self._reason.append(s)
            self._reason_len += len(s)
        else:
            self._tools.append(s)

    def feed(self, chunk: bytes) -> int:
        """Returns how many token-ish stream events the chunk held (0 for a non-streamed body)."""
        if len(self._raw) < PARSE_LIMIT:
            self._raw += chunk[:PARSE_LIMIT - len(self._raw)]
        if not self.stream:
            return 0
        self._buf += chunk
        *lines, self._buf = self._buf.split(b"\n")
        before = self.chunks
        for line in lines:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if not data or data == b"[DONE]":
                continue
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if isinstance(ev, dict):
                self._event(ev)
        return self.chunks - before

    def _event(self, ev: dict) -> None:
        n = self._out_len + self._reason_len + len(self._tools)
        if isinstance(ev.get("usage"), dict):
            self.usage.update({k: v for k, v in ev["usage"].items() if v is not None})
        if isinstance(ev.get("timings"), dict):
            self.timings = ev["timings"]
        if "error" in ev and ev["error"]:
            e = ev["error"]
            self.error = e.get("message", str(e)) if isinstance(e, dict) else str(e)
        for c in ev.get("choices") or []:               # OpenAI chat / completions
            d = c.get("delta") or {}
            self._text("out", d.get("content"))
            self._text("out", c.get("text"))
            self._text("reason", d.get("reasoning_content") or d.get("reasoning"))
            for t in d.get("tool_calls") or []:
                fn = t.get("function") or {}
                self._text("tool", (fn.get("name") or "") + (fn.get("arguments") or ""))
            if c.get("finish_reason"):
                self.finish_reason = c["finish_reason"]
        t = ev.get("type", "")
        if t == "message_start":                          # Anthropic messages
            self.usage.update((ev.get("message") or {}).get("usage") or {})
        elif t == "content_block_delta":
            d = ev.get("delta") or {}
            self._text("out", d.get("text"))
            self._text("reason", d.get("thinking"))
            self._text("tool", d.get("partial_json"))
        elif t == "message_delta":
            self.usage.update(ev.get("usage") or {})
            self.finish_reason = (ev.get("delta") or {}).get("stop_reason") or self.finish_reason
        elif t == "response.output_text.delta":           # OpenAI responses
            self._text("out", ev.get("delta"))
        elif t == "response.reasoning_text.delta":
            self._text("reason", ev.get("delta"))
        elif t == "response.completed":
            self.usage.update((ev.get("response") or {}).get("usage") or {})
        if self._out_len + self._reason_len + len(self._tools) > n:
            self.chunks += 1

    def _parse_body(self) -> None:
        try:
            body = json.loads(self._raw)
        except ValueError:
            return
        if not isinstance(body, dict):
            return
        self.usage = body.get("usage") or {}
        self.timings = body.get("timings") or {}
        if body.get("error"):
            e = body["error"]
            self.error = e.get("message", str(e)) if isinstance(e, dict) else str(e)
        for c in body.get("choices") or []:
            m = c.get("message") or {}
            self._text("out", m.get("content") if isinstance(m.get("content"), str) else None)
            self._text("out", c.get("text"))
            self._text("reason", m.get("reasoning_content") or m.get("reasoning"))
            for t in m.get("tool_calls") or []:
                fn = t.get("function") or {}
                self._text("tool", f"{fn.get('name', '')}({fn.get('arguments', '')})")
            self.finish_reason = c.get("finish_reason") or self.finish_reason
        if isinstance(body.get("content"), list):          # Anthropic
            for b in body["content"]:
                self._text("out", b.get("text"))
                self._text("reason", b.get("thinking"))
                if b.get("type") == "tool_use":
                    self._text("tool", f"{b.get('name', '')}({json.dumps(b.get('input'))})")
            self.finish_reason = body.get("stop_reason") or ""
        for item in body.get("output") or []:              # OpenAI responses
            for c in item.get("content") or []:
                self._text("out" if item.get("type") == "message" else "reason", c.get("text"))
        self.first_token_at = None                         # not observable for a single JSON body

    def finish(self, state: str = "completed", error: str = "") -> None:
        if self.ended_at:
            return
        self.ended_at = time.time()
        if not self.stream and self._raw:
            self._parse_body()
        if error:
            self.error = error
        if state == "aborted" or self.gone:
            self.state = state
            return
        if self.http_status and self.http_status >= 400 and not self.error:
            self.error = bytes(self._raw[:2000]).decode(errors="replace") or f"HTTP {self.http_status}"
        self.state = "error" if (self.error or state == "error") else state

    # ---------- derived ----------
    def prompt_tokens(self):
        return self.timings.get("prompt_n") or self.usage.get("prompt_tokens") or self.usage.get("input_tokens")

    def output_tokens(self):
        return self.usage.get("completion_tokens") or self.usage.get("output_tokens") or self.timings.get("predicted_n") \
            or (self.chunks if self.stream and self.chunks else None)

    def decode_tps(self) -> float | None:
        if self.timings.get("predicted_per_second"):
            return round(float(self.timings["predicted_per_second"]), 1)
        if self.state not in DONE:                          # live estimate while streaming
            return self.live_tps()
        n, t0 = self.output_tokens(), self.first_token_at
        if n and t0 and self.ended_at and self.ended_at - t0 > 0.05 and n > 1:
            return round((n - 1) / (self.ended_at - t0), 1)
        return None

    def live_tps(self) -> float | None:
        if self.first_token_at is None or self.chunks < 2:
            return None
        dt = time.time() - self.first_token_at
        return round((self.chunks - 1) / dt, 1) if dt > 0.05 else None

    def prefill_tps(self) -> float | None:
        v = self.timings.get("prompt_per_second")
        return round(float(v), 1) if v else None

    def summary(self) -> dict:
        end = self.ended_at or time.time()
        first = (self.first_token_at - self.started_at) if self.first_token_at else None
        return {"id": self.id, "path": self.path, "model": self.model_name, "profile": self.profile, "route": self.route,
                "stream": self.stream, "state": self.state, "http_status": self.http_status,
                "started_at": self.started_at, "ended_at": self.ended_at,
                "wallclock_s": round(end - self.started_at, 3), "load_s": self.load_s,
                "first_token_s": round(first, 3) if first is not None else None,
                "prompt_tokens": self.prompt_tokens(), "output_tokens": self.output_tokens(),
                "decode_tps": self.decode_tps(), "prefill_tps": self.prefill_tps(),
                "timings_source": "engine" if self.timings.get("predicted_per_second") else "measured",
                "finish_reason": self.finish_reason, "error": self.error[:500],
                "aborting": self.abort_event.is_set() and self.state not in DONE}

    def detail(self) -> dict:
        out, out_t = _clip("".join(self._out))
        reason, reason_t = _clip("".join(self._reason))
        raw, raw_t = _clip(bytes(self._raw).decode(errors="replace"))
        tools = "".join(self._tools)
        return {**self.summary(), "error": self.error, "input": self.input, "input_truncated": self.input_truncated,
                "output": out + (("\n\n[tool calls]\n" + tools) if tools else ""), "output_truncated": out_t or self._out_len > CAPTURE,
                "reasoning": reason, "reasoning_truncated": reason_t or self._reason_len > CAPTURE,
                "response": raw, "response_truncated": raw_t or len(self._raw) >= PARSE_LIMIT,
                "usage": self.usage, "timings": self.timings, "audio": self.audio}


class Monitor:
    def __init__(self):
        self.records: collections.deque[Record] = collections.deque(maxlen=KEEP)
        self.samples: collections.deque[dict] = collections.deque(maxlen=SAMPLES)
        self.streamed = 0          # stream events seen since start, for the throughput series
        self.served = 0            # requests since start (the deque only keeps the last KEEP)

    def begin(self, path: str, body: dict, model_name: str) -> Record:
        r = Record(path, body, model_name)
        self.records.appendleft(r)
        self.served += 1
        return r

    def feed(self, r: Record, chunk: bytes) -> None:
        self.streamed += r.feed(chunk)

    def get(self, rid: str) -> Record | None:
        return next((r for r in self.records if r.id == rid), None)

    def abort(self, rid: str, reason: str = "") -> Record | None:
        """Reject a request that is still in flight. The proxy notices at once, stops waiting or generating, and
        tells the caller its request was aborted (see main.ABORT_STATUS). None when the request is unknown."""
        r = self.get(rid)
        if r is None:
            return None
        if r.state not in DONE and not r.abort_event.is_set():
            r.abort_reason = (reason or "").strip()[:300]
            r.abort_event.set()
        return r

    def clear(self) -> None:
        self.records = collections.deque((r for r in self.records if r.state not in DONE), maxlen=KEEP)

    def stats(self) -> list[dict]:
        by: dict[str, list[dict]] = {}
        for r in self.records:
            by.setdefault(r.profile or r.model_name or "?", []).append(r.summary())
        out = []
        for name, rows in by.items():
            done = [x for x in rows if x["state"] in DONE]
            dec = [x["decode_tps"] for x in done if x["decode_tps"]]
            pre = [x["prefill_tps"] for x in done if x["prefill_tps"]]
            ttft = [x["first_token_s"] for x in done if x["first_token_s"] is not None]
            out.append({"profile": name, "requests": len(rows), "errors": sum(x["state"] == "error" for x in rows),
                        "decode_avg": round(sum(dec) / len(dec), 1) if dec else None,
                        "decode_max": max(dec) if dec else None,
                        "prefill_avg": round(sum(pre) / len(pre), 1) if pre else None,
                        "ttft_avg": round(sum(ttft) / len(ttft), 2) if ttft else None,
                        "prompt_tokens": sum(x["prompt_tokens"] or 0 for x in rows),
                        "output_tokens": sum(x["output_tokens"] or 0 for x in rows)})
        return sorted(out, key=lambda x: -x["requests"])

    async def sampler(self) -> None:
        last_t, last_n = time.time(), self.streamed
        while True:
            await asyncio.sleep(SAMPLE_S)
            try:
                g = await system.gpu_sample()
            except Exception:       # a sampling hiccup must never kill the loop
                g = None
            now, n = time.time(), self.streamed
            self.samples.append({"t": now, "tps": round((n - last_n) / max(now - last_t, 1e-3), 1),
                                 "active": sum(r.state not in DONE for r in self.records), **(g or {})})
            last_t, last_n = now, n


MON = Monitor()
