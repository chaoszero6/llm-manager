"""Claude through the Claude subscription: each request runs the unmodified `claude` program (claude -p) with this
machine's own sign-in. No key is stored or read here; signing in and renewing it is Claude Code's business.

Anthropic allows this for the subscriber's own use, not for answering other people's requests.

A request becomes one `claude -p` run with no tools, no settings, no CLAUDE.md, no MCP servers and no saved session, in
an empty folder. The prompt goes in through stdin and the system prompt through a file, so neither shows in `ps`.
The program prints the Claude API's own stream events; they are passed on as an Anthropic or an OpenAI answer, whole
or streamed. A request with `tools` or a `response_format` can't be served: the caller's tools can't be passed on.
Sampling settings and stop sequences are ignored."""
import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import signal
import tempfile
import time
import uuid

from . import usage
from .config import SETTINGS, VAR

log = logging.getLogger("claude")
KIND = "claude-code"
WORK = VAR / "claude-cli"
MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
MAX_INPUT = 9 * 2**20            # claude refuses more than 10 MB on stdin
MIN_OUTPUT = 4096                # thinking counts towards max_tokens: a smaller limit could leave no answer
FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "content_filter"}
_slots: asyncio.Semaphore | None = None


class CliError(Exception):
    """Claude did not answer. `status` is what the caller would get if nothing else can serve the request."""

    def __init__(self, msg: str, status: int = 502):
        super().__init__(msg)
        self.status = status


def binary() -> str | None:
    b = SETTINGS.get("claude_bin") or "/root/.local/bin/claude"
    return b if os.access(b, os.X_OK) else shutil.which("claude")


def serves(path: str, body: dict | None) -> bool:
    if path.strip("/") not in ("chat/completions", "messages"):
        return False
    b = body or {}
    rf = b.get("response_format")
    strict = isinstance(rf, dict) and rf.get("type") not in (None, "text")
    return not (b.get("tools") or b.get("functions") or strict or (b.get("output_config") or {}).get("format")
                or b.get("n") not in (None, 1))


# ---------- the request ----------
def _blocks(content) -> list[dict]:
    """A message's content (OpenAI or Anthropic) as Claude content blocks: text and images."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    out = []
    for c in content if isinstance(content, list) else [content]:
        if isinstance(c, str):
            c = {"type": "text", "text": c}
        if not isinstance(c, dict):
            continue
        t = c.get("type")
        if t in ("text", "input_text", "output_text") and c.get("text"):
            out.append({"type": "text", "text": c["text"]})
        elif t == "image_url":
            u = c.get("image_url")
            u = u.get("url", "") if isinstance(u, dict) else str(u or "")
            if m := re.match(r"data:([\w/+.-]+);base64,(.+)$", u, re.S):
                out.append({"type": "image", "source": {"type": "base64", "media_type": m[1], "data": m[2]}})
            elif u:
                out.append({"type": "image", "source": {"type": "url", "url": u}})
        elif t in ("image", "document") and c.get("source"):
            out.append({k: c[k] for k in ("type", "source", "title") if k in c})
        elif t == "tool_result":
            out += _blocks(c.get("content"))
        elif t == "tool_use":
            out.append({"type": "text", "text": f"[called {c.get('name')}: {json.dumps(c.get('input'))}]"})
    return out


def build_prompt(body: dict) -> tuple[str, list[dict]]:
    """(system prompt, content blocks of one user message). Earlier turns are written out as a transcript."""
    system = [b["text"] for b in _blocks(body.get("system")) if b["type"] == "text"]
    turns = []
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role, blocks = m.get("role"), _blocks(m.get("content"))
        if role in ("system", "developer"):
            system += [b["text"] for b in blocks if b["type"] == "text"]
        elif blocks:
            turns.append(("assistant" if role == "assistant" else "user", blocks))
    if not turns:
        raise CliError("the request has no message", 400)
    sys_text = "\n\n".join(system) or "You are a helpful assistant."
    if len(turns) == 1 and turns[0][0] == "user":
        return sys_text, turns[0][1]
    last = turns.pop() if turns[-1][0] == "user" else None
    out = [{"type": "text", "text": "The conversation so far, oldest first:\n<conversation>"}]
    for role, blocks in turns:
        out += [{"type": "text", "text": f"<{role}>"}, *blocks, {"type": "text", "text": f"</{role}>"}]
    out.append({"type": "text", "text": "</conversation>\nWrite the assistant's next reply to the message below. Give "
                                        "only the reply, without a label or tags." if last else
                "</conversation>\nContinue the assistant's last message from where it ends. Give only the continuation."})
    return sys_text, out + (last[1] if last else [])


def _env(max_tokens) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC", "CLAUDE", "AWS_", "GOOGLE_"))}
    env.update(HOME=os.environ.get("HOME") or "/root", CLAUDE_CODE_MAX_RETRIES="2")
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    if isinstance(max_tokens, int) and max_tokens > 0:
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max(max_tokens, MIN_OUTPUT))
    return env


# ---------- the answer ----------
class Answer:
    """One running `claude -p`, shaped like the httpx response the proxy relays (status_code, headers, aiter_raw,
    aclose). open() returns once Claude has begun to answer, so a failure before that can go to the next model."""
    status_code = 200

    def __init__(self, model: str, path: str, body: dict):
        self.model, self.stream = model, bool(body.get("stream"))
        self.anthropic = path.strip("/") == "messages"
        self.want_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        self.headers = {"content-type": "text/event-stream; charset=utf-8" if self.stream else "application/json"}
        self.id = ("msg_" if self.anthropic else "chatcmpl-") + uuid.uuid4().hex[:24]
        self.created = int(time.time())
        self.proc: asyncio.subprocess.Process | None = None
        self.tmp: str | None = None
        self.stderr = b""
        self.held = False
        self.tasks: list[asyncio.Task] = []
        self.first: list[tuple[str, object]] = []      # events read by open(), still to be relayed
        self.usage: dict = {}
        self.stop_reason = "end_turn"

    async def open(self, effort: str, body: dict) -> "Answer":
        global _slots
        exe = binary()
        if not exe:
            raise CliError("the claude program is not installed", 503)
        system, blocks = build_prompt(body)
        data = json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}).encode() + b"\n"
        if len(data) > MAX_INPUT:
            raise CliError(f"the request is too large for claude -p ({len(data) / 2**20:.1f} MB)", 413)
        if _slots is None:
            _slots = asyncio.Semaphore(int(SETTINGS.get("claude_max_parallel", 2)))
        await _slots.acquire()
        self.held = True
        try:
            (WORK / "empty").mkdir(parents=True, exist_ok=True)
            os.chmod(WORK, 0o700)
            self.tmp = tempfile.mkdtemp(prefix="run-", dir=WORK)
            sysfile = os.path.join(self.tmp, "system.txt")
            with open(sysfile, "w") as f:
                f.write(system)
            argv = [exe, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                    "--include-partial-messages", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                    "--disable-slash-commands", "--no-session-persistence", "--system-prompt-file", sysfile,
                    "--model", self.model]
            if effort in EFFORTS:
                argv += ["--effort", effort]
            self.proc = await asyncio.create_subprocess_exec(
                *argv, cwd=WORK / "empty", env=_env(body.get("max_completion_tokens") or body.get("max_tokens")),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                start_new_session=True, limit=32 * 2**20)
            self.tasks = [asyncio.create_task(self._feed(data)), asyncio.create_task(self._drain_err())]
            self.events = self._events()
            async for ev in self.events:
                self.first.append(ev)
                if ev[0] == "text" and self.stream:     # a whole answer is read to its end: a late failure can move on
                    break
                if ev[0] == "end":
                    if self.stop_reason == "refusal":
                        raise CliError(f"{self.model} declined the request")
                    break
            return self
        except BaseException:
            await self.aclose()
            raise

    async def _feed(self, data: bytes) -> None:
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.proc.stdin.write(data)
            await self.proc.stdin.drain()
            self.proc.stdin.close()

    async def _drain_err(self) -> None:
        while chunk := await self.proc.stderr.read(4096):
            self.stderr = (self.stderr + chunk)[-2000:]

    async def _events(self):
        """("text"|"think", str) while Claude writes, then one ("end", stop reason). Raises CliError."""
        async for line in self.proc.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t = d.get("type") if isinstance(d, dict) else None
            if t == "stream_event" and not d.get("parent_tool_use_id"):
                ev = d.get("event") or {}
                if ev.get("type") == "message_start":
                    self._use((ev.get("message") or {}).get("usage"))
                elif ev.get("type") == "content_block_delta":
                    delta = ev.get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        yield "text", delta["text"]
                    elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                        yield "think", delta["thinking"]
                elif ev.get("type") == "message_delta":
                    self._use(ev.get("usage"))
                    self.stop_reason = (ev.get("delta") or {}).get("stop_reason") or self.stop_reason
                    if self.stop_reason == "max_tokens":       # claude would go on by itself: the limit is the limit
                        yield "end", self.stop_reason
                        return
            elif t == "rate_limit_event":
                usage.set_limits(d.get("rate_limit_info") or {})
            elif t == "system" and d.get("subtype") == "api_retry" and d.get("error") in (
                    "rate_limit", "authentication_failed", "billing_error", "oauth_org_not_allowed", "account_on_hold"):
                raise self._failed(d["error"])
            elif t == "result":
                if d.get("is_error") or d.get("subtype") != "success":
                    raise self._failed(str(d.get("result") or d.get("subtype") or "no answer"))
                yield "end", self.stop_reason
                return
        raise self._failed(self.stderr.decode(errors="replace").strip()[-300:] or "claude ended without an answer")

    def _failed(self, why: str) -> CliError:
        if re.search(r"rate_limit|usage limit|limit reached|hit your .*limit", why, re.I):
            if not usage.resting():            # "rate_limit" alone may be a passing 429, not the plan's limit
                usage.rest(time.time() + 120 if why == "rate_limit" else None)
            return CliError("the Claude plan's limit is reached", 503)
        if re.search(r"authentication|not logged in|/login|oauth", why, re.I):
            return CliError("Claude Code is not signed in on this machine: run `claude` there and sign in", 503)
        return CliError(f"claude: {why[:300]}")

    def _use(self, u) -> None:
        if isinstance(u, dict):
            self.usage.update({k: v for k, v in u.items() if isinstance(v, int)})

    def _tokens(self) -> tuple[int, int]:
        u = self.usage
        return (u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0),
                u.get("output_tokens", 0))

    async def _all(self):
        for ev in self.first:
            yield ev
        if not (self.first and self.first[-1][0] == "end"):
            async for ev in self.events:
                yield ev

    async def aiter_raw(self):
        if self.stream:
            async for chunk in (self._sse_anthropic() if self.anthropic else self._sse_openai()):
                yield chunk
            return
        text, think = [], []
        async for kind, v in self._all():
            if kind == "text":
                text.append(v)
            elif kind == "think":
                think.append(v)
        pin, out = self._tokens()
        if self.anthropic:
            d = {"id": self.id, "type": "message", "role": "assistant", "model": self.model,
                 "content": [{"type": "text", "text": "".join(text)}], "stop_reason": self.stop_reason,
                 "stop_sequence": None, "usage": {"input_tokens": pin, "output_tokens": out}}
        else:
            msg = {"role": "assistant", "content": "".join(text)}
            if think:
                msg["reasoning_content"] = "".join(think)
            d = {"id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
                 "choices": [{"index": 0, "message": msg, "finish_reason": FINISH.get(self.stop_reason, "stop")}],
                 "usage": {"prompt_tokens": pin, "completion_tokens": out, "total_tokens": pin + out}}
        yield json.dumps(d, ensure_ascii=False).encode()

    async def _sse_openai(self):
        def chunk(delta: dict, finish=None, **extra) -> bytes:
            d = {"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
            return f"data: {json.dumps(d, ensure_ascii=False)}\n\n".encode()

        yield chunk({"role": "assistant", "content": ""})
        try:
            async for kind, v in self._all():
                if kind == "text":
                    yield chunk({"content": v})
                elif kind == "think":
                    yield chunk({"reasoning_content": v})
        except CliError as e:                      # it broke off mid-answer: say so instead of ending as if complete
            yield f"data: {json.dumps({'error': {'message': str(e), 'type': 'upstream_error'}})}\n\n".encode()
            return
        yield chunk({}, FINISH.get(self.stop_reason, "stop"))
        if self.want_usage:
            pin, out = self._tokens()
            u = {"prompt_tokens": pin, "completion_tokens": out, "total_tokens": pin + out}
            yield f"data: {json.dumps({'id': self.id, 'object': 'chat.completion.chunk', 'created': self.created, 'model': self.model, 'choices': [], 'usage': u})}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def _sse_anthropic(self):
        def ev(name: str, **d) -> bytes:
            return f"event: {name}\ndata: {json.dumps({'type': name, **d}, ensure_ascii=False)}\n\n".encode()

        yield ev("message_start", message={"id": self.id, "type": "message", "role": "assistant", "model": self.model,
                                           "content": [], "stop_reason": None, "stop_sequence": None,
                                           "usage": {"input_tokens": self._tokens()[0], "output_tokens": 0}})
        yield ev("content_block_start", index=0, content_block={"type": "text", "text": ""})
        try:
            async for kind, v in self._all():
                if kind == "text":
                    yield ev("content_block_delta", index=0, delta={"type": "text_delta", "text": v})
        except CliError as e:
            yield ev("error", error={"type": "api_error", "message": str(e)})
            return
        yield ev("content_block_stop", index=0)
        yield ev("message_delta", delta={"stop_reason": self.stop_reason, "stop_sequence": None},
                 usage={"output_tokens": self._tokens()[1]})
        yield ev("message_stop")

    async def aclose(self) -> None:
        """End the run: the program and anything it started, its temporary files, and its slot."""
        held, self.held = self.held, False
        try:
            if self.proc and self.proc.returncode is None:
                for sig, t in ((signal.SIGTERM, 3), (signal.SIGKILL, 5)):
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(self.proc.pid, sig)
                    try:
                        await asyncio.wait_for(self.proc.wait(), t)
                        break
                    except asyncio.TimeoutError:
                        continue
            for t in self.tasks:
                t.cancel()
            if self.tmp:
                shutil.rmtree(self.tmp, ignore_errors=True)
                self.tmp = None
        finally:
            if held:
                _slots.release()


async def ask(p: dict, path: str, body: dict) -> Answer:
    """Run the request with provider p's model and effort; returns once Claude has begun to answer."""
    if until := usage.resting():
        raise CliError(f"the Claude plan's limit is reached until {time.strftime('%H:%M', time.localtime(until))}", 503)
    return await Answer(p["model"], path, body).open(p.get("effort") or "", body)
