"""Speech to text on the CPU (it never needs the GPU, so it works during a render). audio_transcriber in settings
says who listens: "whisper" (whisper.cpp's CLI with the model in settings' whisper: many languages, run once per
file), or the slug of a CPU LLM profile that takes audio (LFM3-Audio: English only in practice). Two ways in:

- POST /v1/audio/transcriptions: an uploaded audio or video file comes back as text (OpenAI's API).
- /v1/chat/completions for a model that cannot hear: each input_audio part is replaced with its transcript before
  the request goes on. A profile that hears for itself is left alone: the transcriber, and any profile in
  audio_native_profiles.

ffmpeg turns everything first into 16 kHz mono WAV: any format it reads works and a video gives its sound track.
For an LLM it is cut into chunks of CHUNK_S seconds, which it transcribes word for word (given five minutes at once,
LFM3-Audio summarised instead); Whisper takes the whole recording and windows it itself."""
import asyncio
import base64
import binascii
import collections
import hashlib
import json
import logging
import re
import tempfile
import time
from pathlib import Path

import httpx

from . import profiles
from .config import SETTINGS, VAR

log = logging.getLogger("audio")

SYSTEM = ("You are a speech-to-text engine. Write down exactly the words spoken in the audio, in the language spoken. "
          "Output only the transcript: no preface, no explanation, no quotes, no summary, no answer to what is said. "
          "Keep numbers and times as spoken words. If there is no speech, output [no speech] and if there are sounds "
          "or music, describe them in square brackets.")
CHUNK_S = 60
CACHE_SIZE = 256                                  # a chat sends its earlier clips again with every turn
NO_SPEECH = "[no speech]"
TMP = VAR / "tmp"


class AudioError(Exception):
    pass


_cache: collections.OrderedDict[str, str] = collections.OrderedDict()


WHISPER = "whisper"
_whisper_lock = asyncio.Lock()                    # one whisper-cli at a time: each takes the threads it is given


def transcriber() -> dict | None:
    """{"slug", "kind": "whisper" | "llm", ...} for the audio_transcriber setting, or None when it is off."""
    name = SETTINGS.get("audio_transcriber") or ""
    if name == WHISPER:
        return {**(SETTINGS.get("whisper") or {}), "slug": WHISPER, "kind": WHISPER}
    p = profiles.get(name)
    return {**p, "kind": "llm"} if p else None


# ---------- ffmpeg ----------
async def _run(*argv: str) -> tuple[int, str, str]:
    p = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.DEVNULL,
                                             stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await p.communicate()
    return p.returncode, out.decode(errors="replace"), err.decode(errors="replace")


async def to_chunks(src: Path, work: Path, chunk_s: int | None = CHUNK_S) -> tuple[list[Path], float]:
    """src (any audio or video ffmpeg reads) -> 16 kHz mono WAV chunks in work (one file if chunk_s is None), and
    the duration in seconds."""
    code, out, err = await _run("ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "a",
                                "-show_entries", "stream=index:format=duration", "-of", "json", str(src))
    if code != 0:
        raise AudioError(f"not an audio or video file ffmpeg can read: {err.strip()[-200:]}")
    try:
        info = json.loads(out)
    except ValueError as e:
        raise AudioError("ffprobe gave no answer") from e
    if not info.get("streams"):
        raise AudioError("the file has no audio track")
    duration = float((info.get("format") or {}).get("duration") or 0)
    split = (["-f", "segment", "-segment_time", str(chunk_s), "-reset_timestamps", "1", str(work / "c%05d.wav")]
             if chunk_s else [str(work / "c00000.wav")])
    code, _, err = await _run("ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", str(src),
                              "-vn", "-ac", "1", "-ar", "16000", *split)
    if code != 0:
        raise AudioError(f"ffmpeg could not decode the audio: {err.strip()[-200:]}")
    # a last chunk of a few milliseconds (a WAV header and little else) has nothing to say
    chunks = [c for c in sorted(work.glob("c*.wav")) if c.stat().st_size > 16000 * 2 // 4]
    if not chunks:
        raise AudioError("the audio track is empty")
    return chunks, duration


# ---------- the transcriber ----------
async def _ask(client: httpx.AsyncClient, port: int, slug: str, wav: Path, language: str = "") -> str:
    system = SYSTEM + (f" The speech is in {language}." if language else "")
    data = base64.b64encode(wav.read_bytes()).decode()
    req = {"model": slug, "temperature": 0, "max_tokens": 4096, "stream": False,
           "messages": [{"role": "system", "content": system},
                        {"role": "user", "content": [{"type": "input_audio",
                                                      "input_audio": {"data": data, "format": "wav"}}]}]}
    try:
        r = await client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=req)
    except httpx.HTTPError as e:
        raise AudioError(f"{slug} did not answer: {e}") from e
    try:
        d = r.json()
    except ValueError:
        d = {}
    if r.status_code != 200:
        e = d.get("error") if isinstance(d, dict) else None
        raise AudioError(f"{slug}: HTTP {r.status_code} {e.get('message', '') if isinstance(e, dict) else e or ''}")
    try:
        return (d["choices"][0]["message"].get("content") or "").strip() or NO_SPEECH
    except (KeyError, IndexError, TypeError) as e:
        raise AudioError(f"{slug} gave no transcript") from e


async def _whisper(t: dict, wav: Path, work: Path, language: str) -> tuple[str, str]:
    """whisper-cli on one WAV: (text, detected or given language code)."""
    exe, model = t.get("bin") or "", t.get("model") or ""
    if not Path(exe).is_file():
        raise AudioError(f"whisper-cli not found at {exe!r} (settings: whisper.bin)")
    if not Path(model).is_file():
        raise AudioError(f"Whisper model not found at {model!r} (settings: whisper.model)")
    lang = re.sub(r"[^a-z]", "", language.lower())[:20] or "auto"     # a code (es) or a name (spanish)
    out = work / "out"
    # Without these, whisper.cpp skipped over half of a six-minute recording (its timestamps run ahead and it
    # jumps): -mc 0 stops it carrying the text so far into the next window, and Silero VAD hands it only speech.
    argv = [exe, "-m", model, "-f", str(wav), "-t", str(int(t.get("threads") or 8)), "-l", lang,
            "-nt", "-np", "-oj", "-of", str(out), "-mc", "0"]
    vad = t.get("vad_model") or ""
    if vad and Path(vad).is_file():
        argv += ["--vad", "-vm", vad]
    async with _whisper_lock:
        code, _, err = await _run(*argv)
    if code != 0:
        raise AudioError(f"whisper-cli failed (exit {code}): {err.strip()[-300:]}")
    try:
        d = json.loads(Path(str(out) + ".json").read_text(errors="replace"))
    except (OSError, ValueError) as e:
        raise AudioError("whisper-cli wrote no JSON") from e
    text = " ".join((s.get("text") or "").strip() for s in d.get("transcription") or [])
    text = re.sub(r"\s*\[BLANK_AUDIO\]\s*", " ", text).strip()
    return text or NO_SPEECH, (d.get("result") or {}).get("language") or ""


async def transcribe_file(src: Path, t: dict, sup, client: httpx.AsyncClient, language: str = "") -> dict:
    """Transcribe an audio or video file. Returns text, duration, chunks, seconds, model (and language, from
    Whisper)."""
    t0 = time.time()
    TMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        if t["kind"] == WHISPER:
            chunks, duration = await to_chunks(src, Path(d), None)
            text, lang = await _whisper(t, chunks[0], Path(d), language)
            return {"text": text, "language": lang, "duration": round(duration, 2), "chunks": 1,
                    "seconds": round(time.time() - t0, 2), "model": "whisper:" + Path(t["model"]).name}
        chunks, duration = await to_chunks(src, Path(d))
        proc = await sup.ensure(t["slug"])
        proc.active += 1
        proc.last_used = time.time()
        try:
            texts = [await _ask(client, proc.port, t["slug"], c, language) for c in chunks]
        finally:
            proc.active -= 1
            proc.last_used = time.time()
    spoken = [x for x in texts if x != NO_SPEECH]
    return {"text": " ".join(spoken) if spoken else NO_SPEECH, "duration": round(duration, 2),
            "chunks": len(chunks), "seconds": round(time.time() - t0, 2), "model": t["slug"]}


# ---------- audio inside a chat request ----------
def _clips(body: dict) -> list[dict]:
    out = []
    for m in body.get("messages") or []:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            out += [c for c in m["content"] if isinstance(c, dict) and c.get("type") == "input_audio"]
    return out


def transcriber_for(path: str, body: dict, slug: str) -> dict | None:
    """The transcriber profile if this request has audio that the model `slug` cannot take itself, else None."""
    if path.strip("/") != "chat/completions" or not _clips(body):
        return None
    t = transcriber()
    if not t or slug == t["slug"] or slug in SETTINGS.get("audio_native_profiles", []):
        return None
    return t


def _decode(part: dict) -> tuple[bytes, str]:
    a = part.get("input_audio")
    if not isinstance(a, dict) or not a.get("data"):
        raise AudioError("an input_audio part has no data")
    data, fmt = str(a["data"]), re.sub(r"[^a-z0-9]", "", str(a.get("format") or "").lower())
    m = re.match(r"data:[^;,]*?/([\w.+-]+)?[^,]*,", data)          # a data: URL instead of bare base64
    if m:
        data, fmt = data[m.end():], fmt or re.sub(r"[^a-z0-9]", "", (m.group(1) or "").lower())
    try:
        return base64.b64decode(data, validate=False), fmt or "bin"
    except (binascii.Error, ValueError) as e:
        raise AudioError("input_audio data is not base64") from e


async def transcribe(body: dict, t: dict, sup, client: httpx.AsyncClient) -> dict:
    """Replace every input_audio part in body with its transcript, in place. Returns what was done, for the monitor.
    The transcriber is started only if a clip is not in the cache."""
    t0, done, cached = time.time(), [], 0
    for m in body.get("messages") or []:
        if not (isinstance(m, dict) and isinstance(m.get("content"), list)):
            continue
        parts = []
        for c in m["content"]:
            if not (isinstance(c, dict) and c.get("type") == "input_audio"):
                parts.append(c)
                continue
            raw, fmt = _decode(c)
            key = hashlib.sha256(raw).hexdigest()
            text = _cache.get(key)
            if text is not None:
                _cache.move_to_end(key)
                cached += 1
            else:
                TMP.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=TMP) as d:
                    src = Path(d) / f"clip.{fmt}"
                    src.write_bytes(raw)
                    text = (await transcribe_file(src, t, sup, client))["text"]
                _cache[key] = text
                if len(_cache) > CACHE_SIZE:
                    _cache.popitem(last=False)
            done.append(text)
            parts.append({"type": "text", "text": f"[Audio transcript]\n{text}"})
        # all text now: send a plain string, which every engine takes
        if all(isinstance(p, dict) and p.get("type") == "text" for p in parts):
            m["content"] = "\n\n".join(p.get("text", "") for p in parts)
        else:
            m["content"] = parts
    return {"by": t["slug"], "clips": len(done), "cached": cached, "seconds": round(time.time() - t0, 2),
            "transcripts": done}
