"""Larmor engine: local speech-to-text (Parakeet) and voice (Chatterbox) in one process.

The menu-bar app starts, watches and restarts it; the ear (larmor_ear.py) calls it.

    POST /transcribe      raw 16 kHz mono int16 PCM  -> {"text", "ms", "audio_s"}
    POST /warm            no-op once loaded (kept for the ear's startup call)
    POST /speak           {"text"} (application/json) -> 24 kHz mono WAV bytes
    POST /speak_stream    {"text"} (application/json) -> chunked raw mono int16 PCM,
                          rate in X-Sample-Rate, sent as each piece renders
    GET  /health          {"state": downloading|loading|ready|unloaded|error, "progress", ...}

When the user has voice paused (~/.larmor/paused exists, set from the menu bar) for
UNLOAD_AFTER_S, both models are dropped to free their memory (about 2 GB) and /health
says "unloaded". When the pause ends they load again ("loading", a few seconds).

Only local programs may call it. Anything a browser sends (an Origin or Sec-Fetch-Site
header, or someone else's Host after DNS rebinding) is refused, so a web page can't use it.

First run downloads the models (about 3 GB) and /health reports the progress.

    python engine/larmor_engine.py            # port 8160, or LARMOR_ENGINE_PORT
"""
import asyncio
import io
import os
import queue
import threading
import time
import traceback
import wave
from pathlib import Path

import numpy as np
from aiohttp import web

PORT = int(os.getenv("LARMOR_ENGINE_PORT", "8160"))
STT_MODEL = os.getenv("LARMOR_STT_MODEL", "mlx-community/parakeet-tdt-0.6b-v2")
TTS_MODEL = os.getenv("LARMOR_TTS_MODEL", "mlx-community/chatterbox-turbo-8bit")
S3TOK = "mlx-community/S3TokenizerV2"   # Chatterbox Turbo fetches this at load; count it in the download
SR = 16000
# /speak_stream renders a line in pieces. Each piece re-runs S3Gen (tokens -> mel -> wav)
# over the whole line so far; a speech token is 40 ms. The first piece is small so audio
# starts sooner. The second is the same size, so it arrives before the first has played;
# after that each is twice the last (up to STREAM_MAX_TOKENS), so the audio ahead of the
# speaker grows faster than it plays.
FIRST_TOKENS = int(os.getenv("LARMOR_TTS_FIRST_TOKENS", "16"))
STREAM_MAX_TOKENS = int(os.getenv("LARMOR_TTS_STREAM_TOKENS", "50"))
LEAD_TOKENS = 2         # silence tokens before the speech: S3Gen zeroes, then fades in, its first 40 ms
TAIL_TOKENS = 5         # silence tokens after it, as mlx-audio adds on its final render
HOLD_TOKENS = 2         # held back from each early piece (the vocoder's edge); the next render redoes it
XFADE_S = 0.03          # crossfade where the next render takes over
# Streamed pieces can't be peak-normalised as a whole line, so they all get one fixed gain
# and a soft limiter above LIMIT_KNEE instead of a gain that changes between pieces.
STREAM_GAIN = float(os.getenv("LARMOR_TTS_GAIN", "2.0"))
LIMIT_KNEE = 0.8

# Paused this long -> unload the models. LARMOR_UNLOAD_AFTER_S=0 never unloads.
UNLOAD_AFTER_S = float(os.getenv("LARMOR_UNLOAD_AFTER_S", "600"))
PAUSED = Path.home() / ".larmor" / "paused"

STATE = {"state": "starting", "detail": "", "progress": 0.0,
         "downloaded_mb": 0, "total_mb": 0, "stt": False, "tts": False, "tts_sr": 24000}


def log(*a):
    print(time.strftime("%H:%M:%S"), "[larmor-engine]", *a, flush=True)


# ── download ──────────────────────────────────────────────────────────────────

def _repo_cache(repo: str) -> Path:
    from huggingface_hub.constants import HF_HUB_CACHE
    return Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))


def _bytes_on_disk(repo: str) -> int:
    d = _repo_cache(repo) / "blobs"
    return sum(f.stat().st_size for f in d.glob("*")) if d.exists() else 0


def download_models() -> None:
    """Fetch the model repos, reporting progress for the menu bar. Already-cached
    files are skipped by huggingface_hub, so reruns are instant.

    Progress comes from huggingface_hub's own network byte counter (its
    "Downloading bytes" bar), hooked through tqdm_class. Watching blobs/ on disk doesn't work: Xet
    downloads don't grow the file as they go."""
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.utils import tqdm as hf_tqdm
    repos = [STT_MODEL, TTS_MODEL, S3TOK]
    only = {S3TOK: ["model.safetensors"]}
    try:
        api = HfApi()
        total = sum(sum((s.size or 0) for s in api.model_info(r, files_metadata=True).siblings
                        if r not in only or s.rfilename in only[r])
                    for r in repos)
    except Exception as e:  # offline with a full cache is fine; offline without one fails below
        log("could not size repos:", e)
        total = 0
    cached = sum(_bytes_on_disk(r) for r in repos)
    got = [0]

    class Progress(hf_tqdm):
        def __init__(self, *a, **k):
            # a disabled tqdm (no TTY under launchd) never sets .unit/.desc, so keep our own
            self._bytes = k.get("unit") == "B" and str(k.get("desc", "")).startswith("Downloading bytes")
            super().__init__(*a, **k)

        def update(self, n=1):
            if self._bytes:
                got[0] += n or 0
                have = min(cached + got[0], total) if total else cached + got[0]
                STATE["downloaded_mb"] = round(have / 1e6)
                STATE["progress"] = round(have / total, 3) if total else 0.0
            return super().update(n)

    STATE.update(state="downloading", total_mb=round(total / 1e6),
                 downloaded_mb=round(cached / 1e6),
                 progress=round(min(cached / total, 1.0), 3) if total else 0.0)
    for r in repos:
        STATE["detail"] = r.split("/")[-1]
        snapshot_download(r, allow_patterns=only.get(r), tqdm_class=Progress)
    STATE.update(progress=1.0, downloaded_mb=round(total / 1e6), detail="")


# ── models: each lives on its own thread (MLX streams are per thread) ─────────

stt_jobs: queue.Queue = queue.Queue()
tts_jobs: queue.Queue = queue.Queue()
loaded = {"stt": threading.Event(), "tts": threading.Event()}
unloaded = {"stt": threading.Event(), "tts": threading.Event()}
reload = {"stt": threading.Event(), "tts": threading.Event()}
UNLOAD = object()                     # queue sentinel: drop the model, wait for reload


def _park(name: str) -> None:
    """Called by a worker once it has dropped its model: free MLX's cached buffers,
    then block until the pause ends."""
    import gc
    import mlx.core as mx
    gc.collect()
    mx.clear_cache()
    STATE[name] = False
    log(f"{name} unloaded")
    unloaded[name].set()
    reload[name].wait()
    reload[name].clear()


def stt_worker():
    import mlx.core as mx
    from parakeet_mlx import from_pretrained
    from parakeet_mlx.audio import get_logmel
    mx.set_cache_limit(512 * 1024 ** 2)
    while True:
        _stt_serve(mx, from_pretrained, get_logmel)
        _park("stt")


def _stt_serve(mx, from_pretrained, get_logmel):
    t = time.time()
    m = from_pretrained(STT_MODEL)
    mx.eval(m.parameters())                      # weights load lazily; pay it now
    m.generate(get_logmel(mx.zeros(SR), m.preprocessor_config))
    STATE["stt"] = True
    loaded["stt"].set()
    log(f"stt {STT_MODEL} ready in {time.time() - t:.1f}s")
    while True:
        job = stt_jobs.get()
        if job is UNLOAD:
            return                               # m goes with this frame
        pcm, fut, loop = job
        try:
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            dur = len(audio) / SR
            t = time.time()
            text = ""
            if dur >= 0.2:
                r = m.generate(get_logmel(mx.array(audio), m.preprocessor_config))[0]
                text = r.text
            mx.clear_cache()
            out = {"text": text.strip(), "ms": round((time.time() - t) * 1000), "audio_s": round(dur, 2)}
            loop.call_soon_threadsafe(fut.set_result, out)
        except Exception as e:  # noqa: BLE001
            loop.call_soon_threadsafe(fut.set_exception, e)


class _FixedNoise:
    """Stands in for S3Gen's flow-matching decoder so every render of a line starts from
    the same noise (mlx-audio draws fresh noise per call, and a seeded draw of a longer
    shape isn't a prefix of a shorter one). Re-renders of a line then agree on the audio
    they share, so a crossfade at the join is enough. Passes through when noise is None.
    It's a plain object, so the decoder drops out of model.parameters(); nothing at
    runtime walks that tree after load."""

    def __init__(self, inner):
        self.inner, self.noise = inner, None

    def __call__(self, *a, noised_mels=None, **k):
        if self.noise is not None and noised_mels is not None:
            import mlx.core as mx
            mu = k["mu"] if "mu" in k else a[0]          # (B, 80, prompt + speech frames)
            while self.noise.shape[2] < mu.shape[2]:
                self.noise = mx.concatenate([self.noise, mx.random.normal(self.noise.shape)], axis=2)
            noised_mels = self.noise[:, :, :mu.shape[2]]  # the whole length: prompt noise fixed too
        return self.inner(*a, noised_mels=noised_mels, **k)


def _pieces(model, text: str, first: int | None, cancel: threading.Event | None = None):
    """Render one line with Chatterbox Turbo, yielding (wav, final): the whole line so far
    as float32 at the model rate. Early pieces come after `first` speech tokens, `first`
    more, then twice as many more each time; the final one always comes, with the line's
    trailing silence. first=None renders once, at the end. Speech starts after
    LEAD_TOKENS of silence, so S3Gen's start fade lands on silence, not the first word.

    Mirrors mlx-audio's stream_generate, minus a gap in it: when T3's stop token is the
    first of a new chunk it never does the final render, so the line ends on an early
    render missing its last 120 ms."""
    import mlx.core as mx
    from mlx_audio.tts.models.chatterbox_turbo.chatterbox_turbo import punc_norm
    from mlx_audio.tts.models.chatterbox_turbo.models.s3gen import S3GEN_SIL
    conds = model._conds
    ids = mx.array(model.tokenizer(punc_norm(text), return_tensors="np",
                                   padding=True, truncation=True).input_ids)
    dec = model.s3gen.decoder
    seed = int(mx.random.randint(0, 2 ** 31 - 1, ()).item())

    def render(toks, final):
        # Same RNG seed for every render of this line, so the vocoder's random harmonic
        # phases match between renders; then reseed from the old stream so T3's sampling
        # doesn't replay the same draws after each piece.
        nxt = int(mx.random.randint(0, 2 ** 31 - 1, ()).item())
        mx.random.seed(seed)
        try:
            seq = [S3GEN_SIL] * LEAD_TOKENS + toks + ([S3GEN_SIL] * TAIL_TOKENS if final else [])
            wav, _ = model.s3gen.inference_stream(mx.array([seq], dtype=mx.int32), ref_dict=conds.gen,
                                                  n_cfm_timesteps=2, prev_audio_samples=0,
                                                  is_final=final)
        finally:
            mx.random.seed(nxt)
        out = np.array(wav, dtype=np.float32).reshape(-1)
        mx.clear_cache()
        return out

    toks: list[int] = []
    step, next_at, sent_early = first, first, 0
    if isinstance(dec, _FixedNoise):
        dec.noise = mx.random.normal((1, 80, 1024))
    try:
        for chunk, final in model.t3.inference_turbo_stream(
                t3_cond=conds.t3, text_tokens=ids, temperature=0.8, top_k=1000, top_p=0.95,
                repetition_penalty=1.2, chunk_size=4, max_gen_len=1000):
            if cancel is not None and cancel.is_set():
                return
            toks += [t for t in np.array(chunk).reshape(-1).tolist() if t < 6561]  # drop OOV
            if final:
                break
            if next_at is not None and len(toks) >= next_at:
                yield render(toks, False), False
                if sent_early:                    # 16, 16, 32, 50: piece two stays small
                    step = min(step * 2, STREAM_MAX_TOKENS)
                sent_early += 1
                next_at = len(toks) + step
        if cancel is None or not cancel.is_set():
            yield render(toks, True), True
    finally:
        if isinstance(dec, _FixedNoise):
            dec.noise = None


def _limit(a: np.ndarray) -> np.ndarray:
    """Soft limiter: linear up to LIMIT_KNEE, then eases toward 1.0 instead of clipping."""
    over = np.abs(a) > LIMIT_KNEE
    if over.any():
        a = a.copy()
        r = 1.0 - LIMIT_KNEE
        a[over] = np.sign(a[over]) * (LIMIT_KNEE + r * np.tanh((np.abs(a[over]) - LIMIT_KNEE) / r))
    return a


def _stream_one(model, sr: int, text: str, sink: dict, loop) -> float:
    """Render one line piece by piece, handing int16 PCM bytes to sink["q"] as they come.
    Each early piece is sent up to HOLD_TOKENS + XFADE_S short of its end; the next render
    crossfades in over that XFADE_S and carries on. The final piece fades out its last 20 ms."""
    put = lambda item: loop.call_soon_threadsafe(sink["q"].put_nowait, item)  # noqa: E731
    hold, x = HOLD_TOKENS * sr // 25, int(XFADE_S * sr)
    sent, tail, total = 0, None, 0           # samples sent; the last render's audio just past them
    pieces = _pieces(model, text, FIRST_TOKENS, sink["cancel"])
    try:
        for w, final in pieces:
            if sink["cancel"].is_set():
                break
            end = len(w) if final else len(w) - hold - x
            if end <= sent:
                continue
            seg = w[sent:end].copy()
            if tail is not None:
                n = min(len(tail), len(seg))
                ramp = np.linspace(0, 1, n, dtype=np.float32)
                seg[:n] = tail[:n] * (1 - ramp) + seg[:n] * ramp
            if final:
                f = min(int(0.02 * sr), len(seg))
                seg[len(seg) - f:] *= np.linspace(1, 0, f, dtype=np.float32)
            else:
                tail = w[end:end + x]
            sent = end
            seg = _limit(seg * STREAM_GAIN)
            total += seg.size
            put((seg * 32767).astype(np.int16).tobytes())
    finally:
        pieces.close()                        # stops T3 mid-line on cancel
    return total / sr


def tts_worker():
    while True:
        _tts_serve()
        _park("tts")


def _tts_serve():
    from mlx_audio.tts.utils import load_model
    t = time.time()
    model = load_model(TTS_MODEL)
    sr = STATE["tts_sr"] = getattr(model, "sample_rate", 24000)
    model.s3gen.decoder = _FixedNoise(model.s3gen.decoder)
    for _ in _pieces(model, "Ready.", FIRST_TOKENS):
        pass
    STATE["tts"] = True
    loaded["tts"].set()
    log(f"tts {TTS_MODEL} ready in {time.time() - t:.1f}s, {sr} Hz")
    while True:
        job = tts_jobs.get()
        if job is UNLOAD:
            return                               # model goes with this frame
        text, sink, fut, loop = job
        try:
            if sink is not None:
                dur = _stream_one(model, sr, text, sink, loop)
                loop.call_soon_threadsafe(sink["q"].put_nowait, None)    # end of line
                loop.call_soon_threadsafe(fut.set_result, dur)
                continue
            parts = [w for w, _ in _pieces(model, text, None)]
            a = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
            peak = float(np.abs(a).max()) if a.size else 0.0
            if peak > 0:
                a = a / peak * 0.95
            fade = min(int(0.02 * sr), a.size)
            if fade > 1:
                a[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes((a * 32767).astype(np.int16).tobytes())
            loop.call_soon_threadsafe(fut.set_result, (buf.getvalue(), len(a) / sr))
        except Exception as e:  # noqa: BLE001
            if sink is not None:
                loop.call_soon_threadsafe(sink["q"].put_nowait, e)
            loop.call_soon_threadsafe(fut.set_exception, e)


def boot():
    try:
        download_models()
        STATE.update(state="loading", detail="")
        threading.Thread(target=stt_worker, daemon=True, name="stt").start()
        threading.Thread(target=tts_worker, daemon=True, name="tts").start()
        for name, ev in loaded.items():
            while not ev.wait(1):
                pass
        STATE.update(state="ready")
        log("ready")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        STATE.update(state="error", detail=f"{type(e).__name__}: {e}")


def _paused_for() -> float:
    try:
        return time.time() - PAUSED.stat().st_mtime
    except OSError:
        return 0.0


def watch_pause():
    """Unload both models once voice has been paused for UNLOAD_AFTER_S; load them
    again as soon as the pause ends. Jobs sent while unloaded get a 503."""
    while UNLOAD_AFTER_S > 0:
        time.sleep(2)
        if STATE["state"] == "ready" and _paused_for() > UNLOAD_AFTER_S:
            log(f"voice paused {int(_paused_for() // 60)} min: unloading models")
            for name, q in (("stt", stt_jobs), ("tts", tts_jobs)):
                loaded[name].clear()
                unloaded[name].clear()
                q.put(UNLOAD)
            for ev in unloaded.values():
                ev.wait()
            STATE.update(state="unloaded")
        elif STATE["state"] == "unloaded" and not PAUSED.exists():
            log("voice resumed: loading models")
            STATE.update(state="loading")
            for ev in reload.values():
                ev.set()
            for ev in loaded.values():
                while not ev.wait(1):
                    pass
            STATE.update(state="ready")
            log("ready")


# ── http ──────────────────────────────────────────────────────────────────────

LOCAL_HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}


@web.middleware
async def local_only(req: web.Request, handler):
    """The ear and the menu-bar app are the only callers, and neither is a browser.
    Browsers send Origin on every cross-site POST (no-cors included) and Sec-Fetch-Site
    on modern requests; a DNS-rebinding page arrives with its own Host."""
    if req.headers.get("Origin") or req.headers.get("Sec-Fetch-Site") or req.host not in LOCAL_HOSTS:
        return web.json_response({"error": "local programs only"}, status=403)
    return await handler(req)


async def _submit(q: queue.Queue, ev: threading.Event, *args):
    if not ev.is_set():
        raise web.HTTPServiceUnavailable(text=f"engine {STATE['state']}")
    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    q.put((*args, fut, loop))
    return await fut


async def transcribe(req: web.Request):
    pcm = await req.read()
    try:
        out = await _submit(stt_jobs, loaded["stt"], pcm)
    except web.HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        return web.json_response({"error": f"{type(e).__name__}: {e}"}, status=500)
    log(f"{out['audio_s']:5.1f}s -> {out['ms']:4d} ms | {out['text'][:60]!r}")
    return web.json_response(out)


async def speak(req: web.Request):
    if req.content_type != "application/json":
        return web.json_response({"error": "send application/json"}, status=415)
    body = await req.json()
    text = (body.get("text") or "").strip()
    if not text:
        return web.json_response({"error": "need text"}, status=400)
    t = time.time()
    try:
        wav, dur = await _submit(tts_jobs, loaded["tts"], text, None)
    except web.HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        return web.json_response({"error": str(e)}, status=500)
    return web.Response(body=wav, content_type="audio/wav",
                        headers={"X-Audio-S": f"{dur:.2f}", "X-Elapsed": f"{time.time() - t:.3f}"})


async def speak_stream(req: web.Request):
    """Like /speak, but the PCM goes out as each piece renders, so the ear can start
    playing before the sentence is done. If the ear hangs up (it stopped talking),
    the render is cancelled at the next piece."""
    if req.content_type != "application/json":
        return web.json_response({"error": "send application/json"}, status=415)
    body = await req.json()
    text = (body.get("text") or "").strip()
    if not text:
        return web.json_response({"error": "need text"}, status=400)
    if not loaded["tts"].is_set():
        raise web.HTTPServiceUnavailable(text=f"engine {STATE['state']}")
    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    fut.add_done_callback(lambda f: f.cancelled() or f.exception())  # never "exception not retrieved"
    sink = {"q": asyncio.Queue(), "cancel": threading.Event()}
    tts_jobs.put((text, sink, fut, loop))
    t = time.time()
    try:
        first = await sink["q"].get()
        if isinstance(first, Exception):
            return web.json_response({"error": str(first)}, status=500)
        resp = web.StreamResponse(headers={"Content-Type": "application/octet-stream",
                                           "X-Sample-Rate": str(STATE["tts_sr"]),
                                           "X-First-Audio": f"{time.time() - t:.3f}"})
        resp.enable_chunked_encoding()
        await resp.prepare(req)
        item = first
        while item is not None:
            if isinstance(item, Exception):
                log("tts stream failed:", item)
                break
            try:
                await resp.write(item)
            except ConnectionResetError:      # the ear hung up (it stopped talking): expected
                return resp
            item = await sink["q"].get()
        await resp.write_eof()
        return resp
    finally:
        sink["cancel"].set()                  # no-op when done; stops the worker if they hung up


async def warm(_):
    return web.json_response({"ok": True, "loaded": STATE["stt"]})


async def health(_):
    return web.json_response({"ok": STATE["state"] == "ready", **STATE,
                              "stt_model": STT_MODEL, "tts_model": TTS_MODEL})


def watch_parent():
    """Exit when the menu-bar app that started us goes away, however it died,
    so a killed app never leaves 3 GB of models resident with nobody owning them."""
    pid = int(os.getenv("LARMOR_ENGINE_PARENT", "0"))
    if not pid:
        return
    while True:
        time.sleep(2)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            log(f"parent {pid} gone, exiting")
            os._exit(0)


def main():
    threading.Thread(target=boot, daemon=True, name="boot").start()
    threading.Thread(target=watch_parent, daemon=True, name="parent").start()
    threading.Thread(target=watch_pause, daemon=True, name="pause").start()
    app = web.Application(client_max_size=64 * 1024 ** 2, middlewares=[local_only])
    app.router.add_post("/transcribe", transcribe)
    app.router.add_post("/warm", warm)
    app.router.add_post("/speak", speak)
    app.router.add_post("/speak_stream", speak_stream)
    app.router.add_get("/health", health)
    web.run_app(app, host="127.0.0.1", port=PORT,
                print=lambda *_: log(f"listening on 127.0.0.1:{PORT}"))
    # run_app returns on SIGTERM, but a download in progress keeps non-daemon
    # executor threads alive and the interpreter would wait on them forever.
    log("stopped")
    os._exit(0)


if __name__ == "__main__":
    main()
