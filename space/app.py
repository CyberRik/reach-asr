"""reach-asr demo: zero-shot whisper-base vs the telephony LoRA, side by side.

First paint needs no model: the page opens on results recorded from this same
Space (replay/*.json, captured by record_replay.py), and clicking a sample
swaps cards instantly. The models load in a background thread meanwhile, and
"Run live" uses them for the visitor's own audio.

The phone-line toggle runs the repo's own `reach_asr.telephony.degrade` (the
chain the training and eval data went through) with ESC-50 clips from the eval
noise bank. Inference goes through `reach_asr.transcribe.load_pipeline`, the
same path the HTTP service uses (adapter merged, forced decoder prefix cleared).

deploy.py copies `reach_asr/` next to this file. Locally, run from the repo
root: `python space/app.py`.
"""

from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))  # repo root, for running from a checkout

import gradio as gr  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

import render  # noqa: E402
from reach_asr.audio_io import decode  # noqa: E402
from reach_asr.telephony import WHISPER_SR, DegradationConfig, degrade  # noqa: E402

BASE_MODEL = os.environ.get("REACH_ASR_MODEL", "openai/whisper-base")
ADAPTER_REPO = os.environ.get("REACH_ASR_ADAPTER_REPO", "Rik0411/reach-asr-whisper-base-lora")
SEED = 1234
NO_NOISE = "none (codec + packet loss only)"



def cpu_budget() -> int:
    """CPUs this container may actually use.

    os.cpu_count() reports the host's cores, not the Space's vCPU quota, and
    sizing torch's thread pool to the host oversubscribes the quota badly
    (measured: ~10x slower generation). Read the cgroup limit instead.
    """
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


THREADS = cpu_budget()
torch.set_num_threads(THREADS)

NOISE = {p.stem: p for p in sorted((HERE / "noise").glob("*.wav"))}
EXAMPLES = json.loads((HERE / "examples" / "examples.json").read_text(encoding="utf-8"))
REPLAY = {
    e["id"]: json.loads((HERE / "replay" / f"{e['id']}.json").read_text(encoding="utf-8"))
    for e in EXAMPLES
    if (HERE / "replay" / f"{e['id']}.json").exists()
}
SAMPLES = {
    f"{i + 1}. {e['noise'].replace('_', ' ')}, {e['snr_db']:g} dB · {e['duration_s']:.0f} s": e["id"]
    for i, e in enumerate(EXAMPLES)
    if e["id"] in REPLAY
}

# ---------------------------------------------------------------- model warm-up
STATE = {"status": "warming", "detail": "loading whisper-base and the LoRA adapter", "t0": time.time()}
READY = threading.Event()
ADAPTER: str | None = None


def _warm() -> None:
    global ADAPTER
    try:
        from huggingface_hub import snapshot_download

        from reach_asr.transcribe import load_pipeline

        ADAPTER = snapshot_download(ADAPTER_REPO)  # baked in by preload_from_hub on the Space
        load_pipeline(BASE_MODEL, None, "cpu")
        load_pipeline(BASE_MODEL, ADAPTER, "cpu")
        STATE.update(status="ready", detail=f"models loaded in {time.time() - STATE['t0']:.0f} s, {THREADS} CPU threads")
        READY.set()
    except Exception as exc:  # surfaced in the status line rather than killing the app
        STATE.update(status="error", detail=f"{type(exc).__name__}: {exc}")


threading.Thread(target=_warm, daemon=True).start()


def status_md() -> str:
    if STATE["status"] == "ready":
        return f"🟢 **Live models ready** ({STATE['detail']}). Run your own audio below."
    if STATE["status"] == "error":
        return f"🔴 **Live models failed to load:** {STATE['detail']}. Recorded samples still work."
    return (f"🟡 **Warming up live models** ({time.time() - STATE['t0']:.0f} s). "
            "The recorded samples above are already real outputs, so browse those meanwhile.")


def poll_status():
    return status_md(), gr.Timer(active=STATE["status"] == "warming")


# ---------------------------------------------------------------- inference
_normalizer = None


def wer(reference: str, hypothesis: str) -> float | None:
    """WER through Whisper's EnglishTextNormalizer, as the reported numbers were scored."""
    global _normalizer
    import jiwer

    from reach_asr.transcribe import load_pipeline

    if _normalizer is None:
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

        _, processor, _ = load_pipeline(BASE_MODEL, None, "cpu")
        _normalizer = EnglishTextNormalizer(processor.tokenizer.english_spelling_normalizer)
    ref = _normalizer(reference)
    if not ref.strip():
        return None
    return jiwer.wer(ref, _normalizer(hypothesis) or "<empty>")


class EmissionTrace:
    """generate() streamer that timestamps every decoded token.

    Pure observation: it does not change decoding (greedy, same tokens). The
    static replay page plays these timestamps back so words appear at the speed
    they were really produced on the Space's CPU.
    """

    def __init__(self, tokenizer, started: float):
        self.tokenizer, self.started = tokenizer, started
        self.ids: list[int] = []
        self.events: list[dict] = []
        self.first = True

    def put(self, value) -> None:
        if self.first:  # the decoder prompt, not generated text
            self.first = False
            return
        self.ids.extend(int(t) for t in value.reshape(-1).tolist())
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True).strip()
        if not self.events or text != self.events[-1]["text"]:
            self.events.append({"ms": round((time.perf_counter() - self.started) * 1000, 1),
                                "text": text})

    def end(self) -> None:
        pass


@torch.no_grad()
def run_model(wave: torch.Tensor, adapter: str | None) -> tuple[str, float, list[dict]]:
    """(text, seconds, emission trace). Seconds cover features + generation."""
    from reach_asr.transcribe import load_pipeline

    torch.set_num_threads(THREADS)  # per calling thread for OpenMP; Gradio runs us in a worker
    model, processor, device = load_pipeline(BASE_MODEL, adapter, "cpu")
    started = time.perf_counter()
    features = processor.feature_extractor(
        wave.numpy(), sampling_rate=WHISPER_SR, return_tensors="pt"
    ).input_features.to(device)
    trace = EmissionTrace(processor.tokenizer, started)
    ids = model.generate(features, max_new_tokens=200, streamer=trace)
    text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
    return text, time.perf_counter() - started, trace.events


def load_noise(name: str) -> torch.Tensor | None:
    if name not in NOISE:
        return None
    array, sr = sf.read(str(NOISE[name]), dtype="float32")
    assert sr == WHISPER_SR
    return torch.from_numpy(array)


def transcribe(audio_path, phone_line, noise_name, snr_db, packet_loss, reference):
    """Live run. Returns (card html, degraded audio file, raw outputs)."""
    if not audio_path:
        raise gr.Error("Upload or record a clip first (English, up to 30 s).")
    if not READY.wait(timeout=180):
        raise gr.Error(f"Models are not ready: {STATE['detail']}")
    t_decode = time.perf_counter()
    try:
        audio = decode(Path(audio_path).read_bytes(), Path(audio_path).name)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    wave = audio.waveform
    decode_s = time.perf_counter() - t_decode

    degrade_s = 0.0
    settings = {"phone_line": bool(phone_line), "noise": None, "snr_db": float(snr_db),
                "packet_loss": float(packet_loss)}
    if phone_line:
        noise = load_noise(noise_name)
        settings["noise"] = noise_name if noise is not None else "no"
        config = DegradationConfig(
            snr_db_min=float(snr_db),
            snr_db_max=float(snr_db),
            packet_loss_rate=float(packet_loss),
            apply_noise=noise is not None,
        )
        t_degrade = time.perf_counter()
        wave, _ = degrade(wave, WHISPER_SR, config, noise, seed=SEED)
        wave = wave.to(torch.float32)
        degrade_s = time.perf_counter() - t_degrade

    base_text, base_s, base_events = run_model(wave, None)
    ft_text, ft_s, ft_events = run_model(wave, ADAPTER)

    ref = (reference or "").strip()
    wb = wer(ref, base_text) if ref else None
    wf = wer(ref, ft_text) if ref else None

    buf = io.BytesIO()
    sf.write(buf, wave.numpy(), WHISPER_SR, format="WAV", subtype="PCM_16")
    heard_path = Path(audio_path).with_suffix(".heard.wav")
    heard_path.write_bytes(buf.getvalue())

    timing = f"CPU time: base {base_s:.1f} s, fine-tuned {ft_s:.1f} s, for {audio.duration_s:.1f} s of audio."
    card = render.card_html(
        title="Your audio (live)", channel=render.channel_text(settings), audio=None,
        base=base_text, finetuned=ft_text, reference=ref or None, wer_base=wb, wer_ft=wf,
        timing=timing,
    )
    info = timing
    if wb is not None:
        info += f" WER on this clip: base {wb:.1%}, fine-tuned {wf:.1%}."
    raw = {"base": base_text, "finetuned": ft_text, "settings": settings, "duration_s": audio.duration_s,
           "wer_base": wb, "wer_finetuned": wf, "seconds_base": round(base_s, 2),
           "seconds_finetuned": round(ft_s, 2), "info": info,
           "trace": {"stages_ms": {"decode_audio": round(decode_s * 1000, 1),
                                   "degrade": round(degrade_s * 1000, 1),
                                   "base_decode": round(base_s * 1000, 1),
                                   "finetuned_decode": round(ft_s * 1000, 1)},
                     "base_emissions": base_events, "finetuned_emissions": ft_events,
                     "cpu_threads": THREADS,
                     "space": os.environ.get("SPACE_ID", "local"),
                     "note": "emission ms are wall-clock from the start of that model's "
                             "feature extraction, on the Space's CPU"}}
    return card, str(heard_path), raw


# ---------------------------------------------------------------- recorded samples
def sample_card(label: str, phone_line: bool) -> tuple[str, str]:
    """(audio the models heard, card html) for a recorded sample."""
    sid = SAMPLES.get(label) or next(iter(SAMPLES.values()))
    mode = "phone" if phone_line else "clean"
    row = REPLAY[sid]
    card = render.replay_card(row, mode, HERE, title=f"Sample {label.split('.')[0]}",
                              embed_audio=False)
    return str(render.replay_audio_path(row, mode, HERE)), card


def sample_inputs(label: str):
    """Load the sample into the live panel so 'Run live' can reproduce it."""
    sid = SAMPLES[label]
    ex = next(e for e in EXAMPLES if e["id"] == sid)
    return str(HERE / "examples" / ex["file"]), ex["noise"], ex["snr_db"], ex["reference"]


FIRST = next(iter(SAMPLES))

with gr.Blocks(title="reach-asr: Whisper for noisy phone audio") as demo:
    gr.HTML(render.header_html())
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=260):
            phone = gr.Checkbox(value=True, label="Simulate phone line",
                                info="Off: the clean original. On: passband, G.711, noise, packet loss.")
            sample = gr.Dropdown(list(SAMPLES), value=FIRST, label="Recorded samples (instant)",
                                 info="Random LibriSpeech eval clips, varied noise and SNR. "
                                      "Some are losses for the fine-tune.")
        with gr.Column(scale=3):
            first_audio, first_card = sample_card(FIRST, True)
            sample_audio = gr.Audio(first_audio, label="What the models heard", interactive=False,
                                    type="filepath")
            card = gr.HTML(first_card)

    gr.Markdown("### Run it live on your own audio")
    status = gr.Markdown(status_md())
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=260):
            audio_in = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                label="English speech, up to 30 s")
            with gr.Accordion("Phone-line settings", open=False):
                noise_dd = gr.Dropdown([NO_NOISE, *NOISE], value="car_horn",
                                       label="Background noise (ESC-50 eval clips)")
                snr = gr.Slider(-5, 20, value=5, step=1, label="SNR (dB)")
                loss = gr.Slider(0, 0.10, value=0.05, step=0.01, label="Packet loss")
            reference = gr.Textbox(label="Reference transcript (optional: enables WER and error marks)",
                                   lines=2)
            with gr.Row():
                load_btn = gr.Button("Use selected sample")
                go = gr.Button("Run live", variant="primary")
        with gr.Column(scale=3):
            heard = gr.Audio(label="What the models heard (live)", interactive=False,
                             type="filepath")
            live_card = gr.HTML('<div class="ra"><div class="card"><div class="meta">Live results '
                                "appear here, using the phone-line toggle above.</div></div></div>")
            raw = gr.JSON(visible=False)

    timer = gr.Timer(2.0)
    demo.load(poll_status, outputs=[status, timer], show_progress="hidden", api_name=False)
    timer.tick(poll_status, outputs=[status, timer], show_progress="hidden", api_name=False)
    sample.change(sample_card, [sample, phone], [sample_audio, card], show_progress="hidden",
                  api_name=False)
    phone.change(sample_card, [sample, phone], [sample_audio, card], show_progress="hidden",
                 api_name=False)
    load_btn.click(sample_inputs, sample, [audio_in, noise_dd, snr, reference], api_name=False)
    go.click(transcribe, [audio_in, phone, noise_dd, snr, loss, reference], [live_card, heard, raw],
             api_name="transcribe")

demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(css=render.CSS, theme=gr.themes.Soft())
