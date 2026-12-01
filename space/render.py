"""HTML shared by the Gradio app and the static page, so both look the same.

Pure string building, no model and no Gradio import: build_static.py uses it
without installing anything.
"""

from __future__ import annotations

import base64
import difflib
import html
import re
from pathlib import Path

GITHUB = "https://github.com/CyberRik/reach-asr"
MODEL = "https://huggingface.co/Rik0411/reach-asr-whisper-base-lora"

CSS = """
.ra{--bg:#ffffff;--fg:#14161a;--mut:#5b6270;--line:#e3e6eb;--soft:#f5f6f8;--acc:#3b4cca;
--bad:#fde2e1;--badfg:#9b1c1c;--good:#dff5e6;--goodfg:#166534;--chg:#fff1c2;
font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--fg);
line-height:1.5;max-width:1080px;margin:0 auto}
.dark .ra{--bg:#16181d;--fg:#e8eaee;--mut:#9aa1ad;--line:#2b2f37;--soft:#1d2027;--acc:#8f9bff;
--bad:#4a1f22;--badfg:#ffb4b0;--good:#173a24;--goodfg:#9fe2b4;--chg:#4a3d12}
.ra *{box-sizing:border-box;color:var(--fg)}
.ra{background:transparent}
.ra a{color:var(--acc);text-decoration:none}.ra a:hover{text-decoration:underline}
.ra h1{font-size:1.65rem;margin:0 0 .25rem;letter-spacing:-.01em}
.ra .pitch{color:var(--mut);margin:0 0 .75rem;font-size:1rem}
.ra .links{display:flex;gap:.5rem;flex-wrap:wrap;margin-bottom:1rem}
.ra .links a{border:1px solid var(--line);border-radius:999px;padding:.2rem .75rem;font-size:.9rem;
background:var(--bg)}
.ra .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(230px,100%),1fr));gap:.75rem}
.ra .stat{border:1px solid var(--line);border-radius:12px;padding:.75rem 1rem;background:var(--soft)}
.ra .stat .k{font-size:.8rem;color:var(--mut);text-transform:uppercase;letter-spacing:.04em}
.ra .stat .v{font-size:1.35rem;font-weight:650;margin:.1rem 0;font-variant-numeric:tabular-nums}
.ra .stat .d{font-size:.9rem;font-variant-numeric:tabular-nums}
.ra .up{color:var(--goodfg)}.ra .down{color:var(--badfg)}
.ra .limits{font-size:.85rem;color:var(--mut);margin:.75rem 0 0}
.ra .card{border:1px solid var(--line);border-radius:14px;padding:1rem;background:var(--bg)}
.ra .meta{font-size:.88rem;color:var(--mut);margin-bottom:.6rem}
.ra .meta b{color:var(--fg);font-weight:600}
.ra audio{width:100%;margin:.25rem 0 .75rem}
.ra .pair{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:.75rem}
@media (max-width:720px){.ra .pair{grid-template-columns:minmax(0,1fr)}.ra h1{font-size:1.35rem}}
.ra .hyp{border:1px solid var(--line);border-radius:10px;padding:.7rem .85rem;background:var(--soft)}
.ra .hyp h4{margin:0 0 .35rem;font-size:.85rem;display:flex;justify-content:space-between;gap:.5rem;
color:var(--mut);font-weight:600}
.ra .hyp h4 .w{font-variant-numeric:tabular-nums;color:var(--fg)}
.ra .hyp p{margin:0;font-size:1rem;overflow-wrap:anywhere}
.ra .ref{font-size:.88rem;color:var(--mut);margin-top:.75rem}
.ra .err{background:var(--bad);color:var(--badfg);border-radius:3px;padding:0 2px}
.ra .chg{background:var(--chg);border-radius:3px;padding:0 2px}
.ra .del{color:var(--badfg);text-decoration:line-through;opacity:.75;font-size:.85em}
.ra .legend{font-size:.8rem;color:var(--mut);margin-top:.5rem}
.ra .note{font-size:.8rem;color:var(--mut);margin-top:.4rem}
"""


# Static page only: follow the OS. Inside Gradio the theme toggles a .dark class
# instead, and following the OS there would put dark cards on a light page.
CSS_OS_DARK = """
@media (prefers-color-scheme:dark){.ra{--bg:#16181d;--fg:#e8eaee;--mut:#9aa1ad;--line:#2b2f37;
--soft:#1d2027;--acc:#8f9bff;--bad:#4a1f22;--badfg:#ffb4b0;--good:#173a24;--goodfg:#9fe2b4;
--chg:#4a3d12}}
"""


def _words(text: str) -> list[str]:
    return text.split()


def _key(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", word.lower()).replace("'", "")


def diff_html(hyp: str, ref: str | None, other: str | None = None) -> str:
    """Hypothesis with errors marked.

    With a reference: substituted/inserted words get .err, dropped reference words
    appear struck through. Without one: words that differ from `other` get .chg.
    Matching is case- and punctuation-insensitive, the same spirit as the WER
    normaliser (the WER figures themselves come from Whisper's normaliser).
    """
    target = ref if ref else other
    hw = _words(hyp)
    if not target:
        return html.escape(hyp)
    tw = _words(target)
    sm = difflib.SequenceMatcher(a=[_key(w) for w in tw], b=[_key(w) for w in hw], autojunk=False)
    out: list[str] = []
    cls = "err" if ref else "chg"
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op == "equal":
            out.extend(html.escape(w) for w in hw[b0:b1])
            continue
        if ref and op == "delete":
            out.extend(f'<span class="del">{html.escape(w)}</span>' for w in tw[a0:a1])
        out.extend(f'<span class="{cls}">{html.escape(w)}</span>' for w in hw[b0:b1])
        if ref and op == "replace" and (a1 - a0) > (b1 - b0):
            out.extend(f'<span class="del">{html.escape(w)}</span>' for w in tw[a0 + (b1 - b0):a1])
    return " ".join(out) if out else '<span class="note">(empty)</span>'


def audio_tag(data: bytes, mime: str = "audio/wav") -> str:
    b64 = base64.b64encode(data).decode("ascii")
    return f'<audio controls preload="metadata" src="data:{mime};base64,{b64}"></audio>'


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def card_html(*, title: str, channel: str, audio: bytes | None, base: str, finetuned: str,
              reference: str | None = None, wer_base: float | None = None,
              wer_ft: float | None = None, timing: str | None = None,
              provenance: str | None = None) -> str:
    ref = reference.strip() if reference and reference.strip() else None
    parts = ['<div class="ra"><div class="card">',
             f'<div class="meta"><b>{html.escape(title)}</b> · {html.escape(channel)}</div>']
    if audio:
        parts.append('<div class="meta" style="margin:0">What the models heard</div>')
        parts.append(audio_tag(audio))
    parts.append('<div class="pair">')
    for label, text, w in (("Base whisper-base (zero-shot)", base, wer_base),
                           ("Fine-tuned (reach-asr LoRA)", finetuned, wer_ft)):
        other = finetuned if text is base else base
        wtxt = f'<span class="w">WER {_pct(w)}</span>' if ref and w is not None else ""
        parts.append(f'<div class="hyp"><h4><span>{label}</span>{wtxt}</h4>'
                     f"<p>{diff_html(text, ref, other)}</p></div>")
    parts.append("</div>")
    if ref:
        parts.append(f'<div class="ref"><b>Reference:</b> {html.escape(ref.capitalize())}</div>')
        parts.append('<div class="legend"><span class="err">word</span> wrong or extra · '
                     '<span class="del">word</span> missed · WER on one clip is an anecdote. '
                     "The measurement is the 300-utterance table above.</div>")
    else:
        parts.append('<div class="legend"><span class="chg">word</span> where the two models '
                     "disagree. Add a reference transcript to see errors and WER.</div>")
    if timing:
        parts.append(f'<div class="note">{html.escape(timing)}</div>')
    if provenance:
        parts.append(f'<div class="note">{provenance}</div>')
    parts.append("</div></div>")
    return "".join(parts)


def header_html(*, static: bool = False) -> str:
    live_note = (
        "This page replays real outputs recorded from the live model. To run it on your own audio, "
        f'use the code on <a href="{GITHUB}">GitHub</a>.'
        if static else ""
    )
    return f"""<div class="ra">
<h1>reach-asr: Whisper for noisy phone-line audio</h1>
<p class="pitch">A LoRA fine-tune of <code>openai/whisper-base</code> for emergency-style calls: telephone
band, codec, background noise, dropped packets. The base and fine-tuned models get the same audio.</p>
<div class="links"><a href="{GITHUB}">GitHub: code, method, evaluation audit</a>
<a href="{MODEL}">Model: Rik0411/reach-asr-whisper-base-lora</a></div>
<div class="stats">
<div class="stat"><div class="k">Noisy phone audio · WER</div><div class="v">23.76% → 21.20%</div>
<div class="d up">−2.56 pp · 95% CI [−3.85, −1.31]</div></div>
<div class="stat"><div class="k">Clean audio · WER (the cost)</div><div class="v">4.37% → 5.24%</div>
<div class="d down">+0.87 pp · 95% CI [+0.35, +1.40]</div></div>
<div class="stat"><div class="k">Worst noise (−5 to 0 dB)</div><div class="v">38.19% → 32.53%</div>
<div class="d up">−5.67 pp, n=99 (no CI per band)</div></div>
</div>
<p class="limits"><b>Known limits:</b> 300 LibriSpeech read-speech utterances, one seed. The phone channel
is simulated (passband, G.711, ESC-50 noise, packet loss) because no real emergency-call audio is public.
The adapter recovers about 13% of the gap the channel opens and costs a little on clean audio. {live_note}</p>
</div>"""


def wav_bytes(path: Path) -> bytes:
    return Path(path).read_bytes()


def parse_wers(info: str) -> tuple[float | None, float | None]:
    m = re.search(r"base ([\d.]+)%, fine-tuned ([\d.]+)%", info or "")
    return (float(m.group(1)) / 100, float(m.group(2)) / 100) if m else (None, None)


def channel_text(settings: dict) -> str:
    if not settings.get("phone_line"):
        return "clean original, no phone line"
    noise = settings.get("noise")
    return (f"phone line: {noise} noise at {float(settings['snr_db']):g} dB SNR, "
            f"{float(settings['packet_loss']) * 100:g}% packet loss, G.711, 300-3400 Hz")


def replay_audio_path(row: dict, mode: str, here: Path) -> Path:
    run = row["runs"][mode]
    if run.get("heard"):
        return here / "replay" / run["heard"]
    return here / "examples" / f"{row['id']}.wav"


def replay_card(row: dict, mode: str, here: Path, title: str, embed_audio: bool = True) -> str:
    """Card for a recorded run (replay/<id>.json), used by both the app and the static page."""
    run = row["runs"][mode]
    audio = replay_audio_path(row, mode, here)
    raw = run.get("raw") or {}
    if raw.get("wer_base") is not None:
        wb, wf = raw["wer_base"], raw["wer_finetuned"]
    else:
        wb, wf = parse_wers(run.get("info", ""))
    prov = (f'Recorded from the live model on {html.escape(row["recorded"])} '
            f'(LibriSpeech validation utterance {html.escape(row["id"])}).')
    timing = None
    if raw.get("seconds_base") is not None:
        timing = (f"CPU time on the live Space: base {raw['seconds_base']:.1f} s, fine-tuned "
                  f"{raw['seconds_finetuned']:.1f} s, for {raw['duration_s']:.1f} s of audio.")
    return card_html(title=title, channel=channel_text(run["settings"]), audio=wav_bytes(audio) if embed_audio else None,
                     base=run["base"], finetuned=run["finetuned"], reference=row["reference"],
                     wer_base=wb, wer_ft=wf, timing=timing, provenance=prov)
