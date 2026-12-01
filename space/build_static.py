"""Build the static (no-Python) replay page from replay/*.json.

    python space/build_static.py      # writes space/static/index.html + README.md

A Gradio Space needs paid hardware on an account without PRO, so this page is
the fallback once the credits run out: the same recorded outputs, the same
cards and header (render.py), with audio embedded, served free as a Static
Space. `deploy.py --mode static` publishes it. No model runs here; every
transcript on the page was returned by the live Space (record_replay.py).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import render

HERE = Path(__file__).resolve().parent
OUT = HERE / "static"

SPACE_README = """---
title: reach-asr
emoji: 📞
colorFrom: indigo
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Whisper LoRA for noisy telephone-band audio, base vs tuned
models:
  - openai/whisper-base
  - Rik0411/reach-asr-whisper-base-lora
---

Static replay of the reach-asr demo: real outputs recorded from the live model.
Source: https://github.com/CyberRik/reach-asr (`space/`). Audio credits: LibriSpeech (CC BY 4.0),
ESC-50 (K. J. Piczak, CC BY-NC 3.0, recordings from freesound.org).
"""


def main() -> None:
    examples = json.loads((HERE / "examples" / "examples.json").read_text(encoding="utf-8"))
    cards, buttons = [], []
    n = 0
    for i, ex in enumerate(examples):
        p = HERE / "replay" / f"{ex['id']}.json"
        if not p.exists():
            continue
        row = json.loads(p.read_text(encoding="utf-8"))
        label = f"{i + 1}. {ex['noise'].replace('_', ' ')}, {ex['snr_db']:g} dB · {ex['duration_s']:.0f} s"
        for mode in ("phone", "clean"):
            body = render.replay_card(row, mode, HERE, title=f"Sample {i + 1}")
            cards.append(f'<div class="slot" data-s="{n}" data-m="{mode}" hidden>{body}</div>')
        buttons.append(f'<button type="button" data-s="{n}">{html.escape(label)}</button>')
        n += 1
    if not n:
        raise SystemExit("no replay/*.json: run record_replay.py against the live Space first")

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>reach-asr: Whisper for noisy phone audio</title>
<style>
{render.CSS}
{render.CSS_OS_DARK}
body{{margin:0;padding:24px 16px 48px;background:#ffffff}}
@media (prefers-color-scheme:dark){{body{{background:#16181d}}}}
.ctl{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,3fr);gap:1rem;margin-top:1.25rem}}
@media (max-width:720px){{.ctl{{grid-template-columns:minmax(0,1fr)}}}}
.side{{display:flex;flex-direction:column;gap:.5rem}}
.side label.tg{{display:flex;gap:.5rem;align-items:center;font-weight:600;cursor:pointer;
border:1px solid var(--line);border-radius:10px;padding:.6rem .75rem;background:var(--soft)}}
.side .hint{{font-size:.8rem;color:var(--mut)}}
.side button{{text-align:left;font:inherit;font-size:.92rem;padding:.55rem .75rem;border-radius:10px;
border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer}}
.side button[aria-pressed=true]{{border-color:var(--acc);box-shadow:0 0 0 1px var(--acc) inset}}
footer{{font-size:.8rem;color:var(--mut);margin-top:1.5rem}}
</style></head>
<body><div class="ra">
{render.header_html(static=True)}
<div class="ctl"><div class="side">
<label class="tg"><input type="checkbox" id="phone" checked> Simulate phone line</label>
<div class="hint">Off: the clean original. On: passband, G.711, noise, packet loss.</div>
<div class="hint" style="margin-top:.5rem">Recorded samples: random LibriSpeech eval clips. One is a
loss for the fine-tune.</div>
{''.join(buttons)}
</div><div>{''.join(cards)}</div></div>
<footer>Every transcript here was returned by the live model (record_replay.py) and nothing is
hand-written. Audio: LibriSpeech (CC BY 4.0) and ESC-50 (K. J. Piczak, CC BY-NC 3.0, freesound.org).</footer>
</div>
<script>
(function(){{
  var cur=0, phone=document.getElementById('phone');
  function show(){{
    var m=phone.checked?'phone':'clean';
    document.querySelectorAll('.slot').forEach(function(el){{
      var on=el.dataset.s==String(cur)&&el.dataset.m==m; el.hidden=!on;
      if(!on) el.querySelectorAll('audio').forEach(function(a){{a.pause();}});
    }});
    document.querySelectorAll('.side button').forEach(function(b){{
      b.setAttribute('aria-pressed', b.dataset.s==String(cur)?'true':'false');
    }});
  }}
  document.querySelectorAll('.side button').forEach(function(b){{
    b.addEventListener('click', function(){{cur=+b.dataset.s; show();}});
  }});
  phone.addEventListener('change', show); show();
}})();
</script></body></html>
"""
    OUT.mkdir(exist_ok=True)
    (OUT / "index.html").write_text(page, encoding="utf-8")
    (OUT / "README.md").write_text(SPACE_README, encoding="utf-8")
    print(f"wrote {OUT / 'index.html'} ({len(page) / 1e6:.1f} MB, {n} samples)")


if __name__ == "__main__":
    main()
