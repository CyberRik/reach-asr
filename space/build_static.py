"""Build the static replay page from replay/*.trace.json.

    python space/build_static.py      # writes space/static/{index.html,README.md,audio/}

A Gradio Space needs paid hardware on an account without PRO, so this page is
the free fallback once the credits run out. It has the same layout as the live
app, and "Run" plays back a real recorded run at its recorded speed: the stage
timings and per-token emission times come from the live Space's CPU
(record_replay.py), so words appear as fast as they were really decoded. The
final card, with WER and error marks, is the same render.py output the live app
shows. The page always says it is a replay and never claims to be live.

`deploy.py --mode static` publishes static/ to the Space.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import shutil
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

Replay of the reach-asr demo: real runs recorded from the live model (outputs, stage timings and
per-token decode times), played back at recorded speed. No model runs on this page.
Source: https://github.com/CyberRik/reach-asr (`space/`). Audio credits: LibriSpeech (CC BY 4.0),
ESC-50 (K. J. Piczak, CC BY-NC 3.0, recordings from freesound.org).
"""

PAGE_CSS = """
body{margin:0;padding:20px 16px 48px;background:#ffffff}
@media (prefers-color-scheme:dark){body{background:#16181d}}
.badge{position:sticky;top:0;z-index:5;display:flex;justify-content:center;padding:6px 0;
background:inherit}
.badge span{font-size:.8rem;border:1px solid var(--line);border-radius:999px;padding:.2rem .75rem;
background:var(--soft);color:var(--mut)}
.badge i{display:inline-block;width:.55rem;height:.55rem;border-radius:50%;background:#d97706;
margin-right:.4rem;vertical-align:baseline}
.ctl{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,3fr);gap:1rem;margin-top:1.25rem}
@media (max-width:720px){.ctl{grid-template-columns:minmax(0,1fr)}}
.side{display:flex;flex-direction:column;gap:.6rem}
.box{border:1px solid var(--line);border-radius:10px;padding:.65rem .75rem;background:var(--soft)}
.box label{display:flex;gap:.5rem;align-items:center;font-weight:600;cursor:pointer}
.hint{font-size:.8rem;color:var(--mut);margin-top:.25rem}
select{width:100%;font:inherit;font-size:.92rem;padding:.5rem;border-radius:8px;
border:1px solid var(--line);background:var(--bg);color:var(--fg)}
.run{font:inherit;font-weight:650;padding:.7rem;border-radius:10px;border:0;cursor:pointer;
background:var(--acc);color:#fff}
.ra .run{color:#fff}
.run:disabled{opacity:.6;cursor:progress}
.drop{border:1.5px dashed var(--line);border-radius:10px;padding:.9rem;text-align:center;opacity:.85}
.drop .t{font-weight:600}
.steps{list-style:none;margin:0 0 .75rem;padding:0;font-size:.88rem}
.steps li{display:flex;justify-content:space-between;gap:.5rem;padding:.15rem 0;color:var(--mut)}
.steps li.on{color:var(--fg);font-weight:600}
.steps li.done .n::before{content:"✓ "}
.steps li.on .n::before{content:"● "}
.steps .ms{font-variant-numeric:tabular-nums}
.cur::after{content:"▍";animation:blink 1s steps(1) infinite;margin-left:1px}
@keyframes blink{50%{opacity:0}}
footer{font-size:.8rem;color:var(--mut);margin-top:1.5rem}
"""

PLAYER_JS = r"""
(function(){
  var D=window.REPLAY, sel=document.getElementById('sample'), phone=document.getElementById('phone'),
      btn=document.getElementById('run'), steps=document.getElementById('steps'),
      stage=document.getElementById('stage'), player=document.getElementById('heard'),
      meta=document.getElementById('meta'), timers=[];
  function clear(){timers.forEach(clearTimeout);timers=[];}
  function at(ms,fn){timers.push(setTimeout(fn,ms));}
  function esc(s){return s.replace(/[&<>]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;'}[c];});}
  function fmt(ms){return ms<1000?Math.round(ms)+' ms':(ms/1000).toFixed(1)+' s';}
  function cur(){return D[sel.value][phone.checked?'phone':'clean'];}
  function live(){
    return '<div class="ra"><div class="card"><div class="pair">'+
      '<div class="hyp"><h4><span>Base whisper-base (zero-shot)</span></h4><p id="hb"></p></div>'+
      '<div class="hyp"><h4><span>Fine-tuned (reach-asr LoRA)</span></h4><p id="hf"></p></div>'+
      '</div></div></div>';
  }
  function run(){
    clear(); var r=cur(); btn.disabled=true; btn.textContent='Replaying...';
    player.src=r.audio; meta.textContent=r.channel;
    var plan=[['Decode the audio',r.stages.decode_audio]];
    if(r.phone) plan.push(['Simulate the phone line',r.stages.degrade]);
    plan.push(['Base whisper-base decodes',r.stages.base_decode]);
    plan.push(['Fine-tuned LoRA decodes',r.stages.finetuned_decode]);
    steps.innerHTML=plan.map(function(p,i){return '<li id="st'+i+'"><span class="n">'+p[0]+
      '</span><span class="ms"></span></li>';}).join('');
    stage.innerHTML=live();
    var t=0;
    plan.forEach(function(p,i){
      var start=t;
      at(start,function(){var li=document.getElementById('st'+i);li.className='on';});
      if(p[0].indexOf('Base')===0) stream(r.base_emissions,'hb',start);
      if(p[0].indexOf('Fine')===0) stream(r.finetuned_emissions,'hf',start);
      t+=Math.max(p[1],60);
      at(t,function(){var li=document.getElementById('st'+i);li.className='done';
        li.querySelector('.ms').textContent=fmt(p[1]);});
    });
    at(t+250,function(){
      stage.innerHTML=r.final; btn.disabled=false; btn.textContent='Run again (replay)';
      steps.insertAdjacentHTML('beforeend','<li class="done"><span class="n">Score with Whisper\'s '+
        'normaliser</span><span class="ms">total '+fmt(t)+'</span></li>');
    });
  }
  function stream(ev,id,start){
    at(start,function(){var el=document.getElementById(id);if(el){el.className='cur';}});
    ev.forEach(function(e){at(start+e.ms,function(){var el=document.getElementById(id);
      if(el){el.innerHTML=esc(e.text);}});});
  }
  btn.addEventListener('click',run);
  sel.addEventListener('change',run);
  phone.addEventListener('change',run);
  run();
})();
"""


def month_label(iso: str) -> str:
    return dt.datetime.fromisoformat(iso).strftime("%b %Y")


def main() -> None:
    examples = json.loads((HERE / "examples" / "examples.json").read_text(encoding="utf-8"))
    audio_out = OUT / "audio"
    if audio_out.exists():
        shutil.rmtree(audio_out)
    audio_out.mkdir(parents=True)

    data, options, months, hardware = {}, [], set(), set()
    for i, ex in enumerate(examples):
        tp = HERE / "replay" / f"{ex['id']}.trace.json"
        rp = HERE / "replay" / f"{ex['id']}.json"
        if not (tp.exists() and rp.exists()):
            continue
        trace = json.loads(tp.read_text(encoding="utf-8"))
        row = json.loads(rp.read_text(encoding="utf-8"))
        months.add(month_label(trace["recorded_utc"]))
        hardware.add(trace.get("hardware", "unknown"))
        entry = {}
        for mode in ("phone", "clean"):
            run = trace["runs"][mode]
            src = render.replay_audio_path(row, mode, HERE)
            shutil.copy(src, audio_out / src.name)
            entry[mode] = {
                "phone": mode == "phone",
                "audio": f"audio/{src.name}",
                "channel": render.channel_text(run["settings"]),
                "stages": run["stages_ms"],
                "base_emissions": run["base_emissions"],
                "finetuned_emissions": run["finetuned_emissions"],
                "final": render.replay_card(row, mode, HERE, title=f"Sample {i + 1}",
                                            embed_audio=False),
            }
        data[str(i)] = entry
        label = (f"{i + 1}. {ex['noise'].replace('_', ' ')}, {ex['snr_db']:g} dB · "
                 f"{ex['duration_s']:.0f} s")
        options.append(f'<option value="{i}">{html.escape(label)}</option>')
    if not data:
        raise SystemExit("no replay/*.trace.json: run record_replay.py against the live Space")

    hw = ", ".join(sorted(hardware))
    badge = f"Replaying a recorded run · CPU ({html.escape(hw)}) · {' / '.join(sorted(months))}"
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>reach-asr: Whisper for noisy phone audio (replay)</title>
<style>
{render.CSS}
{render.CSS_OS_DARK}
{PAGE_CSS}
</style></head>
<body><div class="ra">
<div class="badge"><span><i></i>{badge}</span></div>
{render.header_html(static=True)}
<div class="ctl"><div class="side">
<div class="box"><label><input type="checkbox" id="phone" checked> Simulate phone line</label>
<div class="hint">Off: the clean original. On: passband, G.711, noise, packet loss.</div></div>
<div class="box"><div style="font-weight:600;margin-bottom:.35rem">Recorded samples</div>
<select id="sample">{''.join(options)}</select>
<div class="hint">{len(data)} random LibriSpeech eval clips with varied noise and SNR. Some are
losses for the fine-tune.</div></div>
<button class="run" id="run" type="button">Run (replay)</button>
<div class="drop" aria-disabled="true"><div class="t">Upload / microphone: off</div>
<div class="hint">Live inference is off on this page, so it only replays recorded runs. To try your
own audio, run it from <a href="{render.GITHUB}">GitHub</a>.</div></div>
</div><div>
<ul class="steps" id="steps"></ul>
<div class="meta" id="meta"></div>
<audio id="heard" controls preload="none" style="width:100%;margin:.25rem 0 .75rem"></audio>
<div id="stage"></div>
</div></div>
<footer>Every transcript, timing and decode step here was recorded from the live model on the
Hugging Face Space (record_replay.py), and nothing is hand-written or simulated. Audio: LibriSpeech
(CC BY 4.0) and ESC-50 (K. J. Piczak, CC BY-NC 3.0, freesound.org).</footer>
</div>
<script>window.REPLAY={payload};</script>
<script>{PLAYER_JS}</script>
</body></html>
"""
    (OUT / "index.html").write_text(page, encoding="utf-8")
    (OUT / "README.md").write_text(SPACE_README, encoding="utf-8")
    size = sum(p.stat().st_size for p in audio_out.iterdir()) / 1e6
    print(f"wrote {OUT / 'index.html'} ({len(page) / 1e6:.2f} MB) + {size:.1f} MB audio, "
          f"{len(data)} samples; badge: {badge}")


if __name__ == "__main__":
    main()
