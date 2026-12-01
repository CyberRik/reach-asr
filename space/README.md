---
title: reach-asr
emoji: 📞
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.17.3
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Whisper LoRA for noisy telephone-band audio, base vs tuned
models:
  - openai/whisper-base
  - Rik0411/reach-asr-whisper-base-lora
preload_from_hub:
  - openai/whisper-base added_tokens.json,config.json,generation_config.json,merges.txt,model.safetensors,normalizer.json,preprocessor_config.json,special_tokens_map.json,tokenizer.json,tokenizer_config.json,vocab.json
  - Rik0411/reach-asr-whisper-base-lora
---

# reach-asr demo

Zero-shot `openai/whisper-base` and the
[reach-asr LoRA](https://huggingface.co/Rik0411/reach-asr-whisper-base-lora) side by side on the same
audio, with an optional simulated phone line (`reach_asr.telephony.degrade`: 300-3400 Hz passband,
G.711 mu-law, ESC-50 noise, packet loss).

Source: [github.com/CyberRik/reach-asr](https://github.com/CyberRik/reach-asr), directory `space/`.
`space/deploy.py --mode live|static` publishes it. Static mode is a free replay page of recorded outputs.

Audio credits: example clips are LibriSpeech validation utterances (CC BY 4.0, Panayotov et al.).
Noise clips are from ESC-50 (K. J. Piczak, CC BY-NC 3.0, original recordings from freesound.org),
taken from the evaluation noise bank. `noise/SOURCES.json` lists each file's ESC-50 filename and
freesound id.
