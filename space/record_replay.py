"""Record the live Space's outputs on the bundled examples, for the static page.

    python space/record_replay.py      # the Space must be running (deploy.py --mode live)

For every example in examples/examples.json this calls the deployed /transcribe
endpoint twice: once through the simulated phone line with the example's
settings, and once on the clean original. Each response is saved in
replay/<id>.json (outputs), replay/<id>.trace.json (the run's real stage timings
and per-token emission times on the Space's CPU) and replay/<id>.phone.wav (the
degraded audio the models heard). Nothing is hand-written: build_static.py
only lays these files out and the static page plays the traces back.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

from gradio_client import Client, handle_file

REPO = "Rik0411/reach-asr"
PACKET_LOSS = 0.05
HERE = Path(__file__).resolve().parent
OUT = HERE / "replay"


def main() -> None:
    examples = json.loads((HERE / "examples" / "examples.json").read_text(encoding="utf-8"))
    client = Client(REPO, verbose=False)
    OUT.mkdir(exist_ok=True)
    recorded = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
    try:
        from huggingface_hub import HfApi

        hardware = HfApi().get_space_runtime(REPO).hardware or "unknown"
    except Exception:  # noqa: BLE001 - provenance only
        hardware = "unknown"

    for ex in examples:
        audio = handle_file(str(HERE / "examples" / ex["file"]))
        row = {"id": ex["id"], "reference": ex["reference"], "recorded": recorded,
               "source": f"https://huggingface.co/spaces/{REPO}", "runs": {}}
        trace = {"id": ex["id"], "reference": ex["reference"],
                 "recorded_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                 "space": REPO, "hardware": hardware, "runs": {}}
        for name, phone in (("phone", True), ("clean", False)):
            _card, heard, raw = client.predict(
                audio, phone, ex["noise"], ex["snr_db"], PACKET_LOSS, ex["reference"],
                api_name="/transcribe",
            )
            base, finetuned = raw["base"], raw["finetuned"]
            settings = {"phone_line": phone, "noise": ex["noise"], "snr_db": ex["snr_db"],
                        "packet_loss": PACKET_LOSS}
            tr = raw.pop("trace")
            run = {"settings": settings, "base": base, "finetuned": finetuned,
                   "info": raw["info"], "raw": raw}
            trace["runs"][name] = {"settings": settings, **tr, "base": base,
                                   "finetuned": finetuned, "wer_base": raw["wer_base"],
                                   "wer_finetuned": raw["wer_finetuned"],
                                   "duration_s": raw["duration_s"]}
            if phone:
                shutil.copy(heard, OUT / f"{ex['id']}.phone.wav")
                run["heard"] = f"{ex['id']}.phone.wav"
            row["runs"][name] = run
            print(ex["id"], name, "| base:", base[:60], "| ft:", finetuned[:60])
        (OUT / f"{ex['id']}.trace.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        (OUT / f"{ex['id']}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
