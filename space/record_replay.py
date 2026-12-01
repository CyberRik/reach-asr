"""Record the live Space's outputs on the bundled examples, for the static page.

    python space/record_replay.py      # the Space must be running (deploy.py --mode live)

For every example in examples/examples.json this calls the deployed /transcribe
endpoint twice: once through the simulated phone line with the example's
settings, and once on the clean original. Each response is saved verbatim in
replay/<id>.json, plus the degraded audio the models heard (replay/<id>.phone.wav).
Nothing is hand-written: build_static.py only lays these files out.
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

    for ex in examples:
        audio = handle_file(str(HERE / "examples" / ex["file"]))
        row = {"id": ex["id"], "reference": ex["reference"], "recorded": recorded,
               "source": f"https://huggingface.co/spaces/{REPO}", "runs": {}}
        for name, phone in (("phone", True), ("clean", False)):
            _card, heard, raw = client.predict(
                audio, phone, ex["noise"], ex["snr_db"], PACKET_LOSS, ex["reference"],
                api_name="/transcribe",
            )
            base, finetuned = raw["base"], raw["finetuned"]
            run = {"settings": {"phone_line": phone, "noise": ex["noise"], "snr_db": ex["snr_db"],
                                "packet_loss": PACKET_LOSS},
                   "base": base, "finetuned": finetuned, "info": raw["info"], "raw": raw}
            if phone:
                shutil.copy(heard, OUT / f"{ex['id']}.phone.wav")
                run["heard"] = f"{ex['id']}.phone.wav"
            row["runs"][name] = run
            print(ex["id"], name, "| base:", base[:60], "| ft:", finetuned[:60])
        (OUT / f"{ex['id']}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
