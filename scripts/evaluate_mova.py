#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "mova-tts==0.2.3",
#     "ua-tts-eval",
# ]
#
# [tool.uv.sources]
# ua-tts-eval = { path = "../../ua-tts-eval", editable = true }
# ///
"""Generate and evaluate MOVA TTS. Run from the repo root: uv run scripts/evaluate_mova.py"""

from mova_tts import MovaTTS, preset
from ua_tts_eval import TtsModel, evaluate, export_mp3, generate

ASR_BASE_URL = "http://127.0.0.1:5092/v1"
ASR_MODEL = "parakeet-tdt-0.6b-v3"


class MovaTtsModel(TtsModel):
    name = "mova-tts"
    # The package picks CUDA, then Apple GPU (Metal), then CPU.
    device = "auto"
    params = {
        "package": "mova-tts==0.2.3",
        "checkpoint": "Mikhailo/mova-tts",
        "quant": "Q8_0",
        "voice": "tetiana",
        "seed": 1234,
    }

    def __init__(self):
        # The NeuCodec codec is a gated Hugging Face repo, so `hf auth login` must have run.
        self.tts = MovaTTS(
            model=self.params["checkpoint"],
            quant=self.params["quant"],
            device=self.device,
            seed=self.params["seed"],
        )
        self.device = self.tts.device
        self.voice = preset(self.params["voice"])

    def synthesize(self, text):
        # The package seeds each take from the seed above, so the run is repeatable.
        wav = self.tts.synthesize(text, self.voice)
        return wav, 24_000


if __name__ == "__main__":
    folder = generate(MovaTtsModel())
    evaluate(folder, asr_base_url=ASR_BASE_URL, asr_model=ASR_MODEL)
    export_mp3(folder)
