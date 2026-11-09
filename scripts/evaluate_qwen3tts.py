#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "qwen-tts==0.1.1",
#     "ua-tts-eval",
# ]
#
# [tool.uv.sources]
# ua-tts-eval = { path = "../../ua-tts-eval", editable = true }
# ///
"""Generate and evaluate Qwen3-TTS. Run from the repo root: uv run scripts/evaluate_qwen3tts.py"""

import torch
from huggingface_hub import snapshot_download
from qwen_tts import Qwen3TTSModel
from ua_tts_eval import TtsModel, evaluate, export_mp3, generate

ASR_BASE_URL = "http://127.0.0.1:5092/v1"
ASR_MODEL = "parakeet-tdt-0.6b-v3"


class Qwen3TtsModel(TtsModel):
    name = "qwen3-tts"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    params = {
        "package": "qwen-tts==0.1.1",
        "checkpoint": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "revision": "0c0e3051f131929182e2c023b9537f8b1c68adfe",
        # Ukrainian is not a supported language, so the model gets no language token.
        "language": "auto",
        # The dialect speakers (eric, dylan) switch "auto" to a Chinese dialect.
        "voice": "ryan",
        "seed": 1234,
    }

    def __init__(self):
        checkpoint = snapshot_download(self.params["checkpoint"], revision=self.params["revision"])
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = Qwen3TTSModel.from_pretrained(checkpoint, device_map=self.device, dtype=dtype)

    def synthesize(self, text):
        # Sampling is random, so each item gets the same seed to make the run repeatable.
        torch.manual_seed(self.params["seed"])
        audio, sample_rate = self.model.generate_custom_voice(
            text=text, language=self.params["language"], speaker=self.params["voice"]
        )
        return audio[0], sample_rate


if __name__ == "__main__":
    folder = generate(Qwen3TtsModel())
    evaluate(folder, asr_base_url=ASR_BASE_URL, asr_model=ASR_MODEL)
    export_mp3(folder)
