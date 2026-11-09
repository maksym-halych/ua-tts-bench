#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "ua-tts-eval",
#     "voxcpm==2.0.3",
# ]
#
# [tool.uv.sources]
# ua-tts-eval = { path = "../../ua-tts-eval", editable = true }
# ///
"""Generate and evaluate VoxCPM2. Run from the repo root: uv run scripts/evaluate_voxcpm.py"""

import torch
from huggingface_hub import snapshot_download
from ua_tts_eval import TtsModel, evaluate, export_mp3, generate
from voxcpm import VoxCPM

ASR_BASE_URL = "http://127.0.0.1:5092/v1"
ASR_MODEL = "parakeet-tdt-0.6b-v3"


class VoxCpmTtsModel(TtsModel):
    name = "voxcpm2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    params = {
        "package": "voxcpm==2.0.3",
        "checkpoint": "openbmb/VoxCPM2",
        "revision": "7936080b41163874f38610f46f438e2c0757f9fd",
        "voice": "auto",
        "cfg_value": 2.0,
        "inference_timesteps": 10,
        # The built-in normalizer only knows Chinese and English.
        "normalize": False,
        # Regenerates, up to 3 times, audio that is too long for its text.
        "retry_badcase": True,
        "seed": 1234,
    }

    def __init__(self):
        checkpoint = snapshot_download(self.params["checkpoint"], revision=self.params["revision"])
        # torch.compile is only supported on CUDA.
        self.model = VoxCPM.from_pretrained(
            checkpoint, load_denoiser=False, optimize=self.device == "cuda", device=self.device
        )

    def synthesize(self, text):
        # Sampling is random, so each item gets the same seed to make the run repeatable.
        torch.manual_seed(self.params["seed"])
        audio = self.model.generate(
            text=text,
            cfg_value=self.params["cfg_value"],
            inference_timesteps=self.params["inference_timesteps"],
            normalize=self.params["normalize"],
            retry_badcase=self.params["retry_badcase"],
        )
        return audio, self.model.tts_model.sample_rate


if __name__ == "__main__":
    folder = generate(VoxCpmTtsModel())
    evaluate(folder, asr_base_url=ASR_BASE_URL, asr_model=ASR_MODEL)
    export_mp3(folder)
