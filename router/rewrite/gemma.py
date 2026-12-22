"""Download the pinned version of the Gemma-4-E4B chat model, and load it on one GPU.

The rewrite experiment uses it (llm.py loads the same folder). Download once before the
first run (about 16 GB, no GPU needed):

    python -m router.rewrite.gemma --download
"""

import argparse
import json
import re
from pathlib import Path

from router.routing.data import file_hash, write_json

MODEL_ID = "google/gemma-4-E4B-it"
REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "model" / "gemma-4-E4B-it"
SETTING_KEYS = {"model_path", "device", "max_input_tokens", "max_new_tokens"}


def validate_settings(settings, base):
    """Check {model_path, device, max_input_tokens, max_new_tokens}; model_path resolves from base."""
    if not isinstance(settings, dict) or set(settings) != SETTING_KEYS:
        raise ValueError(f"Gemma settings need exactly {sorted(SETTING_KEYS)}")
    settings = dict(settings)
    if (
        not isinstance(settings["model_path"], str)
        or not settings["model_path"].strip()
    ):
        raise ValueError("model_path must be a local directory")
    settings["model_path"] = str(
        (Path(base) / Path(settings["model_path"]).expanduser()).resolve()
    )
    if not isinstance(settings["device"], str) or not re.fullmatch(
        r"cuda:\d+", settings["device"]
    ):
        raise ValueError("device must be cuda:N")
    for key in ("max_input_tokens", "max_new_tokens"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    return settings


def download(path=DEFAULT_PATH):
    """Fetch the pinned files and record the revision and weight hash in prepared.json."""
    from huggingface_hub import snapshot_download

    path = Path(path)
    snapshot_download(
        MODEL_ID,
        revision=REVISION,
        local_dir=path,
        allow_patterns=["*.json", "*.jinja", "*.safetensors"],
    )
    write_json(
        path / "prepared.json",
        {
            "model": MODEL_ID,
            "revision": REVISION,
            "weights_sha256": file_hash(path / "model.safetensors"),
        },
    )
    print(f"Downloaded {MODEL_ID}@{REVISION[:12]} to {path} (no GPU used)")


class GemmaModel:
    """The pinned Gemma on one GPU; load() checks the files and free memory first."""

    def __init__(self, settings):
        self.settings = dict(settings)
        self.model = self.processor = None
        self.load_error = None
        self.provenance = {
            "model": MODEL_ID,
            "revision": REVISION,
            "settings": self.settings,
            "dtype": "bfloat16",
            "quantized": False,
        }

    def check_environment(self):
        """The GPU supports bf16 and the downloaded files match the pinned revision."""
        import torch

        device = torch.device(self.settings["device"])
        if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
            raise RuntimeError(f"Gemma needs an available CUDA GPU: {device}")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("Gemma needs a GPU that supports bf16")
        path = Path(self.settings["model_path"])
        if not (path / "prepared.json").is_file():
            raise FileNotFoundError(
                "Download Gemma first: python -m router.rewrite.gemma --download"
            )
        prepared = json.loads((path / "prepared.json").read_text())
        if prepared.get("model") != MODEL_ID or prepared.get("revision") != REVISION:
            raise ValueError("The downloaded Gemma does not match the pinned revision")
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError("Gemma weights are missing; run the download again")

    def load(self):
        """Load the model once; a failed load is remembered and raised again."""
        if self.model is not None:
            return
        if self.load_error:
            raise RuntimeError(self.load_error)
        try:
            self.check_environment()
            import torch
            from transformers import AutoProcessor, Gemma4ForConditionalGeneration

            path = Path(self.settings["model_path"])
            free, _ = torch.cuda.mem_get_info(self.settings["device"])
            if free < (path / "model.safetensors").stat().st_size + 2 * 1024**3:
                raise RuntimeError(
                    "Not enough free GPU memory for Gemma plus 2 GB headroom"
                )
            self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
            self.model = Gemma4ForConditionalGeneration.from_pretrained(
                path,
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map={"": self.settings["device"]},
                attn_implementation="sdpa",
            ).eval()
            self.provenance["weights_sha256"] = json.loads(
                (path / "prepared.json").read_text()
            )["weights_sha256"]
        except Exception as error:
            self.load_error = f"{type(error).__name__}: {error}"
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download the pinned Gemma without using a GPU."
    )
    parser.add_argument("--download", action="store_true", required=True)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    download(parser.parse_args(argv).path)


if __name__ == "__main__":
    main()
