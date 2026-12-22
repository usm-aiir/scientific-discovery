"""Load the Gemma chat model and get its replies to a list of prompts.

Prompts are sent in batches to save time; the replies are the same as sending them one
by one. What we ask Gemma and how we read its replies is in reformulate.py.

Download Gemma once before the first run (about 16 GB, no GPU needed):

    python -m router.rewrite.gemma --download
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "model" / "gemma-4-E4B-it"


class ChatModel:
    """A local chat model on one GPU."""

    def __init__(
        self, model_path, device="cuda:0", *, max_input_tokens=2048, max_new_tokens=384
    ):
        self.model_path = Path(model_path).expanduser().resolve()
        self.device = device
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.model = self.processor = None
        self.provenance = {
            "model_path": str(self.model_path),
            "dtype": "bfloat16",
            "do_sample": False,
            "max_input_tokens": max_input_tokens,
            "max_new_tokens": max_new_tokens,
        }
        prepared = self.model_path / "prepared.json"
        if (
            prepared.is_file()
        ):  # written by rewrite.py --download: pinned id, revision and weight hash
            self.provenance.update(json.loads(prepared.read_text()))

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("The reformulation model needs a CUDA GPU")
        weights = sum(f.stat().st_size for f in self.model_path.glob("*.safetensors"))
        if weights == 0:
            raise FileNotFoundError(f"No weights in {self.model_path}")
        free, _ = torch.cuda.mem_get_info(self.device)
        # Refuse rather than squeeze in: other jobs may share this GPU.
        if free < weights + 4 * 1024**3:
            raise RuntimeError(
                f"{self.device} has {free / 1024**3:.1f} GB free; the model needs "
                f"{weights / 1024**3:.1f} GB plus 4 GB headroom"
            )
        self.processor = AutoProcessor.from_pretrained(
            self.model_path, local_files_only=True
        )
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": self.device},
            attn_implementation="sdpa",
        ).eval()

    def generate(self, conversations):
        """[[{"role", "content"}, ...], ...] -> one dict per conversation with the raw reply."""
        import torch

        self.load()
        inputs = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(self.device)
        lengths = inputs["attention_mask"].sum(dim=1).tolist()
        if max(lengths) > self.max_input_tokens:
            raise ValueError(
                f"A prompt has {max(lengths)} tokens, over the {self.max_input_tokens} budget"
            )
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        width = inputs["input_ids"].shape[1]
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        pad = self.processor.tokenizer.pad_token_id
        replies = []
        for row, length in zip(output[:, width:].tolist(), lengths):
            while row and row[-1] == pad and pad not in eos:
                row.pop()
            finished = any(t in eos for t in row)
            if finished:  # drop the stop token and any padding after it
                row = row[: next(i for i, t in enumerate(row) if t in eos)]
            replies.append(
                {
                    "raw": self.processor.decode(row, skip_special_tokens=True).strip(),
                    "input_tokens": int(length),
                    "output_tokens": len(row),
                    "finished": finished,
                }
            )
        return replies
