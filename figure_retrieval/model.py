"""The ColQwen2.5 model: loading it, turning questions into vectors, and keeping the best images.

ColQwen gives a question one vector per word piece and an image one vector per small patch.
An image's score for a question is MaxSim: each question vector finds its closest image
vector, and those best matches are added up.
"""

import datetime
import json
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

DEFAULT_MODEL = "vidore/colqwen2.5-v0.2"
DEFAULT_QUERY_PREFIX = "Query: "
# Saved next to a trained adapter: settings that search must reuse (the query prefix).
ADAPTER_SETTINGS = "retrieval_config.json"


def load_colqwen(source, device_map, four_bit=False):
    """
    Load ColQwen2.5 and its processor in bf16, or in 4-bit with four_bit=True.

    source is the base model name or a trained adapter folder. The base model
    vidore/colqwen2.5-v0.2 is itself a LoRA adapter on colqwen2.5-base; loading
    attaches it, and fine-tuning keeps training that same adapter.
    """
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

    options = {"torch_dtype": torch.bfloat16, "device_map": device_map}
    if four_bit:
        from transformers import BitsAndBytesConfig

        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["custom_text_proj"],
        )
    model = ColQwen2_5.from_pretrained(source, **options)
    processor = ColQwen2_5_Processor.from_pretrained(source)
    return model, processor


def set_query_prefix(processor, prefix):
    """
    Put the same prefix before every question in training and search.

    Newer colpali_engine versions changed the default prefix from "Query: " to "",
    so it is always set here. Questions become prefix + question + 10 padding tokens.
    """
    processor.query_prefix = prefix
    print(f"[QUERY PREFIX] using {prefix!r}")
    return processor


def save_adapter_settings(adapter_dir, **settings):
    os.makedirs(adapter_dir, exist_ok=True)
    with open(os.path.join(adapter_dir, ADAPTER_SETTINGS), "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)


def load_adapter_settings(adapter_dir):
    """The settings saved with an adapter, or {} if there are none."""
    path = os.path.join(adapter_dir or "", ADAPTER_SETTINGS)
    if not adapter_dir or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def describe_adapters(model, label):
    """Print which LoRA adapters are attached, so a run without one is noticed."""
    print(f"[ADAPTERS] {label}: model type = {type(model).__name__}")
    config = getattr(model, "peft_config", None)
    if not config:
        print(
            "  No adapter attached: this is the untrained colqwen2.5-base model, not a retriever."
        )
        return
    for name, c in config.items():
        print(
            f"  adapter '{name}': r={getattr(c, 'r', None)}, "
            f"base_model={getattr(c, 'base_model_name_or_path', None)}, "
            f"targets={getattr(c, 'target_modules', None)}"
        )
    try:
        active = getattr(model, "active_adapters", None)
        active = active() if callable(active) else active
    except Exception as e:  # noqa: BLE001
        active = f"(could not check: {e})"
    print(f"  active adapters: {active}")


def to_device(inputs, device):
    """Move processor output to the GPU; images go in bf16 like the model."""
    out = {k: v.to(device) for k, v in inputs.items()}
    if "pixel_values" in out:
        out["pixel_values"] = out["pixel_values"].to(torch.bfloat16)
    return out


@torch.no_grad()
def encode_queries(model, processor, texts, device, batch_size=16):
    """Questions -> (questions, tokens, dim) tensor on the CPU, zero-padded to one length."""
    parts = []
    for i in range(0, len(texts), batch_size):
        inputs = processor.process_queries(list(texts[i : i + batch_size])).to(device)
        parts.append(model(**inputs).float().cpu())
    longest = max(p.shape[1] for p in parts)
    return torch.cat([F.pad(p, (0, 0, 0, longest - p.shape[1])) for p in parts], dim=0)


class RunningTopK:
    """
    The k best (score, image number) for every question, updated batch by batch.

    update() takes a (questions, images) score block and the image numbers it covers.
    Everything is tensor work, so scanning a large corpus stays fast.
    """

    def __init__(self, n_queries, k, state=None):
        self.k = k
        if state is None:
            self.scores = torch.empty(n_queries, 0, dtype=torch.float32)
            self.ids = torch.empty(n_queries, 0, dtype=torch.long)
        else:
            self.scores = state["scores"].float().cpu()
            self.ids = state["ids"].long().cpu()

    def update(self, scores, doc_indices):
        scores = scores.detach().float().cpu()
        ids = torch.as_tensor(doc_indices, dtype=torch.long)
        if ids.dim() == 1:  # the same images for every question
            ids = ids.unsqueeze(0).expand(scores.shape[0], -1)
        all_scores = torch.cat([self.scores, scores], dim=1)
        all_ids = torch.cat([self.ids, ids], dim=1)
        top, pos = all_scores.topk(min(self.k, all_scores.shape[1]), dim=1)
        self.scores, self.ids = top, all_ids.gather(1, pos)

    def state(self):
        return {"scores": self.scores, "ids": self.ids}


# ---------------------------------------------------------------------------
# Several GPUs (torchrun)
# ---------------------------------------------------------------------------


def setup_distributed(timeout_hours=12):
    """
    Start multi-GPU mode when launched with torchrun. Returns (rank, world, local_rank);
    (0, 1, 0) for a plain python run. The long timeout lets fast GPUs wait for slow ones.
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return 0, 1, 0
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=timeout_hours))
    return rank, world, local_rank


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
