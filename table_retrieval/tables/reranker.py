"""The table reranker: reorders the top 10 tables by reading the question and each table together.

Reading both together is slower but more precise than the first search, which is why it only
sees the top 10. It is BGE-reranker fine-tuned on our table questions (model/reranker).
"""

from pathlib import Path

from table_retrieval.data import resolve_device
from .index import table_text


# The reranker live search uses: BGE fine-tuned on the revised SciDis table questions
# (experiments/train_reranker.py, best epoch on Val; Val nDCG@5 0.897 vs 0.843 before).
DEFAULT_MODEL = str(Path(__file__).resolve().parents[1] / "model" / "reranker")
# The pretrained model that training starts from (and compares against).
BASE_MODEL = "BAAI/bge-reranker-v2-m3"
BASE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
CANDIDATE_COUNT = 10
MAX_LENGTH = 2048


class TableReranker:
    def __init__(self, device="auto", *, model=DEFAULT_MODEL, batch_size=2):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Reranker batch_size must be a positive integer.")
        self.device = resolve_device(device)
        self.batch_size = batch_size
        revision = BASE_REVISION if model == BASE_MODEL else None
        if revision is None and not Path(model).is_dir():
            raise FileNotFoundError(f"Table reranker not found: {model}")
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                model,
                revision=revision,
                torch_dtype=torch.float32,
                attn_implementation="eager",
            )
            .to(self.device)
            .eval()
        )
        self.provenance = {
            "model": str(model),
            "revision": revision,
            "candidate_count": CANDIDATE_COUNT,
            "max_length": MAX_LENGTH,
            "batch_size": batch_size,
            "dtype": "float32",
            "score": "cross-encoder logit",
        }

    def rank(self, query, hits, corpus):
        """Return (table ID, logit), preserving fusion order when scores tie."""
        import torch

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Enter a nonempty query.")
        hits = list(hits)[:CANDIDATE_COUNT]
        ids = [uid for uid, _ in hits]
        if len(ids) != len(set(ids)) or any(uid not in corpus for uid in ids):
            raise ValueError(
                "Reranking requires unique candidate IDs present in the corpus."
            )
        scores = []
        with torch.inference_mode():
            for start in range(0, len(ids), self.batch_size):
                batch = ids[start : start + self.batch_size]
                inputs = self.tokenizer(
                    [query.strip()] * len(batch),
                    [table_text(corpus[uid]) for uid in batch],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                )
                logits = self.model(
                    **{key: value.to(self.device) for key, value in inputs.items()}
                )
                values = logits.logits.float().reshape(-1)
                if len(values) != len(batch) or not torch.isfinite(values).all():
                    raise ValueError("Expected one finite reranker score per table.")
                scores.extend(values.cpu().tolist())
        return sorted(zip(ids, scores), key=lambda hit: -hit[1])
