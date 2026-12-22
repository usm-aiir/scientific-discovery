"""Ask a vision-language model whether one retrieved item helps answer a question.

The model sees the question and one table, figure or paragraph and must answer "yes" or
"no". We don't let it write anything: we read how likely its next word is "yes" (p_yes).
Keeping that score means the cutoff can be changed later without running the model again.

select_evidence.py uses this in the live system. The generator reuses render_item() so its
model sees each item the same way.
"""

import math
from pathlib import Path

PROMPT = (
    "You check search results for a scientific question answering system. You are given a "
    "question and ONE retrieved item from a scientific paper: a table, a figure, or a paragraph. "
    "Decide whether the item is relevant: it contains information needed to answer the question, "
    "either the answer itself or a necessary part of it (for example one side of a requested "
    "comparison). An item on the same broad topic that does not help answer this specific "
    "question is not relevant. Answer with one word: yes or no."
)
MAX_ITEM_CHARS = 8000  # about 1% of tables are longer and get cut
MAX_IMAGE_SIDE = 1024
YES, NO = ("yes", "Yes", "YES"), ("no", "No", "NO")


def render_item(item, table_columns=False):
    """The item as text for the model, and whether it was cut.

    With table_columns, a table that has "columns" is shown with the full header of each column
    instead of its raw header rows, and "|" inside cells becomes "/" so cells cannot run together.
    The relevance judge was tuned without it.
    """
    content, source = item["content"], item.get("source") or {}
    lines = []
    if source.get("paper_title"):
        lines.append(f"Paper: {source['paper_title']}")
    if item["modality"] == "table":
        lines.append(f"Table caption: {content.get('caption') or '(none)'}")
        rows = content.get("rows") or []
        if not table_columns:
            lines.append("Table rows (cells separated by |):")
            lines += [" | ".join(str(cell) for cell in row) for row in rows]
        else:

            def cells(row):
                return " | ".join(str(cell).replace("|", "/") for cell in row)

            if content.get("columns"):
                lines.append(f"Columns: {cells(content['columns'])}")
                rows = rows[content.get("header_rows", 0) :]
            lines.append("Table rows (cells separated by |):")
            lines += [cells(row) for row in rows]
    elif item["modality"] == "figure":
        lines.append(f"Figure caption: {content.get('caption') or '(none)'}")
        for label, caption in (content.get("panel_captions") or {}).items():
            lines.append(f"Panel {label}: {caption}")
        references = content.get("references") or []
        if references:
            lines.append("Sentences in the paper that mention this figure:")
            lines += [f"- {text}" for text in references]
    elif item["modality"] == "text":
        lines.append("Paragraph:")
        lines.append(content.get("text") or "")
    else:
        raise ValueError(f"Unknown modality: {item['modality']}")
    text = "\n".join(lines)
    return (
        (text[:MAX_ITEM_CHARS] + "\n[... cut]", True)
        if len(text) > MAX_ITEM_CHARS
        else (text, False)
    )


def load_figure(path):
    """Open a figure as RGB, at most MAX_IMAGE_SIDE pixels on its longest side."""
    from PIL import Image

    # Some figures are bigger than Pillow allows by default (one is 180 megapixels).
    Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, 1_000_000_000)
    with Image.open(Path(path)) as original:
        image = original.convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    # Qwen refuses images more than 200 times wider than tall. Figure 2504.16106_1 is 4909x6,
    # so pad very thin images with white.
    width, height = image.size
    if max(width, height) > 100 * min(width, height):
        padded = Image.new(
            "RGB", (max(width, height // 100), max(height, width // 100)), "white"
        )
        padded.paste(
            image, ((padded.width - width) // 2, (padded.height - height) // 2)
        )
        image.close()
        image = padded
    return image


class RelevanceJudge:
    """Load the model once, then score items with score(question, item)."""

    def __init__(self, model_path, device="cuda:0"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_path, self.device = str(model_path), device
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map={"": device},
            attn_implementation="sdpa",
        ).eval()
        tokenizer = self.processor.tokenizer
        self.yes_ids, self.no_ids = (
            self._single_tokens(tokenizer, words) for words in (YES, NO)
        )
        if not self.yes_ids or not self.no_ids:
            raise ValueError("The tokenizer has no single-token yes/no")

    @staticmethod
    def _single_tokens(tokenizer, words):
        """Token ids of the words (with and without a leading space) that are one token long."""
        ids = set()
        for word in words:
            for variant in (word, " " + word):
                encoded = tokenizer.encode(variant, add_special_tokens=False)
                if len(encoded) == 1:
                    ids.add(encoded[0])
        return sorted(ids)

    def messages(self, question, item):
        """Chat messages for the model, and details saved with the score."""
        text, cut = render_item(item)
        content, info = [], {"cut": cut}
        if item["modality"] == "figure":
            image = load_figure(item["content"]["image_path"])
            info["image_size"] = list(image.size)
            content.append({"type": "image", "image": image})
        content.append(
            {
                "type": "text",
                "text": f"Question: {question}\n\nRetrieved item:\n{text}\n\n"
                "Is this item relevant to the question? Answer yes or no.",
            }
        )
        return [
            {"role": "system", "content": [{"type": "text", "text": PROMPT}]},
            {"role": "user", "content": content},
        ], info

    def score(self, question, item):
        """Probability that the item is relevant (p_yes), with input details."""
        import torch

        messages, info = self.messages(question, item)
        options = (
            {"enable_thinking": False} if "gemma" in self.model_path.lower() else {}
        )
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            **options,
        ).to(self.device)
        if item["modality"] == "figure" and "pixel_values" not in inputs:
            raise ValueError("The processor dropped the figure image")
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        yes = torch.logsumexp(log_probs[self.yes_ids], 0).item()
        no = torch.logsumexp(log_probs[self.no_ids], 0).item()
        info.update(
            p_yes=1 / (1 + math.exp(no - yes)),
            yes_no_mass=math.exp(yes) + math.exp(no),
            input_tokens=int(inputs["input_ids"].shape[1]),
        )
        for image in (
            part["image"] for part in messages[1]["content"] if part["type"] == "image"
        ):
            image.close()
        return info
