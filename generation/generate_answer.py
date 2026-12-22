"""Write an answer to each question from the evidence the Orchestrator kept, citing it as [E1], [E2], ...

The input is select_evidence output: one result in a .json file (from --query) or one per
line in a .jsonl file (from --input). The model sees the question and every kept
item (figures as images, with their caption and the sentences that mention them) and is
told to answer from those items only. Any citation that points to no kept item is listed
under bad_citations.

    python -m generation.generate_answer --input selected.json --output answer.jsonl
    python -m generation.generate_answer --input selected.jsonl --output answers.jsonl

The model (Qwen3-VL-8B by default) downloads from Hugging Face on first use.
"""

import argparse
import json
import re
import time
from pathlib import Path

from Orchestrator.relevance import load_figure, render_item
from shared.downloads import hf_model

PROMPT = (
    "You answer questions about scientific papers using only the evidence you are given. "
    "Each evidence item has an id such as E1 and is a table, a figure or a paragraph.\n"
    "- Start with a direct answer to the question, then give the supporting details.\n"
    "- After each statement, put the id of the item that supports it in brackets, for example [E2].\n"
    "- Copy numbers exactly as the evidence gives them, with their units and conditions.\n"
    '- When you sum up several values, for example the rows of a table, check each one. Say "all" '
    'or "every" only if every value matches; otherwise give the values that differ.\n'
    "- Put the ids only inside the text. Do not end the answer with a list of ids or references.\n"
    "- Do not add facts that are not in the evidence.\n"
    "- If the evidence answers only part of the question, answer that part and say plainly "
    "which part the evidence does not cover.\n"
    "- If no item helps, say that the evidence does not answer the question."
)
MODEL, REVISION = (
    "Qwen/Qwen3-VL-8B-Instruct",
    "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
)
MAX_NEW_TOKENS = 800
CITATION = re.compile(r"\bE(\d+)\b")
# Lines at the very end that hold only citations, such as "[E1] [E3]" or "[E1, E2]".
CITATION_LIST_AT_END = re.compile(r"(\s*\[E\d+(?:,\s*E\d+)*\][\s,;]*)+$")


def remove_citation_list(text):
    """Drop a list of ids the model sometimes adds after the answer; ids inside sentences stay."""
    lines = text.rstrip().split("\n")
    while len(lines) > 1 and (
        not lines[-1].strip() or CITATION_LIST_AT_END.fullmatch(lines[-1])
    ):
        lines.pop()
    return "\n".join(lines).rstrip()


def build_messages(selected):
    """Chat messages: the question, then each kept item with its id."""
    content = [{"type": "text", "text": f"Question: {selected['query']}\n\nEvidence:"}]
    for item in selected["evidence"]:
        if item["modality"] == "figure":
            content.append(
                {"type": "text", "text": f"\n[{item['citation_id']}] Figure:"}
            )
            content.append(
                {"type": "image", "image": load_figure(item["content"]["image_path"])}
            )
        text, _ = render_item(item, table_columns=True)
        content.append({"type": "text", "text": f"\n[{item['citation_id']}] {text}\n"})
    if not selected["evidence"]:
        content.append({"type": "text", "text": "\n(no evidence was found)\n"})
    content.append(
        {"type": "text", "text": "\nAnswer the question from this evidence."}
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": PROMPT}]},
        {"role": "user", "content": content},
    ]


def check_citations(text, selected):
    """The ids the answer cites, in order, and those that match no kept item."""
    known = {item["citation_id"] for item in selected["evidence"]}
    cited = sorted({f"E{n}" for n in CITATION.findall(text)}, key=lambda c: int(c[1:]))
    return cited, [c for c in cited if c not in known]


def answer_tokens(processor, tokens):
    """The tokens after Gemma's last thought block, if it wrote one even with thinking off."""
    end = processor.tokenizer.convert_tokens_to_ids("<channel|>")
    ids = tokens.tolist()
    if (
        not isinstance(end, int)
        or end == processor.tokenizer.unk_token_id
        or end not in ids
    ):
        return tokens
    return tokens[len(ids) - ids[::-1].index(end) :]


class AnswerWriter:
    """Load the model once, then write answers with answer(selected)."""

    def __init__(self, model_path, device="cuda:0", max_new_tokens=MAX_NEW_TOKENS):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_path, self.device, self.max_new_tokens = (
            str(model_path),
            device,
            max_new_tokens,
        )
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto" if device == "auto" else {"": device},
        ).eval()
        self.input_device = self.model.get_input_embeddings().weight.device

    def answer(self, selected):
        """The answer text, the ids it cites, and any ids that match no kept item."""
        import torch

        messages = build_messages(selected)
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(self.input_device)
        start = time.time()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        text = self.processor.decode(
            answer_tokens(self.processor, new_tokens), skip_special_tokens=True
        )
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        text = remove_citation_list(text)
        for part in messages[1]["content"]:
            if part["type"] == "image":
                part["image"].close()
        cited, bad = check_citations(text, selected)
        return {
            "answer": text,
            "cited": cited,
            "bad_citations": bad,
            "input_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": int(new_tokens.shape[0]),
            "hit_token_limit": int(new_tokens.shape[0]) >= self.max_new_tokens,
            "seconds": round(time.time() - start, 1),
        }


def read_selected(path):
    """Read select_evidence output: a .json file holds one result, any other file one per line."""
    if path.suffix == ".json":
        return [json.loads(path.read_text(encoding="utf-8"))]
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="select_evidence output (.json or .jsonl)",
    )
    parser.add_argument(
        "--model", default=MODEL, help="Hugging Face id or model folder"
    )
    parser.add_argument(
        "--revision",
        default=REVISION,
        help="Hugging Face version to use (ignored for a folder)",
    )
    parser.add_argument("--output", type=Path, required=True, help="New .jsonl file")
    parser.add_argument(
        "--device", default="cuda:0", help="cuda:N, or auto to spread over all GPUs"
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output exists; choose a fresh path")

    questions = read_selected(args.input)
    writer = AnswerWriter(hf_model(args.model, args.revision), args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for selected in questions:
            result = {
                "query_id": selected["query_id"],
                "query": selected["query"],
                "model": writer.model_path,
                "evidence_ids": [item["citation_id"] for item in selected["evidence"]],
                **writer.answer(selected),
            }
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"{result['query_id']}: {result['output_tokens']} tokens, cited {len(result['cited'])}, "
                f"bad {len(result['bad_citations'])}, {result['seconds']} s",
                flush=True,
            )
    print(f"Done -> {args.output}")


if __name__ == "__main__":
    main()
