"""다국어 E5 임베딩 생성 및 검색 색인 버전 검증."""
import hashlib
import json
import logging
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from chunks import search_chunks
from collect import CONFIG, DATA

SETTINGS = CONFIG["retrieval"]
INDEX = DATA / "semantic.npz"


def document_text(row):
    item = f" 제{row['item']}호" if row.get("item") else ""
    if row.get("kind") == "guide":
        return f"{row['heading']} · {row['topics']}\n{row['text']}"
    return f"{row['law']} {row['article']}{item} {row['heading']} {row['text']}"


def signature(rows):
    digest = hashlib.sha256(SETTINGS["revision"].encode())
    for row in rows:
        digest.update(json.dumps(row, ensure_ascii=False, sort_keys=True).encode())
        digest.update(document_text(row).encode())
    return digest.hexdigest()


class Encoder:
    def __init__(self):
        args = dict(revision=SETTINGS["revision"])
        self.tokenizer = AutoTokenizer.from_pretrained(SETTINGS["name"], **args)
        self.model = AutoModel.from_pretrained(SETTINGS["name"], **args).eval()
        if torch.cuda.is_available():
            self.model = self.model.to("cuda").half()

    @torch.inference_mode()
    def encode(self, texts):
        tokens = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                                max_length=SETTINGS["max_tokens"]).to(self.model.device)
        hidden = self.model(**tokens).last_hidden_state.float()
        mask = tokens.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(pooled).cpu().numpy()


class Reranker:
    def __init__(self):
        name, revision = SETTINGS["reranker"], SETTINGS["reranker_revision"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, revision=revision, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    @torch.inference_mode()
    def scores(self, question, rows):
        pairs = [(question, document_text(row)) for row in rows]
        tokens = self.tokenizer(pairs, padding=True, truncation=True, max_length=SETTINGS["max_tokens"],
                                return_tensors="pt").to(self.model.device)
        return self.model(**tokens).logits.flatten().float().cpu().numpy()


def build():
    rows = search_chunks()
    encoder = Encoder()
    size = SETTINGS["batch_size"]
    vectors = []
    for i in range(0, len(rows), size):
        vectors.append(encoder.encode(["passage: " + document_text(r) for r in rows[i:i+size]]).astype(np.float16))
        if i % (size * 100) == 0:
            logging.info("색인 %d / %d", i, len(rows))
    with NamedTemporaryFile(dir=DATA, suffix=".npz", delete=False) as temp:
        path = Path(temp.name)
    try:
        np.savez_compressed(path, vectors=np.vstack(vectors), signature=signature(rows))
        path.replace(INDEX)
    finally:
        path.unlink(missing_ok=True)
    logging.info("검색 단위 %d개 저장 완료", len(rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build()
