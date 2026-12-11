"""질문과 근거를 학습·추론에서 같은 대화 형식으로 전달한다."""
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from collect import CONFIG, ROOT

MODEL = CONFIG["model"]
ADAPTER = ROOT / "model" / "adapter"
SYSTEM = "한국어 법령 도우미입니다. 질문에 답하는 문장을 제공된 근거에서 그대로 인용하세요."


def source_label(row):
    if row.get("kind") == "guide":
        return f"{row['law']} · {row['heading']}"
    part = f" 제{row['part']}항" if row["part"] else ""
    item = f" 제{row['item']}호" if row.get("item") else ""
    return f"{row['law']} {row['article']}{part}{item}({row['heading']})"


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=다\.)\s+", text) if s.strip()]


def messages(question, row):
    evidence = row["text"][:700]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"질문: {question}\n근거: {source_label(row)}\n{evidence}"}]


def load_base():
    tokenizer = AutoTokenizer.from_pretrained(MODEL["name"], revision=MODEL["revision"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL["name"], revision=MODEL["revision"], dtype=dtype)
    return tokenizer, model.to(device)
