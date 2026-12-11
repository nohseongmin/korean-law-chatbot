"""법령별 표본으로 실제 LoRA 지도 미세조정을 수행하고 분리된 조문으로 손실을 측정한다."""
from collections import defaultdict
import json
import logging
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import set_seed

from collect import DATA, ROOT
from corpus import PASSAGES, read_jsonl, write_jsonl
from engine import ADAPTER, MODEL, load_base, messages, sentences

BATCH_SIZE = 2
RANK = 8
QUESTIONS = ("{law}의 {heading}에 관한 규정은 무엇인가요?", "{heading}에 대해 {law}에서는 어떻게 정하고 있나요?",
             "{law} {article}에서 {heading}에 관해 규정한 내용을 알려줘.")


def datasets():
    rng = random.Random(MODEL["seed"])
    by_law = defaultdict(list)
    for row in read_jsonl(PASSAGES):
        answer = sentences(row["text"])[0]
        if 8 <= len(answer) <= 205 and answer.endswith("다.") and len(row["heading"]) <= 55:
            by_law[row["law"]].append((row, answer))
    train, valid = [], []
    for law, group in by_law.items():
        rng.shuffle(group)
        if len({row["article"] for row, _ in group}) < 2:
            raise ValueError(f"{law} 표본 부족")
        held_out = group[0][0]["article"]
        pages = set()
        for i, (row, answer) in enumerate(group):
            if i and (row["article"] == held_out or row["page"] in pages):
                continue
            question = rng.choice(QUESTIONS).format(**row)
            item = dict(question=question, source=row, answer=answer)
            (valid if i == 0 else train).append(item)
            if i:
                pages.add(row["page"])
    rng.shuffle(train)
    for name, rows in (("train", train), ("validation", valid)):
        write_jsonl(DATA / f"{name}.jsonl", rows)
    return train, valid


def encode(item, tokenizer):
    prompt = tokenizer.apply_chat_template(messages(item["question"], item["source"]), tokenize=True, add_generation_prompt=True)
    target = tokenizer.encode(item["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
    budget = MODEL["max_tokens"] - len(target)
    if len(prompt) > budget:
        prompt = prompt[:budget - 5] + prompt[-5:]
    return prompt + target, [-100] * len(prompt) + target


def batch(rows, device, pad):
    width = max(len(ids) for ids, _ in rows)
    ids = [x + [pad] * (width - len(x)) for x, _ in rows]
    labels = [y + [-100] * (width - len(y)) for _, y in rows]
    mask = [[1] * len(x) + [0] * (width - len(x)) for x, _ in rows]
    return {key: torch.tensor(value, device=device) for key, value in
            (("input_ids", ids), ("labels", labels), ("attention_mask", mask))}


def train_model():
    set_seed(MODEL["seed"])
    train, valid = datasets()
    tokenizer, base = load_base()
    model = get_peft_model(base, LoraConfig(r=RANK, lora_alpha=2 * RANK, target_modules=["q_proj", "v_proj"],
                                            revision=MODEL["revision"],
                                            task_type="CAUSAL_LM", lora_dropout=0.05))
    model.config.use_cache = False
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=MODEL["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=model.device.type == "cuda")
    train, valid = ([encode(x, tokenizer) for x in rows] for rows in (train, valid))
    def validation():
        model.eval()
        with torch.inference_mode():
            return sum(model(**batch([row], model.device, tokenizer.pad_token_id)).loss.item() for row in valid) / len(valid)
    baseline = validation()
    model.train()
    start = time.monotonic()
    losses = []
    for offset in range(0, len(train), BATCH_SIZE):
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch(train[offset:offset + BATCH_SIZE], model.device, tokenizer.pad_token_id)).loss
        if not torch.isfinite(loss):
            raise ValueError("학습 손실이 유한하지 않습니다.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
        if len(losses) % 25 == 0:
            logging.info("%d/%d 표본, 손실 %.3f", min(offset + BATCH_SIZE, len(train)), len(train), losses[-1])
    after = validation()
    model.save_pretrained(ADAPTER, safe_serialization=True)
    result = dict(base=MODEL["name"], revision=MODEL["revision"], seed=MODEL["seed"], train=len(train),
                  validation=len(valid), steps=len(losses), trainable=model.get_nb_trainable_parameters()[0],
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", rank=RANK,
                  validation_loss_before=baseline, validation_loss_after=after, seconds=round(time.monotonic()-start, 1))
    (ROOT / "model" / "training.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    logging.info("%s", result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    train_model()
