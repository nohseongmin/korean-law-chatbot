import json
from threading import Lock

from langchain_core.runnables import RunnableLambda
from peft import PeftModel
import torch

from collect import MANIFEST
from engine import ADAPTER, load_base, messages, sentences, source_label
from retrieval import LawIndex

NO_MATCH = "수집한 법령에서 질문에 맞는 근거를 찾지 못했습니다. 법령명이나 조문 번호를 함께 입력해 주세요."


class LawChat:
    def __init__(self):
        if not (ADAPTER / "adapter_model.safetensors").is_file():
            raise FileNotFoundError("학습된 어댑터가 필요합니다. train.py를 실행해 주세요.")
        self.index = LawIndex()
        self.sources = {s["title"]: s for s in json.loads(MANIFEST.read_text("utf-8"))}
        self.tokenizer, base = load_base()
        self.model = PeftModel.from_pretrained(base, ADAPTER).eval()
        self.lock = Lock()
        self.chain = RunnableLambda(self.index.search) | RunnableLambda(self.answer)

    @torch.inference_mode()
    def answer(self, found):
        rows = found["rows"]
        if not rows:
            return dict(answer=NO_MATCH, mode="근거 부족", sources=[])
        row = rows[0]
        sources = []
        for r in rows:
            origin = r if r.get("kind") == "guide" else self.sources[r["law"]]
            sources.append(dict(r, url=origin["url"] + f"#page={r['page']}", effective=origin.get("effective")))
        if found.get("ambiguous"):
            labels = " / ".join(source_label(r) for r in rows)
            return dict(answer=f"적용 상황이 다른 두 근거가 검색됐습니다. {labels}. 아래 근거를 확인하고 어느 상황인지 질문에 함께 적어 주세요.",
                        mode="추가 확인", sources=sources)
        if row.get("kind") == "guide":
            return dict(answer=row["text"], mode="공식 안내서 요약", sources=sources)
        if found.get("enumeration"):
            return dict(answer=row["text"], mode="조문 목록 인용", sources=sources)
        prompt = self.tokenizer.apply_chat_template(messages(found["question"], row), add_generation_prompt=True,
                                                     tokenize=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.lock:
            output = self.model.generate(**inputs, max_new_tokens=120, do_sample=False,
                                         temperature=None, top_k=None, top_p=None,
                                         pad_token_id=self.tokenizer.pad_token_id)
        reply = self.tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip().strip('“”"')
        # 짧은 부분 문자열이나 예외 단서를 끊어 낸 생성문은 인용으로 승인하지 않는다.
        original = sentences(row["text"])
        accepted = reply in original
        answer = reply if accepted else original[0]
        if len(original) > 1 and original[1].startswith(("다만", "그러나", "이 경우")) and answer == original[0]:
            answer += " " + original[1]
        return dict(answer=answer, mode="모델 인용 확인" if accepted else "검색 원문 인용", sources=sources)
