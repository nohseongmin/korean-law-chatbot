"""대표 질문의 근거, 인용 일치, 입력 검증과 학습·검증 분리를 점검한다."""
import json
import logging

from chat import LawChat
from collect import DATA, MANIFEST, ROOT
from corpus import read_jsonl
from retrieval import MAX_QUESTION

CASES = [
    ("민법에서 성년은 몇 살인가요?", "민법", "제4조", 0),
    ("근로기준법 제54조 제1항에서 휴게시간은 어떻게 정하나요?", "근로기준법", "제54조", 1),
    ("주택임대차보호법 제4조 제1항에서 2년 미만인 계약의 기간은?", "주택임대차보호법", "제4조", 1),
    ("소비자기본법 제4조의 소비자의 기본적 권리는?", "소비자기본법", "제4조", None),
    ("민법에서 신의성실은 어떻게 규정하나요?", "민법", "제2조", None),
    ("근로기준법 제99999조는?", None, None, None),
    ("달에서 파스타를 맛있게 요리하는 레시피", None, None, None),
    ("오늘 서울 날씨는?", None, None, None),
]


def verify():
    train, valid = [read_jsonl(DATA / name) for name in ("train.jsonl", "validation.jsonl")]
    def keys(rows):
        return {(r["source"]["law"], r["source"]["article"]) for r in rows}
    assert keys(train).isdisjoint(keys(valid))
    sources = json.loads(MANIFEST.read_text("utf-8"))
    assert len({s["sha256"] for s in sources}) == len(sources)
    bot = LawChat()
    assert not bot.index.search("형법 제1조는?")["rows"]
    assert not bot.index.search("제1조는?")["rows"]
    results = []
    for question, law, article, part in CASES:
        result = bot.chain.invoke(question)
        if law:
            assert result["sources"], question
            row = result["sources"][0]
            assert (row["law"], row["article"]) == (law, article), (question, row)
            assert part is None or row["part"] == part, (question, row)
            assert result["answer"] in row["text"], result
        else:
            assert not result["sources"], (question, result["sources"][0])
        results.append(dict(question=question, mode=result["mode"], answer=result["answer"],
                            citation=[law, article, part] if law else None))
    for invalid in ("", " " * 3, "가" * (MAX_QUESTION + 1), 123):
        try:
            bot.index.search(invalid)
        except ValueError:
            continue
        raise AssertionError("잘못된 질문을 수락함")
    (ROOT / "model" / "verification.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf-8")
    logging.info("%d개 대표 질문 및 예외 입력 확인", len(results))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    verify()
