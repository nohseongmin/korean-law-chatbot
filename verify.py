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
    ("근무하는 도중 쉬는 시간은 얼마나 되나요?", "근로기준법", "제54조", 1),
    ("퇴사 의사를 밝힌 직원의 퇴직금은 언제 줘야 해?", "근로자퇴직급여 보장법", "제9조", 1),
    ("저작권법 제2조 제1호", "저작권법", "제2조", 0),
    ("AI로 맛있는 파스타 레시피 만들어줘", None, None, None),
    ("요즘 AI 주식 사도 될까?", None, None, None),
]
GUIDE_CASES = [
    ("ai 컨텐츠가 저작권 있냐", "copyright"),
    ("AI가 그린 그림도 저작권이 있나요?", "copyright"),
    ("사람이 AI 그림을 직접 고쳤다면 저작권을 인정받을 수 있어?", "copyright"),
    ("생성형 인공지능으로 만든 이미지도 내 작품으로 보호받을까?", "copyright"),
    ("ai가 그린 그림의 저작권은 누구에게 있어?", "copyright"),
    ("프롬프트만 입력했는데 저작자가 되나요?", "prompt"),
    ("AI로 저작권 침해하면 손해배상 해야 해?", "infringement"),
    ("AI가 내 그림을 베꼈는데 신고할 수 있어?", "infringement"),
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
            if question == "저작권법 제2조 제1호":
                assert row["item"] == "1" and "인간" in result["answer"]
            if law == "소비자기본법":
                assert "1. " in result["answer"] and "8. " in result["answer"]
        else:
            assert not result["sources"], (question, result["sources"][0])
        results.append(dict(question=question, mode=result["mode"], answer=result["answer"],
                            citation=[row["law"], row["article"], row["part"], row.get("item")] if law else None))
    for question, topic in GUIDE_CASES:
        result = bot.chain.invoke(question)
        assert result["mode"] == "공식 안내서 요약", (question, result)
        guide, law = result["sources"]
        assert guide["kind"] == "guide" and law["law"] == "저작권법"
        assert result["answer"] == guide["text"] and "#page=" in guide["url"]
        if topic == "copyright":
            assert "창작적 표현이 없다면" in result["answer"] and "보호될 수 있습니다" in result["answer"]
            assert law["article"] == "제2조" and law["item"] == "1"
        elif topic == "prompt":
            assert "프롬프트" in result["answer"] and guide["page"] == 19
        else:
            assert "실질적으로 비슷" in result["answer"] and law["article"] == "제16조"
        results.append(dict(question=question, mode=result["mode"], answer=result["answer"],
                            citation=[guide["article"], guide["page"], law["article"], law.get("item")]))
    question = "계약을 1년으로 했는데 전셋집에서 2년 살 수 있어?"
    result = bot.chain.invoke(question)
    assert result["mode"] == "추가 확인"
    assert {r["article"] for r in result["sources"]} == {"제4조", "제6조"}
    results.append(dict(question=question, mode=result["mode"], answer=result["answer"],
                        citation=[r["article"] for r in result["sources"]]))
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
