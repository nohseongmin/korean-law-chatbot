"""법령 조·항의 출처를 보존하며 호와 긴 본문을 검색 단위로 나눈다."""
import json
import re
from collect import DATA
from corpus import PASSAGES, read_jsonl

MAX_CHARS = 480
OVERLAP = 80
ITEM = re.compile(r"(?<!\S)(\d+(?:의\d+)?)\.\s+(?=\S)")
GUIDE_PATH = DATA / "guidance.json"


def search_chunks():
    rows = []
    for parent in read_jsonl(PASSAGES):
        body = parent["text"]
        items = list(ITEM.finditer(body))
        # 날짜와 개정 이력의 숫자를 법령의 호로 해석하지 않는다.
        numbered = len(items) >= 2 and [m[1] for m in items[:2]] == ["1", "2"]
        sections = [(0, len(body), "")]
        if numbered:
            starts = [(0, "")] if items[0].start() else []
            starts.extend((m.start(), m[1]) for m in items)
            sections = [(start, starts[i+1][0] if i+1 < len(starts) else len(body), item)
                        for i, (start, item) in enumerate(starts)]
        for start, stop, item in sections:
            while start < stop:
                end = min(stop, start + MAX_CHARS)
                if end < stop:
                    space = body.rfind(" ", start + MAX_CHARS // 2, end)
                    if space != -1:
                        end = space
                text = body[start:end].strip()
                if text:
                    rows.append(dict(parent, item=item, text=text))
                if end == stop:
                    break
                start = end - OVERLAP
    guide = json.loads(GUIDE_PATH.read_text("utf-8"))
    rows.extend(dict(guide["source"], **note) for note in guide["notes"])
    return rows
