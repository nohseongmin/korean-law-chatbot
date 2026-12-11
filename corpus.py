"""공식 PDF의 조·항별 문장과 출처 페이지를 추출한다."""
import hashlib
import json
import logging
import re
import unicodedata

import pymupdf

from collect import DATA, MANIFEST

ARTICLE = re.compile(r"^(제\d+조(?:의\d+)?)\s*\(([^)]+)\)\s*(.*)$")
PART = re.compile(r"^([①-⑳])\s*(.*)$")
CHAPTER = re.compile(r"^제\d+[편장절관]\s")
HISTORY = re.compile(r"<(?:개정|신설|전문개정|제목개정|삭제)[^>]*>")
PASSAGES = DATA / "passages.jsonl"


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract(source):
    path = DATA / "pdf" / source["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError(f"{path.name} 해시 불일치")
    article = heading = ""
    current = None
    records = []
    with pymupdf.open(path) as pdf:
        if len(pdf) != source["pages"]:
            raise ValueError(f"{path.name} 쪽수 불일치")
        for page_num, page in enumerate(pdf, 1):
            for x0, y0, x1, y1, raw, *_ in page.get_text("blocks", sort=True):
                # 공식 인쇄본의 상단 법령명과 하단 발행처·쪽번호를 제외한다.
                if y0 < 65 or y0 > page.rect.height * 0.90:
                    continue
                for line in raw.splitlines():
                    line = line.strip()
                    if not line or line.startswith("["):
                        continue
                    if re.match(r"^부\s*칙\s*(?:<|$)", line):
                        return records
                    if CHAPTER.match(line) or re.match(r"^제\d+조(?:의\d+)?\s+삭제", line):
                        current = None
                        article = heading = ""
                        continue
                    match = ARTICLE.match(line)
                    if match:
                        article, heading, line = match.groups()
                        current = None
                    if not article or not line:
                        continue
                    part = PART.match(line)
                    if part:
                        symbol, line = part.groups()
                        current = None
                    if current is None:
                        number = unicodedata.numeric(symbol) if part else None
                        current = dict(law=source["title"], article=article, heading=heading,
                                       part=int(number) if number else 0, page=page_num, end=page_num, text="")
                        records.append(current)
                    current["end"] = page_num
                    current["text"] += (" " if current["text"] else "") + line
    return records


def build():
    all_rows = []
    for source in json.loads(MANIFEST.read_text("utf-8")):
        rows = extract(source)
        if not rows:
            raise ValueError(f"{source['title']} 조문 추출 실패")
        for row in rows:
            row["text"] = HISTORY.sub("", row["text"]).strip()
            if row["text"] and not row["text"].startswith("삭제"):
                all_rows.append(row)
    write_jsonl(PASSAGES, all_rows)
    logging.info("색인 대상 %d개 조·항", len(all_rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build()
