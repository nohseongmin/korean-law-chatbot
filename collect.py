"""국가법령정보센터 현행 본문 화면에서 시행일과 버전을 읽어 공식 PDF를 저장한다."""
import hashlib
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
import tomllib

from bs4 import BeautifulSoup
import pymupdf
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
CONFIG = tomllib.loads((ROOT / "settings.toml").read_text("utf-8"))
DATA = ROOT / "data"
MANIFEST = DATA / "sources.json"


def atomic_write(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        pending = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def collect():
    options = CONFIG["sources"]
    pdf_dir = DATA / "pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    total = 0
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for law in options["laws"]:
            origin = options["origin"]
            url = f"{origin}/법령/{law}"
            page = session.get(url, timeout=options["timeout_seconds"])
            page.raise_for_status()
            soup = BeautifulSoup(page.content, "html.parser")
            def field(name):
                item = soup.select_one(f"input#{name}")
                if not item or not item.get("value"):
                    raise ValueError(f"{law} 화면에서 {name} 확인 실패")
                return item["value"]
            sequence, effective, title = field("lsiSeq"), field("frm_efYd"), field("lsNm")
            if not sequence.isascii() or not sequence.isdigit() or not effective.isdigit() or len(effective) != 8:
                raise ValueError(f"{law} 버전 번호 또는 시행일 형식 오류")
            params = dict(lsiSeq=sequence, efYd=effective, joEfYd=effective, joAllCheck="Y",
                          ancYnChk="0", efGubun="Y", bylChaChk="N", mokChaChk="N", joEfOutPutYn="on")
            response = session.get(f"{origin}/LSW/lsPdfPrint.do", params=params, timeout=options["timeout_seconds"])
            response.raise_for_status()
            if not response.content.startswith(b"%PDF-"):
                raise ValueError(f"{title} 응답이 PDF 형식이 아닙니다.")
            with pymupdf.open(stream=response.content) as pdf:
                pages = len(pdf)
                first = "".join(pdf[0].get_text().split())
                if "".join(title.split()) not in first:
                    raise ValueError(f"{title} 첫 페이지 법령명 불일치")
            filename = f"{sequence}.pdf"
            atomic_write(pdf_dir / filename, response.content)
            entries.append(dict(title=title, sequence=sequence, effective=effective, file=filename,
                                pages=pages, url=response.url, sha256=hashlib.sha256(response.content).hexdigest()))
            total += pages
            logging.info("%s %s쪽, 누계 %s쪽", title, pages, total)
            if total >= options["target_pages"] * 0.99:
                atomic_write(MANIFEST, json.dumps(entries, ensure_ascii=False, indent=2).encode("utf-8"))
                return
            time.sleep(0.4)
    raise RuntimeError(f"수집 분량 부족: {total}쪽")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    collect()
