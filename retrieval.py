"""법령명·조문번호와 한국어 문자 n-gram을 조합하여 근거 조·항을 찾는다."""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from corpus import PASSAGES, read_jsonl

MAX_QUESTION = 500
MIN_SCORE = 0.17
MIN_TERM_COVERAGE = 0.4
ARTICLE_QUERY = re.compile(r"제?\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
PART_QUERY = re.compile(r"제?\s*(\d+)\s*항")
ALIASES = {"전셋집": "주택임대차", "월세": "임대차", "쉬는 시간": "휴게시간", "몇 살": "나이",
           "성인": "성년", "퇴직금": "퇴직급여", "알바": "근로자"}
PARTICLES = re.compile(r"(에서는|으로는|에서|에게|에는|으로|은|는|을|를|이|가|의|에|와|과)$")
FILLER = {"어떻게", "있나요", "대해", "대해서", "정하나요", "무엇인가요", "알려줘", "얼마나",
          "경우", "있는", "무엇", "하나요", "주세요", "규정", "알려주세요"}


def normalize(value):
    return re.sub(r"[^0-9a-z가-힣]", "", value.lower())


class LawIndex:
    def __init__(self):
        self.rows = read_jsonl(PASSAGES)
        self.laws = sorted({r["law"] for r in self.rows}, key=len, reverse=True)
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), dtype=np.float32,
                                         min_df=2, sublinear_tf=True, preprocessor=normalize)
        bodies = [r["text"] for r in self.rows]
        titles = [r["heading"] for r in self.rows]
        self.vectorizer.fit(bodies + titles)
        self.body = self.vectorizer.transform(bodies)
        self.title = self.vectorizer.transform(titles)

    def search(self, question):
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= MAX_QUESTION:
            raise ValueError(f"질문은 1~{MAX_QUESTION}자로 입력하세요.")
        question = question.strip()
        compact = normalize(question)
        law = next((name for name in self.laws if normalize(name) in compact), None)
        article = ARTICLE_QUERY.search(question)
        part = PART_QUERY.search(question)
        if article and not law:
            return dict(question=question, rows=[])
        explicit = law is not None and article is not None
        number = (f"제{article[1]}조" + (f"의{article[2]}" if article[2] else "")) if article else None
        terms = question
        if law:
            terms = re.sub(r"\s*".join(map(re.escape, normalize(law))), " ", terms)
        terms = PART_QUERY.sub(" ", ARTICLE_QUERY.sub(" ", terms))
        for colloquial, legal in ALIASES.items():
            if colloquial in terms:
                terms += " " + legal
        keywords = [PARTICLES.sub("", word) for word in re.findall(r"[가-힣\d]+", terms)]
        keywords = [word for word in keywords if len(word) > 1 and word not in FILLER]
        query = self.vectorizer.transform([" ".join(keywords)])
        scores = (self.body @ query.T).toarray().ravel() + 0.95 * (self.title @ query.T).toarray().ravel()
        candidates = [i for i, row in enumerate(self.rows) if (not law or row["law"] == law)
                      and (not number or row["article"] == number) and (not part or row["part"] == int(part[1]))]
        if explicit and not part:
            # 같은 조의 여러 항이 비슷하면 첫 항부터 읽을 수 있게 한다.
            for i in candidates:
                if self.rows[i]["part"] <= 1:
                    scores[i] += 0.20
        ranked = sorted(candidates, key=scores.__getitem__, reverse=True)
        if not ranked or (not explicit and scores[ranked[0]] < MIN_SCORE):
            return dict(question=question, rows=[])
        if not explicit:
            best = self.rows[ranked[0]]
            content = normalize(best["heading"] + best["text"])
            coverage = sum(word in content for word in keywords) / max(len(keywords), 1)
            if coverage < MIN_TERM_COVERAGE:
                return dict(question=question, rows=[])
        return dict(question=question, rows=[self.rows[i] for i in ranked[:3]])
