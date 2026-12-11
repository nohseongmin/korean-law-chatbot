"""법령명·조문번호와 한국어 문자 n-gram을 조합하여 근거 조·항을 찾는다."""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from chunks import search_chunks
from corpus import PASSAGES, read_jsonl
from semantic import Encoder, INDEX, Reranker, signature

MAX_QUESTION = 500
MIN_SCORE = 0.17
MIN_TERM_COVERAGE = 0.4
DENSE_MIN = 0.84
DENSE_MARGIN = 0.075
DENSE_WEIGHT = 3.0
CANDIDATES_PER_METHOD = 12
MIN_RERANK_LOGIT = -2.0
STRONG_RERANK_LOGIT = 1.0
AMBIGUITY_GAP = 0.85
ARTICLE_QUERY = re.compile(r"제?\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
PART_QUERY = re.compile(r"제?\s*(\d+)\s*항")
ITEM_QUERY = re.compile(r"제?\s*(\d+(?:의\d+)?)\s*호")
ALIASES = {"전셋집": "주택 임대차", "월세": "임대차", "쉬는 시간": "휴게시간", "몇 살": "나이",
           "성인": "성년", "퇴직금": "퇴직급여", "알바": "근로자", "미드저니": "이미지 생성 AI",
           "챗지피티": "생성형 AI", "퇴사": "퇴직"}
PARTICLES = re.compile(r"(에서는|으로는|에서|에게|에는|으로|은|는|을|를|이|가|의|에|와|과)$")
FILLER = {"어떻게", "있나요", "대해", "대해서", "정하나요", "무엇인가요", "알려줘", "얼마나",
          "경우", "있는", "무엇", "하나요", "주세요", "규정", "알려주세요"}


def normalize(value):
    return re.sub(r"[^0-9a-z가-힣]", "", value.lower())


class LawIndex:
    def __init__(self):
        self.rows = search_chunks()
        # 목록 전체를 묻는 경우 도입 문장 뒤의 호들도 함께 표시할 수 있게 원문을 보존한다.
        self.enumerations = {(r["law"], r["article"], r["part"], r["page"]): r["text"]
                             for r in read_jsonl(PASSAGES) if "각 호" in r["text"] and "1. " in r["text"]}
        self.laws = sorted({r["law"] for r in self.rows if not r.get("kind")}, key=len, reverse=True)
        with np.load(INDEX, allow_pickle=False) as saved:
            if str(saved["signature"]) != signature(self.rows) or len(saved["vectors"]) != len(self.rows):
                raise ValueError("법령 자료와 의미 색인의 버전이 다릅니다. semantic.py를 다시 실행하세요.")
            self.embeddings = saved["vectors"].astype(np.float32)
        self.encoder = Encoder()
        self.reranker = Reranker()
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
        item = ITEM_QUERY.search(question)
        if article and not law:
            return dict(question=question, rows=[])
        explicit = law is not None and article is not None
        number = (f"제{article[1]}조" + (f"의{article[2]}" if article[2] else "")) if article else None
        terms = question
        if law:
            terms = re.sub(r"\s*".join(map(re.escape, normalize(law))), " ", terms)
        terms = ITEM_QUERY.sub(" ", PART_QUERY.sub(" ", ARTICLE_QUERY.sub(" ", terms))).lower().replace("컨텐츠", "콘텐츠")
        expanded = question.lower().replace("컨텐츠", "콘텐츠")
        for colloquial, legal in ALIASES.items():
            if colloquial in terms:
                terms += " " + legal
                expanded += " " + legal
        keywords = [PARTICLES.sub("", word) for word in re.findall(r"[a-z가-힣\d]+", terms)]
        keywords = [word for word in keywords if len(word) > 1 and word not in FILLER]
        query = self.vectorizer.transform([" ".join(keywords)])
        lexical = (self.body @ query.T).toarray().ravel() + 0.95 * (self.title @ query.T).toarray().ravel()
        dense = self.embeddings @ self.encoder.encode(["query: " + expanded])[0]
        center = float(np.median(dense))
        scores = lexical + DENSE_WEIGHT * (dense - center)
        candidates = [i for i, row in enumerate(self.rows)
                      if (not law or row["law"] == law or (not number and row.get("linked_law") == law))
                      and (not number or row["article"] == number) and (not part or row["part"] == int(part[1]))
                      and (not item or row.get("item") == item[1])]
        if explicit and not part:
            # 같은 조의 여러 항이 비슷하면 첫 항부터 읽을 수 있게 한다.
            for i in candidates:
                if self.rows[i]["part"] <= 1:
                    scores[i] += 0.20
        ranked = sorted(candidates, key=scores.__getitem__, reverse=True)
        if not ranked:
            return dict(question=question, rows=[])
        ambiguous = False
        if not explicit:
            # 어휘 순위가 낮은 의미 검색 결과도 한국어 재정렬 후보에 남긴다.
            semantic_rank = sorted(candidates, key=dense.__getitem__, reverse=True)
            pool = list(dict.fromkeys(ranked[:CANDIDATES_PER_METHOD] + semantic_rank[:CANDIDATES_PER_METHOD]))
            relevance = self.reranker.scores(expanded, [self.rows[i] for i in pool])
            ordered = np.argsort(-relevance, kind="stable")
            ranked = [pool[i] for i in ordered]
            best = self.rows[ranked[0]]
            content = normalize(best["heading"] + best["text"])
            coverage = sum(word in content for word in keywords) / max(len(keywords), 1)
            best_id = ranked[0]
            word_match = lexical[best_id] >= MIN_SCORE and coverage >= MIN_TERM_COVERAGE
            meaning_match = dense[best_id] >= DENSE_MIN and dense[best_id] - center >= DENSE_MARGIN
            top = relevance[ordered[0]]
            if top < MIN_RERANK_LOGIT or not (word_match or meaning_match or top > STRONG_RERANK_LOGIT):
                return dict(question=question, rows=[])
            if len(ordered) > 1:
                other = self.rows[ranked[1]]
                ambiguous = (top - relevance[ordered[1]] < AMBIGUITY_GAP and
                             (best["law"], best["article"], best["heading"]) !=
                             (other["law"], other["article"], other["heading"]))
        if ambiguous:
            return dict(question=question, rows=[self.rows[i] for i in ranked[:2]], ambiguous=True)
        rows = [self.rows[i] for i in ranked[:3]]
        first = rows[0]
        if not first.get("item") and "각 호" in first["text"] and "1. " not in first["text"]:
            key = (first["law"], first["article"], first["part"], first["page"])
            full = self.enumerations.get(key)
            if full and full.startswith(first["text"]):
                return dict(question=question, rows=[dict(first, text=full)], enumeration=True)
        if rows[0].get("kind") == "guide":
            guide = rows[0]
            provision = next(r for r in self.rows if r["law"] == guide["linked_law"]
                             and r["article"] == guide["linked_article"] and r.get("item") == guide["linked_item"])
            rows = [guide, provision]
        return dict(question=question, rows=rows)
