# 법문답 · 근거를 보여 주는 생활법령 챗봇

한국어 질문에 맞는 법령을 찾고, 학습한 언어 모델이 인용한 문장을 PDF 원문과 대조한다. 답변에는 법령명, 조·항, 시행일, PDF 쪽수와 국가법령정보센터 링크가 붙는다.

![민법 성년 규정에 답한 화면](report/screens/02-civil.png)

## 바로 실행

이 프로젝트를 만든 Windows PC에서는 프로젝트 폴더의 **실행.cmd**를 열면 된다. 이미 설치한 가상환경과 학습된 어댑터를 사용한다. 다른 PC에서는 Python 3.12 가상환경을 준비하고 아래 명령을 프로젝트 루트에서 실행한다. 기본 모델은 첫 실행 시 Hugging Face에서 내려받는다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py
```

CUDA 12.6 호환 NVIDIA GPU에서 학습하려면 requirements 설치 전에 해당 PyTorch 빌드를 설치한다. CPU에서도 추론할 수 있으며 응답 시간은 기기에 따라 달라진다.

```powershell
.\.venv\Scripts\python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
```

## 자료와 학습 결과

| 항목 | 확인값 |
|---|---:|
| PDF | 40종 · 2,052쪽 |
| 조·항 단위 검색 본문 | 18,254개 |
| 학습 | 서로 다른 PDF 시작 쪽에서 구성한 1,999문답 |
| 검증 | 법령당 1건, 학습 세트와 조문이 겹치지 않는 40문답 |
| 기본 모델 | Qwen2.5-0.5B-Instruct |
| 어댑터 | LoRA rank 8 · 학습 파라미터 540,672개 |
| 학습 실행 | RTX 2060 SUPER 8GB · 1,000스텝 |
| 검증 평균 손실 | 0.2437 → 0.0006 |

각 질문은 법령명과 조문 제목으로 구성하고 정답에는 제공한 근거의 첫 문장을 사용했다. 손실은 이 인용 과제에서 측정한 값이다. 별도로 대표 질문 8개를 실행해 규정 질문 5개가 기대 조문을 가리키고 범위 밖 질문 3개가 근거 부족으로 처리되는지 확인했다. 자연어 검색의 전반적인 정확도와 개별 사건에 대한 법률 판단 능력은 평가하지 않았다. [학습 기록](model/training.json) · [대표 질문별 실제 응답](model/verification.json)

## 동작 방식

1. **수집** — 공식 현행 법령 화면에서 법령 버전과 시행일을 읽고 본문 PDF를 내려받는다. PDF와 출처·쪽수·SHA-256 목록을 함께 보관한다. [법령별 출처 목록](data/sources.json)
2. **검색** — 본문을 조·항으로 나누고 한국어 문자 2~4개 단위 TF-IDF로 질문과 조문 제목·본문을 비교한다. 법령명과 조문 번호가 명시되면 검색 범위를 좁힌다.
3. **생성** — LangChain이 검색 결과를 LoRA 어댑터를 장착한 언어 모델에 전달한다. 모델이 만든 문장이 근거 원문과 일치하면 인용하고, 불일치하면 검색한 원문을 표시한다. 바로 이어지는 단서와 해당 근거의 전체 텍스트도 확인할 수 있다.
4. **표시** — Streamlit은 한국어 대화 화면, 수록 법령 목록과 PDF 링크를 제공한다. 질문과 대화 기록은 현재 세션 메모리에 머문다. 기본 서버는 로컬 주소에서 실행된다.

PDF의 줄바꿈 때문에 일부 단어에 공백이 들어갈 수 있다. 적용 시점이나 정확한 문구는 연결된 공식 PDF에서 확인한다. 자료의 범위는 수집한 법령 본문이다. 별표·서식, 판례, 개별 사건 판단은 포함하지 않는다. 각 질문은 독립적으로 검색하므로 후속 질문에도 필요한 법령명이나 주제를 적는다.

## 학습 재현

이미 포함한 데이터와 어댑터로 바로 실행할 수 있다. 같은 버전의 PDF로 재현하려면 **저장소의 PDF**를 사용한다. `collect.py`를 다시 실행하면 그날 제공되는 현행 버전을 수집하므로 쪽수와 결과가 달라질 수 있다.

```powershell
.\.venv\Scripts\python corpus.py
.\.venv\Scripts\python train.py
.\.venv\Scripts\python verify.py
```

모델 버전, 시드, 학습률, PDF 수집 대상과 타임아웃은 `settings.toml`에 있다. 학습용 질문·근거·정답은 `data/train.jsonl`과 `data/validation.jsonl`에 있다. 가중치는 `model/adapter`에 저장된다. 기본 모델을 한 번 받아 두면 환경 변수 `HF_HUB_OFFLINE=1`로 오프라인 실행할 수 있다.

## 제출물과 참고 자료

- [학교 양식 결과보고서](report/법문답_프로젝트_결과보고서.hwpx)
- [원본 법령 PDF](data/pdf) · [국가법령정보센터](https://www.law.go.kr/)
- [참고 프로젝트의 PDF 검색 및 선택적 미세조정 구조](https://github.com/happyche/ChatBot---RAG-Llama2)
- [Qwen 기본 모델과 라이선스](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
