# 법문답 · 근거를 보여 주는 생활법령 챗봇

한국어로 질문하면 법령 조문이나 공식 안내서를 찾아 원문 링크와 함께 답한다. 예를 들어 “ai 컨텐츠가 저작권 있냐”라고 물으면 사람의 창작적 기여 여부에 따라 설명하고, 한국저작권위원회 안내서와 저작권법 제2조 제1호를 함께 표시한다.

[제출용 HWPX 결과보고서](report/법문답_프로젝트_결과보고서.hwpx)

GitHub Actions는 Linux CPU 환경에서 민법 제4조 질의응답과 Streamlit 기동을 검사한다. Hugging Face Docker Space에 배포하려면 저장소의 Actions 시크릿에 `HF_TOKEN`을 등록하고 **Deploy Streamlit → Run workflow**를 실행한다. `DEPLOY_HF` 저장소 변수를 `true`로 설정하면 앱 변경 시 자동 배포한다. 개인 계정으로 CPU Basic에 새 Docker Space를 만들려면 PRO 구독이 필요하다. [배포 기록](https://github.com/nohseongmin/korean-law-chatbot/actions/workflows/deploy.yml) · [Hugging Face 배포 조건](https://huggingface.co/docs/huggingface_hub/guides/manage-spaces)

## 바로 실행

이 프로젝트를 만든 Windows PC에서는 **실행.cmd**를 열면 된다. 다른 PC에서는 Python 3.12 가상환경을 준비하고 아래 명령을 프로젝트 루트에서 실행한다. 첫 질문을 처리할 때 Hugging Face에서 기본 언어 모델, 의미 검색 모델과 한국어 재정렬 모델을 내려받는다. 법령 PDF, 검색 벡터와 학습된 LoRA 어댑터는 저장소에 포함되어 있다.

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
| 조·항 단위 원자료 | 18,254개 |
| 검색 단위 | 법령 조각 29,987개 + 공식 안내서 기반 해설 3개 |
| 학습 | 서로 다른 PDF 시작 쪽에서 구성한 1,999문답 |
| 검증 | 법령당 1건, 학습 세트와 조문이 겹치지 않는 40문답 |
| 기본 모델 | Qwen2.5-0.5B-Instruct |
| 어댑터 | LoRA rank 8 · 학습 파라미터 540,672개 |
| 학습 실행 | RTX 2060 SUPER 8GB · 1,000스텝 |
| 검증 평균 손실 | 0.2437 → 0.0006 |

학습 질문은 법령명과 조문 제목으로 구성했고 정답에는 제공한 근거의 첫 문장을 사용했다. 검증 손실은 이 인용 과제의 지표다. 아래 질의응답 평가는 실제 사용 중 실패한 질문과 바꿔 쓴 표현을 포함한 22건의 기능 검증이다. [학습 기록](model/training.json) · [질문별 실제 응답](model/verification.json)

## 단계별 실행 화면

### 1. 법령 PDF 수집

국가법령정보센터에서 40종을 내려받고 법령 버전, 시행일, PDF 쪽수와 SHA-256을 기록했다. 화면은 저장된 40개 파일을 출처 목록과 다시 대조한 결과다. [법령별 출처 목록](data/sources.json)

![법령 40종의 실제 쪽수와 해시 검증 화면](report/screens/01-sources.png)

### 2. 조·항·호 분할과 벡터 색인

기존에는 저작권법 제2조의 정의 여러 개가 3,796자 본문 하나에 묶여 있었다. 번호 목록을 구분하고 긴 본문을 최대 480자, 80자 중첩으로 나눴다. 같은 조문의 ‘저작물’과 ‘저작자’ 정의도 따로 찾을 수 있다. 각 조각에는 상위 조·항의 원문 쪽수 범위가 남는다.

![저작권법 제2조 제1호와 제2호를 분리한 색인 조회 화면](report/screens/02-chunks.png)

### 3. LoRA 파인튜닝

Qwen2.5-0.5B-Instruct의 q_proj와 v_proj에 LoRA를 적용했다. 학습과 검증은 조문 단위로 분리했다. 이번 검색 개선에는 기존 어댑터를 사용했다.

![저장된 학습 기록에서 조회한 문답 수와 검증 손실](report/screens/03-training.png)

### 4. LangChain 검색과 한국어 재정렬

질문을 문자 단위 TF-IDF와 다국어 E5 임베딩으로 검색한다. 자연어 질문은 어휘와 의미를 합산한 상위 후보와 의미 검색 상위 후보를 합쳐 한국어 재정렬 모델이 질문·문단 쌍을 평가한다. 법령명과 조문 번호를 지정하면 해당 조문으로 범위를 한정한다. 아래는 실제 문제였던 질문에서 보호 여부에 관한 해설이 침해 판단 해설보다 앞에 온 사례다.

![AI 콘텐츠 저작권 질문에 대한 실제 검색 후보와 순위](report/screens/04-retrieval.png)

### 5. Streamlit에서 근거 확인

법령 질문은 LoRA 모델이 생성한 문장을 원문과 대조한다. 안내서가 선택되면 출처를 확인해 작성한 한국어 해설을 표시하고, 대응 조문을 함께 보여 준다. 보호 여부와 타인 작품 침해 여부는 서로 다른 질문으로 평가했다. [등록 안내서](https://www.copyright.or.kr/information-materials/publication/research-report/view.do?brdctsno=54253) · [분쟁 예방 안내서](https://www.copyright.or.kr/information-materials/publication/research-report/view.do?brdctsno=54252)

![실제 Streamlit 대화에서 확인한 답변과 두 개의 공식 원문 링크](report/screens/05-chat.png)

### 6. 회귀 검증

대표 질문 22건을 실행해 법령 원문 인용 8건, 안내서 해설 8건, 근거 부족 5건, 추가 확인 1건을 검증했다. 같은 AI 그림이라도 창작적 기여를 물었을 때와 기존 그림의 복제를 물었을 때 기대 출처가 달라야 통과한다. 22건은 선정한 사례이며 전체 법률 질문의 정확도를 추정하는 표본이 아니다.

![질문별 검증 기록을 조회한 결과](report/screens/06-validation.png)

PDF 줄바꿈 때문에 일부 단어에 공백이 들어갈 수 있다. 법령 40종과 안내서 2종 기반 해설을 대상으로 하며, 별표·서식과 판례는 색인 범위 밖이다. 각 질문은 독립적으로 검색하므로 후속 질문에도 필요한 상황을 함께 적는다. 대화 기록은 Streamlit 세션 메모리에 보관한다.

## 학습 재현

이미 포함한 데이터와 어댑터로 바로 실행할 수 있다. 같은 버전의 PDF로 재현하려면 **저장소의 PDF**를 사용한다. `collect.py`를 다시 실행하면 그날 제공되는 현행 버전을 수집하므로 쪽수와 결과가 달라질 수 있다.

```powershell
.\.venv\Scripts\python corpus.py
.\.venv\Scripts\python semantic.py
.\.venv\Scripts\python train.py
.\.venv\Scripts\python verify.py
```

모델 버전, 시드, 학습률, PDF 수집 대상과 타임아웃은 `settings.toml`에 있다. 학습용 질문·근거·정답은 `data/train.jsonl`과 `data/validation.jsonl`에 있다. 가중치는 `model/adapter`에 저장된다. 기본 모델을 한 번 받아 두면 환경 변수 `HF_HUB_OFFLINE=1`로 오프라인 실행할 수 있다.

## 제출물과 참고 자료

- [학교 양식 결과보고서](report/법문답_프로젝트_결과보고서.hwpx)
- [원본 법령 PDF](data/pdf) · [국가법령정보센터](https://www.law.go.kr/)
- [참고 프로젝트의 PDF 검색 및 선택적 미세조정 구조](https://github.com/happyche/ChatBot---RAG-Llama2)
- [Qwen 기본 모델과 라이선스](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [다국어 E5 의미 검색 모델](https://huggingface.co/intfloat/multilingual-e5-small) · [한국어 재정렬 모델](https://huggingface.co/Dongjin-kr/ko-reranker)
