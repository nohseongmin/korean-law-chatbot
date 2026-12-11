"""GitHub Actions에서 공개 Docker Space의 실행 파일과 데이터만 동기화한다."""
import os
from pathlib import Path
import time

import requests
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

api = HfApi(token=os.environ["HF_TOKEN"].strip())
repository = os.environ["GITHUB_REPOSITORY"]
space = f"{api.whoami()['name']}/{repository.split('/')[1]}"
api.create_repo(space, repo_type="space", space_sdk="docker", private=False, exist_ok=True)
info = api.space_info(space)
if info.private or info.sdk != "docker":
    raise RuntimeError(f"공개 Docker Space인지 확인하세요: {space}")
if any(file.rfilename != ".gitattributes" and file.rfilename != "README.md" for file in info.siblings):
    card = hf_hub_download(space, "README.md", repo_type="space", revision=info.sha)
    if f"https://github.com/{repository})" not in Path(card).read_text("utf-8"):
        raise RuntimeError(f"동일 이름으로 다른 프로젝트가 존재합니다: {space}")

files = [
    "Dockerfile", "requirements.txt", "settings.toml", ".streamlit/config.toml",
    "app.py", "chat.py", "chunks.py", "collect.py", "corpus.py", "engine.py", "retrieval.py", "semantic.py",
    "data/guidance.json", "data/passages.jsonl", "data/semantic.npz", "data/sources.json",
    *sorted(path.as_posix() for path in Path("model/adapter").iterdir() if path.is_file()),
]
operations = [CommitOperationAdd(path, path) for path in files]
operations.append(CommitOperationAdd("README.md", "deploy/SPACE.md"))
commit = api.create_commit(repo_id=space, repo_type="space", operations=operations, parent_commit=info.sha,
                           commit_message=f"Deploy {repository} at {os.environ['GITHUB_SHA'][:12]}")
url = f"https://huggingface.co/spaces/{space}"
print(url, flush=True)
poll_seconds = 15
while True:
    deployed = api.space_info(space, token=False)
    stage = deployed.runtime.stage
    print(stage, flush=True)
    if stage == "RUNNING" and deployed.runtime.raw.get("sha") == commit.oid:
        response = requests.get(f"{deployed.host}/_stcore/health", timeout=15)
        if response.ok and response.text.strip() == "ok":
            break
    if stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "PAUSED"}:
        raise RuntimeError(f"Space 배포 실패 ({stage}): {url}")
    time.sleep(poll_seconds)
with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
    summary.write(f"[공개 챗봇 열기]({url})\n")
