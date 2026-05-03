# Galaxy VOC Requirement Spec Generator - HF API Final

삼성전자 갤럭시폰 VOC를 수집·정제·분류하여 요구사항명세서(PRD/SRS 초안)를 생성하는 Streamlit 앱입니다.

## 추가된 LLM 엔진

- OFF: 규칙 기반만 사용
- Ollama: 로컬 Ollama 사용
- Gemma 4 E2B Local: Hugging Face에서 모델 다운로드 후 로컬 실행
- Hugging Face API - Gemma 4 26B-A4B: 모델 다운로드 없이 HF API 호출

## 로컬 실행

```powershell
cd galaxy_voc_spec_generator
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

## Hugging Face API 사용

`.env` 파일에 다음을 설정합니다.

```env
LLM_ENGINE=hf_api
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxx
HF_MODEL_ID=google/gemma-4-26B-A4B-it
HF_MAX_TOKENS=1200
HF_TEMPERATURE=0.2
```

Streamlit Community Cloud에서는 GitHub에 `.env`를 올리지 말고, App settings → Secrets에 다음을 입력합니다.

```toml
LLM_ENGINE = "hf_api"
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxxxxxx"
HF_MODEL_ID = "google/gemma-4-26B-A4B-it"
HF_MAX_TOKENS = "1200"
HF_TEMPERATURE = "0.2"
```

## 로컬 Gemma 다운로드 실행

```powershell
pip install -r requirements-local-llm.txt
huggingface-cli login
streamlit run app.py
```

## 주의

- `hf_api`는 모델을 PC에 다운로드하지 않습니다.
- `hf_api`는 Hugging Face 토큰과 Provider/Endpoint 지원 상태에 따라 사용 가능 여부가 달라집니다.
- `google/gemma-4-26B-A4B-it`이 Serverless Provider에서 바로 안 되면 Dedicated Endpoint 또는 지원 모델로 변경해야 합니다.
