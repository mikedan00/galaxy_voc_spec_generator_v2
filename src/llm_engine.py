from typing import Optional
import requests
import pandas as pd
import streamlit as st
from .config import CONFIG

class BaseLLMEngine:
    name = 'off'
    def generate(self, prompt: str) -> str:
        return ''

class OffEngine(BaseLLMEngine):
    name = 'off'

class OllamaEngine(BaseLLMEngine):
    name = 'ollama'
    def generate(self, prompt: str) -> str:
        try:
            r = requests.post(
                f'{CONFIG.ollama_base_url}/api/generate',
                json={'model': CONFIG.ollama_model, 'prompt': prompt, 'stream': False, 'options': {'temperature': 0.2}},
                timeout=180,
            )
            r.raise_for_status()
            return r.json().get('response', '').strip()
        except Exception as e:
            return f'[Ollama 오류] {e}'

class HuggingFaceAPIEngine(BaseLLMEngine):
    name = 'hf_api'
    def __init__(self, model_id: Optional[str] = None, token: Optional[str] = None):
        self.model_id = model_id or CONFIG.hf_model_id
        self.token = token or CONFIG.hf_token

    def generate(self, prompt: str) -> str:
        if not self.token or self.token.startswith('hf_xxxxx'):
            return '[HF API 오류] HF_TOKEN이 설정되지 않았습니다. .env 또는 Streamlit Secrets에 HF_TOKEN을 입력하세요.'
        try:
            from huggingface_hub import InferenceClient
            client = InferenceClient(model=self.model_id, token=self.token)
            messages = [
                {'role': 'system', 'content': '당신은 삼성 갤럭시 스마트폰 VOC를 제품 요구사항명세서로 변환하는 시니어 제품기획자이자 요구공학 전문가입니다. 한국어로 간결하고 실행 가능한 요구사항을 작성하세요.'},
                {'role': 'user', 'content': prompt},
            ]
            response = client.chat_completion(
                messages=messages,
                max_tokens=CONFIG.hf_max_tokens,
                temperature=CONFIG.hf_temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return (
                f'[HF API 오류] {e}\n\n'
                '확인할 것:\n'
                '1) HF_TOKEN이 유효한지 확인\n'
                '2) 모델 페이지에서 접근 권한/라이선스 동의가 필요한지 확인\n'
                '3) 해당 모델이 Inference Provider에서 지원되는지 확인\n'
                '4) 안 되면 HF_MODEL_ID를 지원 모델로 바꾸거나 Dedicated Endpoint를 사용'
            )

@st.cache_resource(show_spinner='Gemma 4 E2B 로컬 모델을 로딩/다운로드 중입니다. 첫 실행은 오래 걸릴 수 있습니다.')
def _load_gemma4_model(model_id: str, hf_token: str):
    try:
        from transformers import AutoProcessor, AutoModelForCausalLM
    except Exception as e:
        raise RuntimeError('로컬 Gemma 실행 패키지가 없습니다. pip install -r requirements-local-llm.txt 를 실행하세요. 원인: ' + str(e))
    processor = AutoProcessor.from_pretrained(model_id, token=hf_token if hf_token else None)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype='auto', device_map='auto', token=hf_token if hf_token else None)
    return processor, model

class Gemma4Engine(BaseLLMEngine):
    name = 'gemma4'
    def __init__(self, model_id: Optional[str] = None):
        self.model_id = model_id or CONFIG.gemma4_model_id
    def generate(self, prompt: str) -> str:
        try:
            processor, model = _load_gemma4_model(self.model_id, CONFIG.hf_token)
            messages = [
                {'role': 'system', 'content': '너는 VOC를 요구사항명세서로 바꾸는 제품기획자다. 한국어로 작성한다.'},
                {'role': 'user', 'content': prompt},
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=CONFIG.gemma4_enable_thinking)
            inputs = processor(text=text, return_tensors='pt').to(model.device)
            input_len = inputs['input_ids'].shape[-1]
            outputs = model.generate(**inputs, max_new_tokens=CONFIG.gemma4_max_new_tokens, do_sample=False)
            raw = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
            try:
                parsed = processor.parse_response(raw)
                if isinstance(parsed, dict):
                    return parsed.get('answer', '') or parsed.get('response', '') or str(parsed)
                return str(parsed)
            except Exception:
                return raw.replace('<end_of_turn>', '').strip()
        except Exception as e:
            return f'[Gemma 4 로컬 오류] {e}'

def get_engine(engine_name: str) -> BaseLLMEngine:
    engine_name = (engine_name or 'off').lower()
    if engine_name == 'ollama':
        return OllamaEngine()
    if engine_name == 'gemma4':
        return Gemma4Engine()
    if engine_name == 'hf_api':
        return HuggingFaceAPIEngine()
    return OffEngine()

def make_llm_prompt(df: pd.DataFrame, req_df: pd.DataFrame) -> str:
    sample_cols = ['source', 'category', 'sentiment', 'priority', 'title', 'content_clean']
    sample = df[sample_cols].head(25).copy()
    sample['content_clean'] = sample['content_clean'].astype(str).str.slice(0, 500)
    category_summary = df.groupby(['category', 'sentiment']).size().reset_index(name='count').to_string(index=False)
    req_summary = req_df.to_string(index=False) if not req_df.empty else ''
    return f'''
아래는 삼성 갤럭시폰 VOC 분석 결과입니다.

[카테고리/감성 요약]
{category_summary}

[규칙 기반 요구사항 초안]
{req_summary}

[VOC 샘플]
{sample.to_string(index=False)}

다음 형식으로 보완된 요구사항명세서 섹션을 작성하세요.

## LLM 보완 요약
- 핵심 사용자 불만 Top 5
- 제품 리스크 Top 5
- 기능 요구사항 Top 10
- 비기능 요구사항 Top 5
- 우선순위 재조정 의견
- 다음 조사 필요 데이터

조건:
- 추상적인 표현보다 구현 가능한 요구사항으로 작성
- 각 요구사항은 '해야 한다' 문장으로 작성
- 중복 요구사항은 병합
- 한국어로 작성
'''
