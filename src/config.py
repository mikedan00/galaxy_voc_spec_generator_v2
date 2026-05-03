from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

def _secret_or_env(name: str, default: str = '') -> str:
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)

def _bool(name: str, default: str = 'false') -> bool:
    return _secret_or_env(name, default).lower() in ['1', 'true', 'yes', 'y', 'on']

@dataclass
class AppConfig:
    crawl_delay_sec: float = float(_secret_or_env('CRAWL_DELAY_SEC', '1.5'))
    max_pages_per_source: int = int(_secret_or_env('MAX_PAGES_PER_SOURCE', '3'))
    user_agent: str = _secret_or_env('USER_AGENT', 'GalaxyVOCSpecBot/0.3 (+local research)')

    llm_engine: str = _secret_or_env('LLM_ENGINE', 'off').lower()

    ollama_base_url: str = _secret_or_env('OLLAMA_BASE_URL', 'http://localhost:11434')
    ollama_model: str = _secret_or_env('OLLAMA_MODEL', 'llama3.1:8b')

    gemma4_model_id: str = _secret_or_env('GEMMA4_MODEL_ID', 'google/gemma-4-E2B-it')
    gemma4_max_new_tokens: int = int(_secret_or_env('GEMMA4_MAX_NEW_TOKENS', '1024'))
    gemma4_enable_thinking: bool = _bool('GEMMA4_ENABLE_THINKING', 'false')

    hf_token: str = _secret_or_env('HF_TOKEN', '')
    hf_model_id: str = _secret_or_env('HF_MODEL_ID', 'google/gemma-4-26B-A4B-it')
    hf_max_tokens: int = int(_secret_or_env('HF_MAX_TOKENS', '1200'))
    hf_temperature: float = float(_secret_or_env('HF_TEMPERATURE', '0.2'))

CONFIG = AppConfig()
