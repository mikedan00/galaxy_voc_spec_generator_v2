from dataclasses import asdict
import pandas as pd
import streamlit as st

from src.collectors import collect_voc
from src.processor import process_items
from src.spec_generator import rule_based_requirements, generate_markdown_spec, markdown_to_html
from src.storage import save_dataframe, save_text, OUTPUT_DIR
from src.config import CONFIG
from src.llm_engine import get_engine, make_llm_prompt

st.set_page_config(page_title='Galaxy VOC 요구사항명세서 생성기', page_icon='📱', layout='wide')
st.title('📱 Galaxy VOC → 요구사항명세서 자동 생성기')
st.caption('삼성멤버스/인터넷 공개 VOC/CSV 데이터를 수집·분석하고, 선택적으로 Hugging Face API Gemma 4 26B-A4B로 보완합니다.')

with st.sidebar:
    st.header('수집 설정')
    keywords_text = st.text_area('검색 키워드', value='갤럭시 S25 발열 배터리 카메라 One UI\n갤럭시 업데이트 오류 배터리\nGalaxy S Ultra 카메라 셔터랙 발열', height=160)
    use_samsung = st.checkbox('삼성멤버스 공개 검색 사용', value=True)
    use_web = st.checkbox('인터넷 공개 검색 사용', value=True)
    max_pages = st.slider('소스별 최대 페이지/묶음', 1, 10, int(CONFIG.max_pages_per_source))

    st.divider()
    st.header('LLM 엔진')
    options = [
        'OFF - 규칙 기반만 사용',
        'Ollama - 로컬 Ollama 사용',
        'Gemma 4 E2B Local - 모델 다운로드 후 로컬 실행',
        'Hugging Face API - Gemma 4 26B-A4B',
    ]
    index_map = {'off': 0, 'ollama': 1, 'gemma4': 2, 'hf_api': 3}
    llm_option = st.selectbox('LLM 사용', options, index=index_map.get(CONFIG.llm_engine, 0))
    engine_name = 'off'
    if llm_option.startswith('Ollama'):
        engine_name = 'ollama'
    elif llm_option.startswith('Gemma'):
        engine_name = 'gemma4'
    elif llm_option.startswith('Hugging'):
        engine_name = 'hf_api'

    run_llm = st.checkbox('요구사항명세서에 LLM 보완 섹션 추가', value=(engine_name != 'off'))

    if engine_name == 'hf_api':
        st.info('모델을 다운로드하지 않고 Hugging Face API를 호출합니다. HF_TOKEN이 필요합니다.')
        st.code('''LLM_ENGINE=hf_api\nHF_TOKEN=hf_xxxxxxxxxxxxxxxxx\nHF_MODEL_ID=google/gemma-4-26B-A4B-it''', language='env')
    elif engine_name == 'gemma4':
        st.warning('로컬 Gemma는 PC에 모델을 다운로드합니다. HF API 방식이 더 가볍습니다.')
        st.code('pip install -r requirements-local-llm.txt\nhuggingface-cli login', language='powershell')
    elif engine_name == 'ollama':
        st.info('Ollama 서버가 켜져 있어야 합니다. 예: ollama run llama3.1:8b')

    st.divider()
    st.write('출력 폴더:', str(OUTPUT_DIR.resolve()))

uploaded = st.file_uploader('선택: 기존 VOC CSV/Excel 업로드', type=['csv', 'xlsx'])

def load_uploaded(file):
    if file is None:
        return []
    if file.name.endswith('.xlsx'):
        df = pd.read_excel(file)
    else:
        try:
            df = pd.read_csv(file, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(file, encoding='cp949')
    title_col = next((c for c in df.columns if c.lower() in ['title', '제목', 'subject']), None)
    content_col = next((c for c in df.columns if c.lower() in ['content', '본문', '내용', 'voc', 'review', '리뷰']), None)
    url_col = next((c for c in df.columns if c.lower() in ['url', 'link', '링크']), None)
    source_col = next((c for c in df.columns if c.lower() in ['source', '출처']), None)
    items = []
    for _, r in df.iterrows():
        title = str(r.get(title_col, '')) if title_col else ''
        content = str(r.get(content_col, '')) if content_col else ' '.join([str(x) for x in r.values])
        url = str(r.get(url_col, '')) if url_col else ''
        source = str(r.get(source_col, 'Uploaded')) if source_col else 'Uploaded'
        items.append({'source': source, 'title': title[:200], 'url': url, 'content': content, 'keyword': 'uploaded'})
    return items

if st.button('1) VOC 수집/분석 실행', type='primary', use_container_width=True):
    keywords = [x.strip() for x in keywords_text.splitlines() if x.strip()]
    all_dicts = []
    with st.spinner('VOC 수집 중입니다. 공개 페이지에만 접근하며 요청 간 지연을 둡니다.'):
        all_dicts.extend(load_uploaded(uploaded))
        if keywords and (use_samsung or use_web):
            collected = collect_voc(keywords=keywords, use_samsung=use_samsung, use_web=use_web, max_pages=max_pages)
            all_dicts.extend([asdict(x) for x in collected])
    raw_df = pd.DataFrame(all_dicts)
    if raw_df.empty:
        st.warning('수집된 데이터가 없습니다. 키워드 또는 업로드 파일을 확인하세요.')
        st.stop()
    clean_df = process_items(all_dicts)
    req_df = rule_based_requirements(clean_df)

    llm_section = ''
    if run_llm and engine_name != 'off':
        with st.spinner(f'{engine_name} 엔진으로 요구사항명세서 보완 분석 중입니다.'):
            llm_section = get_engine(engine_name).generate(make_llm_prompt(clean_df, req_df))

    md = generate_markdown_spec(clean_df, req_df, llm_section=llm_section)
    html = markdown_to_html(md)
    save_dataframe(raw_df, 'voc_raw.csv')
    save_dataframe(clean_df, 'voc_clean.csv')
    save_dataframe(req_df, 'requirements_table.xlsx')
    save_text(md, 'requirements_spec.md')
    save_text(html, 'requirements_spec.html')

    st.success('요구사항명세서 생성 완료')
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Raw VOC', len(raw_df))
    m2.metric('Clean VOC', len(clean_df))
    m3.metric('요구사항', len(req_df))
    m4.metric('부정/개선 VOC', int((clean_df['sentiment'] == '부정/개선요청').sum()))
    st.subheader('카테고리별 VOC')
    st.bar_chart(clean_df['category'].value_counts())
    st.subheader('요구사항 테이블')
    st.dataframe(req_df, use_container_width=True)
    if llm_section:
        st.subheader('LLM 보완 분석')
        st.markdown(llm_section)
    st.subheader('VOC 분석 데이터')
    st.dataframe(clean_df[['source', 'category', 'sentiment', 'priority', 'title', 'url', 'keyword']].head(200), use_container_width=True)
    st.subheader('생성된 요구사항명세서 미리보기')
    st.markdown(md)
    st.download_button('requirements_spec.md 다운로드', data=md.encode('utf-8-sig'), file_name='requirements_spec.md')
    st.download_button('requirements_spec.html 다운로드', data=html.encode('utf-8-sig'), file_name='requirements_spec.html')
else:
    st.info('왼쪽에서 키워드와 LLM 엔진을 선택한 뒤 `VOC 수집/분석 실행`을 누르세요.')
