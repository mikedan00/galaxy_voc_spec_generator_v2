import pandas as pd
from .processor import extract_keywords

def make_requirement_id(category: str, idx: int) -> str:
    prefix_map = {'배터리/충전':'BAT','성능/발열':'PERF','카메라':'CAM','디스플레이':'DISP','통신/네트워크':'NET','One UI/소프트웨어':'SW','디자인/내구성':'HW','삼성서비스/AS':'SVC','AI/부가기능':'AI','기타':'GEN'}
    return f"REQ-{prefix_map.get(category, 'GEN')}-{idx:03d}"

def rule_based_requirements(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if df.empty:
        return pd.DataFrame()
    templates = {
        '배터리/충전': ('사용자는 장시간 사용 중에도 배터리 소모와 발열을 예측 가능하게 관리하고 싶다.', '시스템은 앱별 전력 사용, 발열 상태, 충전 속도 저하 원인을 진단하고 개선 액션을 제안해야 한다.', '배터리 이상 소모 감지 시 원인 앱/설정/최근 업데이트 영향을 3단계 이내에서 확인할 수 있어야 한다.'),
        '성능/발열': ('사용자는 게임, 카메라, 멀티태스킹 상황에서도 끊김과 과열 없이 안정적으로 사용하고 싶다.', '시스템은 고부하 상황에서 성능 저하 원인을 표시하고 성능/온도/배터리 우선 모드를 선택할 수 있게 해야 한다.', '발열 또는 프레임 저하가 반복될 때 자동 진단 리포트와 권장 설정을 제공해야 한다.'),
        '카메라': ('사용자는 다양한 조명과 움직임 상황에서 빠르고 선명한 사진/영상을 얻고 싶다.', '카메라 앱은 초점 실패, 셔터랙, 색감 불만을 줄이기 위한 자동 보정과 사용자 조정 옵션을 제공해야 한다.', '촬영 실패 원인을 카메라 앱 내 도움말 또는 진단 메뉴에서 확인할 수 있어야 한다.'),
        '디스플레이': ('사용자는 화면 밝기, 색감, 터치, 주사율이 상황에 맞게 안정적으로 동작하길 원한다.', '시스템은 화면 관련 이상 증상을 자동 감지하고 밝기/색상/터치 민감도/주사율 설정을 쉽게 조정하게 해야 한다.', '화면 관련 설정은 2단계 이내 접근 가능해야 하며 변경 전후 차이를 미리보기로 제공해야 한다.'),
        '통신/네트워크': ('사용자는 통화, 데이터, Wi-Fi, 블루투스, GPS가 끊김 없이 연결되길 원한다.', '시스템은 네트워크 장애 발생 시 원인 후보를 자동 분류하고 초기화/재연결/설정 변경을 안내해야 한다.', '연결 장애 진단은 30초 이내 완료되고 실행 가능한 조치 목록을 제공해야 한다.'),
        'One UI/소프트웨어': ('사용자는 업데이트 이후에도 기존 사용 흐름이 깨지지 않고 오류가 빠르게 수정되길 원한다.', 'One UI는 업데이트 후 주요 앱/설정/알림/배터리 동작 변경점을 명확히 안내하고 완화 옵션을 제공해야 한다.', '업데이트 후 자주 발생하는 오류는 진단 메뉴에서 자동 수집되어 해결 가이드와 연결되어야 한다.'),
        'AI/부가기능': ('사용자는 갤럭시 AI 기능이 실제 사용 맥락에서 빠르고 정확하게 동작하길 원한다.', 'AI 기능은 사용 시점, 지원 앱, 개인정보 처리 범위, 오프라인 가능 여부를 명확히 표시해야 한다.', 'AI 기능 실행 전후 결과를 사용자가 쉽게 수정·되돌리기 할 수 있어야 한다.'),
        '삼성서비스/AS': ('사용자는 문제 발생 시 원인 확인, 수리 가능 여부, 비용, 처리 기간을 빠르게 알고 싶다.', '서비스 앱은 증상 기반 자가진단, 예상 수리비, 예약 가능 센터, 보증 여부를 통합 제공해야 한다.', '자가진단 결과에서 서비스센터 예약까지 3단계 이내로 연결되어야 한다.'),
    }
    req_idx = 1
    for category, g in df.groupby('category'):
        keywords = extract_keywords(g['combined'].tolist(), top_n=10)
        neg_count = int((g['sentiment'] == '부정/개선요청').sum())
        total = int(len(g))
        p1 = int((g['priority'] == 'P1-긴급').sum())
        p2 = int((g['priority'] == 'P2-높음').sum())
        user_need, func_req, acceptance = templates.get(category, (f'사용자는 {category} 관련 불편을 줄이고 명확한 해결 방법을 원한다.', f'시스템은 {category} 관련 VOC를 분류하고 원인/해결책/개선 요청을 구조화해 제공해야 한다.', '동일 유형의 VOC가 반복될 경우 우선순위와 영향 범위를 자동으로 표시해야 한다.'))
        priority = 'P1' if p1 > 0 else ('P2' if p2 > 0 or neg_count / max(total, 1) >= 0.5 else 'P3')
        rows.append({'requirement_id': make_requirement_id(category, req_idx), 'category': category, 'priority': priority, 'voc_count': total, 'negative_count': neg_count, 'keywords': ', '.join(keywords), 'user_need': user_need, 'functional_requirement': func_req, 'non_functional_requirement': '진단 결과는 사용자 개인정보를 최소 수집해야 하며, 3초 이내 주요 요약을 표시해야 한다.', 'acceptance_criteria': acceptance, 'source_examples': '\n'.join(g['url'].dropna().astype(str).head(5).tolist())})
        req_idx += 1
    return pd.DataFrame(rows)

def generate_markdown_spec(df: pd.DataFrame, req_df: pd.DataFrame, llm_section: str = '', title: str = '갤럭시폰 VOC 기반 요구사항명세서') -> str:
    if df.empty:
        return f'# {title}\n\n수집된 VOC가 없습니다. 키워드 또는 입력 데이터를 확인하세요.\n'
    md = []
    md.append(f'# {title}')
    md.append('')
    md.append('## 1. 문서 개요')
    md.append('- 목적: 삼성전자 갤럭시폰 관련 사용자 VOC를 분석하여 제품/서비스 개선 요구사항으로 구조화')
    md.append('- 범위: 삼성멤버스 커뮤니티 공개 글, 인터넷 공개 글, 사용자가 업로드한 VOC 데이터')
    md.append('- 산출물: VOC 요약, 문제 카테고리, 우선순위, 기능 요구사항, 비기능 요구사항, 인수 기준')
    md.append('')
    md.append('## 2. VOC 수집 요약')
    md.append(f'- 총 VOC 건수: **{len(df)}건**')
    md.append(f"- 주요 키워드: {', '.join(extract_keywords(df['combined'].tolist(), top_n=25))}")
    md.append('')
    md.append('### 2.1 카테고리별 분포')
    md.append('| 카테고리 | 건수 |')
    md.append('|---|---:|')
    for k, v in df['category'].value_counts().items():
        md.append(f'| {k} | {v} |')
    md.append('')
    md.append('### 2.2 감성/의도 분포')
    md.append('| 감성/의도 | 건수 |')
    md.append('|---|---:|')
    for k, v in df['sentiment'].value_counts().items():
        md.append(f'| {k} | {v} |')
    md.append('')
    md.append('### 2.3 우선순위 분포')
    md.append('| 우선순위 | 건수 |')
    md.append('|---|---:|')
    for k, v in df['priority'].value_counts().items():
        md.append(f'| {k} | {v} |')
    md.append('')
    md.append('## 3. 요구사항 목록')
    md.append('| ID | 카테고리 | 우선순위 | VOC | 사용자 요구 | 기능 요구사항 | 인수 기준 |')
    md.append('|---|---|---|---:|---|---|---|')
    for _, r in req_df.iterrows():
        md.append(f"| {r['requirement_id']} | {r['category']} | {r['priority']} | {r['voc_count']} | {r['user_need']} | {r['functional_requirement']} | {r['acceptance_criteria']} |")
    md.append('')
    md.append('## 4. 상세 요구사항')
    for _, r in req_df.iterrows():
        md.append(f"### {r['requirement_id']} {r['category']}")
        md.append(f"- 우선순위: **{r['priority']}**")
        md.append(f"- 관련 VOC 수: {r['voc_count']}건")
        md.append(f"- 부정/개선 요청 수: {r['negative_count']}건")
        md.append(f"- 주요 키워드: {r['keywords']}")
        md.append(f"- 사용자 요구: {r['user_need']}")
        md.append(f"- 기능 요구사항: {r['functional_requirement']}")
        md.append(f"- 비기능 요구사항: {r['non_functional_requirement']}")
        md.append(f"- 인수 기준: {r['acceptance_criteria']}")
        md.append('- 근거 URL 예시:')
        for url in str(r['source_examples']).splitlines():
            md.append(f'  - {url}')
        md.append('')
    md.append('## 5. VOC 원문 샘플')
    md.append('| 출처 | 카테고리 | 우선순위 | 제목 | URL |')
    md.append('|---|---|---|---|---|')
    for _, r in df[['source', 'category', 'priority', 'title', 'url']].head(30).iterrows():
        md.append(f"| {r['source']} | {r['category']} | {r['priority']} | {str(r['title'])[:80]} | {r['url']} |")
    if llm_section:
        md.append('')
        md.append('## 6. LLM 보완 분석')
        md.append(llm_section.strip())
    return '\n'.join(md)

def markdown_to_html(md: str) -> str:
    html = md.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    lines = []
    for line in html.splitlines():
        if line.startswith('# '):
            lines.append(f'<h1>{line[2:]}</h1>')
        elif line.startswith('## '):
            lines.append(f'<h2>{line[3:]}</h2>')
        elif line.startswith('### '):
            lines.append(f'<h3>{line[4:]}</h3>')
        elif line.startswith('- '):
            lines.append(f'<li>{line[2:]}</li>')
        elif line.strip() == '':
            lines.append('<br/>')
        else:
            lines.append(f'<p>{line}</p>')
    return """<!doctype html><html lang='ko'><head><meta charset='utf-8'/><title>Galaxy VOC Requirement Spec</title><style>body{font-family:Arial,'Malgun Gothic',sans-serif;line-height:1.55;margin:40px;max-width:1200px}h1,h2,h3{color:#111}p{margin:6px 0}li{margin:4px 0}</style></head><body>""" + '\n'.join(lines) + '</body></html>'
