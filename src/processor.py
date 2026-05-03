import re
from typing import List, Dict
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

VOC_CATEGORIES = {
    '배터리/충전': ['배터리', '충전', '발열', '방전', '전력', '소모', '고속충전', '무선충전'],
    '성능/발열': ['느림', '렉', '버벅', '성능', '발열', '스로틀링', '게임', '프레임'],
    '카메라': ['카메라', '사진', '동영상', '줌', '셔터', '초점', '야간', 'HDR', '색감'],
    '디스플레이': ['화면', '디스플레이', '밝기', '번인', '주사율', '터치', '색감', '플리커'],
    '통신/네트워크': ['와이파이', 'Wi-Fi', 'LTE', '5G', '통화', '문자', '블루투스', 'GPS', 'NFC'],
    'One UI/소프트웨어': ['One UI', '업데이트', '앱', '오류', '버그', '알림', '위젯', '설정'],
    '디자인/내구성': ['무게', '두께', '힌지', '주름', '스크래치', '케이스', '방수', '내구'],
    '삼성서비스/AS': ['서비스센터', '수리', '교환', '환불', '보증', '상담', '고객센터'],
    'AI/부가기능': ['AI', '갤럭시 AI', '통역', '서클', '검색', '빅스비', '음성', '노트'],
}

SENTIMENT_NEG = ['불편', '문제', '오류', '안됨', '안 돼', '느림', '나쁨', '짜증', '실망', '고장', '불량', '발열', '방전', '끊김']
SENTIMENT_POS = ['좋다', '만족', '개선', '편리', '빠르', '깔끔', '추천', '잘됨', '좋아']

def normalize_text(text: str) -> str:
    text = str(text or '')
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'[\r\n\t]+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def classify_category(text: str) -> str:
    scores = {}
    lower = text.lower()
    for cat, kws in VOC_CATEGORIES.items():
        scores[cat] = sum(lower.count(kw.lower()) for kw in kws)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else '기타'

def estimate_sentiment(text: str) -> str:
    neg = sum(text.count(w) for w in SENTIMENT_NEG)
    pos = sum(text.count(w) for w in SENTIMENT_POS)
    if neg > pos and neg >= 1:
        return '부정/개선요청'
    if pos > neg and pos >= 1:
        return '긍정/만족'
    return '중립/정보공유'

def estimate_priority(row) -> str:
    text = row.get('content_clean', '')
    category = row.get('category', '')
    high_words = ['먹통', '꺼짐', '발열', '폭발', '통화불가', '데이터', '결제', '보안', '개인정보', '업데이트 후']
    if any(w in text for w in high_words):
        return 'P1-긴급'
    if row.get('sentiment') == '부정/개선요청' and category in ['배터리/충전', '성능/발열', '통신/네트워크', 'One UI/소프트웨어']:
        return 'P2-높음'
    return 'P3-보통'

def extract_keywords(texts: List[str], top_n: int = 20) -> List[str]:
    texts = [normalize_text(t) for t in texts if len(normalize_text(t)) > 5]
    if not texts:
        return []
    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), token_pattern=r'(?u)\b[가-힣A-Za-z0-9][가-힣A-Za-z0-9\+\-]{1,}\b', stop_words=['삼성','갤럭시','전자','합니다','있습니다','그리고','그런데'])
    try:
        X = vectorizer.fit_transform(texts)
        scores = np.asarray(X.mean(axis=0)).ravel()
        terms = np.array(vectorizer.get_feature_names_out())
        idx = scores.argsort()[::-1][:top_n]
        return terms[idx].tolist()
    except Exception:
        return []

def process_items(items: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(items)
    if df.empty:
        return pd.DataFrame(columns=['source', 'title', 'url', 'content', 'keyword', 'content_clean', 'category', 'sentiment', 'priority'])
    for col in ['source', 'title', 'url', 'content', 'keyword']:
        if col not in df.columns:
            df[col] = ''
    df['content_clean'] = df['content'].map(normalize_text)
    df['title_clean'] = df['title'].map(normalize_text)
    df['combined'] = (df['title_clean'] + ' ' + df['content_clean']).str.slice(0, 8000)
    df['category'] = df['combined'].map(classify_category)
    df['sentiment'] = df['combined'].map(estimate_sentiment)
    df['priority'] = df.apply(estimate_priority, axis=1)
    df = df.drop_duplicates(subset=['title_clean', 'url'], keep='first')
    return df
