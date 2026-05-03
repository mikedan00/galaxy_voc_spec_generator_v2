import re
import time
import hashlib
from dataclasses import dataclass
from typing import List, Optional
from urllib.parse import quote_plus, urlparse

import requests
from bs4 import BeautifulSoup
import trafilatura

try:
    from duckduckgo_search import DDGS
except Exception:
    DDGS = None

from .config import CONFIG

@dataclass
class VOCItem:
    source: str
    title: str
    url: str
    content: str
    date_text: str = ''
    author: str = ''
    keyword: str = ''

    @property
    def uid(self) -> str:
        raw = f'{self.source}|{self.title}|{self.url}|{self.content[:300]}'
        return hashlib.sha256(raw.encode('utf-8', errors='ignore')).hexdigest()[:16]

class BaseCollector:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': CONFIG.user_agent,
            'Accept-Language': 'ko-KR,ko;q=0.9,en;q=0.8',
        })

    def _get(self, url: str, timeout: int = 15) -> Optional[str]:
        try:
            time.sleep(CONFIG.crawl_delay_sec)
            r = self.session.get(url, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception:
            return None

    def _extract_text(self, html: str, url: str = '') -> str:
        try:
            txt = trafilatura.extract(html, url=url, include_comments=False, include_tables=False)
            if txt:
                return re.sub(r'\s+', ' ', txt).strip()
        except Exception:
            pass
        soup = BeautifulSoup(html, 'lxml')
        for tag in soup(['script', 'style', 'noscript']):
            tag.decompose()
        return re.sub(r'\s+', ' ', soup.get_text(' ')).strip()

class SamsungMembersCollector(BaseCollector):
    BASE = 'https://r1.community.samsung.com'

    def search(self, keyword: str, max_pages: int = 3) -> List[VOCItem]:
        items: List[VOCItem] = []
        for page in range(1, max_pages + 1):
            url = f'{self.BASE}/t5/forums/searchpage/tab/message?q={quote_plus(keyword)}&page={page}'
            html = self._get(url)
            if not html:
                continue
            soup = BeautifulSoup(html, 'lxml')
            links = []
            for a in soup.find_all('a', href=True):
                href = a['href']
                text = a.get_text(' ', strip=True)
                if not text or len(text) < 4:
                    continue
                if '/t5/' in href and not any(x in href for x in ['/searchpage', '/ct-p/']):
                    full = href if href.startswith('http') else self.BASE + href
                    links.append((text, full))
            seen = set()
            for title, link in links[:20]:
                if link in seen:
                    continue
                seen.add(link)
                post_html = self._get(link)
                if not post_html:
                    continue
                content = self._extract_text(post_html, link)
                if len(content) < 80:
                    continue
                items.append(VOCItem('Samsung Members', title[:200], link, content[:6000], keyword=keyword))
        return items

class WebSearchCollector(BaseCollector):
    def search(self, keyword: str, max_results: int = 30) -> List[VOCItem]:
        items: List[VOCItem] = []
        if DDGS is None:
            return items
        query = f'{keyword} 갤럭시 삼성전자 스마트폰 VOC 불편 오류 개선 후기'
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, region='kr-kr', safesearch='moderate', max_results=max_results))
        except Exception:
            results = []
        for r in results:
            title = r.get('title', '') or ''
            url = r.get('href', '') or r.get('url', '') or ''
            body = r.get('body', '') or ''
            if not url:
                continue
            domain = urlparse(url).netloc.lower()
            if any(block in domain for block in ['youtube.com', 'youtu.be', 'instagram.com', 'tiktok.com']):
                continue
            html = self._get(url)
            content = self._extract_text(html, url) if html else body
            content = content or body
            if len(content) < 80:
                content = f'{title}. {body}'
            items.append(VOCItem(f'Web:{domain}', title[:200], url, content[:6000], keyword=keyword))
        return items

def collect_voc(keywords: List[str], use_samsung=True, use_web=True, max_pages=3) -> List[VOCItem]:
    all_items: List[VOCItem] = []
    sm = SamsungMembersCollector()
    web = WebSearchCollector()
    for kw in keywords:
        kw = kw.strip()
        if not kw:
            continue
        if use_samsung:
            all_items.extend(sm.search(kw, max_pages=max_pages))
        if use_web:
            all_items.extend(web.search(kw, max_results=max_pages * 10))
    dedup = {}
    for item in all_items:
        dedup[item.uid] = item
    return list(dedup.values())
