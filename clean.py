import json
import os
from openai import OpenAI
from common import MODEL, PROMPT_TEMPLATE, REASONING_EFFORT, THINKING, TAGS
_client = None

def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("环境变量 DEEPSEEK_API_KEY 未设置")
        _client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    return _client

def _build_prompt(news):
    """把新闻和标签枚举填入提示词模板。"""
    return PROMPT_TEMPLATE.format(
        tags=json.dumps(TAGS, ensure_ascii=False),
        news=news,
    )

def short(string):
    """输入一条新闻文本，返回 (约300字摘要, 新闻标签)。"""
    resp = _get_client().chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": _build_prompt(string)}],
        response_format={"type": "json_object"},
        reasoning_effort=REASONING_EFFORT,
        extra_body=THINKING,
    )

    data = json.loads(resp.choices[0].message.content)
    summary = data.get("summary", "").strip()
    tag = data.get("tag", "").strip()
    if tag not in TAGS:
        tag = "其他"
    return summary, tag
