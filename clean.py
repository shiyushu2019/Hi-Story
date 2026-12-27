import argparse
import json
import os
import re
from datetime import date, datetime, timedelta
from hashlib import sha256
from math import ceil

from openai import APIError, OpenAI
from tqdm import tqdm

from common import (
    BEIJING_TIME,
    CHECKPOINT_DIR,
    DEEPSEEK_PRICES,
    MODEL,
    PROMPT_TEMPLATE,
    REASONING_EFFORT,
    TAGS,
    THINKING,
    save_checkpoint,
)


# 每篇约 300 个中文字或 150 个英文词的摘要及其他 JSON 字段。
RESPONSE_TOKENS = 240
# 每篇额外思考 tokens 的预算假设。
THINKING_TOKENS = {"low": 300, "high": 700, "max": 2000}
EFFORT_ALIASES = {"minimal": "low", "medium": "high", "xhigh": "high", "ultra": "max"}
_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("环境变量 DEEPSEEK_API_KEY 未设置")
        _client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    return _client


def _build_prompt(news, title=""):
    """把原标题、正文和标签枚举填入提示词模板。"""
    return PROMPT_TEMPLATE.format(
        tags=json.dumps(TAGS, ensure_ascii=False),
        title=json.dumps(title, ensure_ascii=False),
        news=news,
    )


def parse_model_response(content):
    if not isinstance(content, str) or not content.strip():
        raise ValueError("模型返回空响应")

    text = content.lstrip("\ufeff \t\r\n")
    text = re.sub(r"\A```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    try:
        # 读取开头的 JSON 对象，容忍模型在对象后附带说明或代码围栏。
        data, _ = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"模型返回无效 JSON（{error}）") from error
    if not isinstance(data, dict):
        raise ValueError("模型返回的 JSON 不是对象")
    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("模型返回空摘要")
    return data


def short(content, title=""):
    """返回 (摘要, 标签, 可选的新标题)。"""
    options = {}
    if THINKING["thinking"]["type"] == "enabled" and REASONING_EFFORT is not None:
        options["reasoning_effort"] = REASONING_EFFORT
    prompt = _build_prompt(content, title or "")
    client = _get_client()
    for attempt in range(2):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            extra_body=THINKING,
            **options,
        )
        try:
            data = parse_model_response(resp.choices[0].message.content if resp.choices else None)
            break
        except ValueError:
            if attempt == 1:
                raise
            prompt += "\n回复必须是一个完整的 JSON 对象，JSON 前后不要加任何文字。"

    summary = data["summary"].strip()
    tag = data.get("tag")
    tag = tag.strip() if isinstance(tag, str) else None
    if tag not in TAGS:
        tag = "其他"
    new_title = data.get("new_title")
    if isinstance(title, str) and title.strip() and isinstance(new_title, str):
        new_title = " ".join(new_title.split()) or None
    else:
        new_title = None
    return summary, tag, new_title


def parse_date(value):
    try:
        day = date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError("日期须为 YYYY-MM-DD") from None
    if value != day.isoformat():
        raise argparse.ArgumentTypeError("日期须为 YYYY-MM-DD")
    return day


def print_cost_estimate(articles):
    pricing_model = "deepseek-flash" if MODEL == "deepseek-v4-flash" else MODEL
    prices = DEEPSEEK_PRICES.get(pricing_model)
    if prices is None:
        raise ValueError(f"common.py 中缺少模型 {MODEL} 的定价")

    input_tokens = 0
    for article in articles:
        prompt = _build_prompt(article["content"], article.get("title") or "")
        non_ascii = sum(not char.isascii() for char in prompt)
        # 中文字符约 0.6 token，英文字符约 0.3 token，另预留消息格式开销。
        input_tokens += ceil(0.3 * (len(prompt) + non_ascii)) + 12

    effort_label = "关闭"
    thinking_tokens = 0
    if THINKING["thinking"]["type"] == "enabled":
        effort = REASONING_EFFORT or "high"
        effort_label = EFFORT_ALIASES.get(effort, effort)
        if effort_label not in THINKING_TOKENS:
            raise ValueError(f"未知思考强度 {effort}")
        thinking_tokens = len(articles) * THINKING_TOKENS[effort_label]
    output_tokens = len(articles) * RESPONSE_TOKENS + thinking_tokens
    estimates = [
        f"{period} ¥{(input_tokens * rate['cache_miss'] + output_tokens * rate['output']) / 1_000_000:.4f}"
        for period, rate in prices.items()
    ]
    print(f"预计花费（{len(articles)} 次请求，思考 {effort_label}）  {' / '.join(estimates)}")
    print(f"预计输入 {input_tokens:,} tokens（按缓存未命中），输出 {output_tokens:,} tokens（含思考 {thinking_tokens:,}）", flush=True)


def summarize_day(day, checkpoint_dir=CHECKPOINT_DIR, *, estimate_only=False):
    checkpoint = checkpoint_dir / f"{day.isoformat()}.json"
    with checkpoint.open(encoding="utf-8") as file:
        articles = json.load(file)
    if not isinstance(articles, list):
        raise ValueError(f"采集文件应包含新闻数组 {checkpoint}")
    for index, article in enumerate(articles, start=1):
        if not isinstance(article, dict) or not isinstance(article.get("content"), str):
            raise ValueError(f"第 {index} 条缺少文本字段 content，文件 {checkpoint}")

    destination = checkpoint_dir / f"{day.isoformat()}_clean.json"
    saved = {}
    if destination.exists():
        with destination.open(encoding="utf-8") as file:
            rows = json.load(file)
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"摘要文件应包含新闻数组 {destination}")
        saved = {row["input_sha256"]: row for row in rows if isinstance(row.get("input_sha256"), str)}

    # 新闻或摘要设置变化后重新生成。思考关闭时，强度设置不影响结果。
    thinking_mode = THINKING["thinking"]["type"]
    effort = REASONING_EFFORT if thinking_mode == "enabled" else None
    settings = (MODEL, thinking_mode, effort, PROMPT_TEMPLATE, TAGS)
    keys = [
        sha256(json.dumps((settings, article), sort_keys=True).encode("utf-8")).hexdigest()
        for article in articles
    ]
    pending = [
        (index, key, article)
        for index, (key, article) in enumerate(zip(keys, articles), start=1)
        if key not in saved or "summary_error" in saved[key]
    ]
    reused = len(articles) - len(pending)
    if reused:
        print(f"已复用 {reused} 条落盘结果，剩余 {len(pending)} 条")
    print_cost_estimate([article for _, _, article in pending if article["content"].strip()])
    if estimate_only:
        return None

    with tqdm(pending, total=len(articles), initial=reused, desc=f"摘要 {day}", unit="条") as progress:
        for index, key, article in progress:
            result = article.copy()
            content = result.pop("content")
            result.pop("summary_error", None)
            original_title = article.get("title")
            summary, tag, new_title = None, None, None
            if content.strip():
                try:
                    summary, tag, new_title = short(content, original_title or "")
                except (APIError, ValueError) as error:
                    if getattr(error, "status_code", None) in {401, 402, 403, 404, 429}:
                        raise RuntimeError(f"摘要请求中止（{error}）") from error
                    result["summary_error"] = str(error)
                    tqdm.write(f"第 {index} 条摘要生成失败 {article.get('url', '')}（{error}）", file=progress.fp)
            if new_title:
                result["title"] = new_title
            result.update(original_title=original_title, summary=summary, tag=tag, input_sha256=key)
            saved[key] = result
            save_checkpoint(checkpoint_dir, day, [saved[k] for k in keys if k in saved], suffix="_clean")

    results = [saved[key] for key in keys]
    if not pending:
        save_checkpoint(checkpoint_dir, day, results, suffix="_clean")
    failed = sum("summary_error" in result for result in results)
    if failed:
        raise RuntimeError(f"已保存 {len(results)} 条至 {destination}，其中 {failed} 条摘要失败。重新运行可重试失败条目。")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description="将每日采集的新闻整理为摘要 JSON")
    parser.add_argument("--date", type=parse_date, metavar="YYYY-MM-DD", help="处理日期，默认北京时间昨天")
    parser.add_argument("--estimate-only", action="store_true", help="仅估算费用")
    args = parser.parse_args(argv)
    day = args.date or (datetime.now(BEIJING_TIME).date() - timedelta(days=1))
    destination = summarize_day(day, estimate_only=args.estimate_only)
    if destination is not None:
        print(f"已保存摘要至 {destination}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("已中断，重新运行可从已保存的摘要继续。") from None
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
