import argparse
import json

from openai import APIError
from tqdm import tqdm

from common import (
    ARTICLE_TEMPLATE,
    CHECKPOINT_DIR,
    ENGLISH_ARTICLE_TEMPLATE,
    ENGLISH_PROMPT_TEMPLATE,
    ENGLISH_SOURCE_IDS,
    ENGLISH_TAGS,
    MODEL,
    PROMPT_TEMPLATE,
    REASONING_EFFORT,
    TAGS,
    THINKING_ENABLED,
    deepseek_client,
    existing_short_checkpoint,
    parse_date_range_args,
    parse_json_reply,
    print_cost_estimate,
    save_checkpoint,
    short_input_hash,
)


# 每篇约 300 个中文字或 150 个英文词的摘要及其他 JSON 字段。
RESPONSE_TOKENS = 240


def _build_messages(news, title="", *, english=False):
    template = ENGLISH_PROMPT_TEMPLATE if english else PROMPT_TEMPLATE
    article_template = ENGLISH_ARTICLE_TEMPLATE if english else ARTICLE_TEMPLATE
    tags = list(ENGLISH_TAGS) if english else TAGS
    return [
        {"role": "system", "content": template.format(tags=json.dumps(tags, ensure_ascii=False))},
        {"role": "user", "content": article_template.format(title=json.dumps(title, ensure_ascii=False), news=news)},
    ]


def parse_model_response(response):
    data = parse_json_reply(response)
    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("模型返回空摘要")
    return data


def short(content, title="", *, english=False):
    """返回 (摘要, 标签, 可选的新标题)。"""
    options = {}
    if THINKING_ENABLED and REASONING_EFFORT is not None:
        options["reasoning_effort"] = REASONING_EFFORT
    thinking_mode = "enabled" if THINKING_ENABLED else "disabled"
    messages = _build_messages(content, title or "", english=english)
    client = deepseek_client()
    for attempt in range(2):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": thinking_mode}},
            **options,
        )
        try:
            data = parse_model_response(resp)
            break
        except ValueError:
            if attempt == 1:
                raise
            if english:
                messages[0]["content"] += "\nReturn a single valid JSON object with the requested fields."
            else:
                messages[0]["content"] += "\n回复必须是一个完整的 JSON 对象，JSON 前后不要加任何文字。"

    summary = data["summary"].strip()
    tag = data.get("tag")
    tag = tag.strip() if isinstance(tag, str) else None
    if english and tag:
        tag = ENGLISH_TAGS.get(tag.lower(), tag)
    if tag not in TAGS:
        tag = "其他"
    new_title = data.get("new_title")
    if isinstance(title, str) and title.strip() and isinstance(new_title, str):
        new_title = " ".join(new_title.split()) or None
    else:
        new_title = None
    return summary, tag, new_title


def summarize_day(day, checkpoint_dir=CHECKPOINT_DIR, *, estimate_only=False):
    checkpoint = checkpoint_dir / f"{day.isoformat()}.json"
    with checkpoint.open(encoding="utf-8") as file:
        articles = json.load(file)
    if not isinstance(articles, list):
        raise ValueError(f"采集文件应包含新闻数组 {checkpoint}")
    tasks = []
    for index, article in enumerate(articles, start=1):
        if not isinstance(article, dict) or not isinstance(article.get("content"), str):
            raise ValueError(f"第 {index} 条缺少文本字段 content，文件 {checkpoint}")
        tasks.append((index, short_input_hash(article), article))

    destination = checkpoint_dir / f"{day.isoformat()}_short.json"
    previous = existing_short_checkpoint(checkpoint_dir, day)
    saved = {}
    if previous.exists():
        with previous.open(encoding="utf-8") as file:
            rows = json.load(file)
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"摘要文件应包含新闻数组 {previous}")
        saved = {row["input_sha256"]: row for row in rows if isinstance(row.get("input_sha256"), str)}

    pending = [
        (index, key, article)
        for index, key, article in tasks
        if key not in saved or "summary_error" in saved[key]
    ]
    reused = len(articles) - len(pending)
    if reused:
        print(f"已复用 {reused} 条落盘结果，剩余 {len(pending)} 条")
    billable = [article for _, _, article in pending if article["content"].strip()]
    print_cost_estimate(
        (
            _build_messages(
                article["content"], article.get("title") or "", english=article.get("source_id") in ENGLISH_SOURCE_IDS
            )
            for article in billable
        ),
        len(billable) * RESPONSE_TOKENS,
        effort=(REASONING_EFFORT or "high") if THINKING_ENABLED else None,
    )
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
                    summary, tag, new_title = short(
                        content, original_title or "", english=article.get("source_id") in ENGLISH_SOURCE_IDS
                    )
                except (APIError, ValueError) as error:
                    if getattr(error, "status_code", None) in {401, 402, 403, 404, 429}:
                        raise RuntimeError(f"摘要请求中止（{error}）") from error
                    result["summary_error"] = str(error)
                    tqdm.write(f"第 {index} 条摘要生成失败 {article.get('url', '')}（{error}）", file=progress.fp)
            if new_title:
                result["title"] = new_title
            result.update(original_title=original_title, summary=summary, tag=tag, input_sha256=key)
            saved[key] = result
            results = [saved[key] for _, key, _ in tasks if key in saved]
            save_checkpoint(checkpoint_dir, day, results, suffix="_short")

    results = [saved[key] for _, key, _ in tasks]
    if not pending:
        save_checkpoint(checkpoint_dir, day, results, suffix="_short")
    failed = sum("summary_error" in result for result in results)
    if failed:
        raise RuntimeError(f"已保存 {len(results)} 条至 {destination}，其中 {failed} 条摘要失败。重新运行可重试失败条目。")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description="将每日采集的新闻整理为摘要 JSON")
    parser.add_argument("--estimate-only", action="store_true", help="仅估算费用")
    args, days = parse_date_range_args(parser, argv)
    for day in days:
        if args.estimate_only:
            print(f"[COST] 摘要费用估算 {day}")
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
