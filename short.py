import argparse
import json

from openai import APIError
from tqdm import tqdm

from common import (
    ARTICLE_REASONING_EFFORT,
    ARTICLE_TEMPLATE,
    CHECKPOINT_DIR,
    CONTEXT_BUDGET,
    DEFAULT_MAX_OUTPUT_TOKENS,
    ENGLISH_ARTICLE_TEMPLATE,
    ENGLISH_PROMPT_TEMPLATE,
    ENGLISH_SOURCE_IDS,
    ENGLISH_TAGS,
    PROMPT_TEMPLATE,
    TAGS,
    deepseek_client,
    existing_short_checkpoint,
    json_sha256,
    load_articles,
    normalize_tag,
    parse_date_range_args,
    print_cost_estimate,
    request_model_json,
    save_checkpoint,
    short_input_hash,
)


# 每篇约 300 个中文字或 150 个英文词的摘要及其他 JSON 字段。
RESPONSE_TOKENS = 240


def summary_input(news, title="", *, english=False):
    # 只裁剪超长正文，保留首尾并给标题和提示词留出余量。
    budget = CONTEXT_BUDGET - DEFAULT_MAX_OUTPUT_TOKENS - 8192
    encoded = news.encode("utf-8")
    if len(encoded) > budget:
        tail = budget // 4
        beginning = encoded[:budget - tail].decode("utf-8", errors="ignore")
        ending = encoded[-tail:].decode("utf-8", errors="ignore")
        news = f"{beginning}\n[…]\n{ending}"
    template = ENGLISH_PROMPT_TEMPLATE if english else PROMPT_TEMPLATE
    article_template = ENGLISH_ARTICLE_TEMPLATE if english else ARTICLE_TEMPLATE
    tags = list(ENGLISH_TAGS) if english else TAGS
    prompt = template.format(tags=json.dumps(tags, ensure_ascii=False))
    material = article_template.format(title=json.dumps(title, ensure_ascii=False), news=news)
    return prompt, material


def validate_summary(data):
    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("模型返回空摘要")
    return data


def short(content, title="", *, english=False):
    """返回 (摘要, 标签, 可选的新标题)。"""
    prompt, material = summary_input(content, title or "", english=english)
    data = request_model_json(
        deepseek_client(), prompt, material, validate_summary,
        label="摘要", effort=ARTICLE_REASONING_EFFORT, english=english,
    )
    new_title = data.get("new_title")
    if isinstance(title, str) and title.strip() and isinstance(new_title, str):
        new_title = " ".join(new_title.split()) or None
    else:
        new_title = None
    return data["summary"].strip(), normalize_tag(data.get("tag")), new_title


def summarize_day(day, checkpoint_dir=CHECKPOINT_DIR, *, estimate_only=False):
    checkpoint = checkpoint_dir / f"{day.isoformat()}.json"
    articles = load_articles(checkpoint)
    destination = checkpoint_dir / f"{day.isoformat()}_short.json"
    previous = existing_short_checkpoint(checkpoint_dir, day)
    saved = {}
    if previous.exists():
        saved = {
            row["input_sha256"]: row
            for row in load_articles(previous)
            if isinstance(row.get("input_sha256"), str)
        }

    keys = []
    pending = []
    for index, article in enumerate(articles, start=1):
        if not isinstance(article.get("content"), str):
            raise ValueError(f"第 {index} 条缺少文本字段 content，文件 {checkpoint}")
        key = short_input_hash(article)
        keys.append(key)
        cached = saved.get(key)
        if cached is None or "summary_error" in cached:
            pending.append((index, key, article))
        elif "source_sha256" not in cached:
            cached["source_sha256"] = json_sha256(article)
    reused = len(articles) - len(pending)
    if reused:
        print(f"已复用 {reused} 条落盘结果，剩余 {len(pending)} 条")
    billable = [article for _, _, article in pending if article["content"].strip()]
    print_cost_estimate(
        (
            summary_input(
                article["content"], article.get("title") or "", english=article.get("source_id") in ENGLISH_SOURCE_IDS
            )
            for article in billable
        ),
        len(billable) * RESPONSE_TOKENS,
        effort=ARTICLE_REASONING_EFFORT,
        max_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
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
                except (APIError, EOFError, OverflowError, ValueError) as error:
                    if getattr(error, "status_code", None) in {401, 402, 403, 404, 429}:
                        raise RuntimeError(f"摘要请求中止（{error}）") from error
                    result["summary_error"] = str(error)
                    tqdm.write(f"第 {index} 条摘要生成失败 {article.get('url', '')}（{error}）", file=progress.fp)
            if new_title:
                result["title"] = new_title
            result.update(
                original_title=original_title, summary=summary, tag=tag,
                input_sha256=key, source_sha256=json_sha256(article),
            )
            saved[key] = result
            results = [saved[key] for key in keys if key in saved]
            save_checkpoint(checkpoint_dir, day, results, suffix="_short")

    results = [saved[key] for key in keys]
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
