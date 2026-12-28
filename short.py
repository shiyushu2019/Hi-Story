import argparse
import json
import logging

from openai import APIError
from tqdm import tqdm

from common import (
    ARTICLE_REASONING_EFFORT,
    CHECKPOINT_DIR,
    CONTEXT_BUDGET,
    DEFAULT_MAX_OUTPUT_TOKENS,
    ENGLISH_SOURCE_IDS,
    ENGLISH_TAGS,
    TAGS,
    deepseek_client,
    existing_short_checkpoint,
    json_sha256,
    load_articles,
    normalize_tag,
    parse_date_range_args,
    print_cost_estimate,
    request_model_json,
    run_log,
    save_checkpoint,
    short_input_hash,
)
from prompt import (
    ARTICLE_TEMPLATE,
    BRIEF_PROMPT,
    ENGLISH_ARTICLE_TEMPLATE,
    ENGLISH_BRIEF_PROMPT,
    ENGLISH_PROMPT_TEMPLATE,
    PROMPT_TEMPLATE,
)


log = logging.getLogger("hi_story.short")


# 完整摘要、一句话和其他 JSON 字段。
RESPONSE_TOKENS = 320


def summary_input(news, title="", *, english=False):
    # 只裁剪超长正文，保留首尾；再给提示词、标题和消息格式留约 8 KB。
    budget = CONTEXT_BUDGET - DEFAULT_MAX_OUTPUT_TOKENS - 8192
    encoded = news.encode("utf-8")
    if len(encoded) > budget:
        log.info("压缩超长摘要原文 · %d → %d 字节", len(encoded), budget)
        tail = budget // 4
        beginning = encoded[:budget - tail].decode("utf-8", errors="ignore")
        ending = encoded[-tail:].decode("utf-8", errors="ignore")
        news = f"{beginning}\n[…]\n{ending}"
    template = ENGLISH_PROMPT_TEMPLATE if english else PROMPT_TEMPLATE
    article_template = ENGLISH_ARTICLE_TEMPLATE if english else ARTICLE_TEMPLATE
    tags = list(ENGLISH_TAGS) if english else TAGS
    brief_rule = ENGLISH_BRIEF_PROMPT if english else BRIEF_PROMPT
    prompt = template.format(tags=json.dumps(tags, ensure_ascii=False)) + "\n" + brief_rule
    material = article_template.format(title=json.dumps(title, ensure_ascii=False), news=news)
    return prompt, material


def validate_summary(data):
    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("模型返回空摘要")
    return data


def short(content, title="", *, english=False):
    """返回摘要、一句话、标签和可选的新标题。"""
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
    brief = data.get("brief")
    brief = (brief.strip() or None) if isinstance(brief, str) else None
    return data["summary"].strip(), brief, normalize_tag(data.get("tag")), new_title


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

    results = []
    pending = []
    for index, article in enumerate(articles, start=1):
        if not isinstance(article.get("content"), str):
            raise ValueError(f"第 {index} 条缺少文本字段 content，文件 {checkpoint}")
        key = short_input_hash(article)
        cached = saved.get(key)
        results.append(cached)
        if cached is None or "summary_error" in cached:
            pending.append((index, key, article))
        elif "source_sha256" not in cached:
            cached["source_sha256"] = json_sha256(article)
    reused = len(articles) - len(pending)
    log.info("%s · 复用 %d 条 · 待处理 %d 条 · 仅估算 %s", day, reused, len(pending), estimate_only)
    if reused:
        print(f"摘要复用 {reused} 条，待处理 {len(pending)} 条")
    billable = [article for _, _, article in pending if article["content"].strip()]
    print_cost_estimate(
        (
            summary_input(
                article["content"], article.get("title") or "", english=article.get("source_id") in ENGLISH_SOURCE_IDS
            )
            for article in billable
        ),
        len(billable) * RESPONSE_TOKENS,
        label=f"摘要 {day}",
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
            summary, brief, tag, new_title = None, None, None, None
            if content.strip():
                try:
                    english = article.get("source_id") in ENGLISH_SOURCE_IDS
                    log.debug(
                        "%s · 第 %d 条 · %s · 提示词 %s",
                        day, index, article.get("url"), "英文" if english else "中文",
                    )
                    summary, brief, tag, new_title = short(content, original_title or "", english=english)
                except (APIError, EOFError, OverflowError, ValueError) as error:
                    if getattr(error, "status_code", None) in {401, 402, 403, 404, 429}:
                        raise RuntimeError(f"摘要请求中止：{error}") from error
                    result["summary_error"] = str(error)
                    log.warning("%s · 第 %d 条失败 · %s", day, index, type(error).__name__)
                    tqdm.write(f"摘要第 {index} 条失败：{error} · {article.get('url', '')}", file=progress.fp)
            else:
                log.debug("第 %d 条原文为空，跳过模型请求", index)
            if new_title:
                result["title"] = new_title
            result.update(
                original_title=original_title, summary=summary, brief=brief, tag=tag,
                input_sha256=key, source_sha256=json_sha256(article),
            )
            results[index - 1] = result
            save_checkpoint(checkpoint_dir, day, [row for row in results if row is not None], suffix="_short")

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
        destination = summarize_day(day, estimate_only=args.estimate_only)
        if destination is not None:
            print(f"已保存摘要至 {destination}")


if __name__ == "__main__":
    try:
        with run_log("short"):
            main()
    except KeyboardInterrupt:
        raise SystemExit("已中断，重新运行可从已保存的摘要继续。") from None
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
