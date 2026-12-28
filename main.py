import argparse
import logging
import runpy
import sys

from common import parse_date_range_args, run_log


log = logging.getLogger("hi_story_main")


def main(argv=None):
    parser = argparse.ArgumentParser(description="依次采集、摘要、去重、排名并生成新闻简报")
    args, days = parse_date_range_args(parser, argv)
    start = next(days)
    end = args.date_range[1] if args.date_range else start
    stage_args = ["--date-range", start.isoformat(), end.isoformat()]
    log.info("日期区间 %s 至 %s", start, end)

    original_argv = sys.argv
    try:
        for module in ("crawler", "short", "dedup", "rank", "output"):
            print(f"\n[{module}.py]", flush=True)
            log.info("执行 %s.py", module)
            sys.argv = [original_argv[0], *stage_args]
            runpy.run_module(module, run_name="__main__", alter_sys=True)
            log.info("完成 %s.py", module)
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    with run_log("main"):
        main()
