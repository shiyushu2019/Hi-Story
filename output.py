import argparse
import json
import logging
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlsplit

from common import BEIJING_TIME, CHECKPOINT_DIR, parse_date_range_args, run_log


log = logging.getLogger("hi_story.output")


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
TEX_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&",
    "#": r"\#", "%": r"\%", "_": r"\_", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
    "–": r"\textendash{}",
})
PREAMBLE = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[margin=24mm,headheight=15pt]{geometry}
\usepackage[fallback,CJKspace]{xeCJK}
\usepackage{xcolor,fancyhdr,needspace}
\usepackage[unicode]{hyperref}
\usepackage{bookmark}
\setCJKmainfont[BoldFont=FandolSong-Bold.otf]{FandolSong-Regular.otf}
\IfFontExistsTF{HaranoAjiMincho-Regular.otf}{%
  \setCJKfallbackfamilyfont{\CJKrmdefault}{HaranoAjiMincho-Regular.otf}%
}{}
\xeCJKDeclareCharClass{CJK}{"2162,"2265}
\definecolor{accent}{HTML}{17475B}
\definecolor{muted}{HTML}{4E5F68}
\hypersetup{colorlinks=true,linkcolor=accent,urlcolor=accent,pdflang={zh-CN},bookmarksnumbered=true}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.55em}
\setlength{\emergencystretch}{2em}
\linespread{1.15}
\raggedbottom
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\color{muted} Hi-Story}
\fancyhead[R]{\small\color{muted}\issuedate}
\fancyfoot[C]{\small\color{muted}\thepage}
\renewcommand{\headrulewidth}{0.3pt}
""".strip()


def tex_text(text):
    text = re.sub(r"(?<=[A-Za-z])’(?=[A-Za-z])", "'", text)
    text = re.sub(r"(?<=[A-Za-z ])[\u200b\u200c\u2060]+(?=[A-Za-z ])", "", text)
    text = " ".join(text.split()).translate(TEX_ESCAPES)
    return re.sub(r'(?<!\w)"(\S[^"]*?)"(?!\w)', r'\\textquotedblleft{}\1\\textquotedblright{}', text)


def tex_paragraphs(text):
    paragraphs = re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n"))
    return "\n\n".join(tex_text(part) for part in paragraphs if part.strip())


def source_line(source):
    name = tex_text(source.get("source") or "来源")
    url = source.get("url") or ""
    if urlsplit(url).scheme in {"http", "https"}:
        url = quote(url, safe=":/?&=#%+@,;!$()*'[]-._~")
        url = url.replace("%", r"\%").replace("#", r"\#")
        name = rf"\href{{{url}}}{{{name}}}"
    published_at = source.get("published_at")
    if published_at:
        stamp = datetime.fromisoformat(published_at)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=BEIJING_TIME)
        name += r"\enspace " + stamp.astimezone(BEIJING_TIME).strftime("%Y-%m-%d %H:%M")
    return name


def source_body(source):
    content = (source.get("content") or "").strip()
    if source.get("source_id") == "guardian":
        content = re.sub(
            r"(?ms)^skip past newsletter promotion[ \t]*\n.*?^after newsletter promotion[ \t]*(?:\n|$)",
            "",
            content,
        )
        content = re.sub(r"(?m)^View image in fullscreen[ \t]*(?:\n|$)", "", content)
    return tex_paragraphs(content) or "该来源未提供正文。"


def article_tex(article):
    level = article["rank"]
    parts = [r"\Needspace{5\baselineskip}"]
    sources = article.get("sources") or [article]
    if level != 3:
        title = tex_text(article["title"])
        parts.append(rf"\subsection{{{title}}}")
    if level == 1:
        for source in sources:
            if len(sources) > 1:
                title = tex_text(source.get("title") or source.get("source") or "原文")
                parts.extend([r"\Needspace{5\baselineskip}", rf"\subsubsection{{{title}}}"])
            parts.append(r"{\small\color{muted} " + source_line(source) + r"\par}")
            parts.append(source_body(source))
    else:
        details = r"\quad ".join(source_line(source) for source in sources)
        byline = r"{\small\color{muted} " + details + r"\par}"
        summary = article.get("summary")
        body = tex_paragraphs(summary or "该报道未提供摘要。")
        if level == 3:
            parts.extend([
                r"\stepcounter{subsection}",
                r"{\leftskip=3.2em\noindent\llap{\makebox[3.2em][l]{\bfseries\thesubsection}}"
                + body + r"\par" + byline + "}",
                r"\smallskip",
            ])
        elif not summary and "video" in urlsplit(article.get("url") or "").path.split("/"):
            parts.append(r"{\small\color{muted} 视频报道\quad " + details + r"\par}")
        else:
            parts.extend([byline, body])
    return "\n\n".join(parts)


def issue_tex(day, summary, articles):
    issue_date = f"{day:%Y-%m-%d}"
    parts = [
        PREAMBLE,
        rf"\newcommand{{\issuedate}}{{{issue_date}}}",
        rf"\hypersetup{{pdftitle={{Hi-Story 新闻简报 {issue_date}}},"
        rf"pdfauthor={{Hi-Story}},pdfsubject={{{issue_date} 每日新闻简报（北京时间）}},"
        r"pdfkeywords={Hi-Story, 每日新闻, 新闻简报}}",
        r"\begin{document}",
        r"{\huge\bfseries\color{accent} Hi-Story 新闻简报\par}",
        rf"{{\small\color{{muted}} {issue_date} \enspace 北京时间（UTC+08:00）"
        rf"\enspace 共 {len(articles)} 条\par}}",
    ]
    if summary.strip():
        parts.extend([r"\section{当日综述}", tex_paragraphs(summary)])
    if not articles:
        parts.append("当天没有新闻条目。")
    for level, heading in [(1, "要闻"), (2, "新闻摘要"), (3, "简讯")]:
        stories = [row for row in articles if row["rank"] == level]
        if stories:
            parts.append(r"\Needspace{9\baselineskip}")
            parts.append(rf"\section{{{heading}}}")
            parts.extend(article_tex(row) for row in stories)
    parts.append(r"\end{document}")
    return "\n\n".join(parts) + "\n"


def render_pdf(tex_path):
    tectonic = shutil.which("tectonic")
    if not tectonic and (local_app_data := os.environ.get("LOCALAPPDATA")):
        installed = Path(local_app_data) / "Programs" / "Tectonic" / "tectonic.exe"
        if installed.is_file():
            tectonic = str(installed)
    with TemporaryDirectory(dir=tex_path.parent) as directory:
        build_dir = Path(directory)
        if tectonic:
            command = [tectonic, "--untrusted", "--outdir", str(build_dir), str(tex_path)]
            passes = 1
        elif xelatex := shutil.which("xelatex"):
            command = [
                xelatex, "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                f"-output-directory={build_dir}", str(tex_path),
            ]
            passes = 2
        else:
            raise RuntimeError(f"已保存 {tex_path}。请安装 Tectonic 或 XeLaTeX 并加入 PATH 后重跑。")
        log.info("编译 %s · %s · %d 遍", tex_path.name, command[0], passes)
        for _ in range(passes):
            result = subprocess.run(command, cwd=build_dir, capture_output=True, encoding="utf-8", errors="replace")
            log.debug("编译退出码 %d\n%s\n%s", result.returncode, result.stdout, result.stderr)
            if result.returncode:
                details = (result.stdout + "\n" + result.stderr).strip()
                raise RuntimeError(f"LaTeX 编译失败 {tex_path}\n" + "\n".join(details.splitlines()[-25:]))
        pdf_path = tex_path.with_suffix(".pdf")
        (build_dir / pdf_path.name).replace(pdf_path)
    return pdf_path


def output_day(day, checkpoint_dir=CHECKPOINT_DIR, output_dir=OUTPUT_DIR):
    source = checkpoint_dir / f"{day.isoformat()}_rank.json"
    log.debug("读取排名稿 %s", source)
    with source.open(encoding="utf-8") as file:
        issue = json.load(file)
    if isinstance(issue, list):
        summary, articles = "", issue
        print(f"{day} 的旧版排名文件没有当日综述")
    elif isinstance(issue, dict):
        summary, articles = issue.get("summary"), issue.get("articles")
    else:
        raise ValueError(f"排名文件格式无效 {source}")
    if not isinstance(summary, str) or not isinstance(articles, list) or any(
        not isinstance(row, dict) or type(row.get("rank")) is not int or row["rank"] not in (1, 2, 3)
        for row in articles
    ):
        raise ValueError(f"排名文件的综述、新闻数组或分级无效 {source}")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tex_path = output_dir / f"{day.isoformat()}.tex"
    tex_path.write_text(issue_tex(day, summary, articles), encoding="utf-8", newline="\n")
    pdf_path = render_pdf(tex_path)
    log.info("导出 %s · %d 条", pdf_path, len(articles))
    print(f"已导出 {pdf_path} 和同名 .tex")
    return tex_path, pdf_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="将每日排名新闻排版为 LaTeX 和 PDF")
    _, days = parse_date_range_args(parser, argv)
    for day in days:
        output_day(day)


if __name__ == "__main__":
    try:
        with run_log("output"):
            main()
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
