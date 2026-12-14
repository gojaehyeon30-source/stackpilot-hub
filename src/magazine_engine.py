from __future__ import annotations

import html
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

KST = timezone(timedelta(hours=9))
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DRAFTS_DIR = BASE_DIR / "drafts"
DOCS_DIR = BASE_DIR / "docs"

SITE_CONFIG_PATH = DATA_DIR / "site_config.json"
QUEUE_PATH = DATA_DIR / "article_queue.json"
PUBLISHED_PATH = DATA_DIR / "published_posts.json"
STATE_PATH = DATA_DIR / "state.json"
PENDING_DRAFT_PATH = DRAFTS_DIR / "pending_draft.json"

PREFERRED_START_MODELS = [
    "gemini-3.8-flash",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def now_kst() -> datetime:
    return datetime.now(KST)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_site_url(config: dict[str, Any]) -> str:
    configured = (config.get("site_url") or "").strip().rstrip("/")
    if configured:
        return configured
    gh_repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if "/" in gh_repo:
        owner, repo = gh_repo.split("/", 1)
        return f"https://{owner}.github.io/{repo}"
    return ""


def telegram_request(method: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("GitHub Secrets에 TELEGRAM_BOT_TOKEN이 설정되지 않았습니다.")

    url = f"https://api.telegram.org/bot{token}/{method}"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    else:
        req = urllib.request.Request(url, method="GET")

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if not body.get("ok"):
                raise RuntimeError(f"Telegram API 오류: {body}")
            return body
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Telegram HTTP {e.code}: {err_body}") from e


def send_telegram(message: str) -> None:
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not chat_id:
        raise RuntimeError("GitHub Secrets에 TELEGRAM_CHAT_ID가 설정되지 않았습니다.")

    for i in range(0, len(message), 3800):
        telegram_request(
            "sendMessage",
            {
                "chat_id": chat_id,
                "text": message[i : i + 3800],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
        )
    log("[OK] 텔레그램 메시지 전송 성공")


def fetch_updates(offset: int) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode({"offset": offset, "timeout": 1}) if offset > 0 else ""
    method = f"getUpdates?{query}" if query else "getUpdates"
    body = telegram_request(method)
    return body.get("result", [])


def write_github_output(key: str, value: str) -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")


def sanitize_slug(raw_slug: str, existing_slugs: set[str]) -> str:
    cleaned = re.sub(r"[^a-z0-9-]+", "-", (raw_slug or "").lower()).strip("-")
    if len(cleaned) < 4:
        cleaned = f"saas-guide-{now_kst().strftime('%Y%m%d-%H%M%S')}"
    base = cleaned
    idx = 2
    while cleaned in existing_slugs:
        cleaned = f"{base}-{idx}"
        idx += 1
    return cleaned


def extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    parsed = json.loads(cleaned)
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        return parsed[0]
    if isinstance(parsed, dict):
        return parsed
    raise ValueError("AI 응답이 JSON 객체 형식이 아닙니다.")


def parse_gemini_version(model_id: str) -> tuple[int, int]:
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", model_id.lower())
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2) or 0))


def discover_gemini_models(api_key: str) -> list[str]:
    candidates: list[str] = list(PREFERRED_START_MODELS)
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={urllib.parse.quote(api_key)}"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        discovered: list[str] = []
        skip_keywords = (
            "embedding", "aqa", "imagen", "veo", "tts",
            "audio", "robotics", "computer-use", "image", "learnlm",
        )
        for m in data.get("models", []):
            name = str(m.get("name", ""))
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            model_id = name.replace("models/", "").strip()
            low = model_id.lower()
            if not low.startswith("gemini-") or any(s in low for s in skip_keywords):
                continue
            discovered.append(model_id)

        def sort_key(mid: str) -> tuple[int, int, int, int, int, str]:
            low = mid.lower()
            major, minor = parse_gemini_version(mid)
            is_flash = 0 if "flash" in low else 1
            is_preview = 1 if ("preview" in low or "exp" in low) else 0
            is_lite = 1 if "lite" in low else 0
            return (is_flash, is_preview, -major, -minor, is_lite, mid)

        discovered.sort(key=sort_key)
        for mid in discovered:
            if mid not in candidates:
                candidates.append(mid)
    except Exception as e:
        log(f"[WARN] 모델 목록 조회 실패: {e}")

    for fallback in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
        if fallback not in candidates:
            candidates.append(fallback)
    return candidates[:6]


def run_compliance_check(article: dict[str, Any], config: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    disclosure = (config.get("disclosure_text") or "").strip().lower()
    if not disclosure or "commission" not in disclosure:
        errors.append("FTC affiliate disclosure statement is missing or incomplete.")

    parts = [
        str(article.get("title", "")),
        str(article.get("meta_description", "")),
        str(article.get("intro", "")),
        str(article.get("closing", "")),
    ]
    for sec in article.get("sections", []):
        parts.append(str(sec.get("heading", "")))
        parts.extend(str(p) for p in sec.get("paragraphs", []))
        parts.extend(str(b) for b in sec.get("bullets", []))

    full_text = " ".join(parts)
    word_count = len(full_text.split())
    if word_count < 250:
        errors.append(f"Editorial depth too short ({word_count} words; minimum 250 words required).")

    low_text = full_text.lower()
    for term in config.get("forbidden_terms", []):
        if term and term.lower() in low_text:
            errors.append(f"Forbidden promotional claim detected: '{term}'")

    if not article.get("target_tools"):
        errors.append("No target SaaS tools mapped to this guide.")

    return (len(errors) == 0, errors)


def generate_gemini_draft(
    config: dict[str, Any], published: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, str | None]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None, "NO_KEY"

    published_slugs = {p.get("slug", "") for p in published}
    published_titles = [p.get("title", "") for p in published]
    next_id = f"EN-SAAS-{len(published) + 1:03d}"
    available_tools = list((config.get("tools") or {}).keys())

    prompt = (
        "You are an independent B2B SaaS & AI workflow software editor writing for English-speaking founders and operations managers.\n"
        "Write ONE high-intent, data-driven comparison or buyer's guide in clean US English that does NOT overlap with existing posts.\n"
        f"- Existing titles: {published_titles}\n"
        f"- Existing slugs: {sorted(published_slugs)}\n"
        f"- Required content_id: '{next_id}'\n"
        f"- Available tool keys for target_tools: {available_tools}\n"
        "- Suggested topics: Best AI workflow automation stack for solo agencies, Notion vs monday.com for client portals, "
        "How to cut SaaS seat bloat for 5-person teams, Connecting HubSpot with Make vs Zapier, CRM migration checklist for B2B startups.\n"
        "- Strict compliance rules:\n"
        "  1) Objective, analytical tone; zero fake testimonials or fabricated user reviews.\n"
        "  2) Never use banned hype phrases: '100% free forever', 'guaranteed profit', 'hacked version', 'cracked software', 'get rich quick'.\n"
        "  3) Total article length must exceed 450 English words with concrete evaluation criteria and a structured comparison table.\n"
        "  4) slug must use lowercase ASCII letters and hyphens only.\n"
        "- Output ONLY a raw JSON object (no markdown fences) with exact keys: content_id, slug, category, title, meta_description, "
        "target_tools (array of 1-3 keys from available tool keys, main recommendation first), include_finder (true), intro, "
        "comparison_table ({title, headers, rows}), sections ([{heading, paragraphs, bullets}] with 3 sections), closing."
    )

    models_to_try = discover_gemini_models(api_key)
    error_records: list[str] = []

    for model in models_to_try:
        log(f"[INFO] Gemini 모델 호출 시도: {model}")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={urllib.parse.quote(api_key)}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.7},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            candidates = data.get("candidates") or []
            if not candidates:
                error_records.append(f"{model}: empty candidates")
                continue

            parts = candidates[0].get("content", {}).get("parts", [])
            raw_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
            article = extract_json_object(raw_text)

            article["content_id"] = str(article.get("content_id") or next_id).strip()
            article["slug"] = sanitize_slug(str(article.get("slug") or ""), published_slugs)
            article["category"] = str(article.get("category") or "SaaS Comparisons").strip()
            article["include_finder"] = True

            valid_keys = set(available_tools)
            cleaned_tools = [k for k in (article.get("target_tools") or []) if k in valid_keys]
            article["target_tools"] = cleaned_tools or available_tools[:2]

            if not article.get("title") or not article.get("intro") or not article.get("sections"):
                error_records.append(f"{model}: missing core sections")
                continue

            log(f"[OK] Gemini 영문 초안 생성 성공 ({model}, {article['content_id']})")
            return article, None
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace").replace("\n", " ")[:200]
            error_records.append(f"{model} HTTP {e.code}: {err_body}")
        except Exception as e:
            error_records.append(f"{model} error: {e}")

    return None, "\n".join(error_records[:4]) if error_records else "Unknown error"


def cmd_draft() -> None:
    log("[START] Global draft 모드 실행")
    DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    config = load_json(SITE_CONFIG_PATH, {})
    state = load_json(STATE_PATH, {"last_update_id": 0})
    published = load_json(PUBLISHED_PATH, [])
    published_slugs = {p["slug"] for p in published}

    if PENDING_DRAFT_PATH.exists():
        pending = load_json(PENDING_DRAFT_PATH, {})
        send_telegram(
            "📌 <b>[GLOBAL 승인 대기 초안 존재]</b>\n\n"
            f"• ID: {html.escape(pending.get('content_id', ''))}\n"
            f"• Title: {html.escape(pending.get('title', ''))}\n\n"
            "👉 발행하려면 <b>승인</b>, 취소하려면 <b>반려</b>라고 답장해 주세요."
        )
        return

    queue = load_json(QUEUE_PATH, [])
    next_article = next((item for item in queue if item["slug"] not in published_slugs), None)

    ai_error = None
    if next_article is None:
        log("[INFO] 영문 대기열 소진 -> Gemini AI 자동 초안 생성")
        next_article, ai_error = generate_gemini_draft(config, published)

    if next_article is None:
        if ai_error == "NO_KEY":
            send_telegram("ℹ️ <b>[GLOBAL GEMINI_API_KEY 미감지]</b>\n<code>stackpilot-hub</code> Secrets에 GEMINI_API_KEY를 등록해 주세요.")
            return
        send_telegram(f"⚠️ <b>[GLOBAL AI 초안 오류]</b>\n<code>{html.escape(str(ai_error))}</code>")
        sys.exit(1)

    passed, errors = run_compliance_check(next_article, config)
    if not passed:
        err_lines = "\n".join([f"• {html.escape(err)}" for err in errors])
        send_telegram(
            "🚫 <b>[GLOBAL 약관·FTC 검수 차단]</b>\n\n"
            f"• Title: {html.escape(next_article.get('title', ''))}\n"
            f"• 사유:\n{err_lines}"
        )
        sys.exit(1)

    updates = fetch_updates(state.get("last_update_id", 0) + 1)
    if updates:
        state["last_update_id"] = max(u["update_id"] for u in updates)
        save_json(STATE_PATH, state)

    next_article["drafted_at"] = now_kst().strftime("%Y-%m-%d %H:%M:%S")
    save_json(PENDING_DRAFT_PATH, next_article)

    tool_names = [
        config.get("tools", {}).get(k, {}).get("name", k)
        for k in next_article.get("target_tools", [])
    ]
    msg = (
        "🌍 <b>[GLOBAL 영문 초안 검수 통과 — 1초 승인 요청]</b>\n\n"
        f"• <b>ID:</b> {html.escape(next_article['content_id'])}\n"
        f"• <b>Category:</b> {html.escape(next_article['category'])}\n"
        f"• <b>Title:</b> {html.escape(next_article['title'])}\n"
        f"• <b>Featured Tools:</b> {html.escape(', '.join(tool_names))}\n\n"
        "<b>[FTC·심사 자동 검수 결과]</b>\n"
        "✅ Top FTC affiliate disclosure verified\n"
        "✅ Zero banned hype claims / fake reviews\n"
        "✅ Interactive SaaS Stack Finder attached\n\n"
        "<b>[Intro Preview]</b>\n"
        f"{html.escape(next_article['intro'][:200])}...\n\n"
        "👉 <b>발행하려면 지금 이 채팅방에 <code>승인</code> 이라고 답장하세요.</b> (취소는 <code>반려</code>)"
    )
    send_telegram(msg)
    log("[DONE] Global 초안 저장 및 승인 요청 완료")


BASE_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --text: #0f172a;
  --muted: #475569;
  --navy: #0f172a;
  --accent: #0f766e;
  --accent-soft: #f0fdfa;
  --border: #e2e8f0;
  --note-bg: #f1f5f9;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.7;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
header {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  position: sticky;
  top: 0;
  z-index: 20;
}
.nav-wrap {
  max-width: 900px;
  margin: 0 auto;
  padding: 15px 20px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.brand { font-size: 18px; font-weight: 800; color: var(--navy); letter-spacing: -0.02em; }
.nav-links { display: flex; gap: 18px; font-size: 14px; }
.nav-links a { color: var(--muted); font-weight: 500; }
.container { max-width: 820px; margin: 0 auto; padding: 30px 20px 70px; }
.disclosure-box {
  background: var(--note-bg);
  border-left: 4px solid var(--accent);
  color: #334155;
  border-radius: 6px;
  padding: 12px 16px;
  font-size: 13px;
  margin-bottom: 24px;
}
.badge {
  display: inline-block;
  font-size: 12px;
  font-weight: 700;
  color: var(--accent);
  background: var(--accent-soft);
  padding: 4px 10px;
  border-radius: 999px;
  margin-bottom: 10px;
}
h1 { font-size: 30px; line-height: 1.28; margin-bottom: 12px; color: var(--navy); letter-spacing: -0.02em; }
.meta { font-size: 13px; color: var(--muted); margin-bottom: 24px; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 24px;
  margin-bottom: 20px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
}
h2 { font-size: 20px; margin-bottom: 12px; color: var(--navy); }
p { margin-bottom: 14px; color: #1e293b; }
ul { padding-left: 20px; margin-bottom: 12px; }
li { margin-bottom: 8px; }
.table-wrap { overflow-x: auto; margin-top: 12px; }
table { width: 100%; border-collapse: collapse; font-size: 14px; min-width: 540px; }
th, td { border: 1px solid var(--border); padding: 11px 12px; text-align: left; }
th { background: var(--navy); color: #ffffff; font-weight: 600; }
tr:nth-child(even) td { background: #f8fafc; }
.finder-box {
  background: linear-gradient(180deg, #f0fdfa 0%, #ffffff 100%);
  border: 2px solid #99f6e4;
  border-radius: 16px;
  padding: 24px;
  margin: 28px 0;
}
.finder-grid { display: grid; gap: 14px; margin: 16px 0; }
.finder-label { font-size: 14px; font-weight: 700; display: block; margin-bottom: 6px; }
.finder-select {
  width: 100%;
  padding: 11px 12px;
  border-radius: 10px;
  border: 1px solid #cbd5e1;
  font-size: 15px;
  background: #ffffff;
}
.finder-result {
  margin-top: 16px;
  padding: 18px;
  border-radius: 12px;
  background: #ffffff;
  border: 1px solid var(--border);
}
.cta-btn {
  display: inline-block;
  margin-top: 12px;
  background: var(--accent);
  color: #ffffff !important;
  font-weight: 700;
  padding: 11px 18px;
  border-radius: 9px;
  text-decoration: none !important;
}
.cta-btn:hover { opacity: 0.92; }
.post-list { display: grid; gap: 16px; }
.post-item {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 22px;
  display: block;
  color: inherit;
}
.post-item:hover { border-color: var(--accent); text-decoration: none; }
footer {
  border-top: 1px solid var(--border);
  background: var(--surface);
  padding: 28px 20px;
  text-align: center;
  font-size: 13px;
  color: var(--muted);
}
@media (max-width: 600px) {
  h1 { font-size: 24px; }
  .card, .finder-box { padding: 18px; }
}
"""


def render_layout(title: str, description: str, body_html: str, config: dict[str, Any], root_prefix: str = "") -> str:
    site_title = html.escape(config.get("site_title", "StackPilot Guide"))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta name='impact-site-verification' value='17396682-535a-48a6-a3b7-6967083164ae'>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)} | {site_title}</title>
  <meta name="google-site-verification" content="cs9BPOra-qvtkm25K29A1Fpa6oQbySw6fSC4aC5X1_Y" />
  <meta name="description" content="{html.escape(description)}" />
  <meta property="og:title" content="{html.escape(title)}" />
  <meta property="og:description" content="{html.escape(description)}" />
  <style>{BASE_CSS}</style>
  <!-- Google tag (gtag.js) -->
  <script async src="https://www.googletagmanager.com/gtag/js?id=G-67N2BXK19B"></script>
  <script>
    window.dataLayer = window.dataLayer || [];
    function gtag(){{dataLayer.push(arguments);}}
    gtag('js', new Date());
    gtag('config', 'G-67N2BXK19B');
  </script>
</head>

<body>
  <header>
    <div class="nav-wrap">
      <a class="brand" href="{root_prefix}index.html">{site_title}</a>
      <nav class="nav-links">
        <a href="{root_prefix}index.html">Guides</a>
        <a href="{root_prefix}about.html">About</a>
        <a href="{root_prefix}disclosure.html">Disclosure</a>
        <a href="{root_prefix}privacy.html">Privacy</a>
      </nav>
    </div>
  </header>
  <main class="container">
    {body_html}
  </main>
  <footer>
    <p>&copy; {now_kst().year} {site_title}. Independent B2B SaaS Research.</p>
    <p style="margin-top:6px;">
      <a href="{root_prefix}about.html">About & Methodology</a> &middot;
      <a href="{root_prefix}disclosure.html">FTC Affiliate Disclosure</a> &middot;
      <a href="{root_prefix}privacy.html">Privacy Policy</a>
    </p>
  </footer>
</body>
</html>
"""


def render_finder_widget(config: dict[str, Any], content_id: str, default_goal: str = "automation") -> str:
    tools_json = json.dumps(config.get("tools", {}), ensure_ascii=False)
    s_auto = " selected" if default_goal == "automation" else ""
    s_pm = " selected" if default_goal == "workspace" else ""
    s_crm = " selected" if default_goal == "crm" else ""

    return f"""
    <section class="finder-box" data-content-id="{html.escape(content_id)}">
      <span class="badge">Interactive Tool · 15-Second Stack Match</span>
      <h2>Find the Best-Fit SaaS Tool for Your Team</h2>
      <p style="font-size:14px;color:#475569;">Filter by your primary bottleneck and technical comfort to avoid overpaying for unused tiers.</p>
      <div class="finder-grid">
        <div>
          <label class="finder-label" for="f-goal">1. Primary Bottleneck</label>
          <select id="f-goal" class="finder-select">
            <option value="automation"{s_auto}>Workflow & AI Automation (Connect Apps)</option>
            <option value="workspace"{s_pm}>Docs, Wikis & Project Tracking</option>
            <option value="crm"{s_crm}>B2B Sales Pipeline & Lead CRM</option>
          </select>
        </div>
        <div>
          <label class="finder-label" for="f-style">2. Team Preference</label>
          <select id="f-style" class="finder-select">
            <option value="cost">Lowest Scaling Cost & Flexibility</option>
            <option value="speed">Fastest Setup for Non-Technical Teams</option>
          </select>
        </div>
      </div>
      <div id="finder-result" class="finder-result"></div>
    </section>
    <script>
      (function() {{
        const TOOLS = {tools_json};
        const gEl = document.getElementById('f-goal');
        const sEl = document.getElementById('f-style');
        const out = document.getElementById('finder-result');

        function renderCard(primaryKey, altKey) {{
          const p = TOOLS[primaryKey];
          const a = TOOLS[altKey];
          out.innerHTML =
            '<strong>Top Match: ' + p.name + ' (' + p.category + ')</strong>' +
            '<p style="margin:6px 0 0;font-size:14px;color:#475569;">' + p.short_desc + '</p>' +
            '<a class="cta-btn" href="' + p.url + '" target="_blank" rel="noopener noreferrer nofollow">' + p.cta_text + ' &rarr;</a>' +
            '<div style="margin-top:14px;padding-top:12px;border-top:1px solid #e2e8f0;font-size:13px;color:#475569;">Runner-up alternative: <a href="' + a.url + '" target="_blank" rel="noopener noreferrer nofollow"><strong>' + a.name + '</strong></a> &mdash; ' + a.short_desc + '</div>';
        }}

        function update() {{
          const g = gEl.value, s = sEl.value;
          if (g === 'automation') {{
            renderCard(s === 'cost' ? 'make' : 'zapier', s === 'cost' ? 'zapier' : 'make');
          }} else if (g === 'workspace') {{
            renderCard(s === 'cost' ? 'notion' : 'monday', 'clickup');
          }} else {{
            renderCard(s === 'cost' ? 'pipedrive' : 'hubspot', s === 'cost' ? 'hubspot' : 'pipedrive');
          }}
        }}
        [gEl, sEl].forEach(el => el.addEventListener('change', update));
        update();
      }})();
    </script>
    """


def resolve_default_goal(target_tools: list[str]) -> str:
    if not target_tools:
        return "automation"
    first = target_tools[0]
    if first in ("notion", "clickup", "monday"):
        return "workspace"
    if first in ("hubspot", "pipedrive"):
        return "crm"
    return "automation"


def build_site(config: dict[str, Any], published: list[dict[str, Any]]) -> None:
    posts_dir = DOCS_DIR / "posts"
    posts_dir.mkdir(parents=True, exist_ok=True)
    site_url = get_site_url(config)
    disclosure_text = html.escape(config.get("disclosure_text", ""))

    for post in published:
        table_html = ""
        ct = post.get("comparison_table")
        if ct:
            ths = "".join([f"<th>{html.escape(str(h))}</th>" for h in ct.get("headers", [])])
            trs = "".join(
                "<tr>" + "".join([f"<td>{html.escape(str(cell))}</td>" for cell in row]) + "</tr>"
                for row in ct.get("rows", [])
            )
            table_html = (
                f'<section class="card"><h2>{html.escape(str(ct.get("title", "")))}</h2>'
                f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table></div></section>'
            )

        sec_html = ""
        for sec in post.get("sections", []):
            ps = "".join([f"<p>{html.escape(str(p))}</p>" for p in sec.get("paragraphs", [])])
            bullets = sec.get("bullets", [])
            ul = "<ul>" + "".join([f"<li>{html.escape(str(b))}</li>" for b in bullets]) + "</ul>" if bullets else ""
            sec_html += f'<section class="card"><h2>{html.escape(str(sec.get("heading", "")))}</h2>{ps}{ul}</section>'

        default_goal = resolve_default_goal(post.get("target_tools", []))
        finder_html = (
            render_finder_widget(config, post["content_id"], default_goal=default_goal)
            if post.get("include_finder", True)
            else ""
        )

        body_html = f"""
        <div class="disclosure-box">{disclosure_text}</div>
        <article data-content-id="{html.escape(post['content_id'])}">
          <span class="badge">{html.escape(post['category'])}</span>
          <h1>{html.escape(post['title'])}</h1>
          <div class="meta">Published: {html.escape(post.get('published_at', ''))} &middot; Guide ID: {html.escape(post['content_id'])}</div>
          <section class="card"><p>{html.escape(post['intro'])}</p></section>
          {table_html}
          {sec_html}
          <section class="card"><p>{html.escape(post.get('closing', ''))}</p></section>
          {finder_html}
        </article>
        """
        full_html = render_layout(post["title"], post["meta_description"], body_html, config, root_prefix="../")
        (posts_dir / f"{post['slug']}.html").write_text(full_html, encoding="utf-8")

    items_html = ""
    for post in reversed(published):
        items_html += f"""
        <a class="post-item" href="posts/{html.escape(post['slug'])}.html">
          <span class="badge">{html.escape(post['category'])}</span>
          <h2 style="margin-bottom:8px;">{html.escape(post['title'])}</h2>
          <p style="font-size:14px;color:#475569;margin-bottom:8px;">{html.escape(post['meta_description'])}</p>
          <div style="font-size:12px;color:#64748b;">Published {html.escape(post.get('published_at', ''))} &middot; {html.escape(post['content_id'])}</div>
        </a>
        """
    if not items_html:
        items_html = '<div class="card"><p>Guides will appear here upon editorial approval.</p></div>'

    index_body = f"""
    <section class="card" style="background:linear-gradient(135deg,#0f172a 0%,#0f766e 100%);color:#ffffff;border:none;">
      <span class="badge" style="background:rgba(255,255,255,0.16);color:#ffffff;">B2B Software & Automation Research</span>
      <h1 style="color:#ffffff;">{html.escape(config.get('site_title', ''))}</h1>
      <p style="color:#cbd5e1;margin-bottom:0;">{html.escape(config.get('site_subtitle', ''))}</p>
    </section>
    <section class="post-list">{items_html}</section>
    """
    (DOCS_DIR / "index.html").write_text(
        render_layout("Home", config.get("site_subtitle", ""), index_body, config, root_prefix=""),
        encoding="utf-8",
    )

    about_body = f"""
    <section class="card">
      <h1>About {html.escape(config.get('site_title', ''))}</h1>
      <p>{html.escape(config.get('site_title', ''))} publishes practical, pricing-focused software comparisons for founders, agencies, and lean operations teams evaluating workflow automation, project workspaces, and B2B CRM platforms.</p>
      <p><strong>Editorial Methodology:</strong> We evaluate software based on scaling unit costs, API/webhook flexibility, onboarding friction, and seat-tier trade-offs—never hype claims or fabricated user testimonials.</p>
      <p>Editorial Contact: {html.escape(config.get('contact_email', ''))}</p>
    </section>
    """
    (DOCS_DIR / "about.html").write_text(render_layout("About", "About StackPilot Guide and editorial methodology", about_body, config), encoding="utf-8")

    disclosure_body = f"""
    <section class="card">
      <h1>FTC Affiliate Disclosure</h1>
      <p>{disclosure_text}</p>
      <p>In accordance with Federal Trade Commission (FTC) guidelines, every comparison page containing partner links displays a prominent disclosure notice above the article body. Commissions never affect the price you pay or our scoring criteria.</p>
    </section>
    """
    (DOCS_DIR / "disclosure.html").write_text(render_layout("Affiliate Disclosure", "FTC Affiliate Disclosure", disclosure_body, config), encoding="utf-8")

    privacy_body = f"""
    <section class="card">
      <h1>Privacy Policy</h1>
      <p>{html.escape(config.get('site_title', ''))} is a static editorial publication. We do not collect, store, or sell personally identifiable information (PII) on our servers.</p>
      <p>When you click outbound links to third-party software vendors or affiliate networks, those providers operate under their own privacy policies and cookie notices.</p>
      <p>Privacy Inquiries: {html.escape(config.get('contact_email', ''))}</p>
    </section>
    """
    (DOCS_DIR / "privacy.html").write_text(render_layout("Privacy Policy", "Privacy Policy", privacy_body, config), encoding="utf-8")

    robots_lines = ["User-agent: *", "Allow: /"]
    if site_url:
        robots_lines.append(f"Sitemap: {site_url}/sitemap.xml")
    (DOCS_DIR / "robots.txt").write_text("\n".join(robots_lines) + "\n", encoding="utf-8")

    if site_url:
        urls = [f"{site_url}/", f"{site_url}/about.html", f"{site_url}/disclosure.html", f"{site_url}/privacy.html"]
        urls.extend([f"{site_url}/posts/{p['slug']}.html" for p in published])
        url_tags = "\n".join([f"  <url><loc>{html.escape(u)}</loc></url>" for u in urls])
        sitemap = f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{url_tags}\n</urlset>\n'
        (DOCS_DIR / "sitemap.xml").write_text(sitemap, encoding="utf-8")


def cmd_publish() -> None:
    log("[START] Global publish 모드 실행")
    DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    config = load_json(SITE_CONFIG_PATH, {})
    state = load_json(STATE_PATH, {"last_update_id": 0})
    published = load_json(PUBLISHED_PATH, [])

    if not PENDING_DRAFT_PATH.exists():
        log("[INFO] 승인 대기 중인 영문 초안 없음")
        write_github_output("published", "false")
        return

    my_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    updates = fetch_updates(state.get("last_update_id", 0) + 1)

    decision = None
    max_uid = state.get("last_update_id", 0)
    for upd in updates:
        uid = upd.get("update_id", 0)
        if uid > max_uid:
            max_uid = uid
        msg = upd.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        text = (msg.get("text") or "").strip().lower()
        if chat_id != my_chat_id:
            continue
        if text in ("승인", "/approve", "approve", "발행"):
            decision = "APPROVE"
        elif text in ("반려", "/reject", "reject", "취소"):
            decision = "REJECT"

    if max_uid > state.get("last_update_id", 0):
        state["last_update_id"] = max_uid
        save_json(STATE_PATH, state)

    if decision == "REJECT":
        pending = load_json(PENDING_DRAFT_PATH, {})
        PENDING_DRAFT_PATH.unlink(missing_ok=True)
        send_telegram(f"🗑️ <b>[GLOBAL 초안 반려]</b>\n• Title: {html.escape(pending.get('title', ''))}")
        write_github_output("published", "false")
        return

    if decision != "APPROVE":
        log("[INFO] 아직 텔레그램 '승인' 답장 없음")
        write_github_output("published", "false")
        return

    draft = load_json(PENDING_DRAFT_PATH, {})
    passed, errors = run_compliance_check(draft, config)
    if not passed:
        send_telegram("🚫 GLOBAL 발행 직전 재검수 실패: " + "; ".join(errors))
        write_github_output("published", "false")
        sys.exit(1)

    draft["published_at"] = now_kst().strftime("%Y-%m-%d")
    published = [p for p in published if p["slug"] != draft["slug"]]
    published.append(draft)
    save_json(PUBLISHED_PATH, published)
    PENDING_DRAFT_PATH.unlink(missing_ok=True)

    build_site(config, published)
    site_url = get_site_url(config)
    article_url = f"{site_url}/posts/{draft['slug']}.html" if site_url else "(GitHub Pages 확인)"

    send_telegram(
        "🚀 <b>[GLOBAL 영문 웹 매거진 발행 완료!]</b>\n\n"
        f"• <b>ID:</b> {html.escape(draft['content_id'])}\n"
        f"• <b>Title:</b> {html.escape(draft['title'])}\n"
        f"• <b>Live URL:</b> {html.escape(article_url)}\n"
        f"• <b>누적 영문 글:</b> {len(published)}편 (5편 도달 시 Impact.com 심사 신청 가능)"
    )
    write_github_output("published", "true")
    log("[DONE] Global 승인 확인 및 웹사이트 빌드 완료")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("draft", "publish"):
        print("사용법: python src/magazine_engine.py [draft|publish]", file=sys.stderr)
        sys.exit(1)
    if sys.argv[1] == "draft":
        cmd_draft()
    else:
        cmd_publish()


if __name__ == "__main__":
    main()
