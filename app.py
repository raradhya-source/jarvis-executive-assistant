"""
Jarvis — Executive Assistant (mobile / cloud edition)
Modules: My Profile | Conference Scout | Article Studio | Saved Drafts

Voice: always-on browser-side speech recognition (Web Speech API).
       Say "Jarvis <command>" — after 5 s silence the command is dispatched.
Deploy: Streamlit Community Cloud (free). Set ANTHROPIC_API_KEY in Secrets.
"""
from __future__ import annotations

import json
import os
import datetime
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components_v1
from anthropic import Anthropic
from dotenv import load_dotenv

# ── bootstrap ─────────────────────────────────────────────────────────────────

load_dotenv()

ROOT      = Path(__file__).resolve().parent
DATA_DIR  = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
PROFILE_PATH = DATA_DIR / "profile.json"
DRAFTS_DIR   = DATA_DIR / "drafts"
DRAFTS_DIR.mkdir(exist_ok=True)

# Declare the Jarvis voice component (served from components/voice_jarvis/)
_VOICE_DIR = ROOT / "components" / "voice_jarvis"
_jarvis_voice = components_v1.declare_component(
    "voice_jarvis",
    path=str(_VOICE_DIR),
)

st.set_page_config(
    page_title="Jarvis",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #0f172a; }
  .block-container { padding-top: 1.5rem; }
  .conf-card {
    background: #1e293b; border: 1px solid #334155;
    border-radius: 12px; padding: 16px 20px; margin: 10px 0;
  }
  .conf-card h4 { margin: 0 0 6px 0; color: #f1f5f9; }
  .conf-meta { color: #94a3b8; font-size: 13px; margin: 3px 0; }
  .pill {
    display: inline-block; border-radius: 999px;
    padding: 2px 10px; font-size: 12px; margin: 2px;
  }
  .pill-cyber  { background: rgba(239,68,68,0.15);  color: #fca5a5; }
  .pill-gcc    { background: rgba(59,130,246,0.15); color: #93c5fd; }
  .pill-leader { background: rgba(168,85,247,0.15); color: #c4b5fd; }
  .pill-global { background: rgba(16,185,129,0.15); color: #6ee7b7; }
  .article-box {
    background: #1e293b; border-left: 4px solid #3b82f6;
    border-radius: 8px; padding: 24px; line-height: 1.7;
    white-space: pre-wrap; font-size: 15px; color: #e2e8f0;
  }
  .save-btn { margin-top: 10px; }
</style>
""", unsafe_allow_html=True)

# ── profile helpers ───────────────────────────────────────────────────────────

DEFAULT_PROFILE = {
    "name":            "Rohit Aradhya",
    "title":           "VP Product Management",
    "company":         "Barracuda Networks",
    "bio":             (
        "Cybersecurity product executive with expertise in cloud security, "
        "email security, and leading global product teams. Focused on building "
        "enterprise-grade security products and driving GCC strategy in India."
    ),
    "expertise":       "Cloud Security, Email Security, Product Leadership, GCC Strategy, AI in Cybersecurity, Zero Trust",
    "speaking_topics": "Email Security in the AI Era, Building Cybersecurity Products, Zero Trust Architecture, GCC Leadership & Scale, Cloud Security Trends",
    "target_audience": "CISOs, Security Leaders, GCC Heads, IT Executives, Product Leaders",
    "location":        "India",
    "linkedin_url":    "",
}


def load_profile() -> dict:
    if PROFILE_PATH.exists():
        try:
            return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return DEFAULT_PROFILE.copy()


def save_profile(p: dict) -> None:
    PROFILE_PATH.write_text(json.dumps(p, indent=2, ensure_ascii=False), encoding="utf-8")


# ── Claude helpers ────────────────────────────────────────────────────────────

def get_client() -> Anthropic | None:
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key:
        return None
    return Anthropic(api_key=key)


def run_with_web_search(client: Anthropic, system: str, user_msg: str, max_tokens: int = 4000) -> str:
    """Run Claude with the web_search tool, looping until end_turn."""
    from anthropic import RateLimitError

    messages = [{"role": "user", "content": user_msg}]
    tools    = [{"type": "web_search_20250305", "name": "web_search"}]

    for _ in range(8):
        try:
            response = client.beta.messages.create(
                model      = "claude-sonnet-4-6",
                max_tokens = max_tokens,
                system     = system,
                messages   = messages,
                tools      = tools,
                betas      = ["web-search-2025-03-05"],
            )
        except RateLimitError:
            time.sleep(15)
            try:
                response = client.beta.messages.create(
                    model      = "claude-sonnet-4-6",
                    max_tokens = max_tokens,
                    system     = system,
                    messages   = messages,
                    tools      = tools,
                    betas      = ["web-search-2025-03-05"],
                )
            except RateLimitError:
                return "⚠️ Rate limit hit — please wait 60 seconds and try again."

        text = "".join(b.text for b in response.content if hasattr(b, "text"))

        if response.stop_reason == "end_turn":
            return text

        messages.append({"role": "assistant", "content": response.content})
        tool_results = [
            {"type": "tool_result", "tool_use_id": b.id, "content": ""}
            for b in response.content
            if getattr(b, "type", "") == "tool_use"
        ]
        if tool_results:
            messages.append({"role": "user", "content": tool_results})
        else:
            return text

    return text


def run_plain(client: Anthropic, system: str, user_msg: str, max_tokens: int = 800) -> str:
    from anthropic import RateLimitError
    try:
        response = client.messages.create(
            model      = "claude-sonnet-4-6",
            max_tokens = max_tokens,
            system     = system,
            messages   = [{"role": "user", "content": user_msg}],
        )
        return response.content[0].text if response.content else ""
    except RateLimitError:
        return ""


def stream_article(client: Anthropic, system: str, user_msg: str, max_tokens: int = 1500):
    with client.messages.stream(
        model      = "claude-sonnet-4-6",
        max_tokens = max_tokens,
        system     = system,
        messages   = [{"role": "user", "content": user_msg}],
    ) as stream:
        for chunk in stream.text_stream:
            yield chunk


# ── page constants ─────────────────────────────────────────────────────────────

PAGE_PROFILE = "👤  My Profile"
PAGE_SCOUT   = "🎤  Conference Scout"
PAGE_ARTICLE = "✍️  Article Studio"
PAGE_DRAFTS  = "📁  Saved Drafts"
PAGE_OPTIONS = [PAGE_PROFILE, PAGE_SCOUT, PAGE_ARTICLE, PAGE_DRAFTS]


def parse_voice_command(text: str) -> tuple[str, dict]:
    """Parse transcript (after 'Jarvis' is stripped) into (action, params)."""
    t = text.lower().strip()

    # "write/create/draft article about/on/regarding X" — check before generic nav
    if any(k in t for k in ("write", "create", "draft", "generate")) and \
       any(k in t for k in ("about", "on", "regarding")):
        for sep in ("about", "on", "regarding"):
            if sep in t:
                topic = t[t.index(sep) + len(sep):].strip()
                if topic:
                    return "article_topic", {"topic": topic}

    # Navigation keywords
    if any(k in t for k in ("profile", "my profile", "about me")):
        return "navigate", {"page": PAGE_PROFILE}
    if any(k in t for k in ("conference", "scout", "speaking", "opportunity", "opportunities", "events", "find")):
        return "navigate", {"page": PAGE_SCOUT}
    if any(k in t for k in ("article", "write", "studio", "linkedin", "content")):
        return "navigate", {"page": PAGE_ARTICLE}
    if any(k in t for k in ("draft", "drafts", "saved", "my drafts", "previous")):
        return "navigate", {"page": PAGE_DRAFTS}

    # Help
    if any(k in t for k in ("help", "commands", "what can you do", "options")):
        return "help", {}

    return "unknown", {"text": text}


# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🤖 Jarvis")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        PAGE_OPTIONS,
        label_visibility="collapsed",
        key="nav_radio",
    )
    st.markdown("---")

    # API key status
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if api_key:
        st.success("Claude API ✓")
    else:
        st.error("Claude API key missing")
        st.caption("Set ANTHROPIC_API_KEY in Streamlit Secrets")

    profile = load_profile()
    st.markdown("---")
    st.caption(f"**{profile['name']}**")
    st.caption(profile["title"])

    # ── Jarvis voice listener ───────────────────────────────────────────────
    st.markdown("---")
    # The component renders its own status/transcript UI (height ≈ 56 px)
    voice_result = _jarvis_voice(key="jarvis_listener", default=None)

    # Process a new command only when the id is new
    if voice_result and isinstance(voice_result, dict):
        cmd_id   = voice_result.get("id")
        cmd_text = voice_result.get("text", "")
        if cmd_id and cmd_id != st.session_state.get("_last_vc_id") and cmd_text:
            st.session_state["_last_vc_id"] = cmd_id
            action, params = parse_voice_command(cmd_text)
            if action == "navigate":
                st.session_state["nav_radio"] = params["page"]
                st.rerun()
            elif action == "article_topic":
                st.session_state["nav_radio"] = PAGE_ARTICLE
                st.session_state["_topic_prefill"] = params["topic"]
                st.rerun()
            # "help" and "unknown" — Jarvis JS already spoke feedback, nothing to do

    st.caption('💡 "Jarvis, go to conference scout"')


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: My Profile
# ══════════════════════════════════════════════════════════════════════════════

if page == "👤  My Profile":
    st.header("My Profile")
    st.caption("Used to personalise every speaker pitch and LinkedIn article.")

    profile = load_profile()
    with st.form("profile_form"):
        col1, col2 = st.columns(2)
        with col1:
            name    = st.text_input("Full Name",  value=profile.get("name", ""))
            title   = st.text_input("Job Title",  value=profile.get("title", ""))
            company = st.text_input("Company",    value=profile.get("company", ""))
            location = st.text_input("Location",  value=profile.get("location", ""))
        with col2:
            linkedin_url = st.text_input("LinkedIn URL", value=profile.get("linkedin_url", ""))
            target_audience = st.text_input(
                "Target Audience",
                value=profile.get("target_audience", ""),
                help="Who do you typically speak to or write for?",
            )

        bio = st.text_area(
            "Speaker Bio  (2-3 sentences)",
            value=profile.get("bio", ""),
            height=100,
        )
        expertise = st.text_area(
            "Areas of Expertise  (comma-separated)",
            value=profile.get("expertise", ""),
            height=80,
            help="e.g. Cloud Security, Email Security, GCC Strategy",
        )
        speaking_topics = st.text_area(
            "Preferred Speaking Topics  (comma-separated)",
            value=profile.get("speaking_topics", ""),
            height=80,
            help="Topics you feel confident presenting on",
        )

        submitted = st.form_submit_button("💾  Save Profile", type="primary")
        if submitted:
            save_profile({
                "name": name, "title": title, "company": company,
                "location": location, "linkedin_url": linkedin_url,
                "target_audience": target_audience, "bio": bio,
                "expertise": expertise, "speaking_topics": speaking_topics,
            })
            st.success("Profile saved!")
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Conference Scout
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🎤  Conference Scout":
    st.header("Conference Scout")
    st.caption(
        "Finds speaker slots, panel invitations and roundtable opportunities "
        "in the next 3 months — India first, then Middle East and Asia. "
        "Each result is scored against your expertise."
    )

    client = get_client()
    if not client:
        st.error("Add your ANTHROPIC_API_KEY to Streamlit Secrets to use this feature.")
        st.stop()

    profile = load_profile()

    INDIA_GCC = [
        "NASSCOM GCC Summit", "ET Edge GCC Summit",
        "Inductus GCC Summit", "3AI India events",
        "India GCC Leadership Forum", "GCC Leadership Federation events",
        "Economic Times GCC & Innovation Conclave",
        "CII GCC & Technology Forum",
    ]
    INDIA_LEADERSHIP = [
        "CII Annual Business Summit", "FICCI Annual Convention",
        "Economic Times CEO & CXO Roundtables", "Mint Leadership Summit",
        "Forbes India Leadership Summit", "NASSCOM Leadership Forum",
    ]
    INDIA_CYBER = [
        "DSCI Annual Information Security Summit",
        "Nullcon Goa", "Ground Zero Summit India",
        "NASSCOM Cybersecurity Leadership Summit",
        "Gartner Security Summit India",
    ]
    ME_GCC_CYBER = [
        "GITEX Technology Week Dubai",
        "GISEC Global Dubai", "UAE CISO Summit",
        "Saudi Arabia Cybersecurity Forum Riyadh",
        "Step Conference Dubai",
    ]
    ASIA_CYBER = [
        "Gartner Security & Risk Management Summit Singapore",
        "RSA Conference Asia Pacific",
        "Singapore International Cyber Week SICW",
        "ISC2 APAC",
    ]

    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.markdown("#### 🌏 Geography")
        geo_india = st.checkbox("🇮🇳 India", value=True)
        geo_me    = st.checkbox("🇦🇪 Middle East", value=True)
        geo_asia  = st.checkbox("🌏 Asia Pacific", value=True)

        st.markdown("#### 🎯 Category priority")
        focus = st.radio(
            "focus",
            ["GCC & Leadership first", "Cybersecurity first", "Equal weight"],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("#### 🎤 Opportunity types")
        opp_speaker    = st.checkbox("Speaker session / keynote", value=True)
        opp_panel      = st.checkbox("Panel discussion", value=True)
        opp_roundtable = st.checkbox("Roundtable / CXO invite", value=True)

        st.markdown("#### ➕ Additional")
        extra_keywords = st.text_input(
            "Extra keywords",
            placeholder="e.g. Women in Security, product leadership",
            label_visibility="collapsed",
        )

        search_btn = st.button("🔎  Find Opportunities", type="primary", use_container_width=True)

    with col_right:
        if search_btn:
            if not any([geo_india, geo_me, geo_asia]):
                st.warning("Select at least one geography.")
            elif not any([opp_speaker, opp_panel, opp_roundtable]):
                st.warning("Select at least one opportunity type.")
            else:
                targets_india, targets_me, targets_asia = [], [], []

                if geo_india:
                    if focus == "GCC & Leadership first":
                        targets_india = INDIA_GCC + INDIA_LEADERSHIP + INDIA_CYBER
                    elif focus == "Cybersecurity first":
                        targets_india = INDIA_CYBER + INDIA_GCC + INDIA_LEADERSHIP
                    else:
                        targets_india = INDIA_GCC + INDIA_CYBER + INDIA_LEADERSHIP
                if geo_me:
                    targets_me = ME_GCC_CYBER
                if geo_asia:
                    targets_asia = ASIA_CYBER
                if extra_keywords:
                    targets_india.append(extra_keywords)

                opp_types = ", ".join(filter(None, [
                    "speaker session or keynote slot" if opp_speaker    else "",
                    "panel discussion"               if opp_panel       else "",
                    "roundtable or CXO invite"       if opp_roundtable  else "",
                ]))

                today = datetime.date.today()
                three_months = today + datetime.timedelta(days=92)
                date_window  = f"{today.strftime('%B %d, %Y')} to {three_months.strftime('%B %d, %Y')}"

                system_prompt = (
                    f"Research assistant for {profile['name']}, {profile['title']} at {profile['company']}. "
                    f"Expertise: {profile['expertise']}. "
                    "Find real speaking/panel/roundtable opportunities at the listed events. "
                    "Score each: 🔴 HIGH / 🟡 MEDIUM / ⚪ LOW match. "
                    "Only include events in the given date window. "
                    "Group by geography: India first, then Middle East, then Asia."
                )

                geo_sections = []
                if targets_india:
                    geo_sections.append(
                        "### 🇮🇳 INDIA (search these first — highest priority)\n"
                        + "\n".join(f"- {t}" for t in targets_india)
                    )
                if targets_me:
                    geo_sections.append(
                        "### 🇦🇪 MIDDLE EAST\n"
                        + "\n".join(f"- {t}" for t in targets_me)
                    )
                if targets_asia:
                    geo_sections.append(
                        "### 🌏 ASIA PACIFIC\n"
                        + "\n".join(f"- {t}" for t in targets_asia)
                    )

                user_msg = (
                    f"Find **{opp_types}** opportunities at these events between **{date_window}**.\n\n"
                    + "\n\n".join(geo_sections)
                    + "\n\n---\n"
                    "For each verified event give:\n"
                    "- **Match**: 🔴 HIGH / 🟡 MEDIUM / ⚪ LOW (one sentence why)\n"
                    "- **Dates & location**\n"
                    "- **Opportunity & status** (open/closed/invite-only)\n"
                    "- **How to apply** (URL or process)\n\n"
                    "Sort: HIGH first, then MEDIUM, then LOW. Skip unverified events."
                )

                with st.spinner("Searching India, Middle East and Asia for opportunities…"):
                    result = run_with_web_search(client, system_prompt, user_msg, max_tokens=3000)

                st.markdown(result)
                st.session_state["scout_result"] = result

                st.divider()
                st.markdown("#### ✍️ Generate a Submission")
                conf_name = st.text_input(
                    "Conference / event name from the results above:",
                    key="pitch_conf",
                    placeholder="e.g. DSCI Annual Information Security Summit",
                )
                opp_type_pitch = st.selectbox(
                    "Opportunity type",
                    ["Speaker session", "Panel discussion", "Roundtable / CXO invite", "Keynote"],
                    key="pitch_opp_type",
                )
                pitch_btn = st.button("📝  Draft my submission", key="pitch_btn", type="primary")

                if pitch_btn and conf_name:
                    pitch_system = (
                        f"You write speaker and panel proposals on behalf of {profile['name']}, "
                        f"{profile['title']} at {profile['company']}.\n\n"
                        f"Bio: {profile['bio']}\n"
                        f"Expertise: {profile['expertise']}\n"
                        f"Speaking topics: {profile['speaking_topics']}\n"
                        f"Target audience: {profile['target_audience']}"
                    )
                    pitch_msg = (
                        f"Write a compelling **{opp_type_pitch.lower()} proposal** for **{conf_name}**.\n\n"
                        "Include:\n"
                        "1. **Proposed title** (punchy, specific, audience-facing)\n"
                        "2. **Abstract / description** (150–200 words — what participants will learn or discuss)\n"
                        "3. **Key takeaways or discussion points** (3 bullet points)\n"
                        "4. **Why this fits this event's audience** (2–3 sentences)\n"
                        "5. **Speaker bio** (100 words, third person, tailored to this event)\n\n"
                        "Tone: authoritative but not salesy. Specific, not generic. "
                        "Avoid vendor-speak — position the speaker as an independent expert and thought leader."
                    )
                    with st.spinner(f"Drafting {opp_type_pitch.lower()} submission for {conf_name}…"):
                        pitch = run_with_web_search(client, pitch_system, pitch_msg, max_tokens=1000)

                    st.markdown("---")
                    st.markdown(f"#### 📄 {opp_type_pitch} Submission — {conf_name}")
                    st.markdown(pitch)

                    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M")
                    slug = conf_name[:30].replace(" ", "_")
                    path = DRAFTS_DIR / f"pitch_{ts}_{slug}.md"
                    path.write_text(
                        f"# {opp_type_pitch}: {conf_name}\n"
                        f"_Generated {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}_\n\n"
                        + pitch,
                        encoding="utf-8",
                    )
                    st.success(f"Saved to drafts → {path.name}")

        else:
            st.info(
                "Set your geography, category priority and opportunity types on the left, "
                "then click **Find Opportunities**.\n\n"
                "Results are scored 🔴 HIGH / 🟡 MEDIUM / ⚪ LOW match against your profile "
                "and sorted best-first."
            )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Article Studio
# ══════════════════════════════════════════════════════════════════════════════

elif page == "✍️  Article Studio":
    st.header("Article Studio")
    st.caption("Claude researches current context from the web, then writes a LinkedIn article in your voice.")

    client = get_client()
    if not client:
        st.error("Add your ANTHROPIC_API_KEY to Streamlit Secrets to use this feature.")
        st.stop()

    profile = load_profile()

    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.markdown("#### 📝 Article Settings")
        topic = st.text_area(
            "Topic / prompt",
            value=st.session_state.pop("_topic_prefill", ""),
            height=100,
            placeholder=(
                "e.g. Why AI is making email security harder, not easier\n"
                "e.g. What GCC leaders need to know about cyber risk in 2026\n"
                "e.g. The hidden cost of alert fatigue in security teams"
            ),
        )
        tone = st.selectbox(
            "Tone",
            [
                "Thought leadership — strategic, visionary, data-driven",
                "Practical advice — actionable, specific, how-to",
                "News reaction — timely take on a recent event or trend",
                "Educational — explain a complex concept simply",
                "Personal story — first-person experience and lessons learned",
            ],
        )
        length = st.selectbox("Length", ["Short (400–500 words)", "Standard (600–800 words)", "Long (900–1100 words)"])
        include_research = st.checkbox("Add AI research context (key facts & examples)", value=True)
        generate_btn = st.button("✨  Generate Article", type="primary", use_container_width=True)

    with col_right:
        if generate_btn:
            if not topic.strip():
                st.warning("Enter a topic first.")
            else:
                article_system = (
                    f"Write LinkedIn articles for {profile['name']}, {profile['title']} at {profile['company']}. "
                    f"Expertise: {profile['expertise']}. Audience: {profile['target_audience']}. "
                    "Style: first person, confident, short paragraphs, no bullet points or headers, "
                    "hook opening line, end with a question or CTA, 6-8 hashtags at end. "
                    "Specific and concrete — no buzzword fluff."
                )

                research_context = ""
                if include_research:
                    with st.spinner("🔍 Gathering research context..."):
                        research_context = run_plain(
                            client,
                            "Research assistant. Provide key facts, statistics, trends and concrete examples on the topic. Be concise — 150 words max.",
                            f"Key facts, stats and examples about: {topic}",
                            max_tokens=300,
                        )

                length_map = {
                    "Short (400–500 words)":    ("400-500 words", 700),
                    "Standard (600–800 words)": ("600-800 words", 1100),
                    "Long (900–1100 words)":    ("900-1100 words", 1500),
                }
                word_count, article_max_tokens = length_map[length]

                user_msg = f"Write a LinkedIn article ({word_count}, tone: {tone.split('—')[0].strip()}) about:\n\n{topic}"
                if research_context:
                    user_msg += f"\n\nContext (use specific examples):\n{research_context}"

                st.markdown("#### 📄 Generated Article")
                article_placeholder = st.empty()
                full_article = ""

                with st.spinner("Writing your article..."):
                    try:
                        for chunk in stream_article(client, article_system, user_msg, max_tokens=article_max_tokens):
                            full_article += chunk
                            article_placeholder.markdown(
                                '<div class="article-box">' + full_article + "</div>",
                                unsafe_allow_html=True,
                            )
                    except Exception as e:
                        if "rate_limit" in str(e).lower() or "429" in str(e):
                            st.error("Rate limit reached — please wait 60 seconds and click Generate again.")
                        else:
                            st.error(f"Error: {e}")

                st.divider()
                col_a, col_b, col_c = st.columns(3)

                with col_a:
                    if st.button("💾  Save Draft", use_container_width=True):
                        ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M")
                        slug = topic[:40].replace(" ", "_").replace("/", "-")
                        path = DRAFTS_DIR / f"article_{ts}_{slug}.md"
                        path.write_text(
                            f"# {topic}\n_Generated {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}_\n\n{full_article}",
                            encoding="utf-8",
                        )
                        st.success(f"Saved: {path.name}")

                with col_b:
                    st.download_button(
                        "⬇️  Download .txt",
                        data=full_article,
                        file_name=f"linkedin_{datetime.datetime.now().strftime('%Y%m%d')}.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )

                with col_c:
                    st.text_area(
                        "Copy from here:",
                        value=full_article,
                        height=80,
                        key="copy_box",
                        help="Select all (Ctrl+A) and copy",
                        label_visibility="collapsed",
                    )

        else:
            st.info("Enter your topic and click **Generate Article**.")
            st.markdown("#### 💡 Topic ideas from your expertise")
            ideas = [
                "Why email security is the most underrated attack vector in 2026",
                "What GCC leaders in India should know about cybersecurity responsibility",
                "The AI paradox in cybersecurity: more tools, more risk?",
                "Building a security-first culture in a Global Capability Centre",
                "Zero Trust is not a product — it's a mindset",
                "Why attackers love your cloud migration",
                "What a cybersecurity product leader learned from 100 CISO conversations",
                "The real cost of a data breach that nobody talks about",
            ]
            for idea in ideas:
                if st.button(idea, key=idea, use_container_width=True):
                    st.session_state["_topic_prefill"] = idea
                    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Saved Drafts
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📁  Saved Drafts":
    st.header("Saved Drafts")

    drafts = sorted(DRAFTS_DIR.glob("*.md"), reverse=True)
    if not drafts:
        st.info("No drafts yet. Generate articles or speaker pitches to save them here.")
    else:
        for draft in drafts:
            label = draft.stem.replace("_", " ").replace("article ", "📄 ").replace("pitch ", "🎤 ")
            with st.expander(label):
                content = draft.read_text(encoding="utf-8")
                st.markdown(content)
                col1, col2 = st.columns(2)
                with col1:
                    st.download_button(
                        "⬇️ Download",
                        data=content,
                        file_name=draft.name.replace(".md", ".txt"),
                        mime="text/plain",
                        key=f"dl_{draft.name}",
                    )
                with col2:
                    if st.button("🗑️ Delete", key=f"del_{draft.name}"):
                        draft.unlink()
                        st.rerun()
