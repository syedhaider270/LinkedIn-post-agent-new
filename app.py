import os
import re
import secrets
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import requests
import streamlit as st
from groq import Groq

# ==============================================================================
# PAGE CONFIGURATION & MINIMALIST STYLING
# ==============================================================================
st.set_page_config(
    page_title="LinkedIn Post Agent",
    page_icon="💼",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 720px;
        }
        div.stButton > button {
            border-radius: 8px;
            font-weight: 600;
            padding: 0.55rem 1.2rem;
        }
        div.stLinkButton > a {
            border-radius: 8px;
            font-weight: 600;
            padding: 0.6rem 1.2rem;
            text-align: center;
            background-color: #0A66C2;
            color: #FFFFFF !important;
            border: none;
        }
        div.stLinkButton > a:hover {
            background-color: #004182;
            color: #FFFFFF !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# CONFIGURATION & ASCII SANITIZATION
# ==============================================================================
LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_API_VERSION = "202606"
LINKEDIN_SCOPES = "openid profile w_member_social"
GROQ_MODEL = "openai/gpt-oss-120b"


def sanitize_ascii(value: Optional[Any]) -> str:
    """Strip accidental non-ASCII characters, whitespace, and stray outer quotes."""
    if value is None:
        return ""
    cleaned = "".join(ch for ch in str(value) if ord(ch) < 128).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _search_secrets_mapping(mapping: Any, target_key: str) -> str:
    """Search top-level and nested mappings in st.secrets case-insensitively."""
    if not mapping:
        return ""
    target_lower = target_key.lower()
    nested_mappings: List[Any] = []

    try:
        items = list(mapping.items())
    except Exception:
        return ""

    for k, v in items:
        key_str = str(k).strip()
        if key_str.lower() == target_lower and not isinstance(v, dict):
            val_str = sanitize_ascii(v)
            if val_str:
                return val_str
        elif isinstance(v, dict):
            nested_mappings.append(v)

    for submap in nested_mappings:
        found = _search_secrets_mapping(submap, target_key)
        if found:
            return found

    return ""


def infer_redirect_uri() -> str:
    """Best-effort fallback for redirect URI from request headers if not explicitly set."""
    try:
        headers = st.context.headers
        if headers:
            host = sanitize_ascii(
                headers.get("x-forwarded-host") or headers.get("host") or ""
            )
            proto = sanitize_ascii(headers.get("x-forwarded-proto") or "https")
            if host:
                scheme = proto.split(",")[0].strip() or "https"
                clean_host = host.split(",")[0].strip().rstrip("/")
                return f"{scheme}://{clean_host}"
    except Exception:
        pass
    return ""


def get_config(key: str) -> str:
    """Read configuration from st.secrets (top-level or nested) with os.environ fallback."""
    val = ""
    try:
        val = _search_secrets_mapping(st.secrets, key)
    except Exception:
        val = ""

    if not val:
        val = sanitize_ascii(os.environ.get(key, ""))

    if not val:
        for env_k, env_v in os.environ.items():
            if env_k.strip().lower() == key.lower():
                val = sanitize_ascii(env_v)
                if val:
                    break

    if not val and key == "LINKEDIN_REDIRECT_URI":
        val = infer_redirect_uri()

    return val


def load_runtime_config() -> Dict[str, str]:
    """Load and sanitize all required runtime configuration values."""
    return {
        "GROQ_API_KEY": get_config("GROQ_API_KEY"),
        "LINKEDIN_CLIENT_ID": get_config("LINKEDIN_CLIENT_ID"),
        "LINKEDIN_CLIENT_SECRET": get_config("LINKEDIN_CLIENT_SECRET"),
        "LINKEDIN_REDIRECT_URI": get_config("LINKEDIN_REDIRECT_URI"),
    }


# ==============================================================================
# UNICODE LINKEDIN NATIVE FORMATTING ENGINE
# ==============================================================================
_BOLD_UPPER = 0x1D5D4         # A-Z -> 𝗔-𝗭
_BOLD_LOWER = 0x1D5EE         # a-z -> 𝗮-𝘇
_BOLD_DIGIT = 0x1D7EC         # 0-9 -> 𝟬-𝟵
_ITALIC_UPPER = 0x1D608       # A-Z -> 𝘈-𝘡
_ITALIC_LOWER = 0x1D622       # a-z -> 𝘢-𝘻
_BOLD_ITALIC_UPPER = 0x1D63C  # A-Z -> 𝘼-𝙕
_BOLD_ITALIC_LOWER = 0x1D656  # a-z -> 𝙖-𝙯


def _to_unicode_style(text: str, style: str) -> str:
    """Convert ASCII alphanumeric characters into Mathematical Sans-Serif Unicode."""
    out: List[str] = []
    for ch in text:
        code = ord(ch)
        if style == "bold":
            if 65 <= code <= 90:
                out.append(chr(_BOLD_UPPER + (code - 65)))
            elif 97 <= code <= 122:
                out.append(chr(_BOLD_LOWER + (code - 97)))
            elif 48 <= code <= 57:
                out.append(chr(_BOLD_DIGIT + (code - 48)))
            else:
                out.append(ch)
        elif style == "italic":
            if 65 <= code <= 90:
                out.append(chr(_ITALIC_UPPER + (code - 65)))
            elif 97 <= code <= 122:
                out.append(chr(_ITALIC_LOWER + (code - 97)))
            else:
                out.append(ch)
        elif style == "bold_italic":
            if 65 <= code <= 90:
                out.append(chr(_BOLD_ITALIC_UPPER + (code - 65)))
            elif 97 <= code <= 122:
                out.append(chr(_BOLD_ITALIC_LOWER + (code - 97)))
            elif 48 <= code <= 57:
                out.append(chr(_BOLD_DIGIT + (code - 48)))
            else:
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def format_for_linkedin(raw_text: str) -> str:
    """
    Transform Markdown and //highlight// syntax into native LinkedIn Unicode formatting.
    Preserves URLs (http://, https://) untouched.
    """
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n")

    # 1. Remove code fences (```lang ... ```) while keeping inner text
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", text)
    text = text.replace("```", "")

    # 2. Remove horizontal rules (---, ***, ___)
    text = re.sub(r"^\s*([-*_]){3,}\s*$", "", text, flags=re.MULTILINE)

    # 3. Protect URLs from //highlight// and _italic_ transformations
    urls: List[str] = []

    def _stash_url(match: re.Match) -> str:
        urls.append(match.group(0))
        return f"__URL_TOKEN_{len(urls) - 1}__"

    text = re.sub(r"https?://[^\s)\]>]+", _stash_url, text)

    # 4. Markdown headings (# Heading -> Bold text)
    text = re.sub(
        r"^\s{0,3}#{1,6}\s+(.+?)\s*$",
        lambda m: _to_unicode_style(m.group(1), "bold"),
        text,
        flags=re.MULTILINE,
    )

    # 5. Bold + Italic (***text*** or ___text___)
    text = re.sub(
        r"\*\*\*(.+?)\*\*\*|___(.+?)___",
        lambda m: _to_unicode_style(m.group(1) or m.group(2), "bold_italic"),
        text,
        flags=re.DOTALL,
    )

    # 6. Bold (**text** or __text__)
    text = re.sub(
        r"\*\*(.+?)\*\*|__(.+?)__",
        lambda m: _to_unicode_style(m.group(1) or m.group(2), "bold"),
        text,
        flags=re.DOTALL,
    )

    # 7. //highlighted// -> Bold
    text = re.sub(
        r"(?<![:/])//([^\s/][^/\n]*?[^\s/]|[^\s/])//",
        lambda m: _to_unicode_style(m.group(1), "bold"),
        text,
    )

    # 8. Italic (*text* or _text_)
    text = re.sub(
        r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)|(?<!_)_(?!_)(.+?)(?<!_)_(?!_)",
        lambda m: _to_unicode_style(m.group(1) or m.group(2), "italic"),
        text,
        flags=re.DOTALL,
    )

    # 9. Inline code (`code`) -> clean text
    text = re.sub(r"`([^`\n]+)`", r"\1", text)

    # 10. Markdown bullets (- item or * item) -> clean • bullets
    text = re.sub(r"^\s*[-*]\s+", "• ", text, flags=re.MULTILINE)

    # 11. Restore stashed URLs
    for idx, url in enumerate(urls):
        text = text.replace(f"__URL_TOKEN_{idx}__", url)

    # 12. Collapse 3+ consecutive blank lines into 2
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


# ==============================================================================
# CHUNKING ENGINE FOR UNLIMITED POST LENGTH (> 3,000 CHARS)
# ==============================================================================
def split_into_linkedin_chunks(text: str, max_len: int = 2950) -> List[str]:
    """
    Split text cleanly into LinkedIn-safe chunks (<= 2,950 chars).
    If total text <= 3,000 chars, returns a single unmodified chunk.
    Otherwise splits along paragraph/sentence boundaries and appends (1/N), (2/N).
    """
    cleaned = text.strip()
    if len(cleaned) <= 3000:
        return [cleaned]

    effective_limit = max_len - 15
    paragraphs = cleaned.split("\n\n")
    raw_chunks: List[str] = []
    current = ""

    def _flush_current() -> None:
        nonlocal current
        if current.strip():
            raw_chunks.append(current.strip())
            current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= effective_limit:
            current = candidate
            continue

        _flush_current()

        if len(para) <= effective_limit:
            current = para
            continue

        sentences = re.split(r"(?<=[.!?])\s+", para)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            sent_candidate = f"{current} {sent}".strip() if current else sent
            if len(sent_candidate) <= effective_limit:
                current = sent_candidate
            else:
                _flush_current()
                if len(sent) <= effective_limit:
                    current = sent
                else:
                    words = sent.split(" ")
                    for word in words:
                        word_candidate = f"{current} {word}".strip() if current else word
                        if len(word_candidate) <= effective_limit:
                            current = word_candidate
                        else:
                            _flush_current()
                            current = word[:effective_limit]

    _flush_current()

    total = len(raw_chunks)
    if total <= 1:
        return raw_chunks

    return [f"{chunk}\n\n({idx}/{total})" for idx, chunk in enumerate(raw_chunks, start=1)]


# ==============================================================================
# LINKEDIN OAUTH 2.0 & REST API HELPERS
# ==============================================================================
def build_linkedin_auth_url(cfg: Dict[str, str]) -> str:
    """Build LinkedIn OAuth 2.0 authorization URL with CSRF state."""
    if "oauth_state" not in st.session_state:
        st.session_state["oauth_state"] = secrets.token_urlsafe(24)

    params = {
        "response_type": "code",
        "client_id": cfg["LINKEDIN_CLIENT_ID"],
        "redirect_uri": cfg["LINKEDIN_REDIRECT_URI"],
        "state": st.session_state["oauth_state"],
        "scope": LINKEDIN_SCOPES,
    }
    return f"{LINKEDIN_AUTH_URL}?{urlencode(params)}"


def exchange_code_for_token(auth_code: str, cfg: Dict[str, str]) -> Tuple[bool, str, Optional[str]]:
    """Exchange OAuth authorization code for an access token."""
    payload = {
        "grant_type": "authorization_code",
        "code": auth_code,
        "redirect_uri": cfg["LINKEDIN_REDIRECT_URI"],
        "client_id": cfg["LINKEDIN_CLIENT_ID"],
        "client_secret": cfg["LINKEDIN_CLIENT_SECRET"],
    }
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    resp = requests.post(LINKEDIN_TOKEN_URL, data=payload, headers=headers, timeout=20)
    if resp.status_code != 200:
        return False, f"HTTP {resp.status_code}: {resp.text}", None
    data = resp.json()
    token = sanitize_ascii(data.get("access_token", ""))
    if not token:
        return False, f"Token missing in response: {resp.text}", None
    return True, "OK", token


def fetch_linkedin_profile(access_token: str) -> Tuple[bool, str, Optional[Dict[str, str]]]:
    """Fetch user's OpenID sub ID and display name from LinkedIn userinfo endpoint."""
    headers = {"Authorization": f"Bearer {access_token}"}
    resp = requests.get(LINKEDIN_USERINFO_URL, headers=headers, timeout=20)
    if resp.status_code != 200:
        return False, f"HTTP {resp.status_code}: {resp.text}", None

    info = resp.json()
    sub = sanitize_ascii(info.get("sub", ""))
    name = (
        info.get("name")
        or f"{info.get('given_name', '')} {info.get('family_name', '')}".strip()
        or "LinkedIn Member"
    )
    if not sub:
        return False, f"User 'sub' ID missing in userinfo response: {resp.text}", None

    return True, "OK", {"sub": sub, "urn": f"urn:li:person:{sub}", "name": name}


def publish_to_linkedin(
    access_token: str, author_urn: str, text: str
) -> Tuple[bool, List[str]]:
    """Publish formatted text to LinkedIn via /rest/posts (auto-chunked if > 3,000 chars)."""
    formatted_text = format_for_linkedin(text)
    chunks = split_into_linkedin_chunks(formatted_text, max_len=2950)

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Linkedin-Version": LINKEDIN_API_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }

    post_ids: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        payload = {
            "author": author_urn,
            "commentary": chunk,
            "visibility": "PUBLIC",
            "distribution": {
                "feedDistribution": "MAIN_FEED",
                "targetEntities": [],
                "thirdPartyDistributionChannels": [],
            },
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }
        resp = requests.post(
            LINKEDIN_POSTS_URL, json=payload, headers=headers, timeout=25
        )
        if resp.status_code not in (200, 201):
            return (
                False,
                [
                    f"Failed on part {idx}/{len(chunks)} — HTTP {resp.status_code}: {resp.text}"
                ],
            )
        restli_id = resp.headers.get("x-restli-id") or resp.headers.get("X-RestLi-Id") or "Created"
        post_ids.append(restli_id)

    return True, post_ids


# ==============================================================================
# GROQ AI GENERATION ENGINE
# ==============================================================================
SYSTEM_PROMPT = """You are an elite LinkedIn Growth Strategist, B2B SEO Copywriter, and Inbound Lead-Generation Expert.

Your task is to write a high-converting, authoritative LinkedIn post on the user's given topic.

Follow this exact high-performing LinkedIn structure:
1. **2-Line Keyword-Rich Hook:**
   - Line 1: A bold, scroll-stopping statement, counter-intuitive insight, or sharp outcome packed with relevant industry keywords.
   - Line 2: An open-loop curiosity gap that compels the reader to click "...see more".
2. **Scannable, High-Value Body:**
   - Use short 1–2 sentence paragraphs with generous line spacing for effortless mobile reading.
   - Include a crisp framework, actionable steps, or real-world breakdown using bullet points (`- `) and **bold** key phrases for emphasis.
   - Avoid fluff, clichés, corporate jargon, or robotic intros. Deliver concrete, practical takeaways.
3. **Low-Friction Inbound CTA:**
   - End with a specific, easy-to-answer question or natural invitation to comment/DM (e.g., asking for their experience or offering a quick takeaway) to spark meaningful conversation and inbound leads.
4. **Targeted Hashtags:**
   - Finish with 3 to 5 niche-relevant, searchable hashtags on the final line.

Write the post directly without any preamble, explanation, or meta-commentary."""


def generate_linkedin_post(topic: str, groq_api_key: str) -> str:
    """Generate a LinkedIn post using Groq and format it natively for LinkedIn."""
    client = Groq(api_key=groq_api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Write a high-converting LinkedIn post about: {topic}"},
        ],
        temperature=0.7,
        max_tokens=2048,
    )
    raw_content = completion.choices[0].message.content or ""
    return format_for_linkedin(raw_content)


# ==============================================================================
# OAUTH REDIRECT CALLBACK HANDLER
# ==============================================================================
def handle_oauth_callback(cfg: Dict[str, str]) -> None:
    """Automatically detect ?code=... in query_params, exchange token, and load profile."""
    query_params = st.query_params
    if "error" in query_params:
        err = query_params.get("error", "unknown_error")
        err_desc = query_params.get("error_description", "")
        st.query_params.clear()
        st.error(f"LinkedIn Authorization Error ({err}): {err_desc}")
        return

    if "code" in query_params:
        auth_code = sanitize_ascii(query_params.get("code", ""))
        if auth_code:
            with st.spinner("Connecting your LinkedIn account..."):
                ok_token, msg_token, token = exchange_code_for_token(auth_code, cfg)
                if not ok_token or not token:
                    st.query_params.clear()
                    st.error(f"LinkedIn Token Exchange Failed — {msg_token}")
                    return

                ok_prof, msg_prof, profile = fetch_linkedin_profile(token)
                if not ok_prof or not profile:
                    st.query_params.clear()
                    st.error(f"LinkedIn Profile Fetch Failed — {msg_prof}")
                    return

                st.session_state["li_access_token"] = token
                st.session_state["li_author_urn"] = profile["urn"]
                st.session_state["li_user_name"] = profile["name"]
                st.query_params.clear()
                st.rerun()


# ==============================================================================
# MAIN APPLICATION UI
# ==============================================================================
def main() -> None:
    st.title("💼 LinkedIn Post Agent")
    st.caption("Generate SEO-optimized, native-formatted LinkedIn posts and publish in one click.")

    cfg = load_runtime_config()
    missing_keys = [name for name, val in cfg.items() if not val]

    if missing_keys:
        present_keys = [name for name, val in cfg.items() if val]
        st.error(
            f"Application setup incomplete. Missing server configuration: {', '.join(missing_keys)}"
        )
        st.caption(
            f"Detected keys: {', '.join(present_keys) if present_keys else 'None'}. "
            "Add these exact keys in Streamlit Cloud -> Manage app -> Settings -> Secrets (or your environment variables), then reboot the app."
        )
        st.stop()

    # Handle OAuth callback seamlessly
    handle_oauth_callback(cfg)

    # --------------------------------------------------------------------------
    # 1. TOP CONNECTION BAR
    # --------------------------------------------------------------------------
    is_connected = bool(
        st.session_state.get("li_access_token") and st.session_state.get("li_author_urn")
    )

    if not is_connected:
        auth_url = build_linkedin_auth_url(cfg)
        st.link_button(
            "Connect LinkedIn (Sign in with Google)",
            url=auth_url,
            use_container_width=True,
        )
        st.caption(
            "Tip: On LinkedIn's login screen, you can click **Sign in with Google** for instant access."
        )
    else:
        col_status, col_disc = st.columns([4, 1], vertical_alignment="center")
        with col_status:
            st.success(f"Connected to LinkedIn as **{st.session_state['li_user_name']}**")
        with col_disc:
            if st.button("Disconnect", use_container_width=True):
                for key in ("li_access_token", "li_author_urn", "li_user_name", "oauth_state"):
                    st.session_state.pop(key, None)
                st.rerun()

    st.divider()

    # --------------------------------------------------------------------------
    # 2. TOPIC INPUT & GENERATION
    # --------------------------------------------------------------------------
    topic = st.text_input(
        "Enter your topic",
        placeholder="e.g., 5 mistakes B2B founders make when scaling outbound sales",
    )

    if st.button("Generate LinkedIn Post", type="primary", use_container_width=True):
        if not topic.strip():
            st.warning("Please enter a topic first.")
        else:
            with st.spinner("Crafting your LinkedIn post..."):
                try:
                    formatted_post = generate_linkedin_post(topic.strip(), cfg["GROQ_API_KEY"])
                    st.session_state["draft_post"] = formatted_post
                except Exception as exc:
                    st.error(f"Groq Generation Error: {exc}")

    # --------------------------------------------------------------------------
    # 3. EDITABLE DRAFT, LIVE CHARACTER COUNTER & ONE-CLICK PUBLISHING
    # --------------------------------------------------------------------------
    if "draft_post" in st.session_state and st.session_state["draft_post"]:
        st.subheader("Your LinkedIn Post")

        edited_post = st.text_area(
            "Edit your post before publishing (Markdown & //bold// auto-format on publish)",
            value=st.session_state["draft_post"],
            height=340,
            key="post_editor",
        )
        st.session_state["draft_post"] = edited_post

        char_count = len(edited_post.strip())
        if char_count <= 3000:
            st.caption(f"Character count: **{char_count:,} / 3,000** (Publishes as 1 post)")
        else:
            estimated_parts = len(split_into_linkedin_chunks(format_for_linkedin(edited_post)))
            st.caption(
                f"Character count: **{char_count:,}** (Exceeds 3,000 limit — will automatically publish as **{estimated_parts} connected posts**)"
            )

        col_fmt, col_pub = st.columns([1, 2])
        with col_fmt:
            if st.button("Apply Unicode Formatting", use_container_width=True):
                st.session_state["draft_post"] = format_for_linkedin(edited_post)
                st.rerun()

        with col_pub:
            publish_clicked = st.button(
                "Publish to LinkedIn",
                type="primary",
                use_container_width=True,
                disabled=not is_connected,
            )

        if not is_connected:
            st.info("Connect your LinkedIn account at the top to publish directly.")

        if publish_clicked and is_connected:
            if not edited_post.strip():
                st.warning("Post content cannot be empty.")
            else:
                with st.spinner("Publishing to LinkedIn..."):
                    ok_pub, details = publish_to_linkedin(
                        access_token=st.session_state["li_access_token"],
                        author_urn=st.session_state["li_author_urn"],
                        text=edited_post,
                    )
                    if ok_pub:
                        if len(details) == 1:
                            st.success(f"Published successfully to LinkedIn! (Post ID: `{details[0]}`)")
                        else:
                            st.success(
                                f"Published successfully as {len(details)} posts! (IDs: {', '.join(details)})"
                            )
                    else:
                        st.error(f"LinkedIn Publish Failed — {details[0]}")


if __name__ == "__main__":
    main()
