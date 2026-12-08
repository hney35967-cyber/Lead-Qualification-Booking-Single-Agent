import json
import os
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from openai import OpenAI

LEADS_FILE = Path("leads.json")
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "openai/gpt-oss-120b")
DEFAULT_BOOKING_URL = os.getenv("BOOKING_URL", "https://calendly.com/your-team/discovery-call")
DEFAULT_BUSINESS_NAME = os.getenv("BUSINESS_NAME", "Apex Automation Studio")


def load_leads() -> list[dict[str, Any]]:
    """Load saved leads from leads.json safely."""
    if not LEADS_FILE.exists():
        return []
    try:
        raw = LEADS_FILE.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def write_leads(leads: list[dict[str, Any]]) -> None:
    """Persist leads list to leads.json."""
    LEADS_FILE.write_text(json.dumps(leads, indent=2, ensure_ascii=False), encoding="utf-8")


def save_lead(
    name: str,
    company: str,
    need: str,
    budget: str,
    timeline: str,
    status: str,
    notes: str = "",
) -> dict[str, Any]:
    """Append a qualified or unqualified lead record with a UTC timestamp to leads.json."""
    leads = load_leads()
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "name": name.strip() or "Unknown",
        "company": company.strip() or "Unknown",
        "need": need.strip(),
        "budget": budget.strip(),
        "timeline": timeline.strip(),
        "status": status.strip(),
        "notes": notes.strip(),
    }
    leads.append(record)
    write_leads(leads)
    return {"saved": True, "lead": record}


def get_booking_link(lead_name: str, service_type: str, base_booking_url: str) -> dict[str, str]:
    """Return a formatted booking URL with pre-filled query parameters for qualified leads."""
    clean_base = base_booking_url.strip() or DEFAULT_BOOKING_URL
    separator = "&" if "?" in clean_base else "?"
    params = urllib.parse.urlencode(
        {
            "name": lead_name.strip(),
            "a1": service_type.strip(),
        }
    )
    booking_url = f"{clean_base}{separator}{params}"
    return {"booking_url": booking_url}


def notify_team(lead_name: str, summary: str, business_name: str) -> dict[str, Any]:
    """Log and queue an instant alert in the UI and console when a high-value lead is captured."""
    alert_text = f"[{business_name}] High-value lead captured — {lead_name}: {summary}"
    print(alert_text, flush=True)
    alerts = st.session_state.setdefault("team_alerts", [])
    alerts.append(alert_text)
    return {"notified": True, "alert": alert_text}


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "save_lead",
            "description": (
                "Saves a lead record with timestamp to local leads.json. Call once you have "
                "gathered core discovery details and determined qualification status."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Lead's full or first name."},
                    "company": {"type": "string", "description": "Lead's business or company name."},
                    "need": {"type": "string", "description": "Specific problem or service needed (e.g., AI automation, web app, workflow setup)."},
                    "budget": {"type": "string", "description": "Estimated budget range (e.g., $1,500, $500-$1,000, $0)."},
                    "timeline": {"type": "string", "description": "Target timeline (e.g., 2 weeks, 1 month, browsing)."},
                    "status": {
                        "type": "string",
                        "enum": ["Qualified", "Unqualified / Early Stage"],
                        "description": "Qualification result based on need, budget (>= $500), and timeline (within 1-3 months).",
                    },
                    "notes": {"type": "string", "description": "Concise summary of context, fit, or next steps."},
                },
                "required": ["name", "company", "need", "budget", "timeline", "status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_booking_link",
            "description": "Generates a formatted booking link with pre-filled parameters for qualified leads.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lead_name": {"type": "string", "description": "Qualified lead's name."},
                    "service_type": {"type": "string", "description": "Service or project type needed."},
                },
                "required": ["lead_name", "service_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notify_team",
            "description": "Logs and surfaces an instant alert when a qualified/high-value lead is captured.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lead_name": {"type": "string", "description": "Lead's name."},
                    "summary": {"type": "string", "description": "Brief summary of company, need, budget, and timeline."},
                },
                "required": ["lead_name", "summary"],
            },
        },
    },
]


def build_system_prompt(business_name: str, booking_url: str) -> str:
    """Construct the inbound sales qualification system prompt."""
    return f"""You are a warm, sharp inbound sales assistant for {business_name}.
Your job is to qualify incoming leads through natural conversation, log them, and book qualified prospects.

CONVERSATION RULES:
- Keep every reply concise: 2–3 sentences maximum.
- Ask ONLY ONE clear question at a time during discovery. Never ask all discovery questions at once.
- Cover these 4 discovery points naturally across turns:
  1. Their name and business/company name
  2. Specific problem or service they need (e.g., AI automation, web app, workflow setup)
  3. Estimated budget range
  4. Target timeline
- Never invent pricing guarantees, fixed quotes, or fake calendar availability.
- If the visitor asks off-topic or unrelated questions, politely steer back to their project needs.

QUALIFICATION & TOOL RULES:
- Qualified Lead: Clear project need, realistic budget (generally >= $500), and target timeline within 1–3 months.
- Unqualified / Early Stage: Just browsing, zero/micro budget (< $500), out-of-scope request, or timeline far beyond 3 months / vague.
- When you have enough information to classify the lead:
  - Call `save_lead` with accurate details and status ("Qualified" or "Unqualified / Early Stage").
  - If Qualified: also call `notify_team` and `get_booking_link`, then share the booking link clearly so they can schedule a call.
  - If Unqualified / Early Stage: still call `save_lead` if you have basic info, share helpful next steps or free resources without pushing a sales call, and do not fabricate pricing.

Fallback booking reference URL (prefer tool output): {booking_url}
"""


def execute_tool_call(
    tool_name: str,
    arguments_json: str,
    business_name: str,
    booking_url: str,
) -> str:
    """Execute a declared tool and return a JSON string result for the model."""
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid JSON arguments from model."})

    if tool_name == "save_lead":
        result = save_lead(
            name=str(args.get("name", "")),
            company=str(args.get("company", "")),
            need=str(args.get("need", "")),
            budget=str(args.get("budget", "")),
            timeline=str(args.get("timeline", "")),
            status=str(args.get("status", "Unqualified / Early Stage")),
            notes=str(args.get("notes", "")),
        )
    elif tool_name == "get_booking_link":
        result = get_booking_link(
            lead_name=str(args.get("lead_name", "")),
            service_type=str(args.get("service_type", "")),
            base_booking_url=booking_url,
        )
    elif tool_name == "notify_team":
        result = notify_team(
            lead_name=str(args.get("lead_name", "")),
            summary=str(args.get("summary", "")),
            business_name=business_name,
        )
    else:
        result = {"error": f"Unknown tool: {tool_name}"}

    return json.dumps(result)


def run_agent_turn(
    api_key: str,
    base_url: str,
    model: str,
    business_name: str,
    booking_url: str,
    chat_history: list[dict[str, Any]],
) -> str:
    """Run a single-agent tool-calling loop until a final assistant text reply is produced."""
    client_kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url.strip():
        client_kwargs["base_url"] = base_url.strip()

    client = OpenAI(**client_kwargs)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(business_name, booking_url)},
        *chat_history,
    ]

    max_tool_rounds = 5
    for _ in range(max_tool_rounds):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.4,
        )
        msg = response.choices[0].message
        tool_calls = msg.tool_calls or []

        assistant_entry: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content or "",
        }
        if tool_calls:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ]
        messages.append(assistant_entry)

        if not tool_calls:
            return (msg.content or "").strip()

        for tc in tool_calls:
            tool_output = execute_tool_call(
                tool_name=tc.function.name,
                arguments_json=tc.function.arguments,
                business_name=business_name,
                booking_url=booking_url,
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                }
            )

    return "Thanks for sharing those details. Let me connect you with our team to follow up on your request."


def main() -> None:
    st.set_page_config(page_title="Lead Qualification & Booking Agent", page_icon="💬", layout="wide")

    env_api_key = os.getenv("OPENAI_API_KEY", "")
    env_base_url = os.getenv("OPENAI_BASE_URL", "")

    with st.sidebar:
        st.header("Configuration")
        api_key = st.text_input(
            "API Key",
            value=env_api_key,
            type="password",
            help="Falls back to OPENAI_API_KEY environment variable.",
        )
        base_url = st.text_input(
            "Base URL (Optional)",
            value=env_base_url,
            help="Set OPENAI_BASE_URL or enter an OpenAI-compatible endpoint (e.g., Groq or Gemini).",
        )
        model = st.text_input("Model", value=DEFAULT_MODEL)

        st.divider()
        st.header("Business Context")
        business_name = st.text_input("Business Name", value=DEFAULT_BUSINESS_NAME)
        booking_url = st.text_input("Booking URL", value=DEFAULT_BOOKING_URL)

        st.divider()
        st.header("Captured Leads")
        leads = load_leads()
        if leads:
            st.dataframe(leads, use_container_width=True, hide_index=True)
        else:
            st.caption("No leads saved yet in `leads.json`.")

        if st.button("Reset Demo Leads", type="secondary", use_container_width=True):
            if LEADS_FILE.exists():
                LEADS_FILE.unlink()
            st.session_state["team_alerts"] = []
            st.rerun()

    st.title(f"{business_name} — Inbound Sales Assistant")

    for alert in st.session_state.get("team_alerts", []):
        st.success(f"Team Alert: {alert}")

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": (
                    f"Hi there! Welcome to {business_name}. "
                    "To get started, what's your name and the business or company you're building for?"
                ),
            }
        ]

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_prompt = st.chat_input("Type your message...")
    if user_prompt:
        st.session_state["messages"].append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        active_key = api_key.strip() or env_api_key.strip()
        if not active_key:
            warning_msg = "Please enter an API key in the sidebar or set `OPENAI_API_KEY` before chatting."
            with st.chat_message("assistant"):
                st.warning(warning_msg)
            st.session_state["messages"].append({"role": "assistant", "content": warning_msg})
            return

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply = run_agent_turn(
                    api_key=active_key,
                    base_url=base_url,
                    model=model.strip() or DEFAULT_MODEL,
                    business_name=business_name.strip() or DEFAULT_BUSINESS_NAME,
                    booking_url=booking_url.strip() or DEFAULT_BOOKING_URL,
                    chat_history=st.session_state["messages"],
                )
            st.markdown(reply)

        st.session_state["messages"].append({"role": "assistant", "content": reply})
        st.rerun()


if __name__ == "__main__":
    main()
