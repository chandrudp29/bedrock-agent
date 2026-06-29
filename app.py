"""
AWS Bedrock AI Agent — Gradio UI
=================================
ReAct agent powered by AWS Bedrock (Claude 3 Haiku / 3.5 Haiku / Sonnet · Llama 3).
6 tools · multi-turn memory · token usage · cost estimation · streaming

Deploy: HuggingFace Spaces · Gradio SDK
Secrets: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY (Space Settings → Secrets)
"""
import os
import gradio as gr

from bedrock_client import MODELS, DEFAULT_MODEL, REGIONS
from agent import agent_stream

# Pre-loaded from Space secrets (if set)
ENV_KEY_ID  = os.environ.get("AWS_ACCESS_KEY_ID", "")
ENV_SECRET  = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
KEYS_SET    = bool(ENV_KEY_ID and ENV_SECRET)

# ── Content ──────────────────────────────────────────────────────────────────

EXAMPLES = [
    "What is the current AWS Bedrock pricing for Claude 3.5 Haiku vs Claude 3 Haiku?",
    "If I invest $15,000 at 10% compound interest for 15 years, what will I have?",
    "What are the latest LLM papers on arXiv about multi-agent systems?",
    "Explain Retrieval-Augmented Generation and when to use it vs fine-tuning.",
    "What are the top AI/ML engineering salaries in Singapore right now?",
    "What is Amazon Bedrock and how does it differ from OpenAI API?",
    "Fetch and summarize the top repositories from github.com/chandrudp29",
    "What is the difference between Claude Haiku, Sonnet and Opus?",
]

TOOL_CARDS_HTML = """
<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:14px;">
  <div style="font-weight:600;color:#374151;margin-bottom:10px;">🛠 Tools (6)</div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
    <div style="background:#ede9fe;border-radius:6px;padding:6px 8px;font-size:0.8rem;">🔍 <b>web_search</b><br><span style="color:#6b7280;">Live web search</span></div>
    <div style="background:#e0f2fe;border-radius:6px;padding:6px 8px;font-size:0.8rem;">📖 <b>wikipedia</b><br><span style="color:#6b7280;">Encyclopedic info</span></div>
    <div style="background:#d1fae5;border-radius:6px;padding:6px 8px;font-size:0.8rem;">📄 <b>arxiv_search</b><br><span style="color:#6b7280;">Academic papers</span></div>
    <div style="background:#fef3c7;border-radius:6px;padding:6px 8px;font-size:0.8rem;">🌐 <b>fetch_url</b><br><span style="color:#6b7280;">Read any URL</span></div>
    <div style="background:#fce7f3;border-radius:6px;padding:6px 8px;font-size:0.8rem;">🧮 <b>calculate</b><br><span style="color:#6b7280;">Math & conversions</span></div>
    <div style="background:#f3f4f6;border-radius:6px;padding:6px 8px;font-size:0.8rem;">📅 <b>get_date</b><br><span style="color:#6b7280;">Current date/time</span></div>
  </div>
</div>
"""

CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; }

.header-card {
    background: linear-gradient(135deg, #0f172a 0%, #1a2744 40%, #1a3a1a 100%);
    border-radius: 16px; padding: 24px 32px 20px; margin-bottom: 16px; color: white;
}
.header-card h1 { color: white !important; font-size: 1.75rem; margin: 0 0 5px 0; }
.header-card p  { color: #86efac !important; margin: 0; font-size: 0.88rem; }

.aws-badge {
    display: inline-block; background: #ff9900; color: #000;
    font-weight: 700; font-size: 0.72rem; padding: 2px 8px;
    border-radius: 4px; margin-left: 8px; vertical-align: middle;
}

blockquote {
    border-left: 3px solid #ff9900 !important;
    background: #fffbeb !important;
    margin: 2px 0 !important; padding: 4px 10px !important;
    border-radius: 0 6px 6px 0 !important; font-size: 0.83rem !important;
}

.stats-box {
    background: linear-gradient(135deg, #f0fdf4, #dcfce7);
    border: 1px solid #86efac; border-radius: 10px; padding: 10px;
}

.cred-panel {
    background: #fff7ed; border: 1px solid #fed7aa;
    border-radius: 10px; padding: 12px; margin-bottom: 10px;
}
"""

THEME = gr.themes.Soft(
    primary_hue="orange",
    secondary_hue="green",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Inter"),
)

HEADER_HTML = """
<div class="header-card">
  <h1>🤖 AWS Bedrock AI Agent <span class="aws-badge">AWS</span></h1>
  <p>Powered by <strong>Amazon Bedrock</strong> · Claude 3 Haiku / 3.5 Haiku / Sonnet · Llama 3 · 6 tools · Multi-turn memory</p>
  <p style="margin-top:3px;color:#93c5fd !important;">Tool calls stream in real time · Token usage &amp; cost tracked per query</p>
</div>
"""

PLACEHOLDER = """
<div style="text-align:center;color:#9ca3af;padding:60px 0;">
  <div style="font-size:2.8rem;margin-bottom:10px;">🤖</div>
  <div style="font-size:1rem;font-weight:600;margin-bottom:5px;">AWS Bedrock Agent</div>
  <div style="font-size:0.85rem;">Choose a model and enter your AWS credentials to start</div>
</div>
"""

# Tool call block template
def _tool_block(emoji, label, args_preview):
    return f"\n> {emoji} **{label}** — `{args_preview}`\n"


# ── Streaming respond function ────────────────────────────────────────────────

def respond(message, display_history, api_history,
            model_name, aws_key_id, aws_secret_key, region):

    if not message.strip():
        yield display_history, display_history, api_history, "*Ask something to see stats.*", ""
        return

    key_id  = ENV_KEY_ID  or aws_key_id.strip()
    secret  = ENV_SECRET  or aws_secret_key.strip()

    if not key_id or not secret:
        err = ("❌ **AWS credentials required.**\n\n"
               "Enter your `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in the sidebar.\n\n"
               "Make sure your IAM user has `AmazonBedrockFullAccess` and "
               "the model is enabled in **Bedrock → Model access** for your region.")
        new = display_history + [
            {"role": "user",      "content": message},
            {"role": "assistant", "content": err},
        ]
        yield new, new, api_history, "*No credentials.*", ""
        return

    partial = "⚡ *Connecting to AWS Bedrock...*"
    working = display_history + [
        {"role": "user",      "content": message},
        {"role": "assistant", "content": partial},
    ]
    yield working, display_history, api_history, "⏳ Running...", ""

    tool_count = 0
    final_answer = ""

    try:
        for event in agent_stream(
            message, model_name, key_id, secret, region,
            conversation_history=api_history,
        ):
            etype = event["type"]

            if etype == "tool_call":
                partial += _tool_block(event["emoji"], event["label"], event["args"])
                tool_count += 1

            elif etype == "tool_result":
                preview = event["preview"].replace("\n", " ")[:120]
                partial += f"> &nbsp;&nbsp;&nbsp;↳ `{preview}…`\n"

            elif etype == "final":
                final_answer = event["content"]
                partial += f"\n---\n\n{final_answer}"

            elif etype == "error":
                partial += f"\n\n❌ **Error:** {event['content']}"

            working[-1] = {"role": "assistant", "content": partial}
            yield working, display_history, api_history, "⏳ Running...", ""

        # Persist to history
        saved_display = display_history + [
            {"role": "user",      "content": message},
            {"role": "assistant", "content": partial},
        ]
        saved_api = api_history + [
            {"role": "user",      "content": message},
            {"role": "assistant", "content": final_answer or partial},
        ]

        if event["type"] == "final":
            usage = event.get("usage", "—")
            cost  = event.get("cost",  "—")
            iters = event.get("iters", "—")
            stats = (f"**Model:** {model_name.split('(')[0].strip()}  \n"
                     f"**Tokens:** {usage}  \n"
                     f"**Est. cost:** {cost}  \n"
                     f"**Tool calls:** {tool_count}  \n"
                     f"**Iterations:** {iters}")
        else:
            stats = f"**Tool calls:** {tool_count}"

        yield working, saved_display, saved_api, stats, ""

    except Exception as e:
        err_msg = f"❌ **Pipeline error:** {e}"
        working[-1] = {"role": "assistant", "content": err_msg}
        yield working, display_history, api_history, "Error", ""


def clear_chat():
    return [], [], [], "*Ask something to see stats.*", ""


# ── Build UI ──────────────────────────────────────────────────────────────────

def build_ui():
    with gr.Blocks(title="AWS Bedrock AI Agent") as demo:

        gr.HTML(HEADER_HTML)

        with gr.Row(equal_height=False):

            # ── Left: Chat ───────────────────────────────────────────────────
            with gr.Column(scale=3, min_width=520):

                chatbot = gr.Chatbot(
                    value=[],
                    label="",
                    height=460,
                    layout="bubble",
                    render_markdown=True,
                    placeholder=PLACEHOLDER,
                    sanitize_html=False,
                )

                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Ask anything — Bedrock agent will search, calculate, and reason...",
                        show_label=False,
                        scale=6,
                        lines=1,
                        max_lines=4,
                        autofocus=True,
                        submit_btn=False,
                    )
                    send_btn = gr.Button("Send ▶", variant="primary", scale=2, min_width=100)

                with gr.Row():
                    clear_btn = gr.Button("🗑 Clear", size="sm", variant="secondary")
                    gr.Markdown("*Enter to send · Shift+Enter for newline*")

                gr.Examples(
                    examples=EXAMPLES,
                    inputs=msg_box,
                    label="💡 Example questions",
                    examples_per_page=4,
                )

            # ── Right: Sidebar ───────────────────────────────────────────────
            with gr.Column(scale=1, min_width=260):

                # Model selector
                gr.Markdown("### 🤖 Model")
                model_dd = gr.Dropdown(
                    choices=list(MODELS.keys()),
                    value=DEFAULT_MODEL,
                    label="Bedrock model",
                    info="All models via Amazon Bedrock",
                )

                region_dd = gr.Dropdown(
                    choices=REGIONS,
                    value="us-east-1",
                    label="AWS Region",
                    info="Must have model access enabled",
                )

                # AWS credentials
                if not KEYS_SET:
                    with gr.Group(elem_classes=["cred-panel"]):
                        gr.Markdown("### 🔑 AWS Credentials")
                        aws_key_id_box = gr.Textbox(
                            label="AWS_ACCESS_KEY_ID",
                            placeholder="AKIA...",
                            type="password",
                        )
                        aws_secret_box = gr.Textbox(
                            label="AWS_SECRET_ACCESS_KEY",
                            placeholder="your-secret-key",
                            type="password",
                        )
                    gr.Markdown(
                        "*IAM user needs `AmazonBedrockFullAccess` policy.*\n\n"
                        "*Enable models in Bedrock → Model access first.*",
                        visible=True,
                    )
                else:
                    gr.Markdown("> ✅ **AWS credentials loaded from Space secrets**")
                    aws_key_id_box = gr.Textbox(value="", visible=False)
                    aws_secret_box = gr.Textbox(value="", visible=False)

                # Tools panel
                gr.HTML(TOOL_CARDS_HTML)

                # Stats
                gr.Markdown("### 📊 Last Query")
                stats_md = gr.Markdown(
                    "*Ask something to see stats.*",
                    elem_classes=["stats-box"],
                )

                # Bedrock info
                with gr.Accordion("ℹ️ About AWS Bedrock", open=False):
                    gr.Markdown("""
**Amazon Bedrock** is AWS's managed LLM service — access Claude, Llama, Titan, and more via a single API with enterprise security, no GPU management.

**Setup:**
1. AWS Console → Bedrock → Model access
2. Enable: Claude 3 Haiku + your target models
3. IAM → Add `AmazonBedrockFullAccess` to your user
4. Enter Access Key ID + Secret Key above

**Pricing (approx):**
| Model | Input | Output |
|---|---|---|
| Claude 3 Haiku | $0.25/M | $1.25/M |
| Claude 3.5 Haiku | $0.80/M | $4.00/M |
| Claude 3 Sonnet | $3.00/M | $15.00/M |
| Llama 3 8B | $0.30/M | $0.60/M |
""")

        # ── State ─────────────────────────────────────────────────────────────
        display_state = gr.State([])
        api_state     = gr.State([])

        # ── Wiring ────────────────────────────────────────────────────────────
        inputs  = [msg_box, display_state, api_state,
                   model_dd, aws_key_id_box, aws_secret_box, region_dd]
        outputs = [chatbot, display_state, api_state, stats_md, msg_box]

        msg_box.submit(respond, inputs, outputs)
        send_btn.click(respond, inputs, outputs)
        clear_btn.click(clear_chat, None, outputs)

    return demo


demo = build_ui()

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, share=False)
