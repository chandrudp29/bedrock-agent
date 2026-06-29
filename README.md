---
title: AWS Bedrock AI Agent
emoji: 🤖
colorFrom: orange
colorTo: green
sdk: gradio
sdk_version: "6.19.0"
app_file: app.py
pinned: true
short_description: ReAct agent on AWS Bedrock · Claude 3 Haiku/Sonnet · Llama 3 · 6 tools
---

# 🤖 AWS Bedrock AI Agent

A production **ReAct agent** powered by **Amazon Bedrock** — access Claude 3 Haiku, Claude 3.5 Haiku, Claude 3 Sonnet, and Llama 3 through a single AWS API.

## Features

- **4 Bedrock models** selectable from the UI
- **6 tools**: web search · Wikipedia · arXiv · URL fetch · calculator · date/time
- **Multi-turn memory** — dual-history design keeps context clean across turns
- **Token usage + cost estimation** shown after every query
- **Streaming UI** — tool calls appear in real time

## AWS Setup

1. AWS Console → **Bedrock → Model access** → enable Claude 3 Haiku
2. IAM → create/select user → attach `AmazonBedrockFullAccess`
3. IAM → Security credentials → create Access Key
4. Enter `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in the sidebar

## Architecture

```
User Query
    ↓
Gradio UI (streaming)
    ↓
ReAct Agent Loop (LangChain bind_tools)
    ↓
AWS Bedrock (boto3 + ChatBedrock)
    ├── Claude 3 Haiku  ($0.25/$1.25 per M tokens)
    ├── Claude 3.5 Haiku ($0.80/$4.00 per M tokens)
    ├── Claude 3 Sonnet  ($3.00/$15.00 per M tokens)
    └── Llama 3 8B       ($0.30/$0.60 per M tokens)
    ↓
Tools: web_search · wikipedia · arxiv · fetch_url · calculate · get_date
```

## Stack

`boto3` · `langchain-aws` · `langchain-core` · `gradio` · `ddgs` · `requests`
