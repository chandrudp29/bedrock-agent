"""
AWS Bedrock client — wraps ChatBedrock with model selection and usage tracking.
"""
import os
import boto3
from langchain_aws import ChatBedrock

# All models available in us-east-1 Bedrock
MODELS = {
    "Claude 3 Haiku  (fastest · cheapest)":  "anthropic.claude-3-haiku-20240307-v1:0",
    "Claude 3.5 Haiku (smart · fast)":        "anthropic.claude-3-5-haiku-20241022-v1:0",
    "Claude 3 Sonnet  (balanced)":            "anthropic.claude-3-sonnet-20240229-v1:0",
    "Llama 3 8B       (open-source)":         "meta.llama3-8b-instruct-v1:0",
}
DEFAULT_MODEL = "Claude 3 Haiku  (fastest · cheapest)"

# Approximate Bedrock pricing per 1M tokens (USD) as of mid-2025
PRICING = {
    "anthropic.claude-3-haiku-20240307-v1:0":    (0.25,  1.25),
    "anthropic.claude-3-5-haiku-20241022-v1:0":  (0.80,  4.00),
    "anthropic.claude-3-sonnet-20240229-v1:0":   (3.00, 15.00),
    "meta.llama3-8b-instruct-v1:0":              (0.30,  0.60),
}

REGIONS = ["us-east-1", "us-west-2", "ap-southeast-1", "eu-west-1"]


def get_llm(model_name: str, aws_key_id: str, aws_secret_key: str,
            region: str = "us-east-1") -> ChatBedrock:
    model_id = MODELS.get(model_name, MODELS[DEFAULT_MODEL])
    client = boto3.client(
        "bedrock-runtime",
        region_name=region,
        aws_access_key_id=aws_key_id.strip(),
        aws_secret_access_key=aws_secret_key.strip(),
    )
    return ChatBedrock(
        model_id=model_id,
        client=client,
        model_kwargs={"temperature": 0, "max_tokens": 4096},
    )


def estimate_cost(model_name: str, input_tokens: int, output_tokens: int) -> str:
    model_id = MODELS.get(model_name, MODELS[DEFAULT_MODEL])
    in_price, out_price = PRICING.get(model_id, (0, 0))
    cost = (input_tokens / 1_000_000 * in_price) + (output_tokens / 1_000_000 * out_price)
    return f"${cost:.5f}"


def extract_text(content) -> str:
    """Handle Claude's list-of-blocks content format."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            elif hasattr(block, "text"):
                parts.append(block.text)
            else:
                parts.append(str(block))
        return " ".join(p for p in parts if p).strip()
    return str(content)
