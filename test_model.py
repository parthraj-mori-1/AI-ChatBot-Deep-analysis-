"""
chatbot/test_model.py

Quick test to find which Bedrock model IDs the current IAM role can invoke.
Run: ~/.venvs/global/bin/python3 chatbot/test_model.py
"""
import json
import boto3
import sys

AWS_REGION = "eu-central-1"
bedrock = boto3.client("bedrock-runtime", region_name=AWS_REGION)

# Claude Messages API body (works for all Anthropic models on Bedrock)
CLAUDE_BODY = json.dumps({
    "anthropic_version": "bedrock-2023-05-31",
    "system": "You are a test assistant.",
    "messages": [{"role": "user", "content": "Reply with just the word OK"}],
    "max_tokens": 10,
})

# Nova body (for comparison — known to work in energy_ai)
NOVA_BODY = json.dumps({
    "system": [{"text": "You are a test assistant."}],
    "messages": [{"role": "user", "content": [{"text": "Reply with just the word OK"}]}],
    "inferenceConfig": {"max_new_tokens": 10},
})

MODELS = [
    # Haiku 4.5 — in-region (no cross-region routing)
    ("anthropic.claude-haiku-4-5-20251001-v1:0",       CLAUDE_BODY),
    # Haiku 4.5 — EU cross-region inference profile
    ("eu.anthropic.claude-haiku-4-5-20251001-v1:0",    CLAUDE_BODY),
    # Claude 3.5 Haiku — in-region (older, widely available)
    ("anthropic.claude-3-5-haiku-20241022-v1:0",       CLAUDE_BODY),
    # Claude 3.5 Haiku — EU cross-region
    ("eu.anthropic.claude-3-5-haiku-20241022-v1:0",    CLAUDE_BODY),
    # Claude 3 Haiku — in-region (most widely available)
    ("anthropic.claude-3-haiku-20240307-v1:0",         CLAUDE_BODY),
    # Nova Lite — baseline (known working)
    ("eu.amazon.nova-lite-v1:0",                       NOVA_BODY),
]

print(f"Testing models in region: {AWS_REGION}\n")
print(f"{'STATUS':<6}  {'MODEL ID'}")
print("-" * 70)

working = []
for model_id, body in MODELS:
    try:
        resp = bedrock.invoke_model(
            modelId=model_id,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        raw = json.loads(resp["body"].read())
        # Extract reply text
        if "content" in raw:
            text = raw["content"][0].get("text", "")[:30]
        else:
            text = str(raw.get("output", ""))[:30]
        print(f"{'OK':<6}  {model_id}  →  {text!r}")
        working.append(model_id)
    except Exception as exc:
        err = str(exc)
        if "AccessDenied" in err:
            reason = "AccessDenied"
        elif "ValidationException" in err:
            reason = "ValidationError"
        elif "ResourceNotFoundException" in err:
            reason = "NotFound"
        elif "ThrottlingException" in err:
            reason = "Throttled"
        else:
            reason = err[:50]
        print(f"{'FAIL':<6}  {model_id}  →  {reason}")

print("-" * 70)
if working:
    print(f"\nWorking models: {working}")
    print(f"\nRecommended BEDROCK_MODEL_ID={working[0]}")
else:
    print("\nNo models accessible — check IAM permissions or model access in Bedrock console.")
