"""LiteLLM の fallbacks: 主モデルが失敗したら自動的に別モデルへ切替。"""

from litellm import completion

# 主: GPT-5.5、フォールバック先: Sonnet → Haiku
response = completion(
    model="openai/gpt-5.5",
    messages=[{"role": "user", "content": "AIエージェントを1文で説明して"}],
    fallbacks=["openai/gpt-5.4", "anthropic/claude-sonnet-4-6"],
    num_retries=2,  # リトライ回数（プロバイダーがレートリミット等で失敗したとき）
)

print(f"使用モデル: {response.model}")
print(f"応答: {response.choices[0].message.content}")
