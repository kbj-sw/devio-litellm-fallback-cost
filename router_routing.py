"""LiteLLM Router: 複数モデルへのロードバランシング・コストルーティング。

Router を使うと「複数のデプロイ済みモデルに重み付けで振り分ける」「タスクの
複雑度に応じてモデルを自動選択する」といった戦略が組める。
"""

from litellm import Router

# モデルプール: 同じ役割でも複数のデプロイメントを束ねる
model_list = [
    {
        "model_name": "fast",  # 軽量タスク用エイリアス
        "litellm_params": {"model": "openai/gpt-5-mini"},
    },
    {
        "model_name": "fast",  # フォールバック先
        "litellm_params": {"model": "openai/gpt-5.1"},
    },
    {
        "model_name": "smart",  # 高品質タスク用エイリアス
        "litellm_params": {"model": "anthropic/claude-sonnet-4-6"},
    },
]

router = Router(
    model_list=model_list,
    routing_strategy="simple-shuffle",  # シャッフル / least-busy / latency-based 等
    fallbacks=[{"smart": ["fast"]}],  # smart 失敗時に fast へフォールバック
)


# fast エイリアスで呼ぶと、Haiku か GPT-mini のいずれかに自動ルーティング
for _ in range(3):
    resp = router.completion(
        model="fast",
        messages=[{"role": "user", "content": "東京の天気を1文で"}],
    )
    print(f"使用モデル: {resp.model}, 応答: {resp.choices[0].message.content[:60]}")

# 重要なタスクは smart に
resp = router.completion(
    model="smart",
    messages=[{"role": "user", "content": "AIエージェントの定義を3行で"}],
)
print(f"\nsmart: {resp.model}")
print(resp.choices[0].message.content)
