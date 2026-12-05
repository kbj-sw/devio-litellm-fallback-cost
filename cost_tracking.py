"""LiteLLM の completion_cost で累計コストを追跡する。

各呼び出しのトークン使用量から正確なコストを算出する。
"""

from litellm import completion, completion_cost

queries = [
    "東京の天気は？",
    "AIエージェントを1段落で説明して",
    "Pythonでリスト内包表記を3例示して",
]

models = ["openai/gpt-5-mini", "openai/gpt-5.5", "anthropic/claude-sonnet-4-6"]

total_costs: dict[str, float] = dict.fromkeys(models, 0.0)

for q in queries:
    print(f"\n[Q] {q}")
    for m in models:
        resp = completion(model=m, messages=[{"role": "user", "content": q}])
        cost = completion_cost(completion_response=resp)
        total_costs[m] += cost
        print(f"  {m}: ${cost:.6f}")

print("\n=== 累計コスト比較 ===")
for m, c in total_costs.items():
    print(f"  {m}: ${c:.6f}")
