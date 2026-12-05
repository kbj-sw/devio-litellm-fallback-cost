"""Anthropic Prompt Caching を LiteLLM 経由で利用する。

長い system プロンプトや大きなコンテキストを cache_control マーカー付きで
渡すと、Anthropicが内部キャッシュし、2回目以降の同一プレフィックス利用時に
コストを最大90%削減できる。
"""

from litellm import completion

# 長い system プロンプトをキャッシュ対象として指定
LONG_SYSTEM_PROMPT = (
    """\
あなたは社内ナレッジマスターです。以下の社内ルールを完全に把握して回答してください。

【就業規則】
- 勤務時間: 9:00-18:00
- フレックス: コアタイム 11:00-15:00
- 休憩: 12:00-13:00 が標準
- 残業: 事前申請必須
- 有給休暇: 入社6ヶ月後に10日付与
- リモート: 週3日まで可能

【経費規程】
- 月末締め、翌月15日払い
- 領収書必須
- 5万円以上は事前承認

【その他】
- 健康診断: 年1回、会社負担
- 育児休業: 子が1歳まで取得可能（2歳まで延長可）

上記ルールに基づき、簡潔に回答してください。
"""
    * 10
)  # 実運用ではここに数千〜数万トークンの本物のドキュメントが入る


def chat_with_cache(question: str) -> dict:
    response = completion(
        model="anthropic/claude-sonnet-4-6",
        messages=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": LONG_SYSTEM_PROMPT,
                        # 重要: cache_control を指定してキャッシュ対象にする
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {"role": "user", "content": question},
        ],
    )
    usage = response.usage
    return {
        "answer": response.choices[0].message.content,
        "input_tokens": usage.prompt_tokens,
        "cache_creation": getattr(usage, "cache_creation_input_tokens", 0),
        "cache_read": getattr(usage, "cache_read_input_tokens", 0),
    }


# 1回目: キャッシュを作成
print("=== 1回目（キャッシュ作成） ===")
r1 = chat_with_cache("リモートワークは何日できる？")
print(f"  cache_creation: {r1['cache_creation']} tokens")
print(f"  cache_read: {r1['cache_read']} tokens")
print(f"  answer: {r1['answer'][:80]}")

# 2回目: キャッシュヒット
print("\n=== 2回目（キャッシュヒット） ===")
r2 = chat_with_cache("有給休暇の付与日数は？")
print(f"  cache_creation: {r2['cache_creation']} tokens")
print(f"  cache_read: {r2['cache_read']} tokens")
print(f"  answer: {r2['answer'][:80]}")
