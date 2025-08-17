import requests

API_URL = "https://api-inference.huggingface.co/models/nlptown/bert-base-multilingual-uncased-sentiment"
headers = {"Authorization": "Bearer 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"}  # 발급받은 토큰 입력

def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()

texts = [
    "Apple (AAPL) stock price increase 22%.",
    "Apple (AAPL) stock price decreased 30% ",
    "Apple (AAPL) stock price has no change"
]

for text in texts:
    # text = f"You are a financial expert with stock recommendation experience. Based on a specific stock, score for range from 1 to 5, where 1 is negative, 2 is somewhat negative, 3 is neutral, 4 is somewhat positive, 5 is positive. {text}"
    result = query({"inputs": text})
    print(text, "=>", result[0][0]["label"].split()[0])



# from transformers import pipeline

# # 로컬/허깅페이스 허브에서 모델 불러오기
# sentiment_pipeline = pipeline(
#     "sentiment-analysis",
#     model="nlptown/bert-base-multilingual-uncased-sentiment"
# )

# texts = [
#     "애플 주가가 100% 상승했습니다.",
#     "애플 주가가 20% 상승했습니다.",
#     "애플 주가가 15% 하락했습니다."
# ]

# results = sentiment_pipeline(texts)

# for text, result in zip(texts, results):
#     print(f"{text} => {result['label']} ({result['score']:.4f})")


import os
from huggingface_hub import InferenceClient

client = InferenceClient(
    provider="hf-inference",
    api_key=os.environ["HF_TOKEN"],
)

result = client.text_classification(
    "I like you. I love you",
    model="ProsusAI/finbert",
)