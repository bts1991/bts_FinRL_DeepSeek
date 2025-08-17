import requests

API_URL = "https://api-inference.huggingface.co/models/facebook/bart-large-mnli"
headers = {"Authorization": "Bearer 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"}

def query(text):
    payload = {
        "inputs": text,
        "parameters": {
            "candidate_labels": ["positive", "somewhat positive", "neutral", "somewhat negative", "negative"],
            "hypothesis_template": "You are a financial expert with stock recommendation experience. How is the financial news {}."
        }
    }
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()
    
texts = [
    "Apple (AAPL) stock price increased 20%.",
    "Apple (AAPL) stock price decreased 20% ",
    "Apple (AAPL) stock price has no change"
]

for text in texts:
    result = query(text)
    print(text, "=>", 5 - result["scores"].index(max(result["scores"])))  # Convert index to sentiment score