# import os
# from huggingface_hub import InferenceClient

# client = InferenceClient(
#     provider="hf-inference",
#     api_key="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"
# )

# # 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

# result = client.text_classification(
#     "I like you. I love you",
#     model="ProsusAI/finbert",
# )

# print(result)



import os
import requests

API_URL = "https://router.huggingface.co/hf-inference/models/facebook/bart-large-mnli"
headers = {
    "Authorization": f"Bearer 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",
}

def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()

def get_sentiment(text):
    output = query({
        "inputs": text,
        "parameters": {"candidate_labels": ["positive","somewhat positive", "neutral", "somewhat negative", "negative"]},
    })
    
    output = output["labels"][0]  # Adjusted to match the expected output format
    
    point = {'positive':5,'somewhat positive':4, 'neutral':3, 'somewhat negative':2, 'negative':1}
    result = point[output]  # Convert label to numerical score
    
    return result

def get_risk(text):
    output = query({
        "inputs": text,
        "parameters": {"candidate_labels": ["very certain","certain", "neutral", "risky", "very risky"]},
    })

    output = output["labels"][0]  # Adjusted to match the expected output format
    
    point = {'very certain':5,'certain':4, 'neutral':3, 'risky':2, 'very risky':1}
    result = point[output]  # Convert label to numerical score
    
    return result


texts = [
    "Apple (AAPL) stock price increase 20%.",
    "Apple (AAPL) stock price decreased 30%. ",
    "Apple (AAPL) stock price has no change."
]

# for text in texts:
#     result = get_sentiment(text)
#     print(text, "=>", result)  # Adjusted to match the expected output format
    
