import os
import time
import numpy as np
import pandas as pd
from openai import OpenAI
import requests
from dotenv import load_dotenv

API_URL = "https://router.huggingface.co/hf-inference/models/facebook/bart-large-mnli"

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
headers = {
    "Authorization": f"Bearer {HF_TOKEN}",
}

def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()


def get_sentiment(symbol, *texts):
    texts = [text for text in texts if text != 0]
    num_text = len(texts)
    # print(f"Processing {num_text} texts for symbol {symbol}...")
    
    return_value = []

    try:
        for text in texts:
            output = query({
                    "inputs": text,
                    "parameters": {"candidate_labels": ["positive","somewhat positive", "neutral", "somewhat negative", "negative"]},
            })
    
            output = output["labels"][0]  # Adjusted to match the expected output format
    
            point = {'positive':'5','somewhat positive':'4', 'neutral':'3', 'somewhat negative':'2', 'negative':'1'}
            return_value = point[output]  # Convert label to numerical score

    except Exception as e:
        print(f"Error: {e}")
        return [np.nan] * num_text

    return return_value

    # sentiments = []
    # for sentiment in content.split(','):
    #     try:
    #         sentiment_value = int(sentiment.strip())
    #     except ValueError:
    #         print("content error")
    #         print("sentiment was: " + str(sentiment.strip()))
    #         sentiment_value = np.nan
    #     sentiments.append(sentiment_value)
    # return sentiments

def process_csv(input_csv_path, output_csv_path, batch_size=5, chunk_size=1000):
    start_time = time.time()

    # Check if the output file exists and load the last processed row
    if os.path.exists(output_csv_path):
        output_df = pd.read_csv(output_csv_path, 
                                on_bad_lines='warn',
                                engine='python'
                    )
        
        # print(f"Output file {output_df}")
        print(f"last_processed_row: {len(output_df)}")
        
        last_processed_row = len(output_df)
    else:
        last_processed_row = 0

    # Read the CSV file in chunks
    chunks = pd.read_csv(input_csv_path, encoding="utf-8", chunksize=chunk_size,
    on_bad_lines='warn', 
    engine='python'     # Print a warning for each skipped line
    )

    for chunk_number, chunk in enumerate(chunks):
        # Skip already processed chunks
        if chunk_number * chunk_size < last_processed_row:
            
            continue
        print(f"Processing chunk {chunk_number}...")
        # if chunk_number == 4:
        #     break

        chunk.columns = chunk.columns.str.capitalize()
        # if model_used not in chunk.columns:
        #     chunk[model_used] = np.nan
        
        model_used = "bert_sentiment"

        for i in range(0, len(chunk), batch_size):
            batch = chunk.iloc[i:i + batch_size]
            texts = batch['Lsa_summary'].tolist()
            symbol = batch.iloc[0]['Stock_symbol']  # Extract the stock symbol for the current batch
            # print("Text: ", len(texts))
            sentiments = get_sentiment(symbol, *texts)
            # print(f"Processing symbol {symbol} with {sentiments} sentiments")

            for j, sentiment in enumerate(sentiments):
                if i + j < len(chunk):
                    # print(f"where i ? {i}")
                    # print(f"where j ? {j}")
                    
                    chunk.loc[chunk.index[i + j], model_used] = sentiment
                    # print(chunk.loc[chunk.index[i + j], model_used])

        # Append the processed chunk to the output file
        chunk.to_csv(output_csv_path, mode='a', header=not os.path.exists(output_csv_path), index=False)

    print(f"Process completed in {time.time() - start_time:.2f} seconds.")

if __name__ == "__main__":
    
    input_file = 'data/nasdaq_exteral_data.csv'  # Replace with your input file path
    output_file = 'data/sentiment_deepseek_nasdaq_exteral_data.csv'
    process_csv(input_file, output_file, batch_size=5, chunk_size=300)



