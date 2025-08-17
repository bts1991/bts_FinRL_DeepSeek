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


def get_risk(symbol, *texts):
    texts = [text for text in texts if text != 0]
    num_text = len(texts)
    # print(f"Processing {num_text} texts for symbol {symbol}...")
    
    return_value = []

    try:
        for text in texts:
            output = query({
                            "inputs": text,
                            "parameters": {"candidate_labels": ["very certain","certain", "neutral", "risky", "very risky"]},
                    })
    
            output = output["labels"][0]  # Adjusted to match the expected output format
    
            point = {'very certain':'5','certain':'4', 'neutral':'3', 'risky':'2', 'very risky':'1'}
            return_value = point[output]  # Convert label to numerical score

    except Exception as e:
        print(f"Error: {e}")
        return [np.nan] * num_text

    return return_value

# def from_csv_get_risk(df, saving_path, batch_size=4):
#     df.sort_values(by=model_used, ascending=False, na_position='last', inplace=True)
#     if 'New_text' in df.columns:
#         df.rename(columns={'New_text': 'Lsa_summary'}, inplace=True)
#     for i in range(0, len(df), batch_size):
#         if df.loc[i:min(i + batch_size - 1, len(df) - 1), model_used].notna().all():
#             continue
#         print("Now row: ", i)
#         texts = [df.loc[j, 'Lsa_summary'] if j < len(df) else 0 for j in range(i, i + batch_size)]
#         symbol = df.loc[i, 'Stock_symbol']  # Extract the stock symbol for the current batch
#         risks = get_risk(symbol, *texts)

#         for k, risk in enumerate(risks):
#             if i + k < len(df):
#                 df.loc[i + k, model_used] = risk
#         df.to_csv(saving_path, index=False)  # Save the entire DataFrame with all columns
#     return df

model_used = "bert_risk"

def process_csv(input_csv_path, output_csv_path, batch_size=5, chunk_size=1000):
    start_time = time.time()

    # Check if the output file exists and load the last processed row
    if os.path.exists(output_csv_path):
        output_df = pd.read_csv(output_csv_path, 
                                on_bad_lines='warn',
                                engine='python'
                        )
        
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

        chunk.columns = chunk.columns.str.capitalize()
        # if model_used not in chunk.columns:
        #     chunk[model_used] = np.nan

        print(f"Processing chunk {chunk_number}...")

        for i in range(0, len(chunk), batch_size):
            batch = chunk.iloc[i:i + batch_size]
            texts = batch['Lsa_summary'].tolist()
            symbol = batch.iloc[0]['Stock_symbol']  # Extract the stock symbol for the current batch
            risks = get_risk(symbol, *texts)

            for j, risk in enumerate(risks):
                if i + j < len(chunk):
                    chunk.loc[chunk.index[i + j], model_used] = risk

        # Append the processed chunk to the output file
        chunk.to_csv(output_csv_path, mode='a', header=not os.path.exists(output_csv_path), index=False)

    print(f"Process completed in {time.time() - start_time:.2f} seconds.")
    


if __name__ == "__main__":
    
    input_file = 'data/nasdaq_exteral_data.csv'  # Replace with your input file path
    output_file = 'data/risk_deepseek_nasdaq_exteral_data.csv'
    process_csv(input_file, output_file, batch_size=5, chunk_size=100)
