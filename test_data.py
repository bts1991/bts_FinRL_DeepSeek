import os
import time
import numpy as np
import pandas as pd
from openai import OpenAI


def process_csv(input_csv_path, output_csv_path, batch_size=5, chunk_size=1000):
    start_time = time.time()

    # Check if the output file exists and load the last processed row
    if os.path.exists(output_csv_path):
        output_df = pd.read_csv(output_csv_path, 
        on_bad_lines='warn',
        engine='python'
)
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
        
        # print(f"Processing continue? {chunk_number*chunk_size} < {last_processed_row}")   
        # if chunk_number * chunk_size < last_processed_row:

        #     continue

        # print(len(enumerate(chunks)))
        print(f"where are you? {chunk_number}") # 전체 row 가 10000개, 청크 사이즈가 1000이면, chunk_number는 0부터 9까지의 값을 가집니다.

        chunk.columns = chunk.columns.str.capitalize()

        for i in range(0, len(chunk), batch_size):
            print(f"Processing range from {i} to {batch_size + i -1} of chunk {chunk_number}...")
            batch = chunk.iloc[i:i + batch_size]
            # print(f"Processing batch {batch}")
            
            texts = batch['Lsa_summary'].tolist()
            # for j in range(len(texts)):
            #     print(f"Processing text {i+j}\n{texts[j]}\n")
                
            Stock_symbol = batch['Stock_symbol'].tolist()
            # for j in range(len(Stock_symbol)):
            #     print(f"Processing Stock_symbol {i+j}\n{Stock_symbol[j]}\n")
                
            
            symbol = batch.iloc[0]['Stock_symbol']  # Extract the stock symbol for the current batch
            print(f"Processing symbol {symbol}")

if __name__ == "__main__":
    

    input_file = 'data/nasdaq_exteral_data.csv'  # Replace with your input file path
    output_file = 'sentiment_deepseek_' + input_file
    result = process_csv(input_file, output_file, batch_size=5, chunk_size=1000)
    
    
    

