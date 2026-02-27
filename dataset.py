# Read Parquet file from a huggingface dataset
import os
from pathlib import Path
import requests
import shutil

HF_DIR = "https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/main"
LOCAL_DIR = '/home/karthik/git/transformer_from_scratch/test_data/'
parquet_number = 2
index_to_filename = lambda index: f"shard_{index:05d}.parquet" #

def list_parquet_files(data_dir):
    """List all parquet files in the given directory."""
    p = Path(data_dir)
    return sorted([str(f) for f in p.glob("shard_*.parquet")])

def download_shard(dataset_dir, local_dir, shard_index):
    """Download a specific shard from the Hugging Face dataset to the local directory."""
    filename = index_to_filename(shard_index)
    source_url = f"{HF_DIR}/{filename}"
    dest_path  = os.path.join(local_dir, filename)
    
    response = requests.get(source_url, stream=True, timeout=30)
    response.raise_for_status()
    
    with open(dest_path, 'wb') as f:
        response.raw.decode_content = True # Automatically decode gzip and deflate encodings
        shutil.copyfileobj(response.raw, f)
    
    return True

if __name__ == "__main__":
    # Example usage
    shard_index = 3
    success = download_shard(HF_DIR, LOCAL_DIR, shard_index)
    if success:
        print(f"Successfully downloaded shard {shard_index} to {LOCAL_DIR}")
    # list parquet files in local directory
    parquet_files = list_parquet_files(LOCAL_DIR)
    print("Parquet files in local directory:", parquet_files)
