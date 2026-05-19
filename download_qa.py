from datasets import load_dataset
import os

def download_hf_datasets():
    # Ensure our dataset folder exists
    os.makedirs("dataset", exist_ok=True)
    
    print("Initiating download from Hugging Face...")
    
    try:
        # Download Easy Questions
        print("Fetching PolyFiQA-Easy...")
        easy_data = load_dataset("TheFinAI/PolyFiQA-Easy")
        # Competition datasets use the 'test' split, not 'train'
        easy_data['test'].to_json("dataset/polyfiqa_easy.json")
        print("✅ Saved Easy dataset.")

        # Download Expert Questions
        print("Fetching PolyFiQA-Expert...")
        expert_data = load_dataset("TheFinAI/PolyFiQA-Expert")
        expert_data['test'].to_json("dataset/polyfiqa_expert.json")
        print("✅ Saved Expert dataset.")
        
        print("\n[SUCCESS] Q&A Datasets are locked into your local environment.")
        
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")

if __name__ == "__main__":
    download_hf_datasets()