from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "minilm"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename in ("tokenizer.json", "onnx/model.onnx"):
        hf_hub_download(repo_id=MODEL_ID, filename=filename, local_dir=str(MODEL_DIR))
    print(f"Model files downloaded to {MODEL_DIR}")


if __name__ == "__main__":
    main()
