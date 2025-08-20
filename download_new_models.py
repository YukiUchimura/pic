from huggingface_hub import snapshot_download
import os

# --- ダウンロードするモデルのリスト ---
# OpenPose Detectorは、起動時に自動ダウンロードさせるため、このリストから削除しました。
models_to_download = {
    "InstantID": "InstantX/InstantID",
    "OpenPose ControlNet": "thibaud/controlnet-openpose-sdxl-1.0",
    "IP-Adapter": "h94/IP-Adapter",
    # "OpenPose Detector": "lllyasviel/ControlNet" # この行を削除
}

# --- ダウンロード先のフォルダ ---
cache_dir = os.path.join(os.path.dirname(__file__), "models_hf")
print(f"Checking for missing models in: {cache_dir}")
os.makedirs(cache_dir, exist_ok=True)

# --- ダウンロードの実行 ---
for model_name, repo_id in models_to_download.items():
    print(f"\n--- Checking {model_name} ({repo_id}) ---")
    try:
        # 既に存在する場合はスキップし、不足している場合のみダウンロードします
        snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            local_files_only=True, # まずはローカルに存在するかチェック
        )
        print(f"--- {model_name} already exists. Skipping download. ---")
    except FileNotFoundError:
        # ローカルにない場合のみダウンロードを実行
        print(f"--- {model_name} not found locally. Starting download... ---")
        try:
            snapshot_download(
                repo_id=repo_id,
                cache_dir=cache_dir,
                local_files_only=False,
                ignore_patterns=["*.bin.pt", "*.pt", "*.safetensors.md"]
            )
            print(f"--- Finished downloading {model_name} ---")
        except Exception as e:
            print(f"!!! FAILED to download {model_name}: {e} !!!")
            exit(1)

print("\nAll necessary pre-download models are ready!")