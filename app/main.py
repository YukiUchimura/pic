from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import StreamingResponse
from typing import List, Optional
import os
import uuid
from PIL import Image
import io
import traceback

# --- pipeline.pyから統合された関数をインポート ---
from .image_generator.pipeline import generate_unified_image, load_models as load_pipeline_models

# --- 設定とディレクトリ作成 ---
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(
    title="SDXL InstantID Unified Generator",
    description="Generate an image from face, style, and pose references in a single call."
)

# --- アプリケーション起動時のモデル読み込み ---
@app.on_event("startup")
async def load_models_on_startup():
    print("FastAPI application startup: Loading ML models...")
    try:
        load_pipeline_models()
        print("ML models loaded successfully.")
    except Exception as e:
        print(f"FATAL: Error loading ML models on startup: {e}")
        traceback.print_exc()
        # 本番環境ではここでサーバーを終了させるか、エラー状態にすることが望ましい
        # raise RuntimeError(f"Could not load ML models: {e}")

# --- ヘルパー関数: アップロードされたファイルを一時保存 ---
def save_temp_file(upload_file: UploadFile) -> str:
    """Saves an uploaded file to a temporary location and returns its path."""
    try:
        # 一意のファイル名を生成して衝突を回避
        temp_filename = f"{uuid.uuid4()}{os.path.splitext(upload_file.filename)[1]}"
        save_path = os.path.join(UPLOAD_DIR, temp_filename)
        
        with open(save_path, "wb") as buffer:
            buffer.write(upload_file.file.read())
        return save_path
    finally:
        upload_file.file.close()

# --- メインの統合APIエンドポイント ---
@app.post(
    "/generate/",
    summary="Generate an image seamlessly from all inputs",
    description="Upload face, style, and optional pose images, along with parameters, to generate a final image in one go."
)
async def api_generate_unified_image(
    face_images: List[UploadFile] = File(..., description="1 to 5 face reference images."),
    style_image: UploadFile = File(..., description="Reference image for the desired style, mood, and background."),
    pose_image: Optional[UploadFile] = File(None, description="Optional: Reference image for the pose."),
    prompt: str = Form("a photo of a person", description="Prompt describing the desired output."),
    negative_prompt: str = Form("deformed, ugly, disfigured, low quality, blurry", description="Elements to avoid."),
    face_scale: float = Form(1.0, ge=0.0, le=2.0, description="Strength of face identity preservation."),
    style_scale: float = Form(0.6, ge=0.0, le=1.0, description="Strength of style transfer."),
    steps: int = Form(30, ge=10, le=100, description="Number of inference steps."),
    seed: Optional[int] = Form(None, description="Seed for reproducibility. If None, a random seed is used.")
):
    # --- 入力検証 ---
    if not 1 <= len(face_images) <= 5:
        raise HTTPException(status_code=400, detail="Please upload between 1 and 5 face images.")
    
    temp_files_to_clean = []
    try:
        # --- ファイルの一時保存 ---
        face_image_paths = [save_temp_file(f) for f in face_images]
        temp_files_to_clean.extend(face_image_paths)

        style_image_path = save_temp_file(style_image)
        temp_files_to_clean.append(style_image_path)
        
        pose_image_path = save_temp_file(pose_image) if pose_image else None
        if pose_image_path:
            temp_files_to_clean.append(pose_image_path)

        # --- 画像生成パイプラインの呼び出し ---
        generated_image: Image.Image = generate_unified_image(
            face_image_paths=face_image_paths,
            style_image_path=style_image_path,
            pose_image_path=pose_image_path,
            prompt=prompt,
            negative_prompt=negative_prompt,
            face_scale=face_scale,
            style_scale=style_scale,
            num_inference_steps=steps,
            seed=seed,
        )
        
        # --- 生成された画像をメモリ上で返し、後片付け ---
        img_io = io.BytesIO()
        generated_image.save(img_io, 'PNG')
        img_io.seek(0)
        
        return StreamingResponse(img_io, media_type="image/png")

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"An error occurred during image generation: {e}")
    finally:
        # --- 一時ファイルのクリーンアップ ---
        for f_path in temp_files_to_clean:
            if os.path.exists(f_path):
                os.remove(f_path)

if __name__ == "__main__":
    import uvicorn
    print("Starting FastAPI server. Access the API docs at http://localhost:8000/docs")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)