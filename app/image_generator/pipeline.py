import torch
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel, EulerDiscreteScheduler
from diffusers.utils import load_image
from insightface.app import FaceAnalysis
from controlnet_aux.open_pose import OpenposeDetector # controlnet_auxのインストールが必要
from PIL import Image
import numpy as np
import os
import traceback
from typing import List, Optional
import cv2 # cv2をインポート

# --- グローバル変数とモデルキャッシュ設定 ---
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "/models_hf")
face_analysis_app = None
openpose_detector = None
sdxl_pipe = None

# --- モデルID設定 ---
SDXL_BASE_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
# 【重要】要件を満たすために必要なモデルを追加
INSTANTID_CONTROLNET_ID = "InstantX/InstantID"
OPENPOSE_CONTROLNET_ID = "thibaud/controlnet-openpose-sdxl-1.0" # より高品質なOpenPoseモデル
IP_ADAPTER_ID = "h94/IP-Adapter"
IP_ADAPTER_WEIGHTS_SUBFOLDER = "sdxl_models"
IP_ADAPTER_WEIGHT_NAME = "ip-adapter_sdxl.bin"

def load_models():
    """
    必要な全てのモデル（InstantID, OpenPose, IP-Adapter, SDXL Base）を一度に読み込む。
    """
    global face_analysis_app, openpose_detector, sdxl_pipe

    if sdxl_pipe is not None:
        print("Models appear to be already loaded.")
        return

    print(f"Loading models from pre-cached directory: {MODEL_CACHE_DIR}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32

    try:
        # 1. 顔分析モデル (F-01: 顔の特徴抽出用)
        print("Loading FaceAnalysis model (buffalo_l)...")
        face_analysis_app = FaceAnalysis(name="buffalo_l", root=MODEL_CACHE_DIR, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        face_analysis_app.prepare(ctx_id=0, det_size=(640, 640))
        print("FaceAnalysis model loaded.")

        # 2. OpenPose検出器 (F-03: ポーズ抽出用)
        print("Loading OpenPose Detector...")
        openpose_detector = OpenposeDetector.from_pretrained("lllyasviel/ControlNet", cache_dir=MODEL_CACHE_DIR)
        print("OpenPose Detector loaded.")

        # 3. ControlNetモデル群 (InstantID と OpenPose)
        print("Loading ControlNet models (InstantID and OpenPose)...")
        # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
        # 【修正点】InstantIDモデルの読み込み時に、サブフォルダを指定します
        # ★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
        controlnet_instantid = ControlNetModel.from_pretrained(
            INSTANTID_CONTROLNET_ID, 
            subfolder="controlnet",  # この一行を追加！
            torch_dtype=torch_dtype, 
            cache_dir=MODEL_CACHE_DIR
        )
        controlnet_openpose = ControlNetModel.from_pretrained(OPENPOSE_CONTROLNET_ID, torch_dtype=torch_dtype, cache_dir=MODEL_CACHE_DIR)
        
        # 複数のControlNetをリストでパイプラインに渡す
        controlnets = [controlnet_instantid, controlnet_openpose]
        print("ControlNet models loaded.")

        # 4. SDXL Base パイプライン
        print(f"Loading SDXL base model ({SDXL_BASE_MODEL_ID})...")
        sdxl_pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            SDXL_BASE_MODEL_ID,
            controlnet=controlnets,
            torch_dtype=torch_dtype,
            cache_dir=MODEL_CACHE_DIR,
        )
        sdxl_pipe.scheduler = EulerDiscreteScheduler.from_config(sdxl_pipe.scheduler.config)
        print("SDXL pipeline loaded.")
        
        # 5. IP-Adapterの読み込み (F-02: 雰囲気転写用)
        print("Loading IP-Adapter for style transfer...")
        sdxl_pipe.load_ip_adapter(
            IP_ADAPTER_ID, 
            subfolder=IP_ADAPTER_WEIGHTS_SUBFOLDER, 
            weight_name=IP_ADAPTER_WEIGHT_NAME,
            cache_dir=MODEL_CACHE_DIR
        )
        sdxl_pipe.to(device)
        print("IP-Adapter loaded.")

    except Exception as e:
        print(f"--- モデルの読み込み中にエラーが発生しました ---"); traceback.print_exc(); raise

    print("All models loaded successfully and moved to device.")

def generate_unified_image(
    face_image_paths: List[str],
    style_image_path: str,
    pose_image_path: Optional[str],
    prompt: str,
    negative_prompt: str,
    face_scale: float,
    style_scale: float,
    num_inference_steps: int,
    seed: Optional[int]
) -> Image.Image:
    """
    顔・雰囲気・ポーズの全ての入力を受け取り、一枚の画像を生成する統合関数。
    """
    global face_analysis_app, openpose_detector, sdxl_pipe

    if sdxl_pipe is None:
        raise RuntimeError("Models are not loaded. Please ensure load_models() is called on startup.")

    # --- 1. 顔の特徴(Embedding)を抽出 (F-01) ---
    print("Step 1/4: Processing face images for InstantID...")
    face_embeddings_list = []
    for path in face_image_paths:
        # cv2は日本語パスを扱えないことがあるため、一度numpyに読み込む
        with open(path, 'rb') as f:
            img_bytes = np.frombuffer(f.read(), np.uint8)
        cv2_img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

        faces = face_analysis_app.get(cv2_img)
        if faces:
            # 最も大きい顔のEmbeddingを使用
            faces = sorted(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]), reverse=True)
            face_embeddings_list.append(faces[0].embedding)
    
    if not face_embeddings_list:
        raise ValueError("No faces detected in the provided face images.")
    
    # 複数の顔のEmbeddingを平均化
    face_embeddings = torch.tensor(np.mean(face_embeddings_list, axis=0)).unsqueeze(0)
    print("Face embeddings prepared.")

    # --- 2. 雰囲気画像(Style Image)を準備 (F-02) ---
    print("Step 2/4: Loading style image for IP-Adapter...")
    style_image = load_image(style_image_path).resize((1024, 1024))
    sdxl_pipe.set_ip_adapter_scale(style_scale)
    print("Style image and scale set.")

    # --- 3. ポーズ画像から骨格図を生成 (F-03) ---
    control_images = []
    control_scales = []
    
    # InstantIDは顔画像をControlNetの入力としても使用
    face_control_image = load_image(face_image_paths[0])
    control_images.append(face_control_image)
    control_scales.append(face_scale) # Face scale
    print("Step 3/4: Preparing control images (InstantID face)...")

    if pose_image_path:
        print("Processing pose image with OpenPose Detector...")
        pose_image = load_image(pose_image_path)
        pose_keypoints_image = openpose_detector(pose_image, detect_resolution=512, image_resolution=1024)
        control_images.append(pose_keypoints_image)
        control_scales.append(0.8) # Pose scale (固定値またはパラメータ化)
        print("OpenPose keypoints image generated.")
    else:
        # ポーズ画像がない場合は、2番目のControlNetを無効化
        control_images.append(Image.new('RGB', (1024, 1024))) # ダミー画像
        control_scales.append(0.0) # スケールを0に
        print("No pose image provided, skipping OpenPose.")
        
    # --- 4. 画像生成 ---
    print("Step 4/4: Generating final image...")
    generator = torch.Generator(device=sdxl_pipe.device).manual_seed(seed) if seed is not None else None

    # InstantIDのための特別なパラメータ設定
    # LoRAの読み込みは不要な場合が多いため、一旦コメントアウト。必要に応じて有効化。
    # sdxl_pipe.load_lora_weights("wangqixun/YamerMIX_v8", weight_name="YamerMIX_v8.safetensors", adapter_name="instantid")
    # sdxl_pipe.set_adapters(["instantid"], adapter_weights=[face_scale])
    
    try:
        output_image = sdxl_pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=control_images, # 複数のControlNetへの入力
            controlnet_conditioning_scale=control_scales, # 各ControlNetの強度
            ip_adapter_image=style_image, # IP-Adapterへの入力
            prompt_embeds=face_embeddings, # InstantIDへの顔Embedding入力
            num_inference_steps=num_inference_steps,
            guidance_scale=7.0, # 一般的な推奨値
            generator=generator
        ).images[0]
    except Exception as e:
        print(f"--- 画像生成パイプラインの実行中にエラーが発生しました ---"); traceback.print_exc(); raise
    # finally:
        # LoRAを使用した場合、ここでアンロードする
        # sdxl_pipe.unload_lora_weights()


    print("Image generation completed successfully.")
    return output_image