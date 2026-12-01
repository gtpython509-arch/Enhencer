import os
import base64
import binascii
import threading
from typing import Literal, Optional

# Run from the CodeFormer folder so the weights/ paths resolve correctly
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from fastapi import FastAPI, HTTPException, File, Form, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from torchvision.transforms.functional import normalize
from transformers import pipeline

from basicsr.utils import img2tensor, tensor2img
from basicsr.utils.download_util import load_file_from_url
from basicsr.utils.misc import get_device
from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.utils.realesrgan_utils import RealESRGANer
from facelib.utils.face_restoration_helper import FaceRestoreHelper
from facelib.utils.misc import is_gray

# ---------- Fixed settings ----------
FIDELITY = 0.7          # face identity vs enhancement balance
UPSCALE = 2             # output scale
MAX_INPUT_SIDE = 1024   # larger inputs are shrunk first (big speed-up on CPU)
MAX_OUTPUT_SIDE = 4096  # hard cap on output size
NSFW_THRESHOLD = 0.70   # block if NSFW score is at or above this (lower = stricter)
BLOCK_MESSAGE = "Adult or explicit content is not allowed."

device = get_device()
use_half = torch.cuda.is_available()
if not torch.cuda.is_available():
    torch.set_num_threads(os.cpu_count() or 4)


# ---------- Lightweight background model (fast on CPU) ----------
class SRVGGNetCompact(nn.Module):
    """Compact Real-ESRGAN network used by realesr-general-x4v3."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


# ---------- Load models once at startup ----------
print("Loading safety filter (NSFW classifier)...")
nsfw_classifier = pipeline(
    "image-classification",
    model="Falconsai/nsfw_image_detection",
    device=0 if torch.cuda.is_available() else -1,
)

print("Loading Real-ESRGAN general-x4v3 (background / object enhancer)...")
upsampler = RealESRGANer(
    scale=4,
    model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
    model=SRVGGNetCompact(),
    tile=400,
    tile_pad=10,
    pre_pad=0,
    half=use_half,
)

print("Loading CodeFormer (face enhancer)...")
net = ARCH_REGISTRY.get("CodeFormer")(
    dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
    connect_list=["32", "64", "128", "256"],
).to(device)
ckpt_path = load_file_from_url(
    url="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
    model_dir="weights/CodeFormer",
    progress=True,
    file_name=None,
)
net.load_state_dict(torch.load(ckpt_path, map_location=device)["params_ema"])
net.eval()

face_helper = FaceRestoreHelper(
    UPSCALE,
    face_size=512,
    crop_ratio=(1, 1),
    det_model="retinaface_resnet50",
    save_ext="png",
    use_parse=True,
    device=device,
)

# One image at a time. Extra requests get "busy" instead of piling up in a queue.
lock = threading.Lock()
print("Models loaded. API ready.")


# ---------- Request / response (JSON endpoint) ----------
class EnhanceRequest(BaseModel):
    image: str = Field(..., description="Base64 image (raw base64 or data URL)")
    type: Literal["face", "object"]


class EnhanceResponse(BaseModel):
    type: str
    faces_detected: Optional[int]
    width: int
    height: int
    image: str  # base64 PNG


# ---------- Helpers ----------
def bytes_to_image(raw: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image (use jpg, png or webp)")
    return img


def decode_base64_image(data: str) -> np.ndarray:
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    try:
        raw = base64.b64decode(data)
    except (binascii.Error, ValueError):
        raise HTTPException(400, "image is not valid base64")
    return bytes_to_image(raw)


def png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise HTTPException(500, "could not encode output image")
    return buf.tobytes()


def limit_input_size(img: np.ndarray) -> np.ndarray:
    """Shrink very large inputs so CPU processing stays fast."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= MAX_INPUT_SIDE:
        return img
    scale = MAX_INPUT_SIDE / longest
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def safe_upscale(img: np.ndarray) -> int:
    longest = max(img.shape[:2])
    if longest * UPSCALE > MAX_OUTPUT_SIDE:
        return max(1, MAX_OUTPUT_SIDE // longest)
    return UPSCALE


# ---------- Safety filter ----------
def nsfw_score(img_bgr: np.ndarray) -> float:
    """Return the probability (0-1) that the image is NSFW."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    pil.thumbnail((512, 512))
    results = nsfw_classifier(pil, top_k=None)
    for r in results:
        if r["label"].lower() in ("nsfw", "porn", "sexy", "hentai"):
            return float(r["score"])
    return 0.0


def enforce_safety(img_bgr: np.ndarray, stage: str) -> None:
    """Block the request if the image is NSFW. Fails closed on errors."""
    try:
        score = nsfw_score(img_bgr)
    except Exception as e:
        print(f"[safety] check failed at {stage}: {e} -> blocking")
        raise HTTPException(403, {"error": "content_blocked", "reason": "Safety check failed."})
    print(f"[safety] {stage} nsfw_score={score:.3f}")
    if score >= NSFW_THRESHOLD:
        raise HTTPException(403, {"error": "content_blocked", "reason": BLOCK_MESSAGE})


# ---------- Enhancers ----------
def enhance_object(img: np.ndarray, upscale: int) -> np.ndarray:
    return upsampler.enhance(img, outscale=upscale)[0]


def enhance_face(img: np.ndarray, upscale: int):
    face_helper.clean_all()
    face_helper.upscale_factor = upscale
    face_helper.is_gray = is_gray(img, threshold=10)
    face_helper.read_image(img)
    num_faces = face_helper.get_face_landmarks_5(
        only_center_face=False, resize=640, eye_dist_threshold=5
    )
    face_helper.align_warp_face()

    for cropped_face in face_helper.cropped_faces:
        face_t = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
        normalize(face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        face_t = face_t.unsqueeze(0).to(device)
        try:
            with torch.no_grad():
                output = net(face_t, w=FIDELITY, adain=True)[0]
                restored = tensor2img(output, rgb2bgr=True, min_max=(-1, 1))
            del output
        except Exception as e:
            print(f"Face restore failed, keeping original face: {e}")
            restored = tensor2img(face_t, rgb2bgr=True, min_max=(-1, 1))
        face_helper.add_restored_face(restored.astype("uint8"), cropped_face)

    background = upsampler.enhance(img, outscale=upscale)[0]
    face_helper.get_inverse_affine(None)
    result = face_helper.paste_faces_to_input_image(
        upsample_img=background, draw_box=False, face_upsampler=upsampler
    )
    return result, num_faces


def run_enhance(img: np.ndarray, kind: str):
    if kind not in ("face", "object"):
        raise HTTPException(400, "type must be 'face' or 'object'")

    img = limit_input_size(img)
    upscale = safe_upscale(img)

    if not lock.acquire(blocking=False):
        raise HTTPException(503, "Server is busy with another image. Please try again in a minute.")
    try:
        enforce_safety(img, "input")           # 1. check before enhancing
        if kind == "face":
            result, faces = enhance_face(img, upscale)
        else:
            result, faces = enhance_object(img, upscale), None
        enforce_safety(result, "output")       # 2. check the enhanced result
    except torch.cuda.OutOfMemoryError:
        raise HTTPException(507, "GPU out of memory, try a smaller image")
    finally:
        lock.release()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return result, faces


# ---------- API ----------
app = FastAPI(title="Image Enhancer API")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "gpu": torch.cuda.is_available(),
        "safety_filter": True,
        "busy": lock.locked(),
    }


@app.post("/enhance", response_model=EnhanceResponse)
def enhance_json(req: EnhanceRequest):
    """JSON input (base64 image + type) -> JSON output (base64 PNG)."""
    img = decode_base64_image(req.image)
    result, faces = run_enhance(img, req.type)
    h, w = result.shape[:2]
    return EnhanceResponse(
        type=req.type,
        faces_detected=faces,
        width=w,
        height=h,
        image=base64.b64encode(png_bytes(result)).decode("ascii"),
    )


@app.post("/enhance/upload")
def enhance_upload(
    image: UploadFile = File(...),
    type: str = Form(...),
):
    """Form-data upload (image + type) -> PNG image returned directly."""
    img = bytes_to_image(image.file.read())
    kind = type.strip().lower()
    result, faces = run_enhance(img, kind)
    h, w = result.shape[:2]
    name = os.path.splitext(image.filename or "image")[0]
    return Response(
        content=png_bytes(result),
        media_type="image/png",
        headers={
            "Content-Disposition": f'inline; filename="{name}_{kind}_enhanced.png"',
            "X-Type": kind,
            "X-Faces-Detected": "none" if faces is None else str(faces),
            "X-Width": str(w),
            "X-Height": str(h),
        },
    )