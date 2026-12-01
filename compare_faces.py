import sys
import cv2
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

def embedding(path):
    img = cv2.imread(path)
    if img is None:
        return None, "cannot read file"
    faces = app.get(img)
    if not faces:
        return None, "no face found"
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return face.normed_embedding, "ok"

ref, status = embedding(sys.argv[1])
if ref is None:
    sys.exit(f"Reference image: {status}")

for path in sys.argv[2:]:
    emb, status = embedding(path)
    if emb is None:
        print(f"{path}: {status}")
    else:
        print(f"{path}: similarity = {float(ref @ emb):.3f}")