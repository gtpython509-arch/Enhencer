import sys
import os
import base64
import requests

if len(sys.argv) < 3:
    sys.exit("Usage: python test_api.py <image_path> <face|object> [fidelity] [upscale]")

path, kind = sys.argv[1], sys.argv[2]
payload = {
    "image": base64.b64encode(open(path, "rb").read()).decode("ascii"),
    "type": kind,
}
if len(sys.argv) > 3:
    payload["fidelity"] = float(sys.argv[3])
if len(sys.argv) > 4:
    payload["upscale"] = int(sys.argv[4])

r = requests.post("http://localhost:8000/enhance", json=payload, timeout=600)
if r.status_code != 200:
    sys.exit(f"Error {r.status_code}: {r.text}")

data = r.json()
os.makedirs("results/api", exist_ok=True)
name = os.path.splitext(os.path.basename(path))[0]
out = f"results/api/{name}_{kind}.png"
with open(out, "wb") as f:
    f.write(base64.b64decode(data["image"]))

print(f"Saved: {out}")
print(f"Size: {data['width']}x{data['height']}, upscale: {data['upscale_used']}, faces: {data['faces_detected']}")