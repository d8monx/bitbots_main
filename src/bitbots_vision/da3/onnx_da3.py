
import time
from pathlib import Path
import onnxruntime as ort
import numpy as np
import cv2 
"""
Dieser Prototype-Skript lädt ein DA3-ONNX-Modell und führt eine Tiefenschätzung 20 mal auf 
einem Testbild durch. Das bild wird durch opencv reingeladen, umskaliert sodass die Höhe 
und Breite durch 14 teilbar sind. Danach wird das Bild normalisiert und die Inferenz 
im ONNX-Modell durchgeführt. Hier geschieht dies auf dem Prozessor.
Es wird auch ein Grayscale-Bild der Tiefenkarte gespeichert.
"""


#download paths
#https://huggingface.co/onnx-community/depth-anything-v3-small/tree/main/onnx
#https://huggingface.co/onnx-community/depth-anything-v3-large/tree/main/onnx
#https://huggingface.co/onnx-community/depth-anything-v3-base/tree/main/onnx
#paths to models
#bitbots_main/src/bitbots_vision/models/da3-base
#                                       da3-small
#                                       da3-large

PKG_DIR = Path(__file__).resolve().parent.parent  # src/bitbots_vision
MODEL_PATH = PKG_DIR / "models" / "da3-small" / "onnx" / "model.onnx"
IMAGE_PATH = Path(__file__).resolve().parent / "test_data" / "frame_0002.png"

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SIZE = (672, 378) # multiple of 14: (504, 280); (672, 376)

bgr = cv2.imread(str(IMAGE_PATH))
if bgr is None:
    raise ValueError("Image not found")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
orig_h, orig_w = bgr.shape[:2]
# Same rule as the official DA3 preprocessing: cubic when upscaling, area when downscaling
upscale = SIZE[0] * SIZE[1] > orig_w * orig_h
rgb_resized = cv2.resize(rgb, SIZE, interpolation=cv2.INTER_CUBIC if upscale else cv2.INTER_AREA)
x = (rgb_resized.astype(np.float32) / 255.0 - MEAN) / STD
x = x.transpose(2, 0, 1)[None,None] # [batch, num_images, 3, H,W]

ort_session = ort.InferenceSession(str(MODEL_PATH), 
                                    providers=["CPUExecutionProvider"])

N_RUNS = 20
inference_times = []
for _ in range(N_RUNS):
    t_start = time.perf_counter()
    depth, conf, extrinsics, intrinsics = ort_session.run(None, {"pixel_values": x})
    inference_times.append((time.perf_counter() - t_start) * 1000)

d = depth[0, 0]

# Resize the depth map back to the camera image size (downscale -> INTER_AREA, upscale -> INTER_CUBIC)
t_start = time.perf_counter()
upscale_back = orig_w * orig_h > SIZE[0] * SIZE[1]
d_full = cv2.resize(d, (orig_w, orig_h), 
                    interpolation=cv2.INTER_CUBIC if upscale_back else cv2.INTER_AREA)
resize_ms = (time.perf_counter() - t_start) * 1000

print(f"Model output {d.shape} -> original image size {d_full.shape}, resize took {resize_ms:.2f} ms")
print(f"Inference time over {N_RUNS} runs: "
      f"avg {np.mean(inference_times):.1f} ms, "
      f"max {np.max(inference_times):.1f} ms, "
      f"min {np.min(inference_times):.1f} ms")


# Min-max normalize to 0-255; larger depth values (farther) become brighter
gray = ((d - d.min()) / (np.ptp(d) + 1e-9) * 255).astype(np.uint8)
time_and_date = time.strftime("%Y-%m-%d_%H-%M-%S")
cv2.imwrite(str(Path(__file__).resolve().parent / f"depth_gray_{time_and_date}.png"), gray)
