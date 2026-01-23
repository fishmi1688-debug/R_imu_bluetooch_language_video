import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("best_simplified.onnx")
x = np.random.rand(1, 3, 512, 512).astype(np.float32)
out = session.run(None, {"input": x})
print("输出 shape:", out[0].shape)

sess = ort.InferenceSession("best_simplified.onnx")
print("ONNX Runtime check passed ✅")
