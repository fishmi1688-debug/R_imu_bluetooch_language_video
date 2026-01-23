# 检查安装的ONNX Runtime版本：
import onnxruntime as ort

print(ort.__version__)

# 检查ONNX Runtime是否识别到了GPU
providers = ['CUDAExecutionProvider']

# session = ort.InferenceSession('./onnxocr/models/ppocrv4/cls/cls.onnx', providers=providers)
# session = ort.InferenceSession('./onnxocr/models/ppocrv4/det/det.onnx', providers=providers)
# session = ort.InferenceSession('./onnxocr/models/ppocrv4/rec/rec.onnx', providers=providers)
# session = ort.InferenceSession('./onnxocr/models/ppocrv5/cls/cls.onnx', providers=providers)
session = ort.InferenceSession('./model/best/best_simplified.onnx', providers=providers)
# session = ort.InferenceSession('./onnxocr/models/ppocrv5/rec/rec.onnx', providers=providers)

# 如果输出列表中包含 CUDAExecutionProvider，这表明ONNX Runtime已经安装了GPU支持，并且准备好使用GPU进行推理
print(session.get_providers())
