import onnx
from onnxsim import simplify
import argparse
import os

def simplify_model(input_path, output_path):
    # 检查文件是否存在
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"❌ 找不到模型文件: {input_path}")

    print(f"🔹 加载模型中: {input_path}")
    model = onnx.load(input_path)

    print("🔹 开始简化模型...")
    simplified_model, check = simplify(model)

    if not check:
        raise RuntimeError("❌ 模型简化失败，可能存在不支持的算子或动态维度问题。")

    onnx.save(simplified_model, output_path)
    print(f"✅ 模型简化成功，已保存为: {output_path}")

    # 显示简化前后模型的信息
    print("\n📊 模型信息对比:")
    print(f"输入节点数: {len(model.graph.input)} → {len(simplified_model.graph.input)}")
    print(f"输出节点数: {len(model.graph.output)} → {len(simplified_model.graph.output)}")
    print(f"总节点数: {len(model.graph.node)} → {len(simplified_model.graph.node)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="利用 onnxsim 简化 ONNX 模型")
    parser.add_argument("--input", "-i", required=True, help="输入 ONNX 模型路径")
    parser.add_argument("--output", "-o", required=False, help="输出简化后模型路径")

    args = parser.parse_args()
    input_path = args.input
    output_path = args.output or os.path.splitext(input_path)[0] + "_simplified.onnx"

    simplify_model(input_path, output_path)
