import onnx

def build_op_shortname_map(onnx_path):
    model = onnx.load(onnx_path)
    graph = model.graph

    op_count = {}
    name2short = {}

    # 遍历所有节点，创建 映射表
    for node in graph.node:
        op_type = node.op_type
        full_name = node.name  # 完整路径

        # 构造简写名
        if op_type not in op_count:
            op_count[op_type] = 0
        short_name = f"{op_type}_{op_count[op_type]}"
        op_count[op_type] += 1

        name2short[full_name] = short_name
    
    return name2short


def get_short_names(onnx_path, full_names):
    name2short = build_op_shortname_map(onnx_path)

    print("Mapping results:")
    for full_name in full_names:
        if full_name in name2short:
            print(f"{full_name}  --->  {name2short[full_name]}")
        else:
            print(f"[WARNING] Node not found: {full_name}")


# Example usage
onnx_file = "best_simplified.onnx"

target_nodes = [
    "/backbone/layer3/layer3.1/conv/conv.1/conv/Conv",
    "/backbone/layer3/layer3.1/conv/conv.2/conv/Conv",
    "/backbone/layer3/layer3.2/conv/conv.1/conv/Conv",
    "/backbone/layer3/layer3.2/conv/conv.2/conv/Conv",
    "/backbone/layer4/layer4.1/conv/conv.2/conv/Conv",
    "/backbone/layer4/layer4.2/conv/conv.2/conv/Conv",
    "/backbone/layer4/layer4.3/conv/conv.2/conv/Conv",
    "/backbone/layer5/layer5.1/conv/conv.2/conv/Conv",
    "/backbone/layer5/layer5.2/conv/conv.2/conv/Conv",
    "/backbone/layer6/layer6.1/conv/conv.2/conv/Conv",
    "/backbone/layer6/layer6.2/conv/conv.2/conv/Conv"
]

get_short_names(onnx_file, target_nodes)

# Conv_13:int16;
#   Conv_14:int16;
#   Conv_16:int16;
#    Conv_17:int16;
#   Conv_23:int16;
#   Conv_26:int16;
#   Conv_29:int16;
#   Conv_35:int16;
#   Conv_38:int16;
#   Conv_44:int16;
#   Conv_47:int16