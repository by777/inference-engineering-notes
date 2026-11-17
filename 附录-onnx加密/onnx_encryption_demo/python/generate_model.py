"""Generate a tiny y = 2*x + 1 ONNX model for the demo."""
import onnx
from onnx import TensorProto, helper

x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
two = helper.make_tensor("two", TensorProto.FLOAT, [1], [2.0])
one = helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0])
nodes = [
    helper.make_node("Mul", ["x", "two"], ["twice"]),
    helper.make_node("Add", ["twice", "one"], ["y"]),
]
graph = helper.make_graph(nodes, "simple_affine", [x], [y], [two, one])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
onnx.checker.check_model(model)
onnx.save_model(model, "model.onnx")
print("Wrote model.onnx")
