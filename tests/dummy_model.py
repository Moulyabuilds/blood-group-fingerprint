"""Builds a tiny fake ONNX model (no 'onnx' package needed) so the app and tests can run
without the real blood_resnet.onnx.  The output is NOT a real prediction.
Input (1,128,128,1) -> ReduceMean over H,W -> MatMul(1x8) -> Softmax -> (1,8)
"""
import json
import struct

CLASSES = ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"]


def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _field(num, wire, payload):
    return _varint((num << 3) | wire) + payload


def _vint(num, v):
    return _field(num, 0, _varint(v))


def _bytes(num, b):
    return _field(num, 2, _varint(len(b)) + b)


def _str(num, s):
    return _bytes(num, s.encode())


def _value_info(name, dims):
    shape = b"".join(_bytes(1, _vint(1, d)) for d in dims)
    tensor_type = _vint(1, 1) + _bytes(2, shape)          # elem_type=FLOAT, shape
    return _str(1, name) + _bytes(2, _bytes(1, tensor_type))


def build(path):
    weights = struct.pack("<8f", *[(i - 3.5) / 40.0 for i in range(8)])
    init = _vint(1, 1) + _vint(1, 8) + _vint(2, 1) + _str(8, "W") + _bytes(9, weights)
    attr_axes = _str(1, "axes") + _vint(20, 7) + _bytes(8, _varint(1) + _varint(2))
    attr_keep = _str(1, "keepdims") + _vint(20, 2) + _vint(3, 0)

    def node(op, ins, outs, attrs=()):
        b = b"".join(_str(1, i) for i in ins) + b"".join(_str(2, o) for o in outs)
        b += _str(4, op)
        for a in attrs:
            b += _bytes(5, a)
        return b

    graph = (
        _bytes(1, node("ReduceMean", ["x"], ["m"], [attr_axes, attr_keep]))
        + _bytes(1, node("MatMul", ["m", "W"], ["z"]))
        + _bytes(1, node("Softmax", ["z"], ["y"]))
        + _str(2, "dummy")
        + _bytes(5, init)
        + _bytes(11, _value_info("x", [1, 128, 128, 1]))
        + _bytes(12, _value_info("y", [1, 8]))
    )
    model = _vint(1, 8) + _str(2, "test") + _bytes(7, graph) + _bytes(8, _str(1, "") + _vint(2, 13))
    with open(path, "wb") as f:
        f.write(model)


def build_classes(path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(CLASSES, f)
