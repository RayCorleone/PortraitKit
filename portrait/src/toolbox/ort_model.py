import os
import numpy as np
import onnxruntime as ort


def ensure_dtype(arr, onnx_io_type):
    return arr.astype(np.float16 if onnx_io_type == "tensor(float16)" else np.float32)


class ORTModel:
    def __init__(self, model_path, prefer_trt=False):
        if prefer_trt:
            providers = [
                ("TensorrtExecutionProvider", {
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": "./trt_cache"
                }),
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.sess = ort.InferenceSession(model_path, providers=providers)
        self.inputs  = self.sess.get_inputs()
        self.outputs = self.sess.get_outputs()
        # print(f"[INFO] {os.path.basename(model_path)}")
        # print("  inputs :", [(i.name, i.type, i.shape) for i in self.inputs])
        # print("  outputs:", [(o.name, o.type, o.shape) for o in self.outputs])


    def run(self, feed_dict):
        # 只传本模型需要的输入，且按 dtype 匹配
        fd = {}
        for i in self.inputs:
            assert i.name in feed_dict, f"missing input: {i.name}"
            fd[i.name] = ensure_dtype(feed_dict[i.name], i.type)
        out_names = [o.name for o in self.outputs]
        outs = self.sess.run(out_names, fd)
        return dict(zip(out_names, outs))
