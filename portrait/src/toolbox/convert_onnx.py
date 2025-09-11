import os
import yaml
import torch
from ..train.util import load_model
from ..config.base_config import make_abs_path


base_version = 0
stitching_input_size = 126
module_type_dic = {
    'F': 'appearance_feature_extractor',
    'M': 'motion_extractor_wrapper',
    'W': 'warping_module_wrapper',
    'G': 'spade_generator',
    'S': f'stitching_module_{stitching_input_size}',
}

device = "cuda" if torch.cuda.is_available() else "cpu"
model_config = yaml.load(open(make_abs_path('./models.yaml'), 'r'), Loader=yaml.SafeLoader)
base_ckpt = make_abs_path(f"../../pretrained_weights/liveportrait/base_models_{base_version}")
stitching_ckpt = make_abs_path("../../pretrained_weights/liveportrait/stitching_models")
module_ckpt_dic = {
    'F': make_abs_path(f'{base_ckpt}/appearance_feature_extractor.pth'),
    'M': make_abs_path(f'{base_ckpt}/motion_extractor.pth'),
    'W': make_abs_path(f'{base_ckpt}/warping_module.pth'),
    'G': make_abs_path(f'{base_ckpt}/spade_generator.pth'),
    'S': make_abs_path(f'{stitching_ckpt}/stitching_module_{stitching_input_size}.pth'),
}
save_dir = make_abs_path('../../pretrained_weights/liveportrait_onnx')


def convert_onnx():

    for key in module_type_dic.keys():
        base_name = module_type_dic[key].replace('_wrapper','')
        model = load_model(module_ckpt_dic[key], model_config, device, module_type_dic[key])
        model.eval()

        if key == 'M': # ONNX for motion extractor
            dummy = torch.randn(1, 3, 256, 256, device=device)
            torch.onnx.export(
                model, dummy, os.path.join(save_dir, f"{base_name}.onnx"),
                input_names=["input"], output_names=['t','scale','pitch','yaw','roll','exp','kp'],
                opset_version=17, do_constant_folding=True,
                dynamic_axes={
                    "input": {0:"batch"}, "t": {0: "batch"}, "scale": {0: "batch"}, "pitch": {0: "batch"},
                    "yaw": {0: "batch"}, "roll": {0: "batch"}, "exp": {0: "batch"}, "kp": {0: "batch"}
                }
            )

        elif key == 'F': # ONNX for appearance_feature_extractor
            dummy = torch.randn(1, 3, 256, 256, device=device)
            torch.onnx.export(
                model, dummy, os.path.join(save_dir, f"{base_name}.onnx"),
                input_names=["input"], output_names=['output'],
                opset_version=17, do_constant_folding=True,
                dynamic_axes={"input": {0:"batch"}, "output": {0: "batch"}}
            )

        elif key == 'G': # ONNX for spade_generator
            dummy = torch.randn(1, 256, 64, 64, device=device)
            torch.onnx.export(
                model, dummy, os.path.join(save_dir, f"{base_name}.onnx"),
                input_names=["input"], output_names=['output'],
                opset_version=17, do_constant_folding=True,
                dynamic_axes={"input": {0:"batch"}, "output": {0: "batch"}}
            )

        elif key == 'W': # ONNX for warping_module
            dummy_feat = torch.randn(1, 32, 16, 64, 64, device=device)
            dummy_drv_kps = torch.randn(1, 21, 3, device=device)
            dummy_src_kps = torch.randn(1, 21, 3, device=device)
            torch.onnx.export(
                model, (dummy_feat, dummy_drv_kps, dummy_src_kps), os.path.join(save_dir, f"{base_name}.onnx"),
                input_names=["src_feat", "drv_kps", "src_kps"], output_names=['occlusion', 'deformation', 'output'],
                opset_version=20, do_constant_folding=True,
                dynamic_axes={
                    "src_feat": {0:"batch"}, "drv_kps": {0: "batch"}, "src_kps": {0: "batch"},
                    "occlusion": {0: "batch"}, "deformation": {0: "batch"}, "output": {0: "batch"}
                }
            )

        elif key == 'S': # ONNX for stitching_module
            dummy = torch.randn(1, stitching_input_size, device=device)
            torch.onnx.export(
                model, dummy, os.path.join(save_dir, f"{base_name}.onnx"),
                input_names=["input"], output_names=['output'],
                opset_version=17, do_constant_folding=True,
                dynamic_axes={"input": {0:"batch"}, "output": {0: "batch"}}
            )
