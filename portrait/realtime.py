import cv2
import time
import argparse
import numpy as np


def draw_fps(img_bgr, fps, pos=(10, 28)):
    text = f"FPS: {fps:.1f}"
    cv2.putText(img_bgr, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)


def pad_to_same_height(left_bgr, right_bgr):
    """ Pad right_bgr to match the height of left_bgr."""
    h1, w1 = left_bgr.shape[:2]
    h2, w2 = right_bgr.shape[:2]
    if h1 == h2:
        return left_bgr, right_bgr

    if h2 != 0:
        new_w2 = int(w2 * (h1 / h2))
        right_bgr = cv2.resize(right_bgr, (new_w2, h1), interpolation=cv2.INTER_AREA)
    return left_bgr, right_bgr


def hstack_two(left_bgr, right_bgr):
    left_bgr, right_bgr = pad_to_same_height(left_bgr, right_bgr)
    return np.hstack([left_bgr, right_bgr])


def init_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default='.tempfiles/example/s2.jpg', help="被驱动的目标人脸图像路径")
    parser.add_argument("--device", type=str, default="cuda", help="推理设备 cuda/cpu/mps")
    parser.add_argument("--use_onnx", type=bool, default=False, help="是否使用onnx模型")
    parser.add_argument("--base_version", type=int, default=0, help="基础模型版本号(默认0)")
    parser.add_argument("--stitching_input_size", type=int, default=128, help="拼接模块的输入维度(可选)")
    parser.add_argument("--flag_paste_back", type=bool, default=True, help="是否启用粘贴回原图")
    parser.add_argument("--flag_autofill", type=bool, default=False, help="是否填补黑色边缘")

    parser.add_argument("--camera", type=int, default=0, help="摄像头索引(默认0)")
    parser.add_argument("--cam_width", type=int, default=640, help="摄像头采集宽度(可选)")
    parser.add_argument("--cam_height", type=int, default=480, help="摄像头采集高度(可选)")
    return parser.parse_args()


def main():
    """ NOTE Quit with ESC or 'q' key. """
    from src.train.cropper import TrainCropper
    from src.config.base_config import make_abs_path
    from src.toolbox.frame_grabber import FrameGrabber
    from src.toolbox.realtime_runner import RealtimeRunner, RealtimeRunnerOnnx
    arg = init_argparse()

    # -----------------------------------------------------------------------
    # 初始化 RealtimeRunner
    if arg.use_onnx:
        configs = {
            'device_id': 'cpu',
            'ckpt_dir': make_abs_path('../../pretrained_weights/liveportrait_onnx'),
            'models_config': make_abs_path('./models.yaml'),
            'crop_mask_path': make_abs_path('../utils/resources/mask_template_256.png'),
        }
        if arg.stitching_input_size != None:
            configs['stitching_input_size'] = arg.stitching_input_size

        cropper = TrainCropper()
        runner = RealtimeRunnerOnnx(cropper, configs, arg.flag_paste_back)
    else:
        configs = {
            'device_id': arg.device,
            'base_version': arg.base_version,
            'ckpt_dir': make_abs_path('../../pretrained_weights/liveportrait'),
            'models_config': make_abs_path('./models.yaml'),
            'crop_mask_path': make_abs_path('../utils/resources/mask_template_256.png'),
        }
        if arg.stitching_input_size != None:
            configs['stitching_input_size'] = arg.stitching_input_size

        cropper = TrainCropper()
        runner = RealtimeRunner(cropper, configs, True, arg.flag_paste_back)
    _ = runner.set_source_image(arg.source)

    # -----------------------------------------------------------------------
    # 准备摄像头线程
    grabber = FrameGrabber(arg.camera, width=arg.cam_width, height=arg.cam_height, queue_size=1)
    grabber.start()

    fps = 0.0
    frame_count = 0
    t_prev = time.time()

    # -----------------------------------------------------------------------
    # 启动主循环
    win_name = 'Realtime Runner Test'
    try:
        while True:
            ok, frame = grabber.read(timeout=0.5)
            if not ok or frame is None: # 没有新帧，稍等一下
                time.sleep(0.005)
                continue
            generated_rgb = runner.infer(frame, arg.flag_autofill)
            generated_bgr = cv2.cvtColor(generated_rgb, cv2.COLOR_RGB2BGR)

            # 组合显示 (左: 摄像头画面, 右: 驱动结果)
            display = hstack_two(frame, generated_bgr)

            # 更新 FPS
            frame_count += 1
            now = time.time()
            if now - t_prev >= 0.5:  # 半秒刷新一次 FPS
                fps = frame_count / (now - t_prev)
                frame_count = 0
                t_prev = now
            draw_fps(display, fps)
            cv2.imshow(win_name, display)

            k = cv2.waitKey(1) & 0xFF
            if k == 27 or k == ord('q'):
                break

    finally:
        grabber.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
