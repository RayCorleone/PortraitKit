import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def is_valid_array(x):
    return isinstance(x, np.ndarray) and x.size > 0


def normalize_landmarks(landmarks, H, W):
    # landmarks: [B, N, 2], 像素坐标 -> [-1,1]空间
    x = landmarks[..., 0] / (W - 1) * 2 - 1
    y = landmarks[..., 1] / (H - 1) * 2 - 1
    return np.stack([x, y], axis=-1)


def denormalize_landmarks(landmarks_norm, H, W):
    # landmarks: [B, N, 2], [-1,1]空间 -> 像素坐标
    x = (landmarks_norm[..., 0] + 1) * (W - 1) / 2
    y = (landmarks_norm[..., 1] + 1) * (H - 1) / 2
    return np.stack([x, y], axis=-1)


def resize_to_limit(img: np.ndarray, max_dim=720, division=2):
    """
    ajust the size of the image so that the maximum dimension does not exceed max_dim, and the width and the height of the image are multiples of n.
    :param img: the image to be processed.
    :param max_dim: the maximum dimension constraint.
    :param n: the number that needs to be multiples of.
    :return: the adjusted image.
    """
    h, w = img.shape[:2]

    # ajust the size of the image according to the maximum dimension
    if max_dim > 0 and max(h, w) > max_dim:
        if h > w:
            new_h = max_dim
            new_w = int(w * (max_dim / h))
        else:
            new_w = max_dim
            new_h = int(h * (max_dim / w))
        img = cv2.resize(img, (new_w, new_h))

    # ensure that the image dimensions are multiples of n
    division = max(division, 1)
    new_h = img.shape[0] - (img.shape[0] % division)
    new_w = img.shape[1] - (img.shape[1] % division)

    if new_h == 0 or new_w == 0:
        # when the width or height is less than n, no need to process
        return img

    if new_h != img.shape[0] or new_w != img.shape[1]:
        img = img[:new_h, :new_w]

    return img


def show_image_with_bbox_and_lmk(
        image: np.ndarray,
        bbox: np.ndarray,
        box_color='red',
        linewidth=2,
        landmarks: np.ndarray = None,
        landmark_color='green',
        landmark_radius=2
    ):
    """显示图像, 绘制边界框和可选的landmarks点.

    参数:
        image (np.ndarray): 输入的RGB图像，形状为(H, W, 3)
        bbox (np.ndarray): 一个包含 [x1, y1, x2, y2] 的数组
        box_color (str): 框的颜色
        linewidth (int): 框线宽度
        landmarks (np.ndarray): 可选，一个形如 (N, 2) 的数组，表示 N 个点的 (x, y) 坐标
        landmark_color (str): 标记点的颜色
        landmark_radius (int): 标记点的半径（以像素为单位）
    """

    fig, ax = plt.subplots()
    ax.imshow(image)

    # 绘制 bbox
    if is_valid_array(bbox):
        assert bbox.shape == (4,), "bbox 必须是一个包含 4 个元素的数组 [x1, y1, x2, y2]"
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=linewidth,
            edgecolor=box_color,
            facecolor='none'
        )
        ax.add_patch(rect)

    # 如果有 landmarks，绘制点
    if landmarks is not None:
        assert landmarks.ndim == 2 and landmarks.shape[1] == 2, "landmarks 必须是 (N, 2) 形状的数组"
        for (x, y) in landmarks:
            circ = patches.Circle(
                (x, y),
                radius=landmark_radius,
                color=landmark_color
            )
            ax.add_patch(circ)

    plt.axis('off')
    plt.show()
