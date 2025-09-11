import torch
import torch.nn.functional as F


def make_coordinate_grid_2d(spatial_size, type):
    """ 将原坐标的(i,j)位置变成[-1,1]x[-1,1]位置 (例: 原坐标256,256 -> 新坐标1,1)
    Create a meshgrid [-1,1] x [-1,1] of given spatial_size.
    """
    h, w = spatial_size
    x = torch.arange(w).type(type)
    y = torch.arange(h).type(type)
    x = (2 * (x / (w - 1)) - 1)
    y = (2 * (y / (h - 1)) - 1)
    yy = y.view(-1, 1).repeat(1, w)
    xx = x.view(1, -1).repeat(h, 1)
    meshed = torch.cat([xx.unsqueeze_(2), yy.unsqueeze_(2)], 2)
    return meshed


class Transform:
    """
    Random tps transformation for equivariance constraints.
    NOTE 可以额外设置 Thin‑Plate Spline (TPS) 形变, 在points_tps驱动下为每个坐标生成
    一份光滑、最小弯曲能量的局部位移场，让整体变换从简单的仿射升级为精细可控的非线性扭曲,
    既能保持可微，又能模拟真实世界的柔性形变。
    """
    def __init__(self, bs, sigma_affine, sigma_tps=None, points_tps=None):
        noise = torch.normal(mean=0, std=sigma_affine * torch.ones([bs, 2, 3]))
        self.theta = noise + torch.eye(2, 3).view(1, 2, 3)
        self.theta = self.theta.unsqueeze(1)
        self.bs = bs
        self.A = self.theta[:,:,:,:2]       #(B,1,2,2)
        self.t = self.theta[:,:,:,2:]       #(B,1,2,1)
        self.A_inv = torch.inverse(self.A)  #(B,1,2,2)

        if (sigma_tps != None) and (points_tps != None):
            self.tps = True
            self.control_points = make_coordinate_grid_2d((points_tps, points_tps), type=noise.type())
            self.control_points = self.control_points.unsqueeze(0)
            self.control_params = torch.normal(mean=0, std=sigma_tps * torch.ones([bs, 1, points_tps ** 2]))
        else:
            self.tps = False


    def warp_coordinates_forward(self, coordinates):
        """ Transformed = A * Original + T """
        A = self.A.type(coordinates.type())
        t = self.t.type(coordinates.type())
        transformed = torch.matmul(A, coordinates.unsqueeze(-1)) + t
        transformed = transformed.squeeze(-1)

        if self.tps:
            control_points = self.control_points.type(coordinates.type())
            control_params = self.control_params.type(coordinates.type())
            distances = coordinates.view(coordinates.shape[0], -1, 1, 2) - control_points.view(1, 1, -1, 2)
            distances = torch.abs(distances).sum(-1)

            result = distances ** 2
            result = result * torch.log(distances + 1e-6)
            result = result * control_params
            result = result.sum(dim=2).view(self.bs, coordinates.shape[1], 1)
            transformed = transformed + result
        return transformed


    def warp_coordinates_inverse(self, coordinates, iters=5):
        A_inv = self.A_inv.type(coordinates.type())
        t = self.t.type(coordinates.type())
        transformed = torch.matmul(A_inv, (coordinates.unsqueeze(-1) - t))
        transformed = transformed.squeeze(-1)

        # NOTE TPS 变化没有直接解, 可以使用迭代近似, 修正 TPS 误差
        if self.tps:
            for _ in range(iters):
                fwd = self.warp_coordinates_forward(transformed) # A*x + t + TPS(x)
                transformed = transformed - (fwd - coordinates)  # 近似牛顿:  J≈I
        return transformed


    def transform_frame_forward(self, frame):
        B, _, H, W = frame.shape
        if B != self.bs:
            raise ValueError(f"!ERROR: Transform has a batch size of {self.bs}, get {B} instead.")

        grid = make_coordinate_grid_2d((H,W), type=frame.type()).unsqueeze(0)
        grid = grid.view(1, H*W, 2)
        # NOTE 构造的grid是inverse的, 例: 原图向右移动+50, 新图(i,j)处采样的值是(i, j-50)
        grid = self.warp_coordinates_inverse(grid)  # 获得的图像 out = A*original + t + f(TPS)
        grid = grid.view(self.bs, H, W, 2)
        return F.grid_sample(frame, grid, padding_mode="reflection", align_corners=False)


    def transform_frame_inverse(self, frame):
        B, _, H, W = frame.shape
        if B != self.bs:
            raise ValueError(f"!ERROR: Transform has a batch size of {self.bs}, get {B} instead.")

        grid = make_coordinate_grid_2d((H,W), type=frame.type()).unsqueeze(0)
        grid = grid.view(1, H*W, 2)
        grid = self.warp_coordinates_forward(grid)  # 获得图像out满足 A*out + t + f(TPS) = original
        grid = grid.view(self.bs, H, W, 2)
        return F.grid_sample(frame, grid, padding_mode="reflection", align_corners=False)
