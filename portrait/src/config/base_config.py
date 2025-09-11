# coding: utf-8

"""
pretty printing class (基类)
"""

from __future__ import annotations
import os.path as osp
from typing import Tuple


def make_abs_path(fn):
    """
        返回当前脚本所在目录下某个文件 fn 的绝对路径，
        通常用于加载相对路径的配置文件、模型权重等资源。
    """
    return osp.join(osp.dirname(osp.realpath(__file__)), fn)


class PrintableConfig:  # pylint: disable=too-few-public-methods
    """Printable Config defining str function"""

    def __repr__(self):
        """ [自定义这个对象的官方字符串表示]
            告诉 Python 当你打印一个对象、在解释器中查看一个对象，
            或者用 repr() 函数调用时，该显示什么内容。
            返回值应该尽量 完整、准确、可复现
        """
        lines = [self.__class__.__name__ + ":"]
        for key, val in vars(self).items():

            if isinstance(val, Tuple):
                flattened_val = "["
                for item in val:
                    flattened_val += str(item) + "\n"
                flattened_val = flattened_val.rstrip("\n")
                val = flattened_val + "]"

            lines += f"@{key}: {str(val)}".split("\n")
        return "\n   ".join(lines)


if __name__ == "__main__":
    # Example usage
    class MyConfig(PrintableConfig):
        def __init__(self):
            self.name = "Ray"
            self.size = (256, 256)
            self.debug = True
            self.path = make_abs_path("example.txt")

    cfg = MyConfig()
    print(cfg)
