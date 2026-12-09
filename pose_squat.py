# -*- coding: utf-8 -*-
"""兼容入口：``python pose_squat.py ...`` 等价于 ``python -m pose_squat_coach``。

保留这个文件是为了不打断旧命令和 Windows 上的使用习惯；
新代码请直接用包入口：

    PYTHONPATH=src python -m pose_squat_coach --source /dev/video0
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from pose_squat_coach.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
