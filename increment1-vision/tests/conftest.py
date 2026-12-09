# -*- coding: utf-8 -*-
"""让测试直接使用 src 下的包，不需要先安装。"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
