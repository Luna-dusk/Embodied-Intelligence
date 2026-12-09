# -*- coding: utf-8 -*-
"""让测试直接使用 src 目录里的包，无需先 pip install。"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
