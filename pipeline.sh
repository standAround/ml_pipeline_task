#!/bin/bash

# 设置遇到错误时立即停止执行，这是编写自动化脚本的好习惯
set -e

echo "=== 1. 开始生成数据 ==="
python3 data_creation.py

echo -e "\n=== 2. 开始数据预处理 ==="
python3 model_preprocessing.py

echo -e "\n=== 3. 开始训练模型 ==="
python3 model_preparation.py

echo -e "\n=== 4. 开始测试模型 ==="
python3 model_testing.py

echo -e "\n=== 机器学习流水线执行完成！ ==="
