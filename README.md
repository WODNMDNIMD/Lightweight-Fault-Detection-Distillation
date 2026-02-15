# Lightweight Fault Change Point Detection Based on Feature Optimization and Knowledge Distillation
# 基于特征优选与知识蒸馏的轻量化故障突变检测

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/PyTorch-1.8%2B-orange)](https://pytorch.org/)

This is the official implementation of the paper: **"Lightweight Fault Change Point Detection Based on Feature Optimization and Knowledge Distillation"**.
本文是论文《基于特征优选与知识蒸馏的轻量化故障突变检测》的官方代码实现。

## 📖 Abstract (摘要)
To address the challenges of high data dimensionality and limited edge computing resources in industrial fault diagnosis, we propose a lightweight framework combining:
针对工业边缘端计算资源受限的问题，本文提出了一种轻量化故障诊断框架，核心贡献如下：

1.  **TSTKS Algorithm**: A sliding window Kolmogorov-Smirnov method for adaptive fault onset detection. (基于滑动窗口 TSTKS 的自适应故障突变点检测)
2.  **XGBoost Feature Optimization**: Iteratively selecting the optimal subset, reducing dimensions from **151 to 55**. (基于 XGBoost 的特征迭代优选，将维度从 151 维压缩至 55 维)
3.  **Diamond-MLP Distillation**: A novel teacher-student architecture achieving **99.05%** accuracy with only **0.14M** parameters. (提出了 Diamond-MLP 蒸馏架构，在仅 0.14M 参数量下实现了 99.05% 的高精度)

## 🏗️ Framework (总体框架)
The overall architecture consists of three stages: Signal Perception, Feature Optimization, and Knowledge Distillation.
![Framework](assets/framework.png)
*(Note: Please place your 'Figure 1' image in an `assets` folder and name it `framework.png`)*

## 🛠️ Requirements (环境依赖)
Install dependencies using:
```bash
pip install -r requirements.txt
