import torch

# 看看环境配的怎么样，是否可以使用torch gpu，本机应当sm120，cu13.3，5090
print("CUDA 是否可用", torch.cuda.is_available())
print("PyTorch 版本", torch.__version__)
print("PyTorch 使用的 CUDA 版本", torch.version.cuda)
