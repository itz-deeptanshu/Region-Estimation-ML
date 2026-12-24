import torch

print(torch.__version__)
print(torch.cuda.is_available())

if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    print(gpu.name, round(gpu.total_memory / 1024**3, 1), "GB")