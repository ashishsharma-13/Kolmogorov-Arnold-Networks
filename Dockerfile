# Official PyTorch image: CUDA 12.8 runtime, cuDNN 9, Python 3.11.
# GPU access is supplied by the Windows NVIDIA driver through WSL2/Docker Desktop.
FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CNN_KAN_EXPECT_CUDA=1

WORKDIR /workspace

COPY requirements-linux.txt /tmp/requirements-linux.txt
RUN pip install --no-cache-dir -r /tmp/requirements-linux.txt

COPY . /workspace
RUN mkdir -p /workspace/data /workspace/results /workspace/checkpoints /workspace/logs

CMD ["python", "scripts/smoke_test.py"]
