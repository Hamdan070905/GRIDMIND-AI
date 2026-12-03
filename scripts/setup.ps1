# Run from D:\GRIDMIND-AI in PowerShell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# CUDA build of PyTorch for RTX 4060 (skip this line for CPU only):
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r backend\requirements.txt
cd frontend; npm install; cd ..
python -c "import torch;print('CUDA:',torch.cuda.is_available())"
