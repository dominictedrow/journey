# Training on the Windows box

**Status: not ready.** The training code is written in S06. That session replaces this line with the one command to run.

Cards: RTX 5070 (12 GB) and RTX 5060 (8 GB). They are separate, so each job must fit on one card.

## One-time setup (untested so far)
```
git clone -b vibe/equation_discovery --single-branch https://github.com/dominictedrow/journey.git equation_discovery
cd equation_discovery
conda create -n ceo_stim python=3.12
conda activate ceo_stim
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
pip install -e .
python -c "import torch; print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```
The last line should list both cards. If it doesn't, update the NVIDIA driver first.
