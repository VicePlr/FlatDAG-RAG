# Lightning.ai GPU Studio — SSH & Remote Execution Guide

This guide documents how to run **FlatDAG-RAG** GPU workloads directly on our persistent Lightning.ai Studio over SSH (faster iteration than Kaggle batch kernels, with persistent disk and interactive `nvidia-smi` monitoring).

---

## 1. Studio Details (Verified)

| Property | Value |
|---|---|
| **Studio URL** | `https://platform.lightning.ai/th91rb-org/general/studios/inspiring-heisenberg-802/code` |
| **SSH Target** | `s_01ma1s5hw4thwc0gq4x64pzyf3@ssh.lightning.ai` |
| **Local SSH Key** | `C:\Users\Admin\.ssh\lightning_ed25519` (configured in `C:\Users\Admin\.ssh\config`) |
| **GPU** | `Tesla T4` (`15,360 MiB` VRAM, Driver `595.91.07`) |
| **Persistent Workspace** | `/teamspace/studios/this_studio/FlatDAG-RAG` (`~202 GB` free) |
| **Python Environment** | `/teamspace/studios/this_studio/FlatDAG-RAG/.venv` (`Python 3.12.3`, managed by `uv`) |
| **Installed Stack** | `torch 2.6.0+cu124`, `transformers`, `accelerate`, `bitsandbytes`, `datasets`, `huggingface_hub`, `scipy`, `scikit-learn`, `kaggle` |

---

## 2. Quick Commands (from Windows PowerShell)

### Open an interactive shell
```powershell
ssh s_01ma1s5hw4thwc0gq4x64pzyf3@ssh.lightning.ai
```

### Check GPU & environment status
```powershell
ssh s_01ma1s5hw4thwc0gq4x64pzyf3@ssh.lightning.ai "nvidia-smi"
```

### Sync local `FlatDAG/` code to the Studio
```powershell
scp -r D:\Projects\LinearRAG\FlatDAG s_01ma1s5hw4thwc0gq4x64pzyf3@ssh.lightning.ai:/teamspace/studios/this_studio/FlatDAG-RAG/
```

### Run a Python script on the Studio GPU
```powershell
ssh s_01ma1s5hw4thwc0gq4x64pzyf3@ssh.lightning.ai "cd /teamspace/studios/this_studio/FlatDAG-RAG && .venv/bin/python your_script.py"
```

### Run a long job in the background (survives closing laptop / SSH disconnect)
```powershell
ssh s_01ma1s5hw4thwc0gq4x64pzyf3@ssh.lightning.ai "cd /teamspace/studios/this_studio/FlatDAG-RAG && nohup .venv/bin/python your_script.py > run.log 2>&1 &"
```
Monitor progress anytime:
```powershell
ssh s_01ma1s5hw4thwc0gq4x64pzyf3@ssh.lightning.ai "tail -n 40 /teamspace/studios/this_studio/FlatDAG-RAG/run.log"
```

### Pull result JSONs back to local `benchmarks/flatdag/`
```powershell
scp s_01ma1s5hw4thwc0gq4x64pzyf3@ssh.lightning.ai:/teamspace/studios/this_studio/FlatDAG-RAG/output.json D:\Projects\LinearRAG\benchmarks\flatdag\stage4_retrieve\
```

---

## 3. Reusing Kaggle Caches on the Studio (One-Time Download)

Instead of rebuilding the 10,347-passage MuSiQue index or re-running Stage 3 DAG decomposition, you can pull our existing Kaggle caches once into `/teamspace/studios/this_studio/FlatDAG-RAG/cache/` (persists across Studio restarts):

```bash
# Inside the Studio (after exporting KAGGLE_API_TOKEN)
cd /teamspace/studios/this_studio/FlatDAG-RAG
mkdir -p cache/stage1 cache/stage3
.venv/bin/kaggle kernels output hongtrnghiu/biorag-stage1-indexing-musique -p cache/stage1
.venv/bin/kaggle kernels output hongtrnghiu/biorag-stage3-decompose-musique -p cache/stage3
```

---

## 4. Closing the Browser Tab & Auto-Sleep Behavior

- **Can I close the browser tab?** **Yes.** The Studio runs on Lightning.ai's cloud VM, not in your browser. Closing the tab does **not** stop SSH or background GPU jobs (`nohup` / `tmux`).
- **Is it always online?** **Not indefinitely** — Lightning Studios use **Auto-Sleep** (typically after ~30–60 minutes of inactivity when no GPU job or active session is running) to avoid burning GPU credits while idle.
- **Persistence:** Everything inside `/teamspace/studios/this_studio/` (including `FlatDAG-RAG/`, `.venv/`, and downloaded caches) is stored on persistent storage and survives sleep/wake cycles.
- **Waking up:** If the Studio goes to sleep, open the Studio URL and click **Start** before running `ssh` again (and remember to click **Sleep** manually when done to save GPU credits).
