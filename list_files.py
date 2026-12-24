from huggingface_hub import HfApi
from config import REPO

info = HfApi().repo_info(REPO, repo_type="dataset", files_metadata=True)
for f in info.siblings:
    print(f.rfilename, round((f.size or 0) / 1024**3, 2), "GB")