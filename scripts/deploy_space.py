"""CD step: copy the hf_space/ folder from GitHub to the Hugging Face Space.

GitHub Actions runs this after the tests pass on the main branch. It needs three settings:
  HF_TOKEN      (GitHub *secret*)   a Hugging Face "Write" token, so the robot is allowed to upload
  HF_SPACE      (GitHub *variable*) the Space, e.g. "your-hf-name/virtual-tryon"
  WEIGHTS_REPO  (GitHub *variable*) the model repo with main.safetensors + safety.safetensors

Why upload_folder and not "git push": it sends only files that changed, and it never touches files it was
not told to delete. So big files that live only on Hugging Face are safe."""
import os
import subprocess
import sys

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    token, space = os.environ.get("HF_TOKEN"), os.environ.get("HF_SPACE")
    weights_repo = os.environ.get("WEIGHTS_REPO", "")
    if not token or not space:
        sys.exit("HF_TOKEN (secret) and HF_SPACE (variable) must both be set in the GitHub repo settings.")
    api = HfApi(token=token)
    print("deploying as", api.whoami()["name"], "->", space)

    try:
        api.space_info(space)
    except RepositoryNotFoundError:
        sys.exit(f"Space {space} not found. Create it once on huggingface.co/new-space (SDK: Gradio, "
                 "hardware: ZeroGPU), then re-run this workflow.")

    if weights_repo:   # tell the app where its weights live (a Space "variable" = an environment variable)
        api.add_space_variable(space, "WEIGHTS_REPO", weights_repo)

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    info = api.upload_folder(
        repo_id=space, repo_type="space", folder_path=os.path.join(ROOT, "hf_space"),
        commit_message=f"Deploy from GitHub {sha or ''}".strip(),
        ignore_patterns=["examples/**", "__pycache__/**", "*.pyc"],
        delete_patterns=["*.py", "requirements.txt"],   # remove code files that were deleted on GitHub
    )
    print("uploaded:", info)
    print(f"Space page: https://huggingface.co/spaces/{space}  (it rebuilds by itself; watch the Logs tab)")


if __name__ == "__main__":
    main()
