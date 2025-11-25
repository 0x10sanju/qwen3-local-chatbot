from huggingface_hub import snapshot_download

repo = "Qwen/Qwen3-1.7B"

snapshot_download(
    repo_id=repo,
    local_dir="hf-models/qwen3-1.7b"
)