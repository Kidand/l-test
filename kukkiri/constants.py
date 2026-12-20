
PUBLIC_REPO = "treehog2/kukkiri"
FORK_REPO_URL = "https://github.com/iXerol/kukkiri-mlx"
FORK_ISSUES_URL = f"{FORK_REPO_URL}/issues"

HF_REPO = "treehog/kukkiri"


def hf_hub() -> str:
    import os

    endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if not endpoint:
        return "https://huggingface.co"
    return endpoint if "://" in endpoint else f"https://{endpoint}"
DISCORD_INVITES = (
    "https://discord.gg/n5j4seQaTS",
)

RESTORE_CROP_SIZE = 256

DETECT_CONF_THRESHOLD = 0.35
DETECT_BATCH_SIZE = 16

FRAME_EXT = ".png"
DEFAULT_CRF = 18
