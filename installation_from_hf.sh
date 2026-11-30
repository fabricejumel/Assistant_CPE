export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_XET=1
hf auth login
hf download systran/faster-whisper-medium
hf download coqui/XTTS-v2
