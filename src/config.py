"""全局配置：路径、随机种子与实验超参数。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
RUNS_DIR = ROOT / "runs"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

MANIFEST = DATA_DIR / "dataset_manifest.csv"
CLEAN_DATA = DATA_DIR / "clean_data.csv"
MODEL_CONFIG = MODELS_DIR / "model_config.json"
BEST_MODEL = MODELS_DIR / "best_model.pth"

SEED = 42
LABEL_NAMES = {0: "负向评价", 1: "正向评价"}
BERT_NAME = "google-bert/bert-base-chinese"
MAX_LENGTH = 128
BATCH_SIZE = 32
NUM_WORKERS = 0

E1 = {
    "name": "E1_textcnn_lr1e-3",
    "model": "TextCNN",
    "epochs": 6,
    "lr": 1e-3,
    "batch_size": 32,
    "max_length": 128,
    "embed_dim": 128,
    "num_filters": 64,
    "kernel_sizes": (2, 3, 4),
    "dropout": 0.3,
    "weight_decay": 1e-4,
    "augmentation": False,
}
E2 = {
    "name": "E2_bert_frozen_lr1e-4",
    "model": "BertFrozenHead",
    "epochs": 3,
    "lr": 1e-4,
    "batch_size": 64,
    "max_length": 128,
    "dropout": 0.3,
    "weight_decay": 1e-4,
    "augmentation": False,
}
E3 = {
    "name": "E3_bert_unfreeze2_lr2e-5_aug",
    "model": "BertSelectiveFinetune",
    "epochs": 3,
    "lr": 2e-5,
    "batch_size": 32,
    "max_length": 128,
    "unfreeze_layers": 2,
    "dropout": 0.3,
    "weight_decay": 1e-2,
    "warmup_ratio": 0.1,
    "mask_prob": 0.08,
    "augmentation": True,
}
