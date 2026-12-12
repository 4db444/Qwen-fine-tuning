from pathlib import Path
from os import environ

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw"
RAW_DATA_FILE = "bitext_customer_support.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
ADAPTERS_PATH = MODELS_DIR / "lora_adapters"
FINAL_MODEL_PATH = MODELS_DIR / "fine_tuned_model"

REPORTS_DIR = PROJECT_ROOT / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"
PRECLEANING_TABLES_PATH = TABLES_DIR / "pre-cleaning"
POSTCLEANING_TABLES_PATH = TABLES_DIR / "post-cleaning"
MODELS_TABLES_PATH = TABLES_DIR / "models"
PRECLEANING_FIGURES_PATH = FIGURES_DIR / "pre-cleaning"
POSTCLEANING_FIGURES_PATH = FIGURES_DIR / "post-cleaning"
MODELS_FIGURES_PATH = FIGURES_DIR / "models"

RANDOM_SEED = int(environ.get("RANDOM_SEED", "42"))

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
DATASET_SPLIT = "train"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

TEXT_COLUMNS = ["instruction", "response"]
CATEGORY_COLUMN = "category"
INTENT_COLUMN = "intent"

TRAIN_RATIO = 0.8
VALIDATION_RATIO = 0.1
TEST_RATIO = 0.1

MAX_LENGTH = 512

LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_BIAS = "none"
LORA_TASK_TYPE = "CAUSAL_LM"

TRAINING_EPOCHS = 10
TRAINING_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.03
LOGGING_STEPS = 10
SAVE_STRATEGY = "epoch"
EVALUATION_STRATEGY = "epoch"
EARLY_STOPPING_PATIENCE = 2
OUTPUT_DIR = MODELS_DIR / "checkpoints"
