import os
from dotenv import load_dotenv

load_dotenv()

# Hugging Face OpenAI-compatible Router config
# Priority: env var first, then provided fallback token.
HUGGINGFACE_API_KEY = os.getenv(
    "HUGGINGFACE_API_KEY",
    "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",
)
HUGGINGFACE_BASE_URL = "https://router.huggingface.co/v1"
DEFAULT_MODEL = "google/flan-t5-base"

# OpenAI placeholder (kept intentionally for future switching)
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_API_KEY_HERE")
TEMPERATURE = 0

# Metadata extraction: number of sample rows sent to Thinker prompt
SAMPLE_ROW_COUNT = 50

# Ratio below which an object/text column is treated as categorical
CATEGORICAL_RATIO = 0.05

# Max rows the evaluator will process (caps huge datasets)
MAX_ROWS_FOR_EVAL = 500

# Output report path (relative to project root)
REPORT_OUTPUT_PATH = "audit_report.json"