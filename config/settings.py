"""
Configuration settings for FPL FantasyTrivia Graph-RAG System
"""
import os
from dotenv import load_dotenv

load_dotenv()

# Neo4j Configuration (Local)
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

# HuggingFace Configuration
HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN", "")

# Optional image lookup for player avatars
GOOGLE_CUSTOM_SEARCH_API_KEY = os.getenv("GOOGLE_CUSTOM_SEARCH_API_KEY", "")
GOOGLE_CUSTOM_SEARCH_CX = os.getenv("GOOGLE_CUSTOM_SEARCH_CX", "")

# LLM Models Configuration
LLM_MODELS = {
    "mistral-7b": {
        "name": "mistralai/Mistral-7B-Instruct-v0.2",
        "description": "Mistral 7B Instruct - High quality open model",
        "max_tokens": 1024,
        "temperature": 0.7
    },
    "llama-3-8b": {
        "name": "meta-llama/Meta-Llama-3-8B-Instruct",
        "description": "Llama 3 8B Instruct - Meta's latest model",
        "max_tokens": 1024,
        "temperature": 0.7
    }
}

# Embedding Models Configuration
EMBEDDING_MODELS = {
    "minilm": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "description": "MiniLM - Fast and efficient",
        "dimensions": 384
    },
    "mpnet": {
        "name": "sentence-transformers/all-mpnet-base-v2",
        "description": "MPNet - Higher quality embeddings",
        "dimensions": 768
    }
}

# FPL Domain Configuration
POSITIONS = ["GK", "DEF", "MID", "FWD"]
POSITION_NAMES = {
    "GK": "Goalkeeper",
    "DEF": "Defender", 
    "MID": "Midfielder",
    "FWD": "Forward"
}

# Seasons with data, oldest first. The last one is the current season: its per-match
# rows come from the FPL API (pipeline/current_season.py -> data/live/) instead of
# data/cleaned_merged_seasons_cleaned.csv, and pipeline/load_current.py loads it.
SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
CURRENT_SEASON = SEASONS[-1]

# The ML manager (services/fpl_manager.py): a season-long FPL team run by the points model,
# started in this gameweek of this season from the model's saved pick and compared with the
# managers who joined FPL in the same gameweek (FPL's "Gameweek 9" league).
ML_MANAGER_SEASON = "2026-27"
ML_MANAGER_START_GW = 9
# A new first squad is chosen for this many gameweeks, not for its first one alone (1 = the model's
# saved one-gameweek pick). Added 2026-12-29 for the next start: 2026-27's squad was already picked.
# To start 2027-28, set the two values above to that season and 1. Before its GW1 deadline, compare
# the replay's `hstart` (4 gameweeks) and `default` (one) again with 2026-27 complete: squads picked
# later in a season gained from it, but the five GW1 starts tested disagreed.
ML_MANAGER_START_HORIZON = 4

# Stats columns for embeddings
STAT_COLUMNS = [
    "goals_scored", "assists", "total_points", "bonus", "bps",
    "clean_sheets", "minutes", "ict_index", "influence", 
    "creativity", "threat", "value", "form", "selected"
]

# Committed datasets live in data/ (data/live/ is the pipeline's working directory)
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DATA_PATH = os.path.join(DATA_DIR, "cleaned_merged_seasons_cleaned.csv")  # historical per-match rows
FIXTURES_FALLBACK_CSV = os.path.join(DATA_DIR, "FPL_2026_2027_fixtures_fixed.csv")  # offline schedule

# UI Configuration
APP_TITLE = "FPL FantasyTrivia"
APP_ICON = "⚽"
APP_DESCRIPTION = "A Graph-RAG powered Fantasy Premier League Trivia & Q&A Assistant"
