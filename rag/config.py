"""Rutas y modelos en un solo lugar."""
import os
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parents[1]
load_dotenv(RAIZ / ".env")

DATOS = RAIZ / "datos"
ALMACEN = RAIZ / "almacen"          # se genera solo y no se sube al repo
ARCHIVO_PADRES = ALMACEN / "padres.json"
MODELO_EMBEDDINGS = "text-embedding-3-small"
MODELO_LLM = os.getenv("MODELO_LLM", "gpt-6-luna")
