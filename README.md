# utn-diplomatura-ia-proyecto

Asistente de laboratorio con RAG. Pre-entrega de la Evaluación Final Integradora (Diplomatura en IA y Agentes, UTN BA) y base del proyecto final.

> Los documentos de `datos/` son **ficticios**. No usar como guía de seguridad.

## Qué hace

Responde preguntas sobre fichas de seguridad y procedimientos de un laboratorio, citando el documento y la sección. Si el dato no está en los documentos, lo dice.

```mermaid
flowchart LR
    D["Documentos .md"] --> C["Corte padre-hijo"]
    C -->|hijos| V[("Chroma")]
    C -->|padres| S[("SQLite")]
    Q["Pregunta"] --> H["Densa + BM25 (RRF)"]
    V --> H
    H --> R["Re-ranking de padres"]
    S --> R
    R --> L["LLM"]
    L --> A["Respuesta con cita"]
```

| Pieza | Herramienta |
|---|---|
| Corte | `RecursiveCharacterTextSplitter` (hijos de 100 caracteres, solape 20) |
| Embeddings | OpenAI `text-embedding-3-small` |
| Base vectorial | Chroma (hijos) |
| Padres y stock | SQLite (`datos/laboratorio.db`) |
| Búsqueda léxica | BM25 (`rank_bm25`), fusión RRF |
| Re-ranking | `bge-reranker-v2-m3` (FastEmbed, local) |
| Generación | OpenAI `gpt-6-luna` |
| Evaluación | RAGAS (faithfulness, answer relevancy) |

## Estructura

| Carpeta | Contenido |
|---|---|
| `rag/` | `ingesta.py` (fase 1), `busqueda.py` (fase 2), `respuesta.py` (fase 3), `config.py` |
| `notebooks/` | `01_pre_entrega.ipynb`: las cuatro fases con su evidencia, incluida la evaluación con RAGAS |
| `datos/` | Documentos de entrada y `laboratorio.db` |
| `evaluacion/` | Preguntas de prueba (`preguntas.json`) |
| `agente/` | Reservado para la entrega final |
| `docs/` | Informe |

## Instalación (Mac)

Probado con Python 3.13 en una Mac Intel. Requiere una clave de API de OpenAI.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # completar OPENAI_API_KEY
```

## Uso

1. Abrir `notebooks/01_pre_entrega.ipynb` en VS Code y elegir `.venv` como kernel.
2. Ejecutar todo (**Run All**).

La primera ejecución calcula los *embeddings* y descarga el modelo de re-ranking (unos 570 MB).

Para usar otros documentos, copiarlos a `datos/` en Markdown con este formato y ejecutar `cargar(recargar=True)`:

```markdown
# Nombre del producto
Identificador: CÓDIGO

## Sección 1: Título
Texto de la sección.
```

## Limitaciones conocidas

- Solo lee documentos `.md`; todavía no procesa PDF.
- El re-ranker distingue poco los códigos parecidos: la mejora la aporta BM25.
- El pipeline no consulta la tabla `stock`; las preguntas de estado quedan para el agente.
