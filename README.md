# utn-diplomatura-ia-proyecto

Asistente de laboratorio con RAG. Pre-entrega y base del proyecto final de la Diplomatura en IA y Agentes (UTN BA).

> Los documentos de `datos/` son **ficticios**. No usar como guía de seguridad.

## Estructura

| Carpeta | Contenido |
|---|---|
| `rag/` | Lógica del RAG |
| `notebooks/` | Demostración de las fases |
| `datos/` | Documentos de entrada |
| `evaluacion/` | Preguntas de prueba y RAGAS |
| `agente/` | Entrega final |
| `docs/` | Informe |

## Cómo correrlo (Mac)

Requiere Python 3.10 o superior.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # completar la clave de OpenAI
```

Abrir `notebooks/01_pre_entrega.ipynb` en VS Code, elegir `.venv` como kernel y ejecutar todo.

## Estado

- [x] Fase 1: código listo (falta probar con clave real)
- [ ] Fase 2
- [ ] Fase 3
- [ ] Fase 4
- [ ] SQLite (falta confirmar su uso)
- [ ] Agente (entrega final)
