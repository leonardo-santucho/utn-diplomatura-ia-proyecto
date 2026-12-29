"""Recuperación: denso + BM25, fusión RRF y re-ranking de los padres."""
import re

from fastembed.rerank.cross_encoder import TextCrossEncoder
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

MODELO_RERANKER = "BAAI/bge-reranker-v2-m3-int8"
_reranker = None  # se carga una sola vez, al primer uso


def buscar_densa(vectorstore, pregunta, k=4):
    return vectorstore.similarity_search(pregunta, k=k)


def rrf(rankings, k=60):
    """Combina varios rankings de ids mirando solo el puesto."""
    puntos = {}
    for lista in rankings:
        for puesto, doc in enumerate(lista, start=1):
            puntos[doc] = puntos.get(doc, 0) + 1 / (k + puesto)
    return sorted(puntos, key=puntos.get, reverse=True)


def tokens(texto):
    # mantiene códigos como "slv-2150" en una sola palabra
    return re.findall(r"\w+(?:-\w+)*", texto.lower())


def buscar_hibrida(vectorstore, pregunta, k=10):
    """Devuelve los k mejores hijos combinando búsqueda densa y BM25."""
    datos = vectorstore.get()
    hijos = {i: Document(page_content=t, metadata=m)
             for i, t, m in zip(datos["ids"], datos["documents"], datos["metadatas"])}

    denso = [d.id for d in buscar_densa(vectorstore, pregunta, k=len(hijos))]

    bm25 = BM25Okapi([tokens(d.page_content) for d in hijos.values()])
    puntos = dict(zip(hijos, bm25.get_scores(tokens(pregunta))))
    lexico = sorted((i for i in puntos if puntos[i] > 0), key=puntos.get, reverse=True)

    return [hijos[i] for i in rrf([denso, lexico])[:k]]


def reordenar(pregunta, ids_padres, padres, k=3):
    """Re-ranking: un cross-encoder lee la pregunta junto a cada padre."""
    global _reranker
    if _reranker is None:
        _reranker = TextCrossEncoder(MODELO_RERANKER)
    puntajes = _reranker.rerank(pregunta, [padres[i]["texto"] for i in ids_padres])
    ordenados = sorted(zip(puntajes, ids_padres), reverse=True)
    return [i for _, i in ordenados][:k]
