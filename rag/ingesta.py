"""Fase 1: cortar (padre-hijo) y guardar. Hijos en Chroma, padres en SQLite."""
import re
import sqlite3
from contextlib import closing

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)


def cortar(ruta):
    """Devuelve los padres (secciones) y los hijos (fragmentos) de un documento."""
    texto = ruta.read_text(encoding="utf-8")
    nombre = re.search(r"(?m)^# (.+)$", texto).group(1)
    ident = re.search(r"(?m)^Identificador: (.+)$", texto).group(1)
    padres, hijos = {}, []
    # [1:] descarta el encabezado anterior a la primera sección
    for n, seccion in enumerate(re.split(r"(?m)^## ", texto)[1:]):
        titulo, cuerpo = seccion.strip().split("\n", 1)
        id_padre = f"{ruta.stem}-{n}"
        encabezado = f"[{nombre} | {ident} | {titulo}]"
        padres[id_padre] = {"documento": ruta.name, "texto": f"{encabezado}\n{cuerpo.strip()}"}
        for i, trozo in enumerate(splitter.split_text(cuerpo)):
            # cada hijo lleva el nombre y el código de su documento
            hijos.append({"id": f"{id_padre}-{i}", "id_padre": id_padre,
                          "texto": f"{encabezado}\n{trozo}"})
    return padres, hijos


BASE = config.DATOS / "laboratorio.db"   # misma base que la tabla stock


def guardar_padres(padres):
    """Reemplaza la tabla padres. No toca las demás tablas."""
    with closing(sqlite3.connect(BASE)) as con, con:   # "con" confirma los cambios
        con.execute("CREATE TABLE IF NOT EXISTS padres "
                    "(id TEXT PRIMARY KEY, documento TEXT, texto TEXT)")
        con.execute("DELETE FROM padres")
        con.executemany("INSERT INTO padres VALUES (?, ?, ?)",
                        [(i, p["documento"], p["texto"]) for i, p in padres.items()])


def leer_padres():
    """Devuelve {id: {documento, texto}}; vacío si todavía no hay tabla."""
    with closing(sqlite3.connect(BASE)) as con:
        try:
            filas = con.execute("SELECT id, documento, texto FROM padres").fetchall()
        except sqlite3.OperationalError:
            return {}
    return {i: {"documento": d, "texto": t} for i, d, t in filas}


def cargar(recargar=False):
    """Devuelve (vectorstore, padres). Solo calcula embeddings si hace falta."""
    config.ALMACEN.mkdir(exist_ok=True)
    vectorstore = Chroma(
        collection_name="hijos",
        embedding_function=OpenAIEmbeddings(model=config.MODELO_EMBEDDINGS),
        persist_directory=str(config.ALMACEN / "chroma"),
    )
    if recargar or not leer_padres() or not vectorstore.get()["ids"]:
        padres, hijos = {}, []
        for ruta in sorted(config.DATOS.glob("*.md")):
            p, h = cortar(ruta)
            padres.update(p)
            hijos.extend(h)
        vectorstore.reset_collection()  # evita que queden hijos viejos
        vectorstore.add_texts(
            texts=[h["texto"] for h in hijos],
            metadatas=[{"id_padre": h["id_padre"]} for h in hijos],
            ids=[h["id"] for h in hijos],
        )
        guardar_padres(padres)
    return vectorstore, leer_padres()
