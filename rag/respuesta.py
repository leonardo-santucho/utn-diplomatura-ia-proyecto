"""Pipeline determinístico: recuperar, reordenar y generar con el padre."""
from langchain_openai import ChatOpenAI

from . import config
from .busqueda import buscar_hibrida, reordenar

PROMPT = """Respondé usando SOLO el contexto.
No uses datos de un producto para responder sobre otro.
Si un dato no está, respondé "No figura en los documentos" para ese dato.
Citá el documento y la sección.

Contexto:
{contexto}

Pregunta: {pregunta}"""


def preguntar(pregunta, vectorstore, padres, k_hijos=10, k_padres=3):
    # 1. recuperar hijos
    hijos = buscar_hibrida(vectorstore, pregunta, k_hijos)
    candidatos = list(dict.fromkeys(h.metadata["id_padre"] for h in hijos))  # sin repetir
    # 2. reordenar sus padres
    ids_padres = reordenar(pregunta, candidatos, padres, k_padres)
    # 3. generar con los padres
    contexto = "\n\n".join(padres[i]["texto"] for i in ids_padres)
    prompt = PROMPT.format(contexto=contexto, pregunta=pregunta)
    llm = ChatOpenAI(model=config.MODELO_LLM)
    return {"pregunta": pregunta, "hijos": hijos, "ids_padres": ids_padres,
            "prompt": prompt, "respuesta": llm.invoke(prompt).text}
