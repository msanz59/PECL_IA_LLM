"""Interfaz interactiva de chat en Streamlit para el Asistente con Agentic RAG (UAH)."""

from __future__ import annotations

import streamlit as st

from fase2.rag import MODELO_EMBEDDINGS_DEFAULT, MODELO_LLM_GROQ_DEFAULT
from fase3.agente import (
    CONFIG_CHUNKING_DEFAULT,
    AgenteRAG,
    ResultadoTurnoAgente,
    construir_busqueda_hibrida_por_defecto,
)

st.set_page_config(
    page_title="Asistente Normativa Máster UAH",
    page_icon="🎓",
    layout="centered",
)


@st.cache_resource(show_spinner="Cargando modelo de embeddings e preparando BM25 + Qdrant...")
def obtener_indice_cacheado(config_chunking: str):
    return construir_busqueda_hibrida_por_defecto(
        nombre_config=config_chunking,
        nombre_modelo_embeddings=MODELO_EMBEDDINGS_DEFAULT,
    )


def inicializar_estado(indice, top_k: int) -> None:
    if "agente" not in st.session_state:
        st.session_state.agente = AgenteRAG(
            funcion_busqueda=indice.buscar,
            modelo_llm=MODELO_LLM_GROQ_DEFAULT,
            top_k=top_k,
        )
    else:
        st.session_state.agente.top_k = top_k

    if "mensajes_ui" not in st.session_state:
        st.session_state.mensajes_ui = []


def mostrar_traza_busqueda(traza: dict) -> None:
    if not traza.get("uso_herramienta"):
        st.caption("Respuesta directa del agente (decidió no consultar la base documental).")
        return

    consultas = traza.get("consultas", [])
    etiqueta = f"Herramienta RAG invocada ({len(consultas)} búsqueda{'s' if len(consultas) != 1 else ''})"
    with st.expander(etiqueta, expanded=False):
        for idx, busq in enumerate(traza.get("busquedas", []), start=1):
            st.markdown(f"**Consulta {idx} formulada por el agente:** `{busq['consulta']}`")
            for ch in busq["chunks"]:
                st.markdown(
                    f"- *{ch['titulo_documento']}* (score `{ch['score']:.3f}`): "
                    f"{ch['texto'][:260]}{'...' if len(ch['texto']) > 260 else ''}"
                )


def procesar_entrada_usuario(texto_usuario: str) -> None:
    st.session_state.mensajes_ui.append({"rol": "user", "contenido": texto_usuario})
    with st.chat_message("user"):
        st.markdown(texto_usuario)

    with st.chat_message("assistant"):
        with st.spinner("Pensando..."):
            turno: ResultadoTurnoAgente = st.session_state.agente.conversar(texto_usuario)
        st.markdown(turno.respuesta)
        traza = {
            "uso_herramienta": turno.uso_herramienta,
            "consultas": turno.consultas_formuladas,
            "busquedas": [
                {"consulta": b.consulta, "chunks": b.chunks} for b in turno.busquedas
            ],
        }
        mostrar_traza_busqueda(traza)

    st.session_state.mensajes_ui.append(
        {
            "rol": "assistant",
            "contenido": turno.respuesta,
            "traza": traza,
        }
    )


def main() -> None:
    st.title("🎓 Asistente de Normativa de Máster — UAH")
    st.caption(
        "Agente conversacional con RAG autónomo sobre la normativa oficial de Estudios de "
        "Máster Universitario de la Universidad de Alcalá."
    )

    with st.sidebar:
        st.header("Configuración")
        top_k = st.slider("Fragmentos por búsqueda (k)", min_value=2, max_value=8, value=5)
        st.markdown(f"- **Modelo LLM:** `{MODELO_LLM_GROQ_DEFAULT}`")
        st.markdown(f"- **Embeddings:** `{MODELO_EMBEDDINGS_DEFAULT}`")
        st.markdown("- **Recuperación:** `BM25 + embeddings (RRF)`")
        st.markdown(f"- **Chunking:** `{CONFIG_CHUNKING_DEFAULT}`")

        if st.button("🗑️ Nueva conversación", use_container_width=True):
            if "agente" in st.session_state:
                st.session_state.agente.reiniciar_conversacion()
            st.session_state.mensajes_ui = []
            st.rerun()

        st.divider()
        st.subheader("Ejemplos rápidos")
        ejemplos = [
            "¿Cuánto cuesta la reserva de plaza al ser admitido en un Máster?",
            "¿Y qué más dice sobre eso si al final no me matriculo?",
            "¿Cuántos miembros forman el tribunal del TFM y cuántas palabras máximo tiene el resumen?",
            "¿Qué diferencia hay en Python entre una lista y una tupla?",
        ]
        pregunta_boton = None
        for ej in ejemplos:
            if st.button(ej, use_container_width=True):
                pregunta_boton = ej

    try:
        indice = obtener_indice_cacheado(CONFIG_CHUNKING_DEFAULT)
        inicializar_estado(indice, top_k=top_k)
    except Exception as exc:
        st.error(f"Error al inicializar el asistente: {exc}")
        st.stop()

    for msg in st.session_state.mensajes_ui:
        with st.chat_message(msg["rol"]):
            st.markdown(msg["contenido"])
            if msg["rol"] == "assistant" and "traza" in msg:
                mostrar_traza_busqueda(msg["traza"])

    entrada_chat = st.chat_input("Escribe tu consulta sobre normativa de Máster de la UAH...")
    consulta_activa = pregunta_boton or entrada_chat
    if consulta_activa:
        procesar_entrada_usuario(consulta_activa)
        if pregunta_boton:
            st.rerun()


if __name__ == "__main__":
    main()
