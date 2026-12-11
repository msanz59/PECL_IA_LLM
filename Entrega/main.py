"""Chat interactivo en terminal para conversar con el Agente con RAG de la UAH."""

from __future__ import annotations

import argparse
import sys

from fase2.rag import MODELO_LLM_GROQ_DEFAULT
from fase3.agente import (
    CONFIG_CHUNKING_DEFAULT,
    AgenteRAG,
    construir_busqueda_hibrida_por_defecto,
)

# Reconfigura salida y entrada estándar en UTF-8 para evitar fallos con tildes en consola Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")


def main() -> None:
    """Inicia el bucle interactivo en terminal conectando el agente al buscador híbrido."""
    parser = argparse.ArgumentParser(
        description="Asistente interactivo en terminal sobre Normativa de Máster de la UAH."
    )
    parser.add_argument("--top-k", type=int, default=5, help="Número de chunks por búsqueda.")
    parser.add_argument(
        "--modelo-llm",
        type=str,
        default=MODELO_LLM_GROQ_DEFAULT,
        help="Modelo LLM en Groq.",
    )
    args = parser.parse_args()

    print("Inicializando búsqueda híbrida BM25 + embeddings...")
    # Conecta el agente con la búsqueda híbrida BM25 + embeddings de la Fase 4
    busqueda = construir_busqueda_hibrida_por_defecto(nombre_config=CONFIG_CHUNKING_DEFAULT)
    agente = AgenteRAG(
        funcion_busqueda=busqueda.buscar,
        modelo_llm=args.modelo_llm,
        top_k=args.top_k,
    )

    print("\nAsistente de Normativa de Máster Universitario (UAH)")
    print("Comandos: escribe '/nuevo' para reiniciar el historial o '/salir' para terminar.\n")

    while True:
        try:
            entrada = input("Tú > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta pronto.")
            break

        if not entrada:
            continue
        # Comandos locales para reiniciar el historial o cerrar la sesión interactiva
        if entrada.lower() in {"/salir", "salir", "exit", "quit"}:
            print("Hasta pronto.")
            break
        if entrada.lower() in {"/nuevo", "nuevo", "/reset"}:
            agente.reiniciar_conversacion()
            print("[Historial de conversación reiniciado]\n")
            continue

        turno = agente.conversar(entrada)
        # Muestra en consola si el agente decidió buscar y qué consultas formuló en ese turno
        if turno.uso_herramienta:
            for idx, q in enumerate(turno.consultas_formuladas, start=1):
                print(f"  [Tool búsqueda {idx}] -> {q!r}")
        else:
            print("  [Respuesta directa sin llamar a la herramienta]")

        print(f"\nAsistente > {turno.respuesta}\n")


if __name__ == "__main__":
    main()
