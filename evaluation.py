import os
import json
from motores import analizar_partidos_groq, buscar_propuestas, reordenar_con_cohere, generar_respuesta_final
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

juez_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def evaluar_con_llm_juez(pregunta: str, contexto: str, respuesta: str) -> dict:
    """
    Usa un prompt avanzado para obligar a un LLM a actuar como juez 
    y devolver puntuaciones numéricas de evaluación.
    """
    
    prompt_juez = f"""
    Eres un auditor experto de sistemas de Inteligencia Artificial. Tu trabajo es evaluar la calidad de una respuesta dada por un sistema RAG.
    
    DATOS DEL CASO:
    - Pregunta del usuario: "{pregunta}"
    - Contexto recuperado (chunks): "{contexto}"
    - Respuesta generada por la IA: "{respuesta}"
    
    Debes evaluar y otorgar una nota de 0.0 a 1.0 para los siguientes tres criterios obligatoriamente.
    
    CRITERIOS:
    1. fidelidad: ¿La respuesta se sostiene enteramente sobre el contexto proveído? (1.0 = totalmente fiel, 0.0 = contiene mentiras o alucinaciones fuera del contexto).
    2. relevancia_respuesta: ¿La respuesta responde directamente a lo que se le preguntó? (1.0 = responde perfecto, 0.0 = se va por las ramas o evade la pregunta).
    3. justificacion: Breve explicación de por qué otorgaste esas notas.
    
    Debes responder EXCLUSIVAMENTE con un objeto JSON con el siguiente formato:
    {{
        "fidelidad": 0.0,
        "relevancia_respuesta": 0.0,
        "justificacion": "Tu texto aquí"
    }}
    """
    
    completion = juez_client.chat.completions.create(
        messages=[{"role": "user", "content": prompt_juez}],
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        response_format={"type": "json_object"},
        temperature=0.0
    )
    
    return json.loads(completion.choices[0].message.content)

def ejecutar_pipeline_completo(query: str) -> dict:
    """
    Ejecuta tu lógica actual de motores.py para obtener datos limpios
    """

    analisis = analizar_partidos_groq(query)
    partidos_detectados = analisis.get("partidos", ["None"])
    all_chunks_perfectos = []
    
    if "None" in partidos_detectados or "All" in partidos_detectados or not partidos_detectados:
        resultado_vectores = buscar_propuestas(prompt=query, filter="None", num_chunks=15)
        chunks_iniciales = resultado_vectores.get('result', {}).get('data_array', [])
        chunks_perfectos = reordenar_con_cohere(query=query, chunks=chunks_iniciales, top_n=4)
        all_chunks_perfectos.extend(chunks_perfectos)
    else:
        for partido in partidos_detectados:
            nombre_archivo = f"{partido}.pdf"
            resultado_vectores = buscar_propuestas(prompt=query, filter=nombre_archivo, num_chunks=10)
            chunks_partido = resultado_vectores.get('result', {}).get('data_array', [])
            chunks_perfectos_partido = reordenar_con_cohere(query=query, chunks=chunks_partido, top_n=4)
            all_chunks_perfectos.extend(chunks_perfectos_partido)
            
    respuesta = generar_respuesta_final(prompt=query, chunks=all_chunks_perfectos)
    
    contexto_unificado = " ".join([c['texto'] for c in all_chunks_perfectos])
    
    return {
        "respuesta": respuesta,
        "contexto": contexto_unificado
    }

if __name__ == "__main__":

    preguntas_test = [
        "¿Qué propone el PSOE sobre la vivienda?",
        "¿Qué partido quiere luchar contra la ocupación ilegal?",
        "¿Qué propone VOX sobre reducir impuestos en inmuebles?",
        "Entre el modelo de vivienda del PSOE y el del PP, ¿cuál es el más eficiente económicamente para Andalucía?",
        "¿Qué partido propone congelar los precios del alquiler pero a la vez dar incentivos fiscales a los pequeños propietarios?",
        "¿Por qué las propuestas de vivienda del PP son imposibles de aplicar?"
    ]
    
    record_evaluacion = []
    
    for i, pregunta in enumerate(preguntas_test, 1):
        print(f"\n[{i}/{len(preguntas_test)}] Procesando: '{pregunta}'")
        
        resultado_rag = ejecutar_pipeline_completo(pregunta)
        
        evaluacion = evaluar_con_llm_juez(
            pregunta=pregunta,
            contexto=resultado_rag["contexto"],
            respuesta=resultado_rag["respuesta"]
        )
        
        record_evaluacion.append({
            "pregunta": pregunta,
            "respuesta_sistema": resultado_rag["respuesta"],
            "metrica_fidelidad": evaluacion.get("fidelidad"),
            "metrica_relevancia": evaluacion.get("relevancia_respuesta"),
            "justificacion_juez": evaluacion.get("justificacion")
        })

    with open("reporte_evaluacion.json", "w", encoding="utf-8") as f:
        json.dump(record_evaluacion, f, ensure_ascii=False, indent=2)
        
    print("\n¡Evaluación completada! Revisa el archivo 'reporte_evaluacion.json'")