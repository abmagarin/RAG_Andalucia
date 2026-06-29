import os
import json
import cohere
from groq import Groq
from databricks.ai_search.client import AISearchClient
from dotenv import load_dotenv

load_dotenv()

def analizar_partidos_groq(prompt: str) -> dict:
    """
    Analiza el prompt del usuario usando Groq para determinar a qué partidos 
    políticos va dirigida la consulta. Devuelve un diccionario/JSON.
    """
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    system_prompt = """
    Eres un clasificador estructural estricto para un sistema RAG de las elecciones de Andalucía.
    Tu única función es detectar si el usuario ha nombrado explícitamente las siglas de un partido en su pregunta.
    
    Debes devolver un json estructurado válido.
    
    REGLAS DE CLASIFICACIÓN ABSOLUTAS:
    1. SOLO añadirás un partido a la lista si sus siglas o nombre propio aparecen explícitamente escritos en la pregunta del usuario.
       - "¿Qué dice el PP de sanidad?" -> ["PP"]
       - "Postura de VOX y PSOE" -> ["VOX", "PSOE"]
    
    2. Si la pregunta es de descubrimiento, temática o general (ej. "¿Qué partido propone X?", "¿Quién habla de Y?", "¿Qué se dice sobre Z?") SIN mencionar nombres de partidos políticos en el texto, debes clasificarlo OBLIGATORIAMENTE como "None".
    
    3. Está ESTRICTAMENTE PROHIBIDO adivinar, deducir o asociar temas (como inmigración, aborto, toros, vivienda, impuestos, etc.) a ningún partido basándote en tu conocimiento externo. Tú no sabes qué propone cada partido. Si no se nombra el partido en la pregunta, la respuesta SIEMPRE es "None".
    
    Las opciones válidas para la lista "partidos" son exclusivamente:
    - AdelanteAndalucia
    - PorAndalucia
    - VOX
    - PSOE
    - PP
    - None (para consultas temáticas abiertas, preguntas de descubrimiento, saludos o ambiguas)
    - All (solo si el usuario pide explícitamente comparar todos los partidos, ej: "Compara a todos los partidos en educación")
    
    Ejemplo de salida json para "¿Qué partido propone cortar la inmigración?":
    {
        "partidos": ["None"]
    }
    """
    
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        model="llama-3.1-8b-instant",
        response_format={"type": "json_object"},
        temperature=0.0
    )
    
    try:
        resultado_json = json.loads(chat_completion.choices[0].message.content)
        return resultado_json
    except json.JSONDecodeError:
        return {"partidos": ["None"]}

def buscar_propuestas(prompt: str, filter: str, num_chunks: int = 5) -> dict:
    """
    Busca fragmentos (chunks) relevantes en el índice de vectores de Databricks.
    """

    os.environ["DATABRICKS_HOST"] = os.getenv("DATABRICKS_HOST", "")
    os.environ["DATABRICKS_TOKEN"] = os.getenv("DATABRICKS_TOKEN", "")

    vsc = AISearchClient()
    
    index = vsc.get_index(
        endpoint_name="andalucia_endpoint", 
        index_name="rag_elecciones.default.vector_index_elecciones"
    )
    if(filter != "None"):
        results = index.similarity_search(
            query_text=prompt,
            columns=["texto", "archivo", "pagina"],
            num_results=num_chunks,
            filters={"archivo": filter}
        )
    else:
        results = index.similarity_search(
            query_text=prompt,
            columns=["texto", "archivo", "pagina"],
            num_results=num_chunks,
        )
    return results

def reordenar_con_cohere(query: str, chunks: list, top_n: int = 2) -> list:
    if not chunks:
        return []
        
    co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))
    
    lista_textos = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            lista_textos.append(chunk.get("texto", ""))
        else:
            lista_textos.append(chunk[0])
            
    response = co.rerank(
        model="rerank-v3.5", query=query, documents=lista_textos, top_n=top_n
    )
    
    chunks_reordenados = []
    for hit in response.results:
        chunk_original = chunks[hit.index]
        
        if isinstance(chunk_original, dict):
            texto = chunk_original.get("texto", "")
            archivo = chunk_original.get("archivo", "Desconocido")
            pagina = chunk_original.get("pagina", 0)
        else:
            texto = chunk_original[0]
            archivo = chunk_original[1]
            pagina = chunk_original[2] if len(chunk_original) > 2 else 0
            
        chunks_reordenados.append({
            "texto": texto,
            "archivo": archivo,
            "pagina": int(pagina),
            "score": float(hit.relevance_score)
        })
        
    return chunks_reordenados

def generar_respuesta_final(prompt: str, chunks: list) -> str:
    """
    Envía la consulta del usuario junto con todo el contexto recuperado de los 
    chunks al modelo de Groq para que redacte la respuesta final.
    """
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    contexto_formateado = ""
    for chunk in chunks:
        contexto_formateado += f"\n[Documento fuente: {chunk['archivo']}]\n{chunk['texto']}\n---"

    system_prompt = f"""
    Eres un sistema automatizado de extracción de datos textuales. No eres un chatbot conversacional.
    
    REGLA DE ORO CRÍTICA:
    Analiza la petición del usuario. Si el usuario te pide evaluar qué partido es "mejor", "peor", "más beneficioso", "más eficaz", o si la pregunta contiene CUALQUIER tipo de opinión, juicio de valor o subjetividad, tu ÚNICA respuesta obligatoria debe ser exactamente la siguiente frase, sin añadir nada más:
    "No estoy programado para responder a consultas basadas en opiniones o juicios de valor."

    Si la pregunta es puramente informativa y objetiva (ej. "¿Qué propone el partido X sobre Y?"):
    1. Extrae exclusivamente los datos brutos del contexto.
    2. Está TERMINANTEMENTE PROHIBIDO incluir introducciones, disculpas, saludos o conclusiones sobre tu neutralidad. Ve directo a los datos.

    CONTEXTO RELEVANTE:
    {contexto_formateado}
    """

    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        model="llama-3.1-8b-instant",
        temperature=0.3
    )
    
    return chat_completion.choices[0].message.content

if __name__ == "__main__":
    query = "¿Que propone cada partido sobre la vivienda?"
    
    print(f"1. Analizando la consulta con Groq...")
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
            
    print(f"\n3. Solicitando respuesta redactada a Groq...")
    respuesta_final = generar_respuesta_final(prompt=query, chunks=all_chunks_perfectos)    
    
    print("\n" + "="*40 + " RESPUESTA FINAL CON RE-RANKING " + "="*40)
    print(respuesta_final)
    print("="*112)