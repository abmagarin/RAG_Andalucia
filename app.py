import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from motores import (
    analizar_partidos_groq,
    buscar_propuestas,
    reordenar_con_cohere,
    generar_respuesta_final
)

app = FastAPI(
    title="API RAG - Elecciones Andalucía",
    description="API modular con análisis de partidos, búsqueda vectorial y Re-ranking."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/documents", StaticFiles(directory="documents"), name="documents")

class QueryRequest(BaseModel):
    prompt: str

class SourceDoc(BaseModel):
    archivo: str
    texto: str
    score: float
    pagina: int

class QueryResponse(BaseModel):
    respuesta: str
    partidos_detectados: list[str]
    fuentes: list[SourceDoc]

@app.post("/api/consultar", response_model=QueryResponse)
async def consultar_rag(prompt: str):
    
    analisis = analizar_partidos_groq(prompt)
    partidos_detectados = analisis.get("partidos", ["None"])
    
    all_chunks_perfectos = []
    
    try:
        if "None" in partidos_detectados or not partidos_detectados:
            resultado_vectores = buscar_propuestas(prompt=prompt, filter="None", num_chunks=15)
            chunks_iniciales = resultado_vectores.get('result', {}).get('data_array', [])
            chunks_perfectos = reordenar_con_cohere(query=prompt, chunks=chunks_iniciales, top_n=4)
            all_chunks_perfectos.extend(chunks_perfectos)
            
        else:
            partidos_a_buscar = partidos_detectados
            if "All" in partidos_detectados:
                partidos_a_buscar = ["AdelanteAndalucia", "PorAndalucia", "VOX", "PSOE", "PP"]
            
            for partido in partidos_a_buscar:
                nombre_archivo = f"{partido}.pdf"
                resultado_vectores = buscar_propuestas(prompt=prompt, filter=nombre_archivo, num_chunks=10)
                chunks_partido = resultado_vectores.get('result', {}).get('data_array', [])
                
                chunks_perfectos_partido = reordenar_con_cohere(query=prompt, chunks=chunks_partido, top_n=4)
                all_chunks_perfectos.extend(chunks_perfectos_partido)
        
        respuesta = generar_respuesta_final(prompt=prompt, chunks=all_chunks_perfectos)
        
        fuentes_response = [
            SourceDoc(archivo=c["archivo"], texto=c["texto"], pagina=c["pagina"], score=c["score"]) 
            for c in all_chunks_perfectos
        ]
        
        return QueryResponse(
            respuesta=respuesta,
            partidos_detectados=partidos_detectados,
            fuentes=fuentes_response
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)