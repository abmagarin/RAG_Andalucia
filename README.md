# Consultor RAG - Elecciones Andalucía

Sistema RAG completo para la consulta, extracción y auditoría aséptica de información procedente de los programas electorales de las Elecciones de Andalucía. 

El proyecto cuenta con una arquitectura basada en **Clasificación Sintáctica de Intenciones**, **Búsqueda Vectorial**, **Re-Ranking de Candidatos** y un **Sistema de Evaluación Automatizado mediante LLM-as-a-Judge**.

## Estructura
.  
├── app.py                   # API con FastAPI y endpoints de consulta  
├── motores.py               # Lógica de clasificación, vector search, reranking y generación  
├── evaluation.py            # Suite de tests con LLM-as-a-Judge  
├── index.html               # Interfaz gráfica de usuario  
├── .env                     # Variables de entorno (claves de API)  
└── documents/               # Directorio estático con los programas electorales  

## Requisitos de instalación
### Requisitos previos
+ Python 3.10+
+ Cuentas activas y claves de API para
  - Groq API Key
  - Cohere API Key
  - Databricks Host & Personal Access Token

### Configuración del Entorno
```
git clone [https://github.com/abmagarin/RAG_Andalucia.git](https://github.com/abmagarin/RAG_Andalucia.git)
cd RAG_Andalucia

# Crear y activar entorno virtual
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

# Instalar librerías
pip install fastapi uvicorn pydantic cohere groq databricks-vector-search python-dotenv
```

### Variables de entorno
Crea un archivo .env en la raíz del proyecto con la siguiente configuración:
```
GROQ_API_KEY=tu_groq_api_key
COHERE_API_KEY=tu_cohere_api_key
DATABRICKS_HOST=[https://tu-instancia.cloud.databricks.com](https://tu-instancia.cloud.databricks.com)
DATABRICKS_TOKEN=tu_databricks_token
```

## Uso del Proyecto
### Iniciar la API
Arranca el servidor Uvicorn en el puerto 8000
```
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```
+ API Endpoint: http://localhost:8000/api/consultar
+ Swagger Docs: http://localhost:8000/docs

### Abrir la interfaz web
Simplemente abre el archivo index.html en cualquier navegador web o sírvelo con una extensión tipo Live Server en VS Code.
