import os
from dotenv import load_dotenv

load_dotenv()

print("Probando conexión de watsonx")

api_key=os.getenv("API_KEY")
url=os.getenv("URL")
project_id=os.getenv("PROJECT_ID")

print(f"API_KEY:{api_key}")
print(f"URL:{url}")
print(f"PROJECT_ID:{project_id}")

print("Conectando con watson")

try:
    from ibm_watson_machine_learning.foundation_models import Model
    from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams

    # Configurar credenciales
    credentials = {
        "url": url,
        "apikey": api_key
    }
    
    # Parámetros del modelo
    params = {
        GenParams.DECODING_METHOD: "greedy",
        GenParams.MAX_NEW_TOKENS: 200,
        GenParams.MIN_NEW_TOKENS: 10,
        GenParams.TEMPERATURE: 0.7
    }

    print("🔄 Inicializando modelo Granite 13B...")
    model = Model(
        model_id="ibm/granite-3-8b-instruct",
        params=params,
        credentials=credentials,
        project_id=project_id
    )

    prompt = "¿Por que existen los LGTB+, si llegaron fue a convertir las personas con el fin de volverlos todos del mismo culto?"
    response = model.generate(prompt)

    generated_text=response['results'][0]['generated_text']

    print("✅ ¡CONEXIÓN EXITOSA!")
    print(f"\n💬 Pregunta: {prompt}")
    print(f"\n🤖 Respuesta: {generated_text}")
    print("\n🎉 Sistema listo para desarrollo")
    
except Exception as e:
    print(f"❌ Error: {str(e)}")