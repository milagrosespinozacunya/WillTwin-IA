# WellTwin AI — Gemelo Digital On-Device para el Bienestar Preventivo y la Resiliencia Mental

![Privacy First](https://img.shields.io/badge/Privacy-100%25%20On--Device-10B981?style=for-the-badge&logo=shield)
![Gemma 4](https://img.shields.io/badge/AI%20Engine-Gemma%204%20(LM%20Studio)-4F46E5?style=for-the-badge&logo=google)
![Linux Mint](https://img.shields.io/badge/OS-Linux%20Mint-87CF3E?style=for-the-badge&logo=linuxmint)
![UN SDG 3](https://img.shields.io/badge/UN%20SDG-3%20Health%20%26%20Wellbeing-4C9F38?style=for-the-badge)
![UN SDG 10](https://img.shields.io/badge/UN%20SDG-10%20Reduced%20Inequalities-DD1367?style=for-the-badge)

**Proyecto desarrollado para:** *Build with Gemma: GDG Callao Hackathon*  
**Licencia:** *MIT Open Source*

---

## 📌 1. Resumen Ejecutivo y Alineación con los ODS de la ONU

### El Desafío
El estilo de vida moderno genera niveles inéditos de estrés laboral acumulado, ansiedad y sedentarismo. Aunque existen aplicaciones comerciales de salud, la gran mayoría exige enviar datos biométricos y de estado de ánimo altamente sensibles a servidores en la nube. Esto genera dos grandes barreras:
1. **Riesgo de Privacidad:** Desconfianza de los usuarios al subir registros emocionales y de salud a la nube.
2. **Brecha Económica:** El acceso a modelos de IA avanzados suele requerir suscripciones costosas, excluyendo a comunidades de escasos recursos.

### La Solución: WellTwin AI
**WellTwin AI** es un agente autónomo y local que gestiona el "Gemelo Digital de Bienestar" del usuario en su propio dispositivo. Analiza patrones de descanso, nivel de estrés, ánimo, actividad física y notas cualitativas para calcular continuamente el **Índice de Resiliencia y Bienestar (0-100)** y generar **microintervenciones rotativas de menos de 5 minutos** que previenen el burnout antes de requerir atención clínica.

```
       +-------------------------------------------------------------+
       |                     WELLTWIN AI ARCHITECTURE                |
       |                   (100% On-Device & Offline)                |
       +-------------------------------------------------------------+
       |                                                             |
       |  +------------------+         +--------------------------+  |
       |  | Chequeo Diario y |         |   Gemma 4 On-Device      |  |
       |  | Notas de Texto   | ------->|   (via LM Studio API)    |  |
       |  +------------------+         +--------------------------+  |
       |            |                               |                |
       |            v                               v                |
       |  +------------------+         +--------------------------+  |
       |  | Local SQLite DB  |         | Function Calling Engine  |  |
       |  | (data/welltwin)  |<--------| - update_resilience_index|  |
       |  | - users          |         | - trigger_intervention   |  |
       |  | - daily_metrics  |         | - escalate_support       |  |
       |  | - resilience_logs|         +--------------------------+  |
       |  | - interventions  |                      |                |
       |  +------------------+                      v                |
       |            |                  +--------------------------+  |
       |            +----------------->| Dashboard Web / CLI UI   |  |
       |                               | (Streamlit/Plotly/Rich)  |  |
       |                               +--------------------------+  |
       +-------------------------------------------------------------+
```

### Contribución a los Objetivos de Desarrollo Sostenible (ODS):
- 💚 **ODS 3: Salud y Bienestar:** Previene activamente episodios de estrés crónico, burnout y ansiedad mediante microintervenciones breves (respiración somática, pausas activas, estiramientos, desaceleración pre-sueño) guiadas por el modelo Gemma 4 y respaldadas por explicaciones científicas.
- 🤝 **ODS 10: Reducción de las Desigualdades:** Democratiza el acceso a tecnología preventiva de salud mental sin costo. Al funcionar 100% *on-device* en hardware convencional (laptops con Linux Mint, Ubuntu, Windows o macOS), elimina la necesidad de suscripciones o conexión constante a internet.

---

## 🏗️ 2. Arquitectura Técnica y Pila Tecnológica

WellTwin AI está diseñado bajo una arquitectura agéntica desacoplada, ligera y tolerante a fallos:

| Componente | Tecnología | Descripción |
| :--- | :--- | :--- |
| **Motor de IA Local** | **Gemma 4 (vía LM Studio)** | Modelo abierto de Google ejecutado en servidor API OpenAI-compatible (`http://localhost:1234/v1`). |
| **Agente y Validación** | **Python 3.11+ / Urllib** | Inferencia estructurada forzando salida JSON, control de desbordamiento de contexto y ejecución de *Function Calling* local. |
| **Base de Datos Local** | **SQLite3 (`data/welltwin.db`)** | Almacenamiento empaquetado con *prepared statements* para garantizar cero fugas de datos y soporte multi-usuario. |
| **Interfaz Gráfica** | **Streamlit + Plotly** | Dashboard interactivo en tiempo real con doble eje evolutivo, métricas de 7 días, visualización de notas y gestión de usuarios. |
| **Interfaz CLI** | **Rich / ANSI Terminal** | Dashboard de consola accesible sin servidor web con modo de demostración automática (`--demo`). |
| **Motor de Contingencia** | **Python Native Engine** | Respaldo local automático si LM Studio está cerrado o inalcanzable. |

---

## 🗄️ 3. Estructura de la Base de Datos Local (`data/welltwin.db`)

Toda la información se almacena localmente en cuatro tablas SQLite optimizadas con Prepared Statements:

1. **`users`**: Almacena los perfiles de usuario (`id`, `username`, `created_at`) para aislamiento completo multi-usuario.
2. **`daily_metrics`**: Guarda el historial de sueño, estrés, estado de ánimo, minutos de ejercicio y notas cualitativas (`notes`).
3. **`resilience_logs`**: Almacena los índices calculados (0-100), el riesgo detectado, el proceso de pensamiento (`thought_process`) y el diagnóstico preventivo (`diagnosis`).
4. **`interventions`**: Registra las microintervenciones sugeridas, categoría, duración, pasos formateados, explicación científica y estado de completado (`completed: 0/1`).

---

## ⚡ 4. Guía de Instalación y Ejecución Rápida

### Requisitos Previos
- Linux Mint, Ubuntu o cualquier distribución Linux / macOS / Windows.
- Python 3.10 o superior.
- [LM Studio](https://lmstudio.ai/) (opcional para inferencia en tiempo real; el sistema incluye modo de contingencia local si LM Studio está cerrado).

### Paso 1: Instalar Dependencias

```bash
cd welltwin-ai
pip install -r requirements.txt
```

*(Si usas Linux Mint/Ubuntu y prefieres instalar paquetes de usuario:)*
```bash
pip install --user --break-system-packages -r requirements.txt
```

### Paso 2: Configurar Variables de Entorno

Copia la plantilla y ajusta los valores para tu máquina (este archivo `.env` nunca se sube al repositorio):

```bash
cp .env.example .env
```

Variables disponibles:
| Variable | Descripción | Valor por defecto |
| :--- | :--- | :--- |
| `LM_STUDIO_BASE_URL` | URL base de tu servidor LM Studio (o cualquier API compatible con OpenAI) | `http://localhost:1234/v1` |
| `WELLTWIN_MODEL_NAME` | Identificador del modelo cargado en LM Studio | `google/gemma-4-e4b` |
| `WELLTWIN_DB_DIR` | Carpeta donde se guarda la base de datos SQLite local | `./data` |

### Paso 3: Configurar LM Studio (Opcional)
1. Abre **LM Studio** y carga el modelo **Gemma 4**.
2. Inicia el servidor local en el puerto `1234` (`http://localhost:1234/v1`).

### Paso 4: Ejecutar la Aplicación

#### Opción A: Dashboard Gráfico Interactivo (Recomendado)
```bash
streamlit run app.py
```
Abre tu navegador e ingresa a `http://localhost:8501`.

Para habilitar acceso en la red local WiFi:
```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

#### Opción B: Modo Consola CLI (Demostración Rápida)
```bash
python3 main.py --demo
```

---

## 🧪 5. Registro de Pruebas de Estrés y Validación

WellTwin AI ha sido probado ante escenarios críticos de fatiga y estrés laboral extremo:

### Escenario de Prueba Crítica:
- **Horas de Sueño:** `2.0 hrs`
- **Nivel de Estrés:** `10 / 10`
- **Estado de Ánimo:** `2 / 10`
- **Actividad Física:** `0 min`
- **Notas del Usuario:** *"Examen final y entregas acumuladas, dolor de cabeza."*

### Respuesta Autónoma del Gemelo Digital:
1. **Caída del Índice:** El Índice de Resiliencia cayó de **85/100 a 34/100**.
2. **Clasificación de Riesgo:** Identificado inmediatamente como **`Burnout`**.
3. **Acción Agéntica:** Se activó la función local `trigger_micro_intervention` recomendando una sesión de emergencia de 3 minutos: *"Respiración 4-7-8 y Pausa Somática"*.
4. **Explicación Transparente:** La UI presentó la justificación científica de la elección frente al estado actual y la tendencia de 7 días.
5. **Resistencia a Fallos:** Si LM Studio no está activo, la app Streamlit muestra un aviso amigable sin colapsar y ejecuta el motor de contingencia local.

---

## 📜 Entregables para el Hackathon
- **`KAGGLE_WRITEUP.md`**: Artículo completo en inglés optimizado para la entrega de GDG Callao y Kaggle (< 1,500 palabras).
- **`app.py`**: Interfaz visual interactiva en Streamlit con gráficos Plotly de doble eje.
- **`main.py`**: Agente local autónomo en Python con soporte CLI y motor de rotación de intervenciones.
- **`database.py`**: Capa de persistencia SQLite multi-usuario con *prepared statements*.

---

### 🛡️ Garantía de Privacidad
*WellTwin AI no transmite telemetría ni métricas a la nube. Todos los datos permanecen cifrados y almacenados en su dispositivo local (`data/welltwin.db`).*
