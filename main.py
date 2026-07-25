"""
main.py - WellTwin AI Main Autonomous Agent Script
Local Digital Twin for Preventive Health and Well-being powered by Gemma 4 via LM Studio.
Supports UN SDGs 3 (Good Health & Well-being) & 10 (Reduced Inequalities) via 100% On-Device Privacy.
Runs on Pure Python 3 Standard Library (or optional Rich/Pydantic if installed).
"""

import os
import sys
import json
import urllib.request
import urllib.error
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

load_dotenv()

from database import (
    init_db,
    save_daily_metric,
    save_resilience_eval,
    save_intervention,
    get_recent_history,
    get_latest_resilience_score,
    get_users,
    create_user
)

# Check if Rich is installed, otherwise fallback to custom ANSI formatting
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.prompt import Prompt, FloatPrompt, IntPrompt
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False

LM_STUDIO_BASE_URL = os.environ.get("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LM_STUDIO_URL = f"{LM_STUDIO_BASE_URL}/chat/completions"
LM_STUDIO_MODELS_URL = f"{LM_STUDIO_BASE_URL}/models"
MODEL_NAME = os.environ.get("WELLTWIN_MODEL_NAME", "google/gemma-4-e4b")

SYSTEM_PROMPT = """Eres WellTwin AI, agente de bienestar preventivo 100% local (no eres medico; "diagnosis" es una lectura preventiva, no una diagnosis clinica).
Responde SOLO con JSON valido, sin texto adicional, en espanol, sin emojis. Usa los datos reales del usuario (no relleno generico):
{
  "thought_process": "1 frase factual sobre el patron observado",
  "diagnosis": "3-5 frases de INTERPRETACION real (no repitas los numeros): que puede estar pasando segun las notas y el patron reciente, no solo listarlos",
  "resilience_score": 0-100,
  "detected_risk": "None" | "Stress" | "Burnout" | "Anxiety" | "Sedentary",
  "tool_calls": [{"name": "update_resilience_index", "parameters": {"score": 0-100, "factor_breakdown": {"sleep": "...", "stress": "...", "mood": "..."}}}],
  "user_message": "mensaje calido y contextual sobre el resultado"
}"""

# ANSI Color codes for clean standard CLI
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def print_box(title: str, content: str, color_name: str = "cyan") -> None:
    """Prints a styled border box."""
    if HAS_RICH:
        console.print(Panel(content, title=title, border_style=color_name))
        return

    color_map = {
        "cyan": CYAN,
        "green": GREEN,
        "yellow": YELLOW,
        "red": RED,
        "dim": DIM
    }
    color = color_map.get(color_name, CYAN)
    width = 70
    line = "─" * (width - 2)
    print(f"{color}┌{line}┐{RESET}")
    print(f"{color}│ {BOLD}{title[:width-4]}{RESET}")
    print(f"{color}├{line}┤{RESET}")
    for l in content.split("\n"):
        print(f"{color}│{RESET} {l[:width-4]}")
    print(f"{color}└{line}┘{RESET}\n")


def execute_local_tool(call: Dict[str, Any], user_id: int = 1, explanation: str = "") -> None:
    """Simulates execution of local function calls requested by Gemma 4."""
    name = call.get("name")
    params = call.get("parameters", {})

    if name == "update_resilience_index":
        score = params.get("score")
        factors = params.get("factor_breakdown", {})
        print(f"[Herramienta Local Ejecutada] Indice Actualizado a {YELLOW}{BOLD}{score}/100{RESET} | Desglose: {factors}")

    elif name == "trigger_micro_intervention":
        title = params.get("title", "Acción Rápida")
        duration = params.get("duration_minutes", 3)
        steps = params.get("action_steps", [])
        category = params.get("category", "general")

        # Save intervention to local SQLite table
        save_intervention(title=title, category=category, completed=False, user_id=user_id,
                           duration_minutes=duration, steps=steps, explanation=explanation or "")

        steps_formatted = "\n".join([f"  • {step}" for step in steps])
        print_box(f"Microintervención (< {duration} min): {title} [{category}]", steps_formatted, "green")

    elif name == "escalate_to_support_network":
        severity = params.get("severity_level", "high")
        reason = params.get("trigger_reason", "Señales continuas de alto riesgo")
        msg = f"ALERTA CRITICA [{severity.upper()}]: {reason}\n¿Desea autorizar el contacto con su red de apoyo local?"
        print_box("Escalado a Red de Apoyo", msg, "red")


def get_active_model_name() -> str:
    """Dynamically fetches the loaded model name from LM Studio endpoint."""
    try:
        req = urllib.request.Request(LM_STUDIO_MODELS_URL)
        with urllib.request.urlopen(req, timeout=3) as response:
            data = json.loads(response.read().decode('utf-8'))
            models = data.get("data", [])
            if models:
                for m in models:
                    model_id = m.get("id", "")
                    if "embed" not in model_id:
                        return model_id
                return models[0]["id"]
    except Exception:
        pass
    return MODEL_NAME


def query_gemma4(user_input: Dict[str, Any], history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Sends user metrics and history to LM Studio's Gemma 4 endpoint."""
    trimmed_history = history[-2:] if history and len(history) > 2 else (history or [])

    def build_payload(h_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        if h_list:
            context_str = " | ".join(
                f"sueno {h.get('sleep_hours')}h, estres {h.get('stress_level')}/10, animo {h.get('mood_score')}/10"
                for h in h_list
            )
        else:
            context_str = "sin historial previo"
        notes_str = user_input.get('notes') or 'ninguna'
        prompt = (
            f"Historial reciente: {context_str}\n"
            f"Hoy: sueno {user_input.get('sleep_hours')}h, estres {user_input.get('stress_level')}/10, "
            f"animo {user_input.get('mood_score')}/10, actividad {user_input.get('activity_minutes')}min, "
            f"notas: {notes_str}\n"
            "Calcula el indice e interpreta las notas junto al historial. Responde solo el JSON."
        )
        return {
            "model": get_active_model_name(),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.6,
            "max_tokens": 350,
            "reasoning_effort": "minimal"
        }

    # Attempt API call with retries using progressively smaller history if context overflows
    res: Optional[Dict[str, Any]] = None
    attempts = [trimmed_history, []]
    for h_attempt in attempts:
        try:
            payload = build_payload(h_attempt)
            data = json.dumps(payload).encode('utf-8')
            req = urllib.request.Request(LM_STUDIO_URL, data=data, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=90) as response:
                res_body = response.read().decode('utf-8')
                res_json = json.loads(res_body)
                content = res_json["choices"][0]["message"]["content"]

                cleaned_content = content.strip()
                if cleaned_content.startswith("```json"):
                    cleaned_content = cleaned_content[7:]
                if cleaned_content.startswith("```"):
                    cleaned_content = cleaned_content[3:]
                if cleaned_content.endswith("```"):
                    cleaned_content = cleaned_content[:-3]

                res = json.loads(cleaned_content.strip())
                res["is_fallback"] = False
                break

        except urllib.error.HTTPError as http_err:
            if http_err.code == 400:
                # If context size exceeded in LM Studio, retry with reduced context
                continue
            break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, Exception) as e:
            print(f"{YELLOW}Aviso: Servidor LM Studio no disponible ({e}). Usando agente local de respaldo...{RESET}\n")
            break

    if res is None:
        print(f"{YELLOW}Aviso: LM Studio no alcanzado o límite de contexto superado. Usando lógica de respaldo local...{RESET}\n")
        res = generate_mock_fallback(user_input, history)
        res["is_fallback"] = True

    # The diagnosis is Gemma 4's own interpretation (it is genuinely good at reading free-text notes) —
    # we only fall back to the deterministic Python version if the model didn't produce one (e.g. offline).
    # The micro-intervention itself stays fully deterministic so the suggested technique reliably
    # varies with accumulated history instead of the model defaulting to the same one every time.
    score = res.get("resilience_score", 80)
    if not (res.get("diagnosis") or "").strip():
        res["diagnosis"] = build_diagnosis(user_input, history, score)
    intervention = build_intervention(user_input, history, score)
    res["intervention_explanation"] = intervention["explanation"]
    tool_calls = [c for c in res.get("tool_calls", []) if c.get("name") != "trigger_micro_intervention"]
    tool_calls.append({
        "name": "trigger_micro_intervention",
        "parameters": {
            "title": intervention["title"],
            "duration_minutes": intervention["duration_minutes"],
            "action_steps": intervention["steps"],
            "category": intervention["category"]
        }
    })
    res["tool_calls"] = tool_calls
    return res


INTERVENTION_LIBRARY: Dict[str, List[Dict[str, Any]]] = {
    "sleep_recovery": [
        {
            "title": "Rutina de Desconexión Pre-Sueño",
            "steps": [
                "Aleje pantallas (celular, laptop) al menos 5 minutos antes de intentar descansar.",
                "Baje la intensidad de la luz del ambiente.",
                "Realice 5 respiraciones lentas, alargando la exhalación más que la inhalación.",
                "Anote mentalmente una sola preocupación pendiente para soltarla hasta mañana."
            ],
        },
        {
            "title": "Escaneo Corporal Breve para Conciliar el Sueño",
            "steps": [
                "Recuéstese o siéntese cómodamente y cierre los ojos.",
                "Recorra mentalmente su cuerpo de los pies a la cabeza, relajando cada zona.",
                "Al notar tensión (mandíbula, hombros, manos), suéltela conscientemente.",
                "Termine con tres respiraciones profundas y lentas."
            ],
        },
        {
            "title": "Siesta Express de Recuperación",
            "steps": [
                "Busque un lugar tranquilo y baje la luz durante los próximos minutos.",
                "Cierre los ojos sin exigirse dormir, solo descansar la vista y la mente.",
                "Respire de forma natural, sin forzar el ritmo.",
                "Al terminar, estírese suavemente antes de retomar su actividad."
            ],
        },
    ],
    "stress_reduction": [
        {
            "title": "Respiración 4-7-8 y Pausa Somática",
            "steps": [
                "Siéntese con los hombros relajados y los pies apoyados en el suelo.",
                "Inhale suavemente por la nariz durante 4 segundos.",
                "Mantenga el aire durante 7 segundos.",
                "Exhale lentamente por la boca durante 8 segundos.",
                "Repita el ciclo 3 veces (aprox. 2.5 minutos)."
            ],
        },
        {
            "title": "Relajación Muscular Progresiva Exprés",
            "steps": [
                "Tense los hombros y puños con fuerza durante 5 segundos.",
                "Suelte de golpe y note la diferencia entre tensión y relajación.",
                "Repita el mismo ciclo con la mandíbula y el rostro.",
                "Cierre con una respiración profunda y una exhalación larga."
            ],
        },
        {
            "title": "Pausa de Enfriamiento Sensorial",
            "steps": [
                "Nombre en silencio 3 cosas que puede ver a su alrededor.",
                "Nombre 2 cosas que puede escuchar en este momento.",
                "Nombre 1 sensación física que percibe en su cuerpo ahora.",
                "Termine con una respiración profunda y lenta."
            ],
        },
    ],
    "mood_lift": [
        {
            "title": "Anclaje de Gratitud y Enfoque Positivo",
            "steps": [
                "Piense en un momento puntual de hoy, por pequeño que sea, que le generó calma o satisfacción.",
                "Descríbalo mentalmente con detalle durante 30 segundos.",
                "Sonría deliberadamente durante unos segundos, aunque no sienta ganas al inicio.",
                "Escriba una palabra que resuma ese momento para recordarlo después."
            ],
        },
        {
            "title": "Pausa de Reencuadre Cognitivo",
            "steps": [
                "Identifique el pensamiento que más le está pesando ahora mismo.",
                "Pregúntese: ¿es un hecho comprobado o una interpretación?",
                "Formule una versión más equilibrada de ese pensamiento.",
                "Repítala en voz baja una vez para reforzarla."
            ],
        },
        {
            "title": "Contacto Breve con tu Red de Apoyo",
            "steps": [
                "Piense en una persona con la que le haría bien conectar hoy.",
                "Envíele un mensaje corto, aunque sea un simple saludo.",
                "Note cómo se siente al abrir ese canal de contacto.",
                "Permítase recibir una respuesta sin presionarse por una reacción inmediata."
            ],
        },
    ],
    "movement_break": [
        {
            "title": "Pausa Activa de Escritorio",
            "steps": [
                "Póngase de pie y estire los brazos por encima de la cabeza durante 10 segundos.",
                "Gire suavemente el cuello y los hombros en círculos.",
                "Camine en el lugar o por el pasillo durante 1 minuto.",
                "Haga 10 sentadillas suaves o flexiones de piernas si el espacio lo permite."
            ],
        },
        {
            "title": "Reactivación Física de 3 Minutos",
            "steps": [
                "Camine a paso ligero durante 1 minuto, dentro o fuera del espacio de trabajo.",
                "Realice 15 saltos suaves o marcha en el lugar.",
                "Estire piernas y espalda baja durante 30 segundos.",
                "Beba un vaso de agua al terminar."
            ],
        },
        {
            "title": "Estiramiento de Cuerpo Completo",
            "steps": [
                "Estire los brazos hacia el techo y sostenga 10 segundos.",
                "Incline el torso lentamente hacia cada lado.",
                "Toque las puntas de los pies sin forzar, sosteniendo 10 segundos.",
                "Termine caminando un minuto a paso relajado."
            ],
        },
    ],
}

CATEGORY_LABELS = {
    "sleep_recovery": "recuperación de sueño",
    "stress_reduction": "reducción de estrés",
    "mood_lift": "impulso de ánimo",
    "movement_break": "activación física",
}


def _weighted(today_val: float, hist_vals: List[float], weight_today: float = 0.6) -> float:
    """Blends today's value with the recent historical average, so selection reflects accumulated patterns too."""
    if hist_vals:
        hist_avg = sum(hist_vals) / len(hist_vals)
        return weight_today * today_val + (1 - weight_today) * hist_avg
    return today_val


def _select_intervention_category(sleep: float, stress: int, mood: int, activity: int,
                                   history: List[Dict[str, Any]]) -> str:
    """Picks the weakest factor to target, blending today's input with the accumulated recent history."""
    w_sleep = _weighted(sleep, [h.get("sleep_hours", sleep) for h in history])
    w_stress = _weighted(stress, [h.get("stress_level", stress) for h in history])
    w_mood = _weighted(mood, [h.get("mood_score", mood) for h in history])
    w_activity = _weighted(activity, [h.get("activity_minutes", activity) for h in history])

    deficits = {
        "sleep_recovery": max(0.0, 7.5 - w_sleep) * 12,
        "stress_reduction": max(0.0, w_stress - 5) * 10,
        "mood_lift": max(0.0, 6 - w_mood) * 10,
        "movement_break": max(0.0, 30 - w_activity) * 1.5,
    }
    return max(deficits, key=deficits.get)


def build_intervention(user_input: Dict[str, Any], history: Optional[List[Dict[str, Any]]], score: int) -> Dict[str, Any]:
    """Computes a micro-intervention deterministically from today's inputs AND accumulated history,
    so the suggestion is always personalized and rotates instead of repeating the same technique."""
    sleep = user_input.get("sleep_hours", 7.0)
    stress = user_input.get("stress_level", 4)
    mood = user_input.get("mood_score", 7)
    activity = user_input.get("activity_minutes", 30)
    notes = user_input.get("notes", "") or ""
    history = history or []

    category = _select_intervention_category(sleep, stress, mood, activity, history)
    variants = INTERVENTION_LIBRARY[category]

    # Variety seed ties the chosen variant to accumulated check-in count plus today's specific
    # values, so it rotates over time instead of always landing on the same technique.
    seed = len(history) * 7 + int(sleep * 10) + int(stress) + int(mood) + int(activity) + len(notes.strip())
    variant = variants[seed % len(variants)]

    context_note = ""
    if history:
        context_note = f" Considerando también tus últimos {len(history)} registros, este sigue siendo tu punto débil actual."

    explanation = (
        f"Se te sugiere esta técnica de {CATEGORY_LABELS[category]} porque, entre sueño, estrés, ánimo y actividad, "
        f"es el área con mayor margen de mejora frente a tu Índice de Resiliencia de {score}/100.{context_note} "
        f"Tomarte estos minutos ayuda a bajar la carga acumulada antes de que se convierta en un riesgo mayor."
    )

    return {
        "title": variant["title"],
        "duration_minutes": 3,
        "category": category,
        "steps": variant["steps"],
        "explanation": explanation,
    }


def build_diagnosis(user_input: Dict[str, Any], history: Optional[List[Dict[str, Any]]], score: int) -> str:
    """Builds a short, concrete preventive well-being read personalized to ALL current inputs
    (sleep, stress, mood, activity, notes) plus the accumulated recent trend."""
    sleep = user_input.get("sleep_hours", 7.0)
    stress = user_input.get("stress_level", 4)
    mood = user_input.get("mood_score", 7)
    activity = user_input.get("activity_minutes", 30)
    notes = (user_input.get("notes") or "").strip()
    history = history or []

    parts = []
    parts.append(f"dormiste poco ({sleep} h)" if sleep < 6 else (f"descansaste bien ({sleep} h)" if sleep >= 8 else f"tu sueño fue moderado ({sleep} h)"))
    parts.append(f"tu estrés está alto ({stress}/10)" if stress >= 7 else (f"tu estrés está controlado ({stress}/10)" if stress <= 3 else f"tu estrés es moderado ({stress}/10)"))
    parts.append(f"tu ánimo está bajo ({mood}/10)" if mood <= 4 else (f"tu ánimo es positivo ({mood}/10)" if mood >= 8 else f"tu ánimo es aceptable ({mood}/10)"))
    if activity < 15:
        parts.append(f"tu actividad física fue muy baja ({activity} min)")
    elif activity >= 45:
        parts.append(f"tuviste buena actividad física ({activity} min)")
    today_summary = "Hoy " + ", ".join(parts) + "."

    notes_sentence = f' En tus notas mencionas: "{notes}", lo cual refuerza esta lectura.' if notes else ""

    category = _select_intervention_category(sleep, stress, mood, activity, history)

    if history:
        prev_scores = [h.get("resilience_score") for h in history if h.get("resilience_score") is not None]
        avg_sleep = round(sum(h.get("sleep_hours", sleep) for h in history) / len(history), 1)
        avg_stress = round(sum(h.get("stress_level", stress) for h in history) / len(history), 1)
        trend_sentence = ""
        if prev_scores:
            diff = score - prev_scores[-1]
            trend_word = "mejorando" if diff >= 5 else ("empeorando" if diff <= -5 else "estable")
            trend_sentence = f" Comparado con tus últimos {len(history)} registros (sueño prom. {avg_sleep} h, estrés prom. {avg_stress}/10), tu tendencia va {trend_word}."
    else:
        trend_sentence = " Este es tu primer registro, así que servirá de base para comparar tu evolución."

    closing = f" El área que más pesa en tu índice hoy es {CATEGORY_LABELS[category]}."

    return (
        f"{today_summary}{notes_sentence}{trend_sentence}{closing} "
        f"Esto es una lectura preventiva de bienestar, no un diagnóstico clínico."
    )


def generate_mock_fallback(user_input: Dict[str, Any], history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Baseline score/risk/message generator used when LM Studio is not reachable.
    Diagnosis and micro-intervention are computed separately in query_gemma4 via
    build_diagnosis()/build_intervention() so they stay consistent whether this fallback
    or the live Gemma 4 response is used."""
    sleep = user_input.get("sleep_hours", 7.0)
    stress = user_input.get("stress_level", 4)
    mood = user_input.get("mood_score", 7)
    activity = user_input.get("activity_minutes", 30)
    notes = user_input.get("notes", "")

    base = 50
    base += min(sleep * 5, 35)
    base += mood * 2
    base -= stress * 3
    score = int(min(max(base, 10), 100))

    risk = "None"
    if sleep < 5.5 or stress >= 8:
        risk = "Burnout" if (mood < 5 or stress >= 8) else "Stress"
    elif mood <= 4:
        risk = "Anxiety"
    elif activity < 15:
        risk = "Sedentary"

    notes_context = f" Notas adicionales analizadas: '{notes}'." if notes else ""

    return {
        "is_fallback": True,
        "thought_process": f"Evaluación de patrón: {sleep}h de sueño, estrés {stress}/10, ánimo {mood}/10.{notes_context} Índice de resiliencia calculado en {score}/100. Nivel de riesgo: {risk}.",
        "resilience_score": score,
        "detected_risk": risk,
        "tool_calls": [
            {
                "name": "update_resilience_index",
                "parameters": {
                    "score": score,
                    "factor_breakdown": {"sleep": "low" if sleep < 6 else "good", "stress": "high" if stress >= 7 else "normal", "mood": "low" if mood < 5 else "good"}
                }
            }
        ],
        "user_message": f"Hola. Registramos {sleep} horas de descanso, nivel de estrés {stress}/10 y ánimo {mood}/10.{notes_context} Tu Índice de Resiliencia es {score}/100 ({'Riesgo: ' + risk if risk != 'None' else 'Estado Estable'})."
    }


def render_dashboard(agent_output: Dict[str, Any], user_id: int = 1) -> None:
    """Renders dashboard in terminal."""
    score = agent_output.get("resilience_score", 80)
    risk = agent_output.get("detected_risk", "None")
    thought = agent_output.get("thought_process", "")
    diagnosis = agent_output.get("diagnosis", "")
    message = agent_output.get("user_message", "")
    explanation = agent_output.get("intervention_explanation", "")

    header = f"WellTwin AI - Gemelo Digital de Bienestar\nIndice de Resiliencia: {score}/100 | Riesgo Detectado: {risk}"
    print_box("Agente Privado On-Device (ODS 3 y 10)", header, "cyan")
    print_box("Razonamiento de Gemma 4 (`thought_process`)", thought, "dim")
    if diagnosis:
        print_box("Diagnóstico Preventivo Personalizado", diagnosis, "cyan")
    print_box("Mensaje del Agente y Recomendación", message, "yellow")

    for call in agent_output.get("tool_calls", []):
        execute_local_tool(call, user_id=user_id, explanation=explanation)
        if call.get("name") == "trigger_micro_intervention" and explanation:
            print_box("Por qué se sugiere esta microintervención", explanation, "dim")


def interactive_cli() -> None:
    """Runs interactive terminal loop."""
    init_db()
    print_box("WellTwin AI", "Gemma 4 via LM Studio | Privacidad 100% On-Device (ODS 3 y 10)", "cyan")
    
    users = get_users()
    current_user = users[0] if users else {"id": 1, "username": "Usuario Principal"}
    print(f"Usuario activo: {BOLD}{current_user['username']}{RESET}")

    latest_score = get_latest_resilience_score(current_user["id"])
    print(f"Indice de Resiliencia Base Actual: {YELLOW}{BOLD}{latest_score}/100{RESET}\n")

    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        sample_input = {
            "sleep_hours": 4.5,
            "stress_level": 8,
            "mood_score": 4,
            "activity_minutes": 15,
            "notes": "Jornada de alta exigencia."
        }
        print(f"{CYAN}Ejecutando Demostración Automatizada...{RESET}\n")
        
        save_daily_metric(
            sleep_hours=sample_input["sleep_hours"],
            stress_level=sample_input["stress_level"],
            mood_score=sample_input["mood_score"],
            activity_minutes=sample_input["activity_minutes"],
            notes=sample_input["notes"],
            user_id=current_user["id"]
        )
        
        history = get_recent_history(days=7, user_id=current_user["id"])
        agent_output = query_gemma4(sample_input, history)
        
        save_resilience_eval(
            score=agent_output.get("resilience_score", 80),
            detected_risk=agent_output.get("detected_risk", "None"),
            thought_process=agent_output.get("thought_process", ""),
            diagnosis=agent_output.get("diagnosis", ""),
            user_id=current_user["id"]
        )
        
        render_dashboard(agent_output, user_id=current_user["id"])
        from database import DB_PATH
        print(f"{GREEN}Demostración completada con éxito. Datos guardados en {DB_PATH}.{RESET}")
        return

    while True:
        print(f"{BOLD}{CYAN}--- Chequeo Diario de Bienestar ---{RESET}")
        try:
            sleep_str = input("Horas de sueño anoche [defecto: 7.0]: ").strip()
            sleep = float(sleep_str) if sleep_str else 7.0

            stress_str = input("Nivel de estrés (1=Bajo, 10=Extremo) [defecto: 4]: ").strip()
            stress = int(stress_str) if stress_str else 4

            mood_str = input("Estado de ánimo (1=Muy bajo, 10=Excelente) [defecto: 7]: ").strip()
            mood = int(mood_str) if mood_str else 7

            activity_str = input("Minutos de actividad física hoy [defecto: 30]: ").strip()
            activity = int(activity_str) if activity_str else 30

            notes = input("Notas adicionales / observaciones [defecto: Ninguna]: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nSaliendo de WellTwin AI. ¡Cuida tu bienestar!")
            break

        user_input = {
            "sleep_hours": sleep,
            "stress_level": stress,
            "mood_score": mood,
            "activity_minutes": activity,
            "notes": notes
        }

        save_daily_metric(sleep, stress, mood, activity, notes, user_id=current_user["id"])
        history = get_recent_history(days=7, user_id=current_user["id"])

        print(f"\n{GREEN}Gemma 4 analizando hábitos e información de notas...{RESET}\n")
        
        agent_output = query_gemma4(user_input, history)

        save_resilience_eval(
            score=agent_output.get("resilience_score", 80),
            detected_risk=agent_output.get("detected_risk", "None"),
            thought_process=agent_output.get("thought_process", ""),
            diagnosis=agent_output.get("diagnosis", ""),
            user_id=current_user["id"]
        )

        render_dashboard(agent_output, user_id=current_user["id"])

        cont = input("\n¿Realizar otro chequeo? (s/n) [n]: ").strip().lower()
        if cont != "s":
            print(f"\n{GREEN}¡Gracias por usar WellTwin AI! Tus datos se conservan 100% on-device.{RESET}")
            print(f"{CYAN}Para acceder a la interfaz web ejecute:{RESET}")
            print(f"{YELLOW}{BOLD}streamlit run app.py --server.address 0.0.0.0 --server.port 8501{RESET}\n")
            break


if __name__ == "__main__":
    interactive_cli()
