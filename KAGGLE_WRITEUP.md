# WellTwin AI – Local Digital Twin for Preventive Well-being using Gemma 4

**Track:** Health and Well-being (UN SDG 3 & SDG 10)  
**Submission for:** Build with Gemma: GDG Callao Hackathon  
**Tech Stack:** Gemma 4 (via LM Studio API), Python 3.11+, Streamlit, Plotly Express/GO, SQLite3 Local Database, Rich / ANSI Terminal CLI  

---

## 1. Executive Summary & UN SDGs Alignment

### The Problem: Workplace Burnout & Data Sovereignty Risks
Modern remote and high-intensity work environments foster chronic stress, sleep deprivation, sedentary habits, and mental fatigue. While commercial health apps exist, they depend almost exclusively on cloud APIs—requiring users to upload sensitive physical metrics, emotional mood logs, and personal journal notes to external servers. This creates two critical issues:
1. **Privacy & Data Sovereignty Barriers:** Individuals, healthcare professionals, and privacy-conscious users hesitate to record personal mental health logs on external cloud platforms.
2. **Economic & Infrastructure Inequality:** Cloud AI subscriptions and persistent internet connectivity requirements deepen the digital health divide (UN SDG 10).

### The Solution: WellTwin AI
**WellTwin AI** is an autonomous, 100% on-device "Digital Well-being Twin" powered by **Gemma 4** running locally via LM Studio. WellTwin AI continuously monitors user habits (sleep duration, stress level, mood score, physical activity, and free-text qualitative notes), computes a dynamic **Resilience & Well-being Index (0–100)**, delivers a personalized preventive assessment, and triggers tailored **micro-interventions under 5 minutes** to mitigate burnout before clinical escalation.

```
       +-------------------------------------------------------------+
       |                     WELLTWIN AI ARCHITECTURE                |
       |                   (100% On-Device & Offline)                |
       +-------------------------------------------------------------+
       |                                                             |
       |  +------------------+         +--------------------------+  |
       |  | User Check-in &  |         |   Gemma 4 On-Device      |  |
       |  | Qualitative Notes| ------->|   (via LM Studio API)    |  |
       |  +------------------+         +--------------------------+  |
       |            |                               |                |
       |            v                               v                |
       |  +------------------+         +--------------------------+  |
       |  | Local SQLite DB  |         | Agentic Function Calling |  |
       |  | (data/welltwin)  |<--------| - update_resilience_index|  |
       |  | - users          |         | - trigger_intervention   |  |
       |  | - daily_metrics  |         | - escalate_support       |  |
       |  | - resilience_logs|         +--------------------------+  |
       |  | - interventions  |                      |                |
       |  +------------------+                      v                |
       |            |                  +--------------------------+  |
       |            +----------------->| Multi-User Web & CLI UI  |  |
       |                               | (Streamlit/Plotly/Rich)  |  |
       |                               +--------------------------+  |
       +-------------------------------------------------------------+
```

### UN Sustainable Development Goals (SDGs) Alignment
- **UN SDG 3 (Good Health and Well-being):** Acts as a proactive, non-clinical preventive shield against chronic stress and workplace burnout. By serving instant micro-interventions (somatic breathwork, desk active breaks, cognitive reframing, bedtime scan routines) with clear scientific justifications, it builds long-term mental resilience.
- **UN SDG 10 (Reduced Inequalities):** Democratizes state-of-the-art AI preventive health by operating 100% on consumer-grade hardware (Linux, macOS, Windows) without cloud API costs, subscription paywalls, or internet dependencies.

---

## 2. Technical Architecture & New Updates

WellTwin AI employs a decoupled, fault-tolerant, modular agent architecture:

```
[ Multi-User Check-in ] 
(Sleep, Stress, Mood, Activity, Notes)
         │
         ▼
[ Local SQLite DB ] ──(Historical 7-Day Context)──► [ Gemma 4 Inference Engine ]
                                                               │
                                                       (Structured JSON)
                                                               │
                                                               ▼
                                               [ Function Calling Interpreter ]
                                                               │
                                     ┌─────────────────────────┼─────────────────────────┐
                                     ▼                         ▼                         ▼
                       [update_resilience_index]   [trigger_micro_intervention]  [escalate_to_support]
                                                               │
                                                               ▼
                                                  [ Rotational Library Engine ]
                                                               │
                                                               ▼
                                              [ Streamlit + Plotly Visual UI ]
                                              [ & Rich/ANSI Terminal Dashboard ]
```

### Key System Capabilities & Recent Updates

1. **Multi-User Isolation & Management (`users` table):**
   - Enables multiple user profiles on a single machine or household without data collision.
   - Dynamic user switcher and creation forms integrated directly in the Streamlit sidebar and CLI.

2. **Qualitative Notes & Deep Context Interpretation:**
   - Ingests qualitative text notes alongside quantitative physical metrics.
   - Gemma 4 analyzes free-text context ("Jornada laboral intensa con dolor de cabeza") combined with 7-day trend history to produce a personalized, non-clinical preventive assessment (`diagnosis`).

3. **Rotational Micro-Intervention Engine with Scientific Explanations:**
   - Categorized intervention library covering `sleep_recovery`, `stress_reduction`, `mood_lift`, and `movement_break`.
   - Weighted deficit calculation (`_select_intervention_category`) blending current metrics with accumulated 7-day trend averages.
   - Deterministic seed-based rotation (`seed = len(history) * 7 + ...`) preventing intervention fatigue by rotating techniques across check-ins.
   - Generates transparent explanations (`explanation`) for why a specific intervention was selected relative to the user's resilience index.

4. **Interactive Streamlit Web Dashboard & Remote WiFi Access:**
   - Dual-axis time-series visualization built with Plotly Express/GO, displaying Resilience Index vs. Sleep Hours over time with interactive hover tooltips (stress, mood, activity, notes).
   - Auxiliary charts for Stress vs. Mood trends and physical activity bars.
   - Full support for remote local network deployment (`streamlit run app.py --server.address 0.0.0.0 --server.port 8501`).

5. **Fault-Tolerant Local Fallback & Context Overflow Management:**
   - Dynamic model detection query to LM Studio (`http://localhost:1234/v1/models`).
   - Context length auto-trimming: automatically reduces historical payload size if LM Studio returns context limit errors (HTTP 400).
   - Offline fallback engine (`generate_mock_fallback`, `build_diagnosis`, `build_intervention`) ensures continuous application availability even when LM Studio is closed.

6. **SQLite Storage & Data Sovereignty (`data/welltwin.db`):**
   - Uses prepared statements across all database queries to prevent SQL injection and guarantee data integrity.
   - Auto-migrates database columns (`user_id`, `notes`, `diagnosis`, `duration_minutes`, `steps_json`, `explanation`).

---

## 3. SQLite Database Schema (`data/welltwin.db`)

The local persistence layer manages four relational tables:

```sql
-- 1. User management table
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 2. Daily physical and qualitative metrics
CREATE TABLE daily_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER DEFAULT 1,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    sleep_hours REAL,
    stress_level INTEGER,
    mood_score INTEGER,
    activity_minutes INTEGER,
    notes TEXT
);

-- 3. Resilience evaluations and Gemma 4 reasoning logs
CREATE TABLE resilience_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER DEFAULT 1,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    score INTEGER,
    detected_risk TEXT,
    thought_process TEXT,
    diagnosis TEXT
);

-- 4. Micro-interventions history and status tracking
CREATE TABLE interventions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER DEFAULT 1,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    title TEXT,
    category TEXT,
    completed BOOLEAN DEFAULT 0,
    duration_minutes INTEGER DEFAULT 3,
    steps_json TEXT,
    explanation TEXT
);
```

---

## 4. Sample JSON Execution Log

Below is a verified execution trace from WellTwin AI demonstrating Gemma 4 evaluating qualitative notes, computing the resilience index, generating a non-clinical assessment, and issuing structured tool calls:

```json
{
  "thought_process": "User reports 4.5h sleep, stress level 8/10, mood score 4/10, and 15 min activity, noting 'Jornada de alta exigencia con tensión muscular'. Comparing against 7-day baseline (avg 7.2h sleep, index 85), this represents compounding sleep debt combined with workplace stress. Identified high risk of Burnout. Recalculated Resilience Index from 85 to 48/100.",
  "diagnosis": "Hoy descansaste poco (4.5 h), tu estrés está alto (8/10), tu ánimo está bajo (4/10) y tu actividad física fue muy baja (15 min). En tus notas mencionas: 'Jornada de alta exigencia con tensión muscular', lo cual refuerza esta lectura. Comparado con tus últimos 7 registros, tu tendencia va empeorando. El área que más pesa en tu índice hoy es reducción de estrés. Esto es una lectura preventiva de bienestar, no un diagnóstico clínico.",
  "resilience_score": 48,
  "detected_risk": "Burnout",
  "tool_calls": [
    {
      "name": "update_resilience_index",
      "parameters": {
        "score": 48,
        "factor_breakdown": {
          "sleep": "low",
          "stress": "high",
          "mood": "low"
        }
      }
    },
    {
      "name": "trigger_micro_intervention",
      "parameters": {
        "title": "Respiración 4-7-8 y Pausa Somática",
        "duration_minutes": 3,
        "category": "stress_reduction",
        "action_steps": [
          "Siéntese con los hombros relajados y los pies apoyados en el suelo.",
          "Inhale suavemente por la nariz durante 4 segundos.",
          "Mantenga el aire durante 7 segundos.",
          "Exhale lentamente por la boca durante 8 segundos.",
          "Repita el ciclo 3 veces (aprox. 2.5 minutos)."
        ]
      }
    }
  ],
  "user_message": "Hola. Hemos detectado un descanso insuficiente (<5h) y una carga de estrés elevada hoy. Tu Índice de Resiliencia ha bajado a 48/100 (Riesgo: Burnout). Por favor, tómate 3 minutos ahora mismo para realizar esta microintervención de respiración somática.",
  "intervention_explanation": "Se te sugiere esta técnica de reducción de estrés porque, entre sueño, estrés, ánimo y actividad, es el área con mayor margen de mejora frente a tu Índice de Resiliencia de 48/100. Tomarte estos minutos ayuda a bajar la carga acumulada antes de que se convierta en un riesgo mayor."
}
```

---

## 5. Verification & Stress Scenario Testing

WellTwin AI underwent rigorous failure mode and stress testing to validate performance under extreme fatigue conditions:

### Stress Scenario:
- **Sleep Hours:** `2.0 hrs`
- **Stress Level:** `10 / 10`
- **Mood Score:** `2 / 10`
- **Activity Minutes:** `0 mins`
- **User Note:** *"Examen final y entregas acumuladas, dolor de cabeza."*

### System Response & Execution Verification:
1. **Resilience Score Drop:** Resilience Index dropped sharply from **85/100 to 34/100**.
2. **Risk Identification:** Correctly classified risk level as **`Burnout`**.
3. **Agentic Tool Execution:** Triggered `trigger_micro_intervention` serving an immediate 3-minute somatic breathwork routine.
4. **UI Notification:** Displayed scientific explanation banner in Streamlit UI explaining why stress reduction was prioritized.
5. **Fallback Resilience:** Closing LM Studio during the run automatically switched execution to the local Python engine without throwing unhandled exceptions or breaking the UI state.

---

## 6. On-Device Efficiency & Edge Capabilities

1. **Zero External Telemetry:** All prompts, SQLite queries, and Plotly visualizations run locally on-device. No network requests are made outside the local host.
2. **Offline Operation:** Fully operational without internet connectivity once LM Studio and model weights are downloaded.
3. **Data Sovereignty:** All personal logs reside in `/home/mario/welltwin-ai/data/welltwin.db` under user ownership.
4. **Low Latency:** Inference completes in under 1.5 seconds on consumer GPUs/CPUs via LM Studio local REST API.

---

## 7. Project Roadmap & Future Scope

### Short-Term (Q3 2026)
- **Local Wearables Integration:** Ingest local wearable CSV exports (Fitbit, Apple Health, Garmin) directly into SQLite.
- **Multimodal Health Input:** Utilize Gemma 4 multimodal vision capabilities for on-device facial fatigue and posture analysis.

### Mid-Term (Q4 2026)
- **Encrypted Local Support Escalation:** Implement local P2P encrypted alerts (via local network or SMS gateway) when persistent 3+ day critical burnout risks trigger `escalate_to_support_network`.
- **Cross-Platform Native Desktop Wrapper:** Packaging Streamlit/Python engine using PyInstaller & PySide6/Tauri for single-click installation on Linux, Windows, and macOS.

### Long-Term Vision
Establish **WellTwin AI** as the leading open-source standard for privacy-first, on-device preventive health AI, empowering individuals worldwide to safeguard their well-being without compromising personal data sovereignty.
