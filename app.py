"""
app.py - Streamlit Graphical Dashboard for WellTwin AI
Optimized for remote access (WiFi local network) & modern UX/UI.
Supports UN SDGs 3 (Health) & 10 (Reduced Inequalities) via 100% On-Device Privacy.
Run remote with: streamlit run app.py --server.address 0.0.0.0 --server.port 8501
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from database import (
    init_db,
    save_daily_metric,
    save_resilience_eval,
    save_intervention,
    get_recent_history,
    get_latest_resilience_score,
    get_latest_resilience_eval,
    get_latest_intervention,
    mark_intervention_completed,
    get_users,
    create_user
)
from main import query_gemma4, execute_local_tool

# 1. CONFIGURACION DE PAGINA Y LAYOUT
init_db()
st.set_page_config(
    page_title="WellTwin AI - Gemelo Digital de Bienestar",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Theme CSS
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #10B981 0%, #3B82F6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2px;
    }
    .privacy-tag {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10B981;
        border: 1px solid #10B981;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 20px;
    }
    .kpi-card {
        background: #1E293B;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #334155;
        text-align: center;
    }
    .action-card {
        background-color: #0F172A;
        border-left: 5px solid #10B981;
        padding: 20px;
        border-radius: 10px;
        border-top: 1px solid #1E293B;
        border-right: 1px solid #1E293B;
        border-bottom: 1px solid #1E293B;
        margin-top: 15px;
        margin-bottom: 15px;
    }
    .user-section {
        background-color: rgba(59, 130, 246, 0.1);
        border: 1px solid #3B82F6;
        padding: 12px;
        border-radius: 8px;
        margin-bottom: 15px;
    }
    .reasoning-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 14px;
    }
    .reasoning-label {
        color: #64748B;
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }
    .reasoning-text {
        font-size: 1.2rem;
        line-height: 1.65;
        color: #E2E8F0;
    }
    .diagnosis-card {
        border-left: 5px solid #3B82F6;
    }
    .stat-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px 10px;
        text-align: center;
    }
    .stat-label {
        color: #94A3B8;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 6px;
    }
    .stat-value {
        color: #E2E8F0;
        font-size: 1.5rem;
        font-weight: 800;
    }
    .explanation-box {
        background: #F1F5F9;
        border-left: 4px solid #3B82F6;
        border-radius: 8px;
        padding: 14px 18px;
        margin-top: 12px;
        margin-bottom: 4px;
    }
    .explanation-label {
        color: #334155;
        font-size: 0.78rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
    }
    .explanation-text {
        font-size: 1.05rem;
        line-height: 1.6;
        color: #0F172A;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# 2. PANEL LATERAL (SIDEBAR): USUARIOS Y INGRESO RAPIDO
with st.sidebar:
    st.markdown("### **WellTwin AI**")
    st.caption("Gemelo Digital On-Device | Gemma 4")
    st.markdown("---")
    
    # SECCION DE GESTION DE USUARIOS
    st.markdown("#### **Gestión de Usuario**")
    users = get_users()
    user_map = {u["id"]: u["username"] for u in users}
    
    if "selected_user_id" not in st.session_state or st.session_state["selected_user_id"] not in user_map:
        st.session_state["selected_user_id"] = users[0]["id"] if users else 1

    selected_user_id = st.selectbox(
        "Usuario Activo",
        options=list(user_map.keys()),
        format_func=lambda x: user_map[x],
        index=list(user_map.keys()).index(st.session_state["selected_user_id"])
    )
    st.session_state["selected_user_id"] = selected_user_id

    with st.expander("Crear Nuevo Usuario", expanded=False):
        with st.form("create_user_form", clear_on_submit=True):
            new_name = st.text_input("Nombre de Usuario")
            create_btn = st.form_submit_button("Crear Usuario", use_container_width=True)
            if create_btn:
                if new_name.strip():
                    try:
                        new_id = create_user(new_name.strip())
                        st.session_state["selected_user_id"] = new_id
                        st.toast(f"Usuario '{new_name.strip()}' creado correctamente.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {e}")
                else:
                    st.warning("Ingrese un nombre válido.")

    st.markdown("---")

    # INGRESO RAPIDO DE HABITOS Y NOTAS
    with st.expander("Ingreso Rápido de Hábitos", expanded=True):
        with st.form("daily_checkin_form", clear_on_submit=False):
            sleep_hours = st.slider("Sueño (Horas)", min_value=0.0, max_value=12.0, value=7.0, step=0.5)
            stress_level = st.slider("Nivel de Estrés (1-10)", min_value=1, max_value=10, value=4)
            mood_score = st.slider("Estado de Ánimo (1-10)", min_value=1, max_value=10, value=7)
            activity_minutes = st.number_input("Actividad Física (Minutos)", min_value=0, max_value=300, value=30, step=5)
            notes = st.text_area("Notas y Contexto Adicional", value="Jornada sin novedades.", height=90, help="Escriba aquí observaciones sobre su día, síntomas o factores de estrés que servirá como información adicional para el análisis.")
            
            submit_btn = st.form_submit_button("Evaluar con Gemelo Digital", use_container_width=True)

    st.markdown("---")
    st.markdown("Acceso Remoto WiFi Local:")
    st.code("streamlit run app.py --server.address 0.0.0.0 --server.port 8501", language="bash")

# Manejo del envío del formulario
if submit_btn:
    with st.spinner("Gemma 4 está interpretando tus notas y patrones (puede tardar hasta 1-2 min en este equipo)..."):
        save_daily_metric(
            sleep_hours=sleep_hours,
            stress_level=stress_level,
            mood_score=mood_score,
            activity_minutes=activity_minutes,
            notes=notes,
            user_id=selected_user_id
        )
        
        history = get_recent_history(days=7, user_id=selected_user_id)
        user_input = {
            "sleep_hours": sleep_hours,
            "stress_level": stress_level,
            "mood_score": mood_score,
            "activity_minutes": activity_minutes,
            "notes": notes
        }
        
        agent_output = query_gemma4(user_input, history)

        save_resilience_eval(
            score=agent_output.get("resilience_score", 80),
            detected_risk=agent_output.get("detected_risk", "None"),
            thought_process=agent_output.get("thought_process", ""),
            diagnosis=agent_output.get("diagnosis", ""),
            user_id=selected_user_id
        )

        for call in agent_output.get("tool_calls", []):
            if call.get("name") == "trigger_micro_intervention":
                params = call.get("parameters", {})
                save_intervention(
                    title=params.get("title", "Microintervención de Bienestar"),
                    category=params.get("category", "general"),
                    completed=False,
                    user_id=selected_user_id,
                    duration_minutes=params.get("duration_minutes", 3),
                    steps=params.get("action_steps", []),
                    explanation=agent_output.get("intervention_explanation", "")
                )
        
        st.toast("Gemelo Digital actualizado con éxito.")
        st.rerun()

# 3. PANEL PRINCIPAL DINAMICO Y MODERNO
current_username = user_map.get(selected_user_id, "Usuario Principal")
st.markdown(f'<div class="main-title">WellTwin AI - Gemelo Digital de Bienestar ({current_username})</div>', unsafe_allow_html=True)
st.markdown('<div class="privacy-tag">Modo 100% On-Device & Privado (Gemma 4 + Local SQLite | ODS 3 & 10)</div>', unsafe_allow_html=True)

# Carga de datos recientes para el usuario seleccionado
latest_score = get_latest_resilience_score(selected_user_id)
latest_eval = get_latest_resilience_eval(selected_user_id)
recent_history = get_recent_history(days=7, user_id=selected_user_id)
latest_intervention = get_latest_intervention(selected_user_id)

# --- FILA SUPERIOR (KPIs DESTACADOS) ---
kpi_col1, kpi_col2, kpi_col3 = st.columns(3)

with kpi_col1:
    st.metric(
        label="Índice de Resiliencia Actual",
        value=f"{latest_score} / 100",
        delta=f"{'+' if latest_score >= 70 else ''}{latest_score - 70} pt vs base"
    )

with kpi_col2:
    risk_val = latest_eval.get("detected_risk", "None")
    if risk_val in ["Burnout", "High Stress"]:
        status_label = f"[Alto Riesgo] {risk_val}"
    elif risk_val in ["Stress", "Anxiety", "Sedentary"]:
        status_label = f"[Alerta] {risk_val}"
    else:
        status_label = "Normal / Estable"
        
    st.metric(
        label="Estado de Riesgo",
        value=status_label,
        delta="Atención requerida" if risk_val != "None" else "Óptimo"
    )

with kpi_col3:
    avg_sleep = round(sum(h["sleep_hours"] for h in recent_history) / max(len(recent_history), 1), 1) if recent_history else 7.0
    st.metric(
        label="Tendencia Sueño Promedio (7 días)",
        value=f"{avg_sleep} hrs",
        delta="Objetivo: 7.5 hrs"
    )

st.markdown("---")

# --- FILA CENTRAL (GRAFICA AMPLIADA Y RAZONAMIENTO) ---
st.subheader("Evolución Temporal: Resiliencia, Sueño y Notas Registradas")

if recent_history:
    df = pd.DataFrame(recent_history)
    df["timestamp_fmt"] = pd.to_datetime(df["timestamp"]).dt.strftime("%b %d, %H:%M")
    
    fig = go.Figure()
    
    # Línea principal de Resiliencia
    fig.add_trace(go.Scatter(
        x=df["timestamp_fmt"],
        y=df["resilience_score"],
        name="Índice Resiliencia (0-100)",
        mode="lines+markers",
        line=dict(color="#10B981", width=4),
        marker=dict(size=10, symbol="circle"),
        customdata=list(zip(df["notes"], df["stress_level"], df["mood_score"], df["activity_minutes"])),
        hovertemplate="<b>Fecha:</b> %{x}<br>" +
                      "<b>Índice Resiliencia:</b> %{y}/100<br>" +
                      "<b>Estrés:</b> %{customdata[1]}/10 | <b>Ánimo:</b> %{customdata[2]}/10<br>" +
                      "<b>Actividad:</b> %{customdata[3]} min<br>" +
                      "<b>Notas:</b> %{customdata[0]}<extra></extra>"
    ))
    
    # Línea secundaria de Sueño
    fig.add_trace(go.Scatter(
        x=df["timestamp_fmt"],
        y=df["sleep_hours"],
        name="Horas de Sueño",
        mode="lines+markers",
        line=dict(color="#3B82F6", width=3, dash="dash"),
        marker=dict(size=8, symbol="diamond"),
        yaxis="y2",
        hovertemplate="<b>Sueño:</b> %{y} hrs<extra></extra>"
    ))
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.7)",
        xaxis=dict(title="Fecha y Hora de Registro", gridcolor="#334155", tickfont=dict(size=13)),
        yaxis=dict(title="Índice de Resiliencia (0-100)", range=[0, 105], gridcolor="#334155", tickfont=dict(size=13)),
        yaxis2=dict(title="Horas de Sueño (hrs)", overlaying="y", side="right", range=[0, 13], gridcolor="rgba(0,0,0,0)", tickfont=dict(size=13)),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(15,23,42,0.85)", font=dict(size=12)),
        height=550,
        margin=dict(l=20, r=20, t=40, b=30)
    )
    
    st.plotly_chart(fig, use_container_width=True)

    # --- GRAFICAS ADICIONALES: ESTRES/ANIMO Y ACTIVIDAD FISICA ---
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Estrés vs. Estado de Ánimo (1-10)**")
        fig_mood = go.Figure()
        fig_mood.add_trace(go.Scatter(
            x=df["timestamp_fmt"], y=df["stress_level"], name="Estrés",
            mode="lines+markers", line=dict(color="#EF4444", width=3), marker=dict(size=8)
        ))
        fig_mood.add_trace(go.Scatter(
            x=df["timestamp_fmt"], y=df["mood_score"], name="Ánimo",
            mode="lines+markers", line=dict(color="#F59E0B", width=3), marker=dict(size=8)
        ))
        fig_mood.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.7)",
            xaxis=dict(gridcolor="#334155", tickfont=dict(size=11)),
            yaxis=dict(title="Escala (1-10)", range=[0, 10.5], gridcolor="#334155", tickfont=dict(size=11)),
            legend=dict(x=0.01, y=0.99, bgcolor="rgba(15,23,42,0.85)"),
            height=380,
            margin=dict(l=20, r=20, t=20, b=30)
        )
        st.plotly_chart(fig_mood, use_container_width=True)

    with chart_col2:
        st.markdown("**Actividad Física Registrada (Minutos)**")
        fig_activity = go.Figure()
        fig_activity.add_trace(go.Bar(
            x=df["timestamp_fmt"], y=df["activity_minutes"], name="Minutos de Actividad",
            marker=dict(color="#10B981")
        ))
        fig_activity.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.7)",
            xaxis=dict(gridcolor="#334155", tickfont=dict(size=11)),
            yaxis=dict(title="Minutos", gridcolor="#334155", tickfont=dict(size=11)),
            height=380,
            margin=dict(l=20, r=20, t=20, b=30),
            showlegend=False
        )
        st.plotly_chart(fig_activity, use_container_width=True)
else:
    st.info("Aún no hay suficiente historial para este usuario. Registre su primer reporte en el panel lateral.")

# RAZONAMIENTO Y DIAGNOSTICO DEL AGENTE GEMMA 4
st.subheader("Razonamiento del Agente Gemma 4")

diagnosis_text = latest_eval.get("diagnosis", "") or "Registra tu primer chequeo diario para recibir un diagnóstico preventivo personalizado."

if recent_history:
    n_days = len(recent_history)
    stat_avg_sleep = round(sum(h["sleep_hours"] for h in recent_history) / n_days, 1)
    stat_avg_stress = round(sum(h["stress_level"] for h in recent_history) / n_days, 1)
    stat_avg_mood = round(sum(h["mood_score"] for h in recent_history) / n_days, 1)
    stat_avg_activity = round(sum(h["activity_minutes"] for h in recent_history) / n_days)
else:
    stat_avg_sleep = stat_avg_stress = stat_avg_mood = stat_avg_activity = 0

st.markdown('<div class="reasoning-label" style="margin-bottom:10px;">Resumen del día (promedio de tus registros recientes)</div>', unsafe_allow_html=True)
stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
with stat_col1:
    st.markdown(f'<div class="stat-card"><div class="stat-label">Sueño Prom.</div><div class="stat-value">{stat_avg_sleep} h</div></div>', unsafe_allow_html=True)
with stat_col2:
    st.markdown(f'<div class="stat-card"><div class="stat-label">Estrés Prom.</div><div class="stat-value">{stat_avg_stress}/10</div></div>', unsafe_allow_html=True)
with stat_col3:
    st.markdown(f'<div class="stat-card"><div class="stat-label">Ánimo Prom.</div><div class="stat-value">{stat_avg_mood}/10</div></div>', unsafe_allow_html=True)
with stat_col4:
    st.markdown(f'<div class="stat-card"><div class="stat-label">Actividad Prom.</div><div class="stat-value">{stat_avg_activity} min</div></div>', unsafe_allow_html=True)

st.markdown(
    f"""
    <div class="reasoning-card diagnosis-card" style="margin-top:16px;">
        <div class="reasoning-label">Diagnóstico preventivo personalizado</div>
        <div class="reasoning-text">{diagnosis_text}</div>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# --- FILA INFERIOR (MICROINTERVENCION ACTIVA) ---
st.subheader("Microintervención Activa (< 5 min)")

if latest_intervention:
    with st.container():
        duration = latest_intervention.get("duration_minutes", 3)
        st.markdown(
            f"""
            <div class="action-card">
                <h3 style="margin-top:0; color:#10B981;">{latest_intervention['title']} (&lt; {duration} min)</h3>
                <p style="color:#94A3B8;">Categoría: <strong>{latest_intervention['category']}</strong> | Registrada: {latest_intervention['timestamp']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        steps = latest_intervention.get("steps", [])
        for idx, step in enumerate(steps, 1):
            st.markdown(f"**{idx}.** {step}")

        explanation = latest_intervention.get("explanation", "")
        if explanation:
            st.markdown(
                f"""
                <div class="explanation-box">
                    <div class="explanation-label">Por qué se sugiere</div>
                    <div class="explanation-text">{explanation}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        completed = st.checkbox(
            "Marcar esta microintervención como COMPLETADA",
            value=latest_intervention["completed"],
            key=f"interv_{latest_intervention['id']}"
        )
        if completed != latest_intervention["completed"]:
            mark_intervention_completed(latest_intervention["id"], completed)
            st.toast("Estado de intervención actualizado localmente.")
            st.rerun()
else:
    st.success("No hay microintervenciones pendientes en este momento. Excelente trabajo en mantener su equilibrio de salud.")

# Footer
st.markdown("---")
f_col1, f_col2 = st.columns([2, 1])
with f_col1:
    st.caption("WellTwin AI • Gemelo Digital de Bienestar Preventivo • Privacidad 100% On-Device (Gemma 4 + SQLite)")
with f_col2:
    st.caption("Servidor Remoto WiFi: `streamlit run app.py --server.address 0.0.0.0 --server.port 8501`")
