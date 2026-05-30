import io
import base64
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from flask import Flask, request, render_template
from flask import send_file
from reportlab.lib.pagesizes import landscape, A4
from reportlab.platypus import SimpleDocTemplate, Spacer, Image, Paragraph, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from PIL import Image as PILImage
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

app = Flask(__name__)

# ── Paleta ────────────────────────────────────────────────────────────────────
C_BG      = "#f5f4f0"
C_SURFACE = "#ffffff"
C_BORDER  = "#d8d5ce"
C_TEXT    = "#1a1a18"
C_MUTED   = "#6b6860"
C_POS     = "#2d5a27"
C_NEG     = "#7a1f1f"
C_NEU     = "#3d3d2e"
C_ACCENT  = "#1a1a18"
C_BAR_EMP = "#1a1a18"      # barra del empleado
C_BAR_REF = "#d8d5ce"      # barra de referencia


# ── Entrenamiento ─────────────────────────────────────────────────────────────
def entrenar_modelo():
    n = 100
    horas  = np.linspace(2, 10, n)
    tareas = np.linspace(1, 8,  n)
    bugs   = np.linspace(0, 6,  n)

    interacciones = (["bajas"]  * (n // 3) +
                     ["medias"] * (n // 3) +
                     ["altas"]  * (n - 2 * (n // 3)))
    calidad = (["deficiente"] * (n // 3) +
               ["aceptable"]  * (n // 3) +
               ["excelente"]  * (n - 2 * (n // 3)))

    df = pd.DataFrame({
        "horas_desarrollo":     horas,
        "tareas_completadas":   tareas,
        "bugs_resueltos":       bugs,
        "interacciones_equipo": interacciones,
        "calidad_commits":      calidad,
    })

    enc_inter   = LabelEncoder().fit(["altas", "bajas", "medias"])
    enc_calidad = LabelEncoder().fit(["aceptable", "deficiente", "excelente"])

    df["interacciones_equipo_encoded"] = enc_inter.transform(df["interacciones_equipo"])
    df["calidad_commits_encoded"]      = enc_calidad.transform(df["calidad_commits"])

    df["cumple_daily"] = (
        (df["horas_desarrollo"]   > 6) &
        (df["tareas_completadas"] > 4) &
        (df["bugs_resueltos"]     > 3)
    ).astype(int)

    X = df[["horas_desarrollo", "tareas_completadas", "bugs_resueltos",
            "interacciones_equipo_encoded", "calidad_commits_encoded"]]
    y = df["cumple_daily"]

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, _, y_train, _ = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

    modelo = LogisticRegression()
    modelo.fit(X_train, y_train)

    return modelo, scaler, enc_inter, enc_calidad, df

MODELO, SCALER, ENC_INTER, ENC_CALIDAD, DF_REF = entrenar_modelo()

RANGOS = {
    "horas_desarrollo":   (2, 10),
    "tareas_completadas": (1, 8),
    "bugs_resueltos":     (0, 6),
}

# ── Feedback ──────────────────────────────────────────────────────────────────
UMBRALES = {
    "horas_desarrollo":   {"bajo": 4, "alto": 7},
    "tareas_completadas": {"bajo": 2, "alto": 5},
    "bugs_resueltos":     {"bajo": 1, "alto": 4},
}

MENSAJES = {
    "horas_desarrollo": {
        "positivo": "Las horas de desarrollo superan el umbral esperado para el período.",
        "neutral":  "Las horas de desarrollo se encuentran dentro del rango habitual.",
        "negativo": "Las horas de desarrollo están por debajo de lo requerido.",
    },
    "tareas_completadas": {
        "positivo": "El número de tareas completadas refleja una carga de trabajo sostenida.",
        "neutral":  "Las tareas completadas son suficientes, aunque pueden mejorar.",
        "negativo": "El volumen de tareas completadas no alcanza el mínimo esperado.",
    },
    "bugs_resueltos": {
        "positivo": "La resolución de bugs indica atención sostenida a la calidad del código.",
        "neutral":  "Los bugs resueltos son aceptables para el ciclo actual.",
        "negativo": "La cantidad de bugs resueltos sugiere deuda técnica sin atender.",
    },
    "interacciones_equipo": {
        "altas":  "La frecuencia de interacción con el equipo contribuye a la cohesión del trabajo.",
        "medias": "Las interacciones con el equipo son funcionales, aunque podrían ampliarse.",
        "bajas":  "La baja interacción con el equipo puede afectar la coordinación del sprint.",
    },
    "calidad_commits": {
        "excelente":  "La calidad de los commits indica prácticas de desarrollo bien consolidadas.",
        "aceptable":  "Los commits cumplen el estándar mínimo del proyecto.",
        "deficiente": "La calidad de los commits requiere revisión antes del próximo ciclo.",
    },
}

def nivel_numerico(campo, valor):
    u = UMBRALES[campo]
    if valor >= u["alto"]:   return "positivo"
    elif valor >= u["bajo"]: return "neutral"
    else:                    return "negativo"

def generar_feedback(datos):
    fb = []
    for campo in ["horas_desarrollo", "tareas_completadas", "bugs_resueltos"]:
        nivel = nivel_numerico(campo, datos[campo])
        fb.append({"campo": campo.replace("_", " ").capitalize(),
                   "nivel": nivel, "mensaje": MENSAJES[campo][nivel]})
    for campo in ["interacciones_equipo", "calidad_commits"]:
        val = datos[campo]
        fb.append({
            "campo":   campo.replace("_", " ").capitalize(),
            "nivel":   "positivo" if val in ("altas", "excelente") else
                       ("neutral"  if val in ("medias", "aceptable") else "negativo"),
            "mensaje": MENSAJES[campo][val],
        })
    return fb


# ── Percentil ─────────────────────────────────────────────────────────────────
def calcular_percentil(campo, valor):
    return float(np.mean(DF_REF[campo] <= valor) * 100)


# ── Generación de gráficos ────────────────────────────────────────────────────
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=C_BG, edgecolor="none")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded

def b64_to_temp_image(b64_string, filename):
    import tempfile
    import os

    image_data = base64.b64decode(b64_string)

    temp_dir = tempfile.gettempdir()
    path = os.path.join(temp_dir, filename)

    with open(path, "wb") as f:
        f.write(image_data)

    return path


def color_nivel(nivel):
    return {"positivo": C_POS, "neutral": C_NEU, "negativo": C_NEG}[nivel]


def grafico_percentiles(datos, feedback):
    """Gráfico horizontal de percentiles para variables numéricas."""
    campos  = ["horas_desarrollo", "tareas_completadas", "bugs_resueltos"]
    labels  = ["Horas de desarrollo", "Tareas completadas", "Bugs resueltos"]
    valores = [calcular_percentil(c, datos[c]) for c in campos]
    niveles = [nivel_numerico(c, datos[c]) for c in campos]
    colores = [color_nivel(n) for n in niveles]

    fig, ax = plt.subplots(figsize=(7, 2.8), facecolor=C_BG)
    ax.set_facecolor(C_BG)

    y_pos = np.arange(len(campos))
    # fondo (100 %)
    ax.barh(y_pos, [100]*3, color=C_BORDER, height=0.45, zorder=1)
    # valor
    bars = ax.barh(y_pos, valores, color=colores, height=0.45, zorder=2)

    for i, (bar, val) in enumerate(zip(bars, valores)):
        ax.text(min(val + 2, 97), bar.get_y() + bar.get_height()/2,
                f"{val:.0f}°", va="center", ha="left",
                fontsize=8, color=C_TEXT,
                fontfamily="monospace")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5, color=C_TEXT)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Percentil respecto al dataset de referencia",
                  fontsize=7.5, color=C_MUTED)
    ax.tick_params(axis="x", labelsize=7.5, colors=C_MUTED)
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.set_tick_params(length=0)
    ax.set_title("Posición percentil — variables numéricas",
                 fontsize=9, color=C_MUTED, loc="left", pad=8)

    fig.tight_layout(pad=1.2)
    return fig_to_b64(fig)


def grafico_barras(datos):
    """Barras comparando el empleado vs. promedio del dataset."""
    campos   = ["horas_desarrollo", "tareas_completadas", "bugs_resueltos"]
    labels   = ["Horas", "Tareas", "Bugs"]
    emp_vals = [datos[c] for c in campos]
    ref_vals = [DF_REF[c].mean() for c in campos]

    x    = np.arange(len(campos))
    w    = 0.35

    fig, ax = plt.subplots(figsize=(7, 3.2), facecolor=C_BG)
    ax.set_facecolor(C_BG)

    b1 = ax.bar(x - w/2, emp_vals, w, color=C_BAR_EMP, label="Empleado",   zorder=2)
    b2 = ax.bar(x + w/2, ref_vals, w, color=C_BAR_REF, label="Promedio ref.", zorder=2)

    for bar in b1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .1,
                f"{bar.get_height():.1f}", ha="center", va="bottom",
                fontsize=8, color=C_TEXT, fontfamily="monospace")
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .1,
                f"{bar.get_height():.1f}", ha="center", va="bottom",
                fontsize=8, color=C_MUTED, fontfamily="monospace")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color=C_TEXT)
    ax.tick_params(axis="y", labelsize=7.5, colors=C_MUTED)
    ax.tick_params(axis="x", length=0)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(C_BORDER)
    ax.yaxis.set_tick_params(length=0)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=C_BORDER, linewidth=.6)

    leg = ax.legend(fontsize=8, frameon=False,
                    labelcolor=[C_TEXT, C_MUTED])
    ax.set_title("Métricas cuantitativas — empleado vs. promedio",
                 fontsize=9, color=C_MUTED, loc="left", pad=8)

    fig.tight_layout(pad=1.2)
    return fig_to_b64(fig)


def grafico_torta(datos, probabilidad):
    """Torta de distribución de cumplimiento + indicador de probabilidad."""
    cumple_pct    = round(len(DF_REF[DF_REF["cumple_daily"] == 1]) / len(DF_REF) * 100)
    no_cumple_pct = 100 - cumple_pct

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2), facecolor=C_BG)

    # — Torta izquierda: distribución del dataset —
    ax1 = axes[0]
    ax1.set_facecolor(C_BG)
    wedge_colors = [C_POS, C_NEG]
    wedges, texts, autotexts = ax1.pie(
        [cumple_pct, no_cumple_pct],
        labels=["Cumple", "No cumple"],
        colors=wedge_colors,
        autopct="%1.0f%%",
        startangle=90,
        wedgeprops={"linewidth": 1.5, "edgecolor": C_BG},
        textprops={"fontsize": 8, "color": C_TEXT},
        pctdistance=0.75,
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color(C_SURFACE)
        at.set_fontfamily("monospace")
    ax1.set_title("Distribución en dataset\nde referencia",
                  fontsize=8.5, color=C_MUTED, pad=6)

    # — Torta derecha: probabilidad del empleado —
    ax2 = axes[1]
    ax2.set_facecolor(C_BG)
    prob_color = C_POS if probabilidad >= 50 else C_NEG
    ax2.pie(
        [probabilidad, 100 - probabilidad],
        colors=[prob_color, C_BORDER],
        startangle=90,
        wedgeprops={"linewidth": 1.5, "edgecolor": C_BG},
    )
    ax2.text(0, 0, f"{probabilidad:.0f}%",
             ha="center", va="center",
             fontsize=18, color=prob_color,
             fontfamily="monospace", fontweight="bold")
    ax2.set_title("Probabilidad estimada\nde cumplimiento",
                  fontsize=8.5, color=C_MUTED, pad=6)

    fig.tight_layout(pad=1.2)
    return fig_to_b64(fig)


def grafico_radar(datos):
    """Gráfico de radar con las 3 métricas numéricas normalizadas 0-1."""
    campos  = ["horas_desarrollo", "tareas_completadas", "bugs_resueltos"]
    labels  = ["Horas", "Tareas", "Bugs"]
    N       = len(campos)

    # Normalizar entre min y max del rango del dataset
    norm = []
    for c in campos:
        lo, hi = RANGOS[c]
        norm.append((datos[c] - lo) / (hi - lo))

    norm_ref = []
    for c in campos:
        lo, hi = RANGOS[c]
        norm_ref.append((DF_REF[c].mean() - lo) / (hi - lo))

    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    norm   += norm[:1]
    norm_ref += norm_ref[:1]

    fig, ax = plt.subplots(figsize=(3.5, 3.5), subplot_kw={"polar": True},
                           facecolor=C_BG)
    ax.set_facecolor(C_BG)

    # Referencia (gris)
    ax.plot(angles, norm_ref, color=C_BORDER, linewidth=1.2, linestyle="--")
    ax.fill(angles, norm_ref, color=C_BORDER, alpha=0.25)

    # Empleado
    ax.plot(angles, norm, color=C_ACCENT, linewidth=1.8)
    ax.fill(angles, norm, color=C_ACCENT, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8.5, color=C_TEXT)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"],
                       fontsize=6.5, color=C_MUTED)
    ax.spines["polar"].set_color(C_BORDER)
    ax.grid(color=C_BORDER, linewidth=.6)
    ax.set_title("Perfil normalizado\ndel empleado",
                 fontsize=8.5, color=C_MUTED, pad=12)

    emp_patch = mpatches.Patch(color=C_ACCENT, label="Empleado")
    ref_patch = mpatches.Patch(color=C_BORDER, label="Promedio ref.")
    ax.legend(handles=[emp_patch, ref_patch], fontsize=7.5,
              loc="lower right", frameon=False,
              bbox_to_anchor=(1.25, -0.05))

    fig.tight_layout(pad=.8)
    return fig_to_b64(fig)

def generar_pdf_dashboard(datos, probabilidad, cumple,
                           feedback, graficos, percentiles):

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=1.2*cm,
        leftMargin=1.2*cm,
        topMargin=1.2*cm,
        bottomMargin=1.2*cm
    )

    styles = getSampleStyleSheet()
    elements = []

    title_style = styles["Heading1"]
    title_style.textColor = colors.HexColor("#1a1a18")

    subtitle_style = styles["BodyText"]
    subtitle_style.textColor = colors.HexColor("#6b6860")

    title = "Dashboard — Daily Predictor"
    subtitle = f"Probabilidad de cumplimiento: {probabilidad}%"

    elements.append(Paragraph(title, title_style))
    elements.append(Paragraph(subtitle, subtitle_style))
    elements.append(Spacer(1, 0.5*cm))

    # Convertir imágenes
    img_percentiles = b64_to_temp_image(graficos["percentiles"], "percentiles.png")
    img_barras      = b64_to_temp_image(graficos["barras"], "barras.png")
    img_radar       = b64_to_temp_image(graficos["radar"], "radar.png")
    img_torta       = b64_to_temp_image(graficos["torta"], "torta.png")

    # Imágenes
    percentiles_img = Image(img_percentiles, width=24*cm, height=6*cm)
    barras_img      = Image(img_barras, width=11*cm, height=5*cm)
    radar_img       = Image(img_radar, width=8*cm, height=5*cm)
    torta_img       = Image(img_torta, width=24*cm, height=6*cm)

    elements.append(percentiles_img)
    elements.append(Spacer(1, 0.4*cm))

    table = Table([
        [barras_img, radar_img]
    ], colWidths=[12*cm, 10*cm])

    table.setStyle(TableStyle([
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ]))

    elements.append(table)
    elements.append(Spacer(1, 0.4*cm))
    elements.append(torta_img)

    elements.append(Spacer(1, 0.6*cm))

    # Tabla de datos
    table_data = [
        ["Métrica", "Valor"],
        ["Horas desarrollo", str(datos["horas_desarrollo"])],
        ["Tareas completadas", str(datos["tareas_completadas"])],
        ["Bugs resueltos", str(datos["bugs_resueltos"])],
        ["Interacciones", datos["interacciones_equipo"]],
        ["Calidad commits", datos["calidad_commits"]],
    ]

    data_table = Table(table_data, colWidths=[8*cm, 8*cm])

    data_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1a1a18")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#d8d5ce")),
        ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#f5f4f0")),
    ]))

    elements.append(data_table)

    doc.build(elements)

    buffer.seek(0)
    return buffer


# ── Rutas ─────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predecir", methods=["POST"])
def predecir():
    datos = {
        "horas_desarrollo":     float(request.form["horas_desarrollo"]),
        "tareas_completadas":   float(request.form["tareas_completadas"]),
        "bugs_resueltos":       float(request.form["bugs_resueltos"]),
        "interacciones_equipo": request.form["interacciones_equipo"],
        "calidad_commits":      request.form["calidad_commits"],
    }

    inter_enc   = ENC_INTER.transform([datos["interacciones_equipo"]])[0]
    calidad_enc = ENC_CALIDAD.transform([datos["calidad_commits"]])[0]

    X = pd.DataFrame([[
        datos["horas_desarrollo"], datos["tareas_completadas"],
        datos["bugs_resueltos"],   inter_enc, calidad_enc,
    ]], columns=["horas_desarrollo", "tareas_completadas", "bugs_resueltos",
                 "interacciones_equipo_encoded", "calidad_commits_encoded"])

    X_scaled     = SCALER.transform(X)
    prediccion   = MODELO.predict(X_scaled)[0]
    probabilidad = round(MODELO.predict_proba(X_scaled)[0][1] * 100, 1)
    feedback     = generar_feedback(datos)

    graficos = {
        "percentiles": grafico_percentiles(datos, feedback),
        "barras":      grafico_barras(datos),
        "torta":       grafico_torta(datos, probabilidad),
        "radar":       grafico_radar(datos),
    }

    percentiles = {
        c: round(calcular_percentil(c, datos[c]), 1)
        for c in ["horas_desarrollo", "tareas_completadas", "bugs_resueltos"]
    }

    return render_template(
        "result.html",
        cumple=bool(prediccion),
        probabilidad=probabilidad,
        feedback=feedback,
        datos=datos,
        graficos=graficos,
        percentiles=percentiles,
    )

@app.route("/descargar_pdf", methods=["POST"])
def descargar_pdf():

    datos = {
        "horas_desarrollo": float(request.form["horas_desarrollo"]),
        "tareas_completadas": float(request.form["tareas_completadas"]),
        "bugs_resueltos": float(request.form["bugs_resueltos"]),
        "interacciones_equipo": request.form["interacciones_equipo"],
        "calidad_commits": request.form["calidad_commits"],
    }

    nombre_pdf = request.form.get("nombre_pdf", "dashboard_daily")

    inter_enc = ENC_INTER.transform([datos["interacciones_equipo"]])[0]
    calidad_enc = ENC_CALIDAD.transform([datos["calidad_commits"]])[0]

    X = pd.DataFrame([[
        datos["horas_desarrollo"],
        datos["tareas_completadas"],
        datos["bugs_resueltos"],
        inter_enc,
        calidad_enc,
    ]], columns=[
        "horas_desarrollo",
        "tareas_completadas",
        "bugs_resueltos",
        "interacciones_equipo_encoded",
        "calidad_commits_encoded"
    ])

    X_scaled = SCALER.transform(X)

    prediccion = MODELO.predict(X_scaled)[0]
    probabilidad = round(MODELO.predict_proba(X_scaled)[0][1] * 100, 1)

    feedback = generar_feedback(datos)

    graficos = {
        "percentiles": grafico_percentiles(datos, feedback),
        "barras": grafico_barras(datos),
        "torta": grafico_torta(datos, probabilidad),
        "radar": grafico_radar(datos),
    }

    percentiles = {
        c: round(calcular_percentil(c, datos[c]), 1)
        for c in [
            "horas_desarrollo",
            "tareas_completadas",
            "bugs_resueltos"
        ]
    }

    pdf_buffer = generar_pdf_dashboard(
        datos,
        probabilidad,
        prediccion,
        feedback,
        graficos,
        percentiles
    )

    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f"{nombre_pdf}.pdf",
        mimetype="application/pdf"
    )

if __name__ == "__main__":
    app.run(debug=True)
