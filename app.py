
import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO

st.set_page_config(
    page_title="Calculadora CLV",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Calculadora de Customer Lifetime Value")
st.write(
    "Sube un archivo CSV de transacciones o usa datos de ejemplo para estimar CLV por cliente y segmento."
)

# -----------------------------
# Funciones auxiliares
# -----------------------------

def generar_datos_ejemplo(seed=42):
    np.random.seed(seed)

    segmentos = {
        "Premium": {"clientes": 80, "frecuencia": 8, "ticket": 180000},
        "Regular": {"clientes": 170, "frecuencia": 5, "ticket": 95000},
        "Ocasional": {"clientes": 250, "frecuencia": 2, "ticket": 52000},
    }

    filas = []
    fecha_inicio = pd.Timestamp("2024-01-01")
    dias = 730

    for segmento, params in segmentos.items():
        for i in range(params["clientes"]):
            customer_id = f"{segmento[:3].upper()}-{i+1:04d}"
            n_compras = max(1, int(np.random.normal(params["frecuencia"], params["frecuencia"] / 3)))

            for _ in range(n_compras):
                fecha = fecha_inicio + pd.Timedelta(days=int(np.random.randint(0, dias)))
                monto = max(5000, np.random.normal(params["ticket"], params["ticket"] * 0.25))

                filas.append({
                    "customer_id": customer_id,
                    "transaction_date": fecha,
                    "transaction_value": monto,
                    "segment": segmento
                })

    return pd.DataFrame(filas)


def validar_datos(df):
    columnas_obligatorias = ["customer_id", "transaction_date", "transaction_value"]
    faltantes = [c for c in columnas_obligatorias if c not in df.columns]

    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias: {', '.join(faltantes)}")

    df = df.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
    df["transaction_value"] = pd.to_numeric(df["transaction_value"], errors="coerce")

    if df["transaction_date"].isna().any():
        raise ValueError("Hay fechas inválidas en transaction_date.")

    if df["transaction_value"].isna().any():
        raise ValueError("Hay valores inválidos en transaction_value.")

    if "segment" not in df.columns:
        df["segment"] = "Sin segmento"

    return df


def calcular_clv(df, horizonte_anios, margen, tasa_descuento, sensibilidad_inactividad):
    df = validar_datos(df)

    fecha_analisis = df["transaction_date"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("customer_id")
        .agg(
            first_purchase=("transaction_date", "min"),
            last_purchase=("transaction_date", "max"),
            frequency=("transaction_date", "count"),
            avg_ticket=("transaction_value", "mean"),
            segment=("segment", "first")
        )
        .reset_index()
    )

    rfm["dias_observados"] = (fecha_analisis - rfm["first_purchase"]).dt.days.clip(lower=1)
    rfm["dias_desde_ultima_compra"] = (fecha_analisis - rfm["last_purchase"]).dt.days.clip(lower=0)

    rfm["tasa_compra_anual"] = (rfm["frequency"] / rfm["dias_observados"]) * 365
    rfm["compras_esperadas"] = rfm["tasa_compra_anual"] * horizonte_anios

    rfm["probabilidad_activo"] = np.exp(
        -sensibilidad_inactividad * (rfm["dias_desde_ultima_compra"] / 365)
    )

    factor_descuento = 1 / ((1 + tasa_descuento) ** horizonte_anios) if tasa_descuento > 0 else 1

    rfm["clv"] = (
        rfm["compras_esperadas"]
        * rfm["probabilidad_activo"]
        * rfm["avg_ticket"]
        * margen
        * factor_descuento
    )

    return rfm.sort_values("clv", ascending=False)


def formato_clp(x):
    return f"${x:,.0f}".replace(",", ".")


# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.header("Supuestos del modelo")

horizonte_anios = st.sidebar.number_input(
    "Horizonte CLV, años",
    min_value=0.25,
    max_value=10.0,
    value=1.0,
    step=0.25
)

margen = st.sidebar.slider(
    "Margen bruto",
    min_value=0.0,
    max_value=1.0,
    value=0.35,
    step=0.01
)

tasa_descuento = st.sidebar.slider(
    "Tasa de descuento anual",
    min_value=0.0,
    max_value=1.0,
    value=0.10,
    step=0.01
)

sensibilidad_inactividad = st.sidebar.slider(
    "Sensibilidad a inactividad",
    min_value=0.1,
    max_value=5.0,
    value=2.0,
    step=0.1
)

st.sidebar.markdown("---")
st.sidebar.write("CSV esperado:")
st.sidebar.code(
    "customer_id,transaction_date,transaction_value,segment\n"
    "C001,2025-01-10,150000,Premium"
)

# -----------------------------
# Carga de datos
# -----------------------------

opcion = st.radio(
    "Selecciona origen de datos",
    ["Usar datos de ejemplo", "Subir CSV"],
    horizontal=True
)

df = None

if opcion == "Usar datos de ejemplo":
    df = generar_datos_ejemplo()
else:
    archivo = st.file_uploader("Sube un archivo CSV", type=["csv"])

    if archivo is not None:
        df = pd.read_csv(archivo)

if df is not None:
    st.subheader("Vista previa de datos")
    st.dataframe(df.head(10), use_container_width=True)

    try:
        resultados = calcular_clv(
            df,
            horizonte_anios=horizonte_anios,
            margen=margen,
            tasa_descuento=tasa_descuento,
            sensibilidad_inactividad=sensibilidad_inactividad
        )

        total_clientes = len(resultados)
        clv_total = resultados["clv"].sum()
        clv_promedio = resultados["clv"].mean()
        clientes_activos = (resultados["probabilidad_activo"] >= 0.5).sum()

        st.subheader("Resumen ejecutivo")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Clientes", f"{total_clientes:,.0f}".replace(",", "."))
        col2.metric("CLV total", formato_clp(clv_total))
        col3.metric("CLV promedio", formato_clp(clv_promedio))
        col4.metric("Clientes activos estimados", f"{clientes_activos:,.0f}".replace(",", "."))

        st.subheader("CLV por segmento")

        resumen_segmento = (
            resultados.groupby("segment")
            .agg(
                clientes=("customer_id", "count"),
                clv_total=("clv", "sum"),
                clv_promedio=("clv", "mean"),
                compras_esperadas=("compras_esperadas", "mean"),
                probabilidad_activo=("probabilidad_activo", "mean")
            )
            .reset_index()
            .sort_values("clv_total", ascending=False)
        )

        st.dataframe(
            resumen_segmento.style.format({
                "clv_total": "${:,.0f}",
                "clv_promedio": "${:,.0f}",
                "compras_esperadas": "{:.2f}",
                "probabilidad_activo": "{:.1%}"
            }),
            use_container_width=True
        )

        st.subheader("Top clientes por CLV")

        tabla_top = resultados[[
            "customer_id",
            "segment",
            "frequency",
            "dias_desde_ultima_compra",
            "avg_ticket",
            "compras_esperadas",
            "probabilidad_activo",
            "clv"
        ]].head(20)

        st.dataframe(
            tabla_top.style.format({
                "avg_ticket": "${:,.0f}",
                "compras_esperadas": "{:.2f}",
                "probabilidad_activo": "{:.1%}",
                "clv": "${:,.0f}"
            }),
            use_container_width=True
        )

        csv_export = resultados.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Descargar resultados CSV",
            data=csv_export,
            file_name="resultados_clv.csv",
            mime="text/csv"
        )

        st.caption(
            "Nota: esta versión usa una aproximación simple basada en frecuencia histórica, ticket promedio, margen, "
            "descuento e inactividad. Para una versión estadística avanzada se puede implementar BG/NBD y Gamma-Gamma."
        )

    except Exception as e:
        st.error(str(e))
else:
    st.info("Carga un CSV o usa los datos de ejemplo para comenzar.")
