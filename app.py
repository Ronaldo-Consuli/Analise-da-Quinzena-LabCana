from base64 import b64encode
from html import escape
from io import BytesIO
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

AZUL = "#004881"
VERDE = "#00983A"
MARINHO = "#143257"
ENSAIOS = {"Brix": (3, 9), "Pol": (6, 10), "Fibra": (8, 11)}


def decimal(valor):
    return f"{valor:.4f}".replace(".", ",")


def preparar_aba(tabela):
    if tabela.shape[1] < 12:
        raise ValueError("A aba precisa conter as colunas A até L do modelo.")
    esperados = {1: "Quinzena"}
    for nome, (x, y) in ENSAIOS.items():
        esperados[x] = f"{nome} % Convencional"
        esperados[y] = f"{nome} % Nir"
    for pos, esperado in esperados.items():
        recebido = " ".join(str(tabela.columns[pos]).split())
        if recebido.casefold() != esperado.casefold():
            raise ValueError(f"Confira a coluna {chr(65 + pos)}. Cabeçalho esperado: {esperado}.")
    tabela = tabela.copy()
    periodo = tabela.columns[1]
    tabela[periodo] = tabela[periodo].astype("string").str.strip()
    return tabela.loc[tabela[periodo].notna() & tabela[periodo].ne("")]


def grafico(tabela, nome, aba):
    ix, iy = ENSAIOS[nome]
    pares = tabela.iloc[:, [ix, iy]].apply(
        lambda coluna: pd.to_numeric(coluna.astype("string").str.replace(",", ".", regex=False),
                                     errors="coerce")
    ).replace([np.inf, -np.inf], np.nan).dropna()
    x, y = pares.to_numpy(dtype=float).T
    fig = Figure(figsize=(5.6, 4.2), facecolor="white", layout="constrained")
    ax = fig.subplots()
    ax.scatter(x, y, s=18, color=AZUL, alpha=0.72, linewidths=0)
    resumo = "Ajuste indisponível"
    if len(x) >= 2 and np.ptp(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        extremos = np.array([x.min(), x.max()])
        ax.plot(extremos, slope * extremos + intercept, color=VERDE, linewidth=2)
        r2 = decimal(np.corrcoef(x, y)[0, 1] ** 2) if np.ptp(y) > 0 else "indefinido"
        sinal = "+" if intercept >= 0 else "−"
        resumo = f"y = {decimal(slope)}x {sinal} {decimal(abs(intercept))}     R² = {r2}"
    fig.suptitle(f"{nome} % Convencional × {nome} % NIR\n{aba}", fontsize=14,
                 color=MARINHO, fontweight="bold", wrap=True)
    ax.set_title(f"{resumo}\n{len(x)} pares válidos", fontsize=10, color=MARINHO, pad=8)
    ax.set_xlabel(str(tabela.columns[ix]).strip())
    ax.set_ylabel(str(tabela.columns[iy]).strip())
    ax.grid(color="#E0E5EA", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#CBD3DC")
    return fig


def relatorio_html(aba, quinzena, imagens):
    cartoes = []
    for nome, png in imagens.items():
        dados = b64encode(png).decode("ascii")
        cartoes.append(f'<img alt="Correlação de {nome}" src="data:image/png;base64,{dados}">')
    return f"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Correlação entre métodos | {escape(aba)}</title>
<style>
* {{box-sizing:border-box}}
body {{margin:0 auto;padding:24px;max-width:1600px;background:#E9EDF1;
font-family:Arial,sans-serif;color:#143257}}
header {{background:linear-gradient(118deg,#00983A,#004881 64%,#083050);
color:white;border-radius:12px;padding:20px 26px}}
h1 {{margin:0;font-size:26px}}
main {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:16px}}
img {{display:block;width:100%;border:1px solid #E0E5EA;border-radius:10px}}
@media(max-width:760px) {{main {{grid-template-columns:1fr}}}}
</style></head><body><header><h1>Correlação entre métodos</h1>
<p>Aba: {escape(aba)} · Quinzena: {escape(quinzena)}</p></header>
<main>{''.join(cartoes)}</main></body></html>"""


def main():
    import streamlit as st

    st.set_page_config(page_title="Correlação • NIR", layout="wide")
    st.markdown("""
    <style>
    .stApp {background:#E9EDF1;font-family:Arial,Helvetica,sans-serif}
    .cabecalho {background:linear-gradient(118deg,#00983A,#004881 64%,#083050);
      border-radius:12px;padding:22px 28px;margin-bottom:18px}
    .cabecalho h1 {color:white;font:700 30px Arial;margin:0;padding:0}
    </style><div class="cabecalho"><h1>Correlação entre métodos</h1></div>
    """, unsafe_allow_html=True)
    arquivo = st.sidebar.file_uploader("Carregar planilha Excel", type=["xlsx"])
    if arquivo is None:
        st.info("Carregue a planilha na barra lateral para visualizar as correlações.")
        return
    try:
        with pd.ExcelFile(BytesIO(arquivo.getvalue()), engine="openpyxl") as livro:
            esquerda, direita = st.columns(2)
            abas = [nome for nome in livro.sheet_names
                    if "".join(nome.casefold().split()) in {"nircp1", "nircp2", "nircaldo"}]
            if not abas:
                st.error("A planilha precisa conter uma das abas: NIR CP1, NIR CP2 ou NIR Caldo.")
                return
            aba = esquerda.selectbox("Aba da planilha", abas)
            tabela = preparar_aba(livro.parse(aba))
    except (ValueError, OSError, BadZipFile, KeyError) as erro:
        st.error(f"Não foi possível ler a planilha. {erro}")
        return
    periodos = tabela.iloc[:, 1]
    if tabela.empty:
        st.info("A aba selecionada está sem registros com quinzena preenchida.")
        return
    quinzena = direita.selectbox("Quinzena", periodos.unique().tolist())
    selecionados = tabela.loc[periodos == quinzena]
    imagens = {}
    for coluna, nome in zip(st.columns(3), ENSAIOS):
        with coluna.container(border=True):
            figura = grafico(selecionados, nome, aba)
            imagem = BytesIO()
            figura.savefig(imagem, format="png", dpi=160)
            imagens[nome] = imagem.getvalue()
            st.image(imagens[nome], use_container_width=True)
    st.download_button(
        "Baixar HTML",
        data=relatorio_html(aba, quinzena, imagens).encode("utf-8"),
        file_name=f"correlacao_{aba.replace(' ', '_')}.html",
        mime="text/html",
    )


if __name__ == "__main__":
    main()
