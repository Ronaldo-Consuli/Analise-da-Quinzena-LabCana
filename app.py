from base64 import b64encode
import json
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


def grafico(tabela, nome):
    ix, iy = ENSAIOS[nome]
    pares = tabela.iloc[:, [ix, iy]].apply(
        lambda coluna: pd.to_numeric(coluna.astype("string").str.replace(",", ".", regex=False),
                                     errors="coerce")
    ).replace([np.inf, -np.inf], np.nan).dropna()
    x, y = pares.to_numpy(dtype=float).T
    fig = Figure(figsize=(6.4, 4.7), facecolor="white")
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.14, top=0.80)
    ax = fig.subplots()
    ax.scatter(x, y, s=18, color=AZUL, alpha=0.72, linewidths=0)
    r2 = "indefinido"
    if len(x) >= 2 and np.ptp(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        extremos = np.array([x.min(), x.max()])
        ax.plot(extremos, slope * extremos + intercept, color=VERDE, linewidth=2)
        r2 = decimal(np.corrcoef(x, y)[0, 1] ** 2) if np.ptp(y) > 0 else "indefinido"
    fig.text(0.04, 0.94, nome, ha="left", va="center", fontsize=21,
             color=MARINHO, fontweight="bold")
    fig.text(0.96, 0.94, f"R²  {r2}", ha="right", va="center", fontsize=16,
             color=MARINHO, fontweight="bold")
    ax.set_xlabel(str(tabela.columns[ix]).strip())
    ax.set_ylabel(str(tabela.columns[iy]).strip())
    ax.grid(color="#E0E5EA", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#CBD3DC")
    return fig


TITULO = "Análise do desempenho dos NIRs"
CABECALHO = f'<header class="cabecalho"><h1>{TITULO}</h1><p>Laboratório de Cana</p></header>'
SECAO = '<h2 class="secao">Análise de correlação</h2>'
ESTILO = """
.cabecalho {background:linear-gradient(118deg,#00983A,#004881 64%,#083050);
color:white;border-radius:12px;padding:22px 28px;margin-bottom:18px}
.cabecalho h1 {color:white;font:700 30px Arial;margin:0;padding:0}
.cabecalho p {color:white;font:18px Arial;margin:6px 0 0}
h2.secao {text-align:center;font:600 24px Arial;color:#143257;margin:18px 0}
"""


def montar_paineis(conteudo):
    """Gera os cartões com o ensaio à esquerda e o R² à direita."""
    paineis = {}
    avisos = []
    with pd.ExcelFile(BytesIO(conteudo), engine="openpyxl") as livro:
        for aba in livro.sheet_names:
            if "".join(aba.casefold().split()) not in {"nircp1", "nircp2", "nircaldo"}:
                continue
            try:
                tabela = preparar_aba(livro.parse(aba))
            except ValueError as erro:
                avisos.append(f"{aba}: {erro}")
                continue
            if tabela.empty:
                avisos.append(f"{aba}: sem registros com quinzena preenchida.")
                continue
            paineis[aba] = {}
            for periodo, bloco in tabela.groupby(tabela.columns[1], sort=False):
                imagens = {}
                for nome in ENSAIOS:
                    figura = grafico(bloco, nome)
                    imagem = BytesIO()
                    figura.savefig(imagem, format="png", dpi=120)
                    imagens[nome] = b64encode(imagem.getvalue()).decode("ascii")
                paineis[aba][periodo] = imagens
    return paineis, avisos


def relatorio_html(paineis, aba, quinzena):
    dados = json.dumps([paineis, aba, quinzena], ensure_ascii=False).replace("<", r"\u003c")
    return f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITULO}</title>
<style>{ESTILO}
* {{box-sizing:border-box}} body {{margin:auto;padding:24px;max-width:1600px;
background:#E9EDF1;font-family:Arial,sans-serif;color:#143257}}
.filtros,main {{display:grid;gap:12px}} .filtros {{grid-template-columns:1fr 1fr}}
select {{display:block;width:100%;padding:9px;margin-top:5px;color:#143257;
background:white;border:1px solid #cbd3dc;border-radius:6px}}
main {{grid-template-columns:repeat(3,minmax(0,1fr))}}
img {{width:100%;border-radius:10px;border:1px solid #E0E5EA}}
@media(max-width:760px) {{main,.filtros {{grid-template-columns:1fr}}}}
</style></head><body>{CABECALHO}
<div class="filtros"><label>Aba da planilha<select id="aba"></select></label>
<label>Quinzena<select id="periodo"></select></label></div>{SECAO}<main></main>
<script type="application/json" id="dados">{dados}</script>""" + """
<script>
const [paineis, abaInicial, quinzenaInicial] = JSON.parse(document.querySelector('#dados').textContent);
const aba = document.querySelector('#aba');
const periodo = document.querySelector('#periodo');
function opcoes(campo, valores) {
  campo.replaceChildren(...valores.map(valor => new Option(valor, valor)));
}
function mostrar() {
  const imagens = Object.entries(paineis[aba.value][periodo.value]).map(([nome, png]) => {
    const img = new Image();
    img.alt = nome + ' — Convencional X Nir';
    img.src = 'data:image/png;base64,' + png;
    return img;
  });
  document.querySelector('main').replaceChildren(...imagens);
}
function trocarAba(preferida) {
  const periodos = Object.keys(paineis[aba.value]);
  opcoes(periodo, periodos);
  if (periodos.includes(preferida)) periodo.value = preferida;
  mostrar();
}
opcoes(aba, Object.keys(paineis));
aba.value = abaInicial;
trocarAba(quinzenaInicial);
aba.onchange = () => trocarAba(periodo.value);
periodo.onchange = mostrar;
</script></body></html>"""


def main():
    import streamlit as st
    from base64 import b64decode

    st.set_page_config(page_title=TITULO, layout="wide")
    css = """
    [data-testid="stImage"] img {border-radius:12px;border:1px solid #D9E2E8}
    .stApp {background:#E9EDF1;color:#143257;font-family:Arial,sans-serif}
    [data-testid="stDownloadButton"] button,[data-testid="stDownloadButton"] a {
      width:100%;min-height:48px;border:0;border-radius:7px;
      background:#143257;color:white;font-weight:600}
    [data-testid="stDownloadButton"] button:hover {background:#004881;color:white}
    """
    st.markdown(f"<style>{ESTILO}{css}</style>{CABECALHO}", unsafe_allow_html=True)
    arquivo = st.sidebar.file_uploader("Importar planilha Excel", type=["xlsx"])
    if arquivo is None:
        st.info("Importe a planilha na barra lateral para visualizar os gráficos.")
        return
    try:
        carregar = st.cache_data(show_spinner="Preparando os gráficos…", max_entries=3)(montar_paineis)
        paineis, avisos = carregar(arquivo.getvalue())
    except (ValueError, OSError, BadZipFile, KeyError) as erro:
        st.error(f"Não foi possível ler a planilha. {erro}")
        return
    for aviso in avisos:
        st.warning(aviso)
    if not paineis:
        st.error("Nenhuma aba válida disponível. Confira NIR CP1, NIR CP2 ou NIR Caldo.")
        return
    esquerda, direita = st.columns(2)
    aba = esquerda.selectbox("Aba da planilha", list(paineis))
    quinzena = direita.selectbox("Quinzena", list(paineis[aba]))
    st.markdown(SECAO, unsafe_allow_html=True)
    for coluna, png in zip(st.columns(3), paineis[aba][quinzena].values()):
        with coluna:
            st.image(b64decode(png), use_container_width=True)
    with st.container(border=True):
        st.markdown("**Exportação**")
        st.caption("Baixe um HTML interativo com filtros de aba e quinzena.")
        st.download_button("Baixar relatório (HTML)", relatorio_html(paineis, aba, quinzena),
                           file_name="desempenho_nirs.html", mime="text/html",
                           use_container_width=True)


if __name__ == "__main__":
    main()
