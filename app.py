from base64 import b64encode
import json
from io import BytesIO
from itertools import chain
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

AZUL = "#004881"
VERDE = "#00983A"
MARINHO = "#143257"
ENSAIOS = {"Brix": (3, 9), "Pol": (6, 10), "Fibra": (8, 11)}


COLUNAS_DIFERENCA = {"Brix": 12, "Pol": 13, "Fibra": 14}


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
    estilizar_eixos(ax)
    return fig


def estilizar_eixos(ax):
    ax.grid(color="#E0E5EA", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#CBD3DC")



def valores_diferenca(tabela, nome):
    coluna = COLUNAS_DIFERENCA[nome]
    valores = np.full(len(tabela), np.nan)
    if coluna < tabela.shape[1]:
        dados = tabela.iloc[:, coluna].astype("string").str.strip().str.replace(",", ".", regex=False)
        valores = pd.to_numeric(dados, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        valores[~np.isfinite(valores)] = np.nan
    return valores


def serie_temporal(tabela, nome):
    coluna = COLUNAS_DIFERENCA[nome]
    fig = Figure(figsize=(6.4, 4.7), facecolor="white")
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.29, top=0.80)
    fig.text(0.04, 0.94, nome, va="center", fontsize=21, color=MARINHO, fontweight="bold")
    ax = fig.subplots()
    estilizar_eixos(ax)
    ax.set_xlabel("Índice da amostra")
    ax.set_ylabel(f"Diferença {nome} (%)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    valores = valores_diferenca(tabela, nome)
    validos = valores[np.isfinite(valores)]
    if not validos.size:
        aviso = "Sem diferenças válidas" if coluna < tabela.shape[1] else f"Coluna {chr(65 + coluna)} ausente"
        ax.text(0.5, 0.5, aviso, transform=ax.transAxes, ha="center", color=MARINHO)
        ax.set_xticks([])
        ax.set_yticks([])
        return fig
    indice = np.arange(1, len(valores) + 1)
    ax.axhline(0, color="#A84242", linestyle="--", linewidth=1)
    ax.plot(indice, valores, color=AZUL, linewidth=0.85, marker="o", markersize=2.8)
    ax.set_xlim(0.5, len(valores) + 0.5)
    fig.text(0.96, 0.94, f"n = {validos.size}", ha="right", va="center",
             fontsize=16, color=MARINHO, fontweight="bold")
    for x, sinal, quantidade in zip((0.19, 0.5, 0.81), ("< 0", "> 0", "= 0"),
                                    ((validos < 0).sum(), (validos > 0).sum(), (validos == 0).sum())):
        percentual = f"{100 * quantidade / validos.size:.1f}%".replace(".", ",")
        fig.text(x, 0.115, f"Diferenças {sinal}", ha="center", color=MARINHO, fontsize=11)
        fig.text(x, 0.045, percentual, ha="center", color=AZUL, fontsize=15, fontweight="bold")
    return fig


def histograma(tabela, nome):
    valores = valores_diferenca(tabela, nome)
    validos = valores[np.isfinite(valores)]
    fig = Figure(figsize=(6.4, 4.7), facecolor="white")
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.14, top=0.80)
    fig.text(0.04, 0.94, nome, va="center", fontsize=21, color=MARINHO, fontweight="bold")
    fig.text(0.96, 0.94, f"n = {validos.size}", ha="right", va="center",
             fontsize=16, color=MARINHO, fontweight="bold")
    ax = fig.subplots()
    estilizar_eixos(ax)
    ax.set_xlabel(f"Diferença {nome} (%)")
    ax.set_ylabel("Frequência")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if validos.size:
        classes = min(30, int(np.ceil(np.sqrt(validos.size))))
        ax.hist(validos, bins=classes, color="#80A8CF", edgecolor=AZUL, linewidth=0.7)
        ax.axvline(0, color="#A84242", linestyle="--", linewidth=1.5)
    else:
        coluna = COLUNAS_DIFERENCA[nome]
        aviso = "Sem diferenças válidas" if coluna < tabela.shape[1] else f"Coluna {chr(65 + coluna)} ausente"
        ax.text(0.5, 0.5, aviso, transform=ax.transAxes, ha="center", color=MARINHO)
        ax.set_xticks([])
        ax.set_yticks([])
    return fig


LIMITES = {"Brix": 0.6, "Pol": 0.6, "Fibra": 0.7}


def carta_controle(tabela, nome):
    valores = valores_diferenca(tabela, nome)
    validos = valores[np.isfinite(valores)]
    limite = LIMITES[nome]
    fig = Figure(figsize=(6.4, 4.7), facecolor="white")
    fig.subplots_adjust(left=0.14, right=0.83, bottom=0.25, top=0.80)
    fig.text(0.04, 0.94, nome, va="center", fontsize=21, color=MARINHO, fontweight="bold")
    fig.text(0.96, 0.94, f"n = {validos.size}", ha="right", va="center",
             fontsize=16, color=MARINHO, fontweight="bold")
    ax = fig.subplots()
    estilizar_eixos(ax)
    ax.set_xlabel("Índice da amostra")
    ax.set_ylabel(f"Diferença {nome} (%)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    if not validos.size:
        coluna = COLUNAS_DIFERENCA[nome]
        aviso = "Sem diferenças válidas" if coluna < tabela.shape[1] else f"Coluna {chr(65 + coluna)} ausente"
        ax.text(0.5, 0.5, aviso, transform=ax.transAxes, ha="center", color=MARINHO)
        ax.set_xticks([])
        ax.set_yticks([])
        return fig
    for nivel, sigla in ((limite, "LS"), (-limite, "LI")):
        ax.axhline(nivel, color="#A84242", linewidth=1.2)
        rotulo = f"{sigla} {nivel:+.1f}".replace(".", ",")
        ax.text(1.015, nivel, rotulo, transform=ax.get_yaxis_transform(),
                va="center", fontsize=10, color="#A84242")
    ax.axhline(validos.mean(), color=VERDE, linestyle="--", linewidth=1)
    ax.plot(np.arange(1, len(valores) + 1), valores, color=AZUL, linewidth=0.85,
            marker="o", markersize=2.8)
    ax.set_xlim(0.5, len(valores) + 0.5)
    dentro = np.count_nonzero(np.abs(validos) <= limite)
    percentual = f"{100 * dentro / validos.size:.1f}%".replace(".", ",")
    fig.text(0.5, 0.055, f"Dentro dos limites: {percentual} ({dentro} de {validos.size})",
             ha="center", fontsize=14, color=MARINHO, fontweight="bold")
    return fig


TITULO = "Análise do desempenho dos NIRs"
CABECALHO = f'<header class="cabecalho"><h1>{TITULO}</h1><p>Laboratório de Cana</p></header>'
SECAO = '<h2 class="secao">Análise de correlação</h2>'
SECAO_SERIES = '<h2 class="secao">Séries temporais das diferenças</h2>'
SECAO_HISTOGRAMAS = '<h2 class="secao">Histogramas das diferenças</h2>'
SECAO_CARTAS = '<h2 class="secao">Cartas de controle das diferenças</h2>'
ESTILO = """
.cabecalho {background:linear-gradient(118deg,#00983A,#004881 64%,#083050);
color:white;border-radius:12px;padding:22px 28px;margin-bottom:18px}
.cabecalho h1 {color:white;font:700 30px Arial;margin:0;padding:0}
.cabecalho p {color:white;font:18px Arial;margin:6px 0 0}
h2.secao {text-align:center;font:600 24px Arial;color:#143257;margin:18px 0}
"""


def montar_paineis(conteudo):
    """Gera os gráficos por aba e quinzena, incluindo a porcentagem dentro dos limites."""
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
            quinzenas = tabela.groupby(tabela.columns[1], sort=False)
            for periodo, bloco in chain(quinzenas, [("", tabela)]):
                grupos = {}
                for chave, desenhar in (("correlacao", grafico), ("series", serie_temporal), ("histogramas", histograma),
                                        ("cartas", carta_controle)):
                    imagens = {}
                    for nome in ENSAIOS:
                        figura = desenhar(bloco, nome)
                        imagem = BytesIO()
                        figura.savefig(imagem, format="png", dpi=120)
                        imagens[nome] = b64encode(imagem.getvalue()).decode("ascii")
                    grupos[chave] = imagens
                paineis[aba][periodo] = grupos
    return paineis, avisos


def relatorio_html(paineis, aba, quinzena):
    dados = json.dumps([paineis, aba, quinzena], ensure_ascii=False).replace("<", r"\u003c")
    return f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITULO}</title>
<style>{ESTILO}
* {{box-sizing:border-box}} body {{margin:auto;padding:24px;max-width:1600px;
background:#E9EDF1;font-family:Arial,sans-serif;color:#143257}}
.filtros,.graficos {{display:grid;gap:12px}} .filtros {{grid-template-columns:1fr 1fr}}
select {{display:block;width:100%;padding:9px;margin-top:5px;color:#143257;
background:white;border:1px solid #cbd3dc;border-radius:6px}}
.graficos {{grid-template-columns:repeat(3,minmax(0,1fr))}}
img {{width:100%;border-radius:10px;border:1px solid #E0E5EA}}
@media(max-width:760px) {{.graficos,.filtros {{grid-template-columns:1fr}}}}
</style></head><body>{CABECALHO}
<div class="filtros"><label>Aba da planilha<select id="aba"></select></label>
<label>Período<select id="periodo"></select></label></div><main>{SECAO}<div class="graficos" id="correlacao"></div>
{SECAO_SERIES}<div class="graficos" id="series"></div>
{SECAO_HISTOGRAMAS}<div class="graficos" id="histogramas"></div>
{SECAO_CARTAS}<div class="graficos" id="cartas"></div></main>
<script type="application/json" id="dados">{dados}</script>""" + """
<script>
const [paineis, abaInicial, quinzenaInicial] = JSON.parse(document.querySelector('#dados').textContent);
const aba = document.querySelector('#aba');
const periodo = document.querySelector('#periodo');
function opcoes(campo, valores) {
  campo.replaceChildren(...valores.map(valor => new Option(valor || "Todos", valor)));
}
function mostrar() {
  for (const [grupo, dados] of Object.entries(paineis[aba.value][periodo.value])) {
    const imagens = Object.entries(dados).map(([nome, png]) => {
      const img = new Image();
      img.alt = nome + ' — ' + document.getElementById(grupo).previousElementSibling.textContent;
      img.src = 'data:image/png;base64,' + png;
      return img;
    });
    document.getElementById(grupo).replaceChildren(...imagens);
  }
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
    quinzena = direita.selectbox("Período", list(paineis[aba]), format_func=lambda valor: valor or "Todos")
    for chave, titulo in (("correlacao", SECAO), ("series", SECAO_SERIES), ("histogramas", SECAO_HISTOGRAMAS),
                          ("cartas", SECAO_CARTAS)):
        st.markdown(titulo, unsafe_allow_html=True)
        for coluna, png in zip(st.columns(3), paineis[aba][quinzena][chave].values()):
            with coluna:
                st.image(b64decode(png), use_container_width=True)
    with st.container(border=True):
        st.markdown("**Exportação**")
        st.caption("Baixe um HTML interativo com filtros de aba e período.")
        st.download_button("Baixar relatório (HTML)", relatorio_html(paineis, aba, quinzena),
                           file_name="desempenho_nirs.html", mime="text/html",
                           use_container_width=True)


if __name__ == "__main__":
    main()
