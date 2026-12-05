from base64 import b64decode, b64encode
import json
from io import BytesIO
from itertools import chain
from math import exp, expm1, hypot
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
import matplotlib.patheffects as pe
from matplotlib.ticker import MaxNLocator
from scipy.stats import norm, ttest_rel

AZUL = "#004881"
VERDE = "#00983A"
MARINHO = "#143257"
VERMELHO = "#B45B67"
VERMELHO_FORTE = "#A84242"
CINZA = "#6C7A89"
FUNDO = "#E9EDF1"
ENSAIOS = {"Brix": (3, 9), "Pol": (6, 10), "Fibra": (8, 11)}
COLUNAS_DIFERENCA = {"Brix": 12, "Pol": 13, "Fibra": 14}
LIMITES = {"Brix": 0.6, "Pol": 0.6, "Fibra": 0.7}
LIMITES_CALDO = {"Brix": 0.20, "Pol": 0.25}
ALFA_TESTE_T = 0.05
ALVO = 0.0
TITULO = "Análise do desempenho dos NIRs"
CABECALHO = f'<header class="cabecalho"><h1>{TITULO}</h1><p>Laboratório de Cana</p></header>'
SECAO = '<h2 class="secao">Análise de correlação</h2>'
SECAO_SERIES = '<h2 class="secao">Séries temporais das diferenças</h2>'
SECAO_HISTOGRAMAS = '<h2 class="secao">Histogramas das diferenças</h2>'
SECAO_CARTAS = '<h2 class="secao">Cartas de controle das diferenças</h2>'
SECAO_TESTE_T = '<h2 class="secao">Teste t pareado</h2><p class="subsecao">Comparação entre os resultados convencionais e NIR, com os pares válidos do período selecionado.</p>'
SECAO_CAPACIDADE = '<h2 class="secao">Análise de capacidade</h2><p class="subsecao">Diferenças (Convencional − NIR) do período selecionado</p>'


def decimal(valor):
    return f"{valor:.4f}".replace(".", ",")


def formatar_numero(valor, casas=2, sinal=False):
    if valor is None or not np.isfinite(valor):
        return "—"
    if np.isposinf(valor):
        return "∞"
    if np.isneginf(valor):
        return "−∞"
    txt = f"{valor:+.{casas}f}" if sinal else f"{valor:.{casas}f}"
    return txt.replace(".", ",").replace("-", "−")



def formatar_percentual(valor):
    if valor is None or not np.isfinite(valor):
        return "—"
    return f"{valor:.1f}%".replace(".", ",")



def formatar_inteiro(valor):
    return f"{int(valor):,}".replace(",", ".")



def casas_limite(limite):
    return 2 if abs(limite) < 0.3 else 1



def formatar_limite(limite):
    return f"{limite:.{casas_limite(limite)}f}".replace(".", ",")



def caixa(chave, texto=""):
    titulo = "Considerações finais e sugestões de melhoria" if chave == "final" else "Considerações"
    return f'<aside class="nota"><strong>{titulo}</strong><p id="nota-{chave}">{texto}</p></aside>'



def preparar_cp(tabela):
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



def preparar_caldo(tabela):
    cabecalhos = [" ".join(str(c).casefold().split()) for c in tabela.columns]
    if "data" not in cabecalhos:
        raise ValueError("Cabeçalho Data ausente no NIR Caldo.")
    pos_data = cabecalhos.index("data")
    deslocamento = 0
    if pos_data + 1 < tabela.shape[1] and pd.api.types.is_datetime64_any_dtype(tabela.iloc[:, pos_data + 1]):
        deslocamento = 1
    campos = {"Quinzena": "quinzena"}
    for nome in ("Brix", "Pol"):
        for metodo in ("Convencional", "Nir"):
            titulo = f"{nome} % {metodo}"
            campos[titulo] = titulo.casefold()
        campos[f"Diferença {nome}"] = f"diferença {nome.casefold()} %"
    dados = {}
    for titulo, esperado in campos.items():
        posicoes = [i for i, c in enumerate(cabecalhos) if c == esperado or c.startswith(esperado + " (")]
        if len(posicoes) != 1 or posicoes[0] + deslocamento >= tabela.shape[1]:
            raise ValueError(f"Confira a coluna {titulo} no NIR Caldo.")
        dados[titulo] = tabela.iloc[:, posicoes[0] + deslocamento]
    dados = pd.DataFrame(dados)
    dados["Quinzena"] = dados["Quinzena"].astype("string").str.strip()
    return dados.loc[dados["Quinzena"].notna() & dados["Quinzena"].ne("")]



def preparar_aba(tabela, caldo):
    if caldo:
        return preparar_caldo(tabela)
    tabela = preparar_cp(tabela)
    nomes = {tabela.columns[1]: "Quinzena"}
    for nome, (ix, iy) in ENSAIOS.items():
        nomes[tabela.columns[ix]] = f"{nome} % Convencional"
        nomes[tabela.columns[iy]] = f"{nome} % Nir"
        pos = COLUNAS_DIFERENCA[nome]
        if pos < tabela.shape[1]:
            nomes[tabela.columns[pos]] = f"Diferença {nome}"
    return tabela.rename(columns=nomes)



def pares_correlacao(tabela, nome):
    pares = tabela[[f"{nome} % Convencional", f"{nome} % Nir"]].apply(
        lambda coluna: pd.to_numeric(coluna.astype("string").str.replace(",", ".", regex=False), errors="coerce")
    ).replace([np.inf, -np.inf], np.nan).dropna()
    return pares.to_numpy(dtype=float).T



def valores_diferenca(tabela, nome):
    coluna = f"Diferença {nome}"
    valores = np.full(len(tabela), np.nan)
    if coluna in tabela:
        dados = tabela[coluna].astype("string").str.strip().str.replace(",", ".", regex=False)
        valores = pd.to_numeric(dados, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        valores[~np.isfinite(valores)] = np.nan
    return valores



def estilizar_eixos(ax):
    ax.grid(color="#E0E5EA", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#CBD3DC")



def linha_referencia(ax, valor, cor, estilo="-"):
    ax.axhline(valor, color=cor, linestyle=estilo, linewidth=1.6, zorder=5,
               path_effects=[pe.Stroke(linewidth=2.8, foreground="white"), pe.Normal()])



def grafico(tabela, nome):
    x, y = pares_correlacao(tabela, nome)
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
    fig.text(0.04, 0.94, nome, ha="left", va="center", fontsize=21, color=MARINHO, fontweight="bold")
    fig.text(0.96, 0.94, f"R²  {r2}", ha="right", va="center", fontsize=16, color=MARINHO, fontweight="bold")
    ax.set_xlabel(f"{nome} % Convencional")
    ax.set_ylabel(f"{nome} % Nir")
    estilizar_eixos(ax)
    return fig



def serie_temporal(tabela, nome):
    coluna = f"Diferença {nome}"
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
        aviso = "Sem diferenças válidas" if coluna in tabela else f"Coluna {coluna} ausente"
        ax.text(0.5, 0.5, aviso, transform=ax.transAxes, ha="center", color=MARINHO)
        ax.set_xticks([])
        ax.set_yticks([])
        return fig
    indice = np.arange(1, len(valores) + 1)
    linha_referencia(ax, 0, VERMELHO_FORTE, "--")
    ax.plot(indice, valores, color=AZUL, linewidth=0.85, marker="o", markersize=2.8)
    ax.set_xlim(0.5, len(valores) + 0.5)
    fig.text(0.96, 0.94, f"n = {validos.size}", ha="right", va="center", fontsize=16, color=MARINHO, fontweight="bold")
    for x, sinal, quantidade in zip((0.19, 0.5, 0.81), ("< 0", "> 0", "= 0"),
                                    ((validos < 0).sum(), (validos > 0).sum(), (validos == 0).sum())):
        percentual = f"{100 * quantidade / validos.size:.1f}%".replace(".", ",")
        fig.text(x, 0.115, f"Diferenças {sinal}", ha="center", color=MARINHO, fontsize=11)
        fig.text(x, 0.045, percentual, ha="center", color=AZUL, fontsize=15, fontweight="bold")
    return fig



def classes_histograma(validos):
    return min(30, int(np.ceil(np.sqrt(validos.size))))



def histograma(tabela, nome):
    valores = valores_diferenca(tabela, nome)
    validos = valores[np.isfinite(valores)]
    fig = Figure(figsize=(6.4, 4.7), facecolor="white")
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.14, top=0.80)
    fig.text(0.04, 0.94, nome, va="center", fontsize=21, color=MARINHO, fontweight="bold")
    fig.text(0.96, 0.94, f"n = {validos.size}", ha="right", va="center", fontsize=16, color=MARINHO, fontweight="bold")
    ax = fig.subplots()
    estilizar_eixos(ax)
    ax.set_xlabel(f"Diferença {nome} (%)")
    ax.set_ylabel("Frequência")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if validos.size:
        classes = classes_histograma(validos)
        ax.hist(validos, bins=classes, color="#80A8CF", edgecolor=AZUL, linewidth=0.7)
        ax.axvline(0, color=VERMELHO_FORTE, linestyle="--", linewidth=1.5)
    else:
        coluna = f"Diferença {nome}"
        aviso = "Sem diferenças válidas" if coluna in tabela else f"Coluna {coluna} ausente"
        ax.text(0.5, 0.5, aviso, transform=ax.transAxes, ha="center", color=MARINHO)
        ax.set_xticks([])
        ax.set_yticks([])
    return fig



def contar_dentro_limites(validos, limite):
    return int(np.count_nonzero(np.abs(validos) <= limite))



def carta_controle(tabela, nome, limites=LIMITES):
    valores = valores_diferenca(tabela, nome)
    validos = valores[np.isfinite(valores)]
    limite = limites[nome]
    fig = Figure(figsize=(6.4, 4.7), facecolor="white")
    fig.subplots_adjust(left=0.14, right=0.80 if limite < 0.3 else 0.83, bottom=0.25, top=0.80)
    fig.text(0.04, 0.94, nome, va="center", fontsize=21, color=MARINHO, fontweight="bold")
    fig.text(0.96, 0.94, f"n = {validos.size}", ha="right", va="center", fontsize=16, color=MARINHO, fontweight="bold")
    ax = fig.subplots()
    estilizar_eixos(ax)
    ax.set_xlabel("Índice da amostra")
    ax.set_ylabel(f"Diferença {nome} (%)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    if not validos.size:
        coluna = f"Diferença {nome}"
        aviso = "Sem diferenças válidas" if coluna in tabela else f"Coluna {coluna} ausente"
        ax.text(0.5, 0.5, aviso, transform=ax.transAxes, ha="center", color=MARINHO)
        ax.set_xticks([])
        ax.set_yticks([])
        return fig
    for nivel, sigla in ((limite, "LS"), (-limite, "LI")):
        linha_referencia(ax, nivel, VERMELHO_FORTE)
        rotulo = f"{sigla} {nivel:+.{casas_limite(limite)}f}".replace(".", ",")
        ax.text(1.015, nivel, rotulo, transform=ax.get_yaxis_transform(), va="center", fontsize=10, color=VERMELHO_FORTE)
    ax.plot(np.arange(1, len(valores) + 1), valores, color=AZUL, linewidth=0.85, marker="o", markersize=2.8)
    ax.set_xlim(0.5, len(valores) + 0.5)
    dentro = contar_dentro_limites(validos, limite)
    percentual = f"{100 * dentro / validos.size:.1f}%".replace(".", ",")
    fig.text(0.5, 0.055, f"Dentro dos limites: {percentual} ({dentro} de {validos.size})", ha="center", fontsize=14, color=MARINHO, fontweight="bold")
    return fig



def teste_t_pareado(tabela, nome):
    x, y = pares_correlacao(tabela, nome)
    d = x - y
    finitos = np.isfinite(d)
    x, y, d = x[finitos], y[finitos], d[finitos]
    n = int(d.size)
    vies = float(d.mean()) if n else None
    p = None
    motivo = ""
    if n < 2:
        motivo = "menos de dois pares válidos"
    elif np.ptp(d) <= 8 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(x))), float(np.max(np.abs(y)))):
        motivo = "diferenças constantes (variância nula)"
    else:
        resultado = ttest_rel(x, y, alternative="two-sided")
        if np.isfinite(resultado.pvalue):
            p = float(resultado.pvalue)
        else:
            motivo = "valor-p indefinido"
    if p is None:
        situacao = "Teste não calculável"
    elif p < ALFA_TESTE_T:
        situacao = "Diferença significativa"
    else:
        situacao = "Sem evidência de diferença"
    return {"n": n, "vies": vies, "p": p, "situacao": situacao, "motivo": motivo}



def formatar_vies(vies):
    if vies is None:
        return "—"
    if round(vies, 3) == 0:
        return "0,000"
    return f"{vies:+.3f}".replace(".", ",").replace("-", "−")



def formatar_p_t(p):
    if p is None:
        return "—"
    if p < 0.001:
        return "&lt; 0,001"
    if round(p, 3) == ALFA_TESTE_T and p != ALFA_TESTE_T:
        return ("&lt;" if p < ALFA_TESTE_T else "&gt;") + " 0,050"
    return f"{p:.3f}".replace(".", ",")



def cartoes_teste_t(resultados):
    cartoes = []
    for nome, r in resultados.items():
        n = formatar_inteiro(r["n"])
        linhas = (("Pares válidos", n), ("Viés médio (p.p.)", formatar_vies(r["vies"])), ("Valor-p", formatar_p_t(r["p"])))
        corpo = "".join(f'<div class="teste-t-linha"><span>{rotulo}</span><span>{valor}</span></div>' for rotulo, valor in linhas)
        cartoes.append(
            f'<article class="teste-t-card"><h3>{nome}</h3><div class="teste-t-corpo"><div class="teste-t-status">{r["situacao"]}</div>{corpo}</div></article>'
        )
    return f'<div class="teste-t-grid" style="--n-testes:{len(cartoes)}">' + "".join(cartoes) + "</div>"



def consideracoes_teste_t(resultados):
    textos = []
    for nome, r in resultados.items():
        if r["p"] is None:
            textos.append(f"{nome}: teste não calculável ({r['motivo']}).")
        elif r["p"] < ALFA_TESTE_T:
            direcao = "abaixo" if r["vies"] > 0 else "acima"
            textos.append(f"{nome}: diferença significativa; o NIR mediu, em média, {direcao} do método convencional.")
        else:
            textos.append(f"{nome}: o teste não detectou diferença média significativa entre os métodos.")
    textos.append("Teste t pareado bilateral, nível de significância de 5%. Viés médio = média das diferenças (Convencional − NIR). Ausência de significância não comprova equivalência entre os métodos.")
    return " ".join(textos)



def anderson_darling_pvalor(valores):
    """AD para normal com média e variância estimadas; valor-p aproximado.

    Correção de Stephens para tamanho amostral. Usa logcdf/logsf para
    evitar saturação nas caudas e não extrapola a aproximação acima de 13.
    """
    v = np.asarray(valores, dtype=float)
    v = v[np.isfinite(v)]
    n = v.size
    if n < 5 or np.ptp(v) == 0:
        return None, None
    desvio = float(np.std(v, ddof=1))
    if not np.isfinite(desvio) or desvio <= 0:
        return None, None
    z = (np.sort(v) - np.mean(v)) / desvio
    pesos = (2 * np.arange(1, n + 1) - 1) / n
    ad = float(-n - np.sum(pesos * (norm.logcdf(z) + norm.logsf(z[::-1]))))
    if not np.isfinite(ad):
        return None, None
    ad = max(0.0, ad)
    a = ad * (1 + 0.75 / n + 2.25 / n ** 2)
    if a > 13:
        p = 0.0
    elif a >= 0.6:
        p = exp(1.2937 - 5.709 * a + 0.0186 * a ** 2)
    elif a >= 0.34:
        p = exp(0.9177 - 4.279 * a - 1.38 * a ** 2)
    elif a >= 0.2:
        p = -expm1(-8.318 + 42.796 * a - 59.938 * a ** 2)
    else:
        p = -expm1(-13.436 + 101.14 * a - 223.73 * a ** 2)
    return ad, float(np.clip(p, 0, 1))


def mini_grafico_capacidade(validos, limite, normal):
    """Histograma em frequência; ajuste normal apenas se AD não rejeitar."""
    fig = Figure(figsize=(5.2, 3.25), facecolor="white")
    ax = fig.subplots()
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.22, top=0.82)
    estilizar_eixos(ax)
    ax.grid(axis="x", visible=False)
    ax.tick_params(labelsize=10, colors=MARINHO)
    ax.set_ylabel("Frequência", fontsize=11, color=MARINHO)
    ax.set_xlabel("Diferença (p.p.)", fontsize=11, color=MARINHO)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    n = validos.size
    margem = 0.12 * limite
    alcance = max(limite, float(np.max(np.abs(validos))) if n else 0.0) + margem
    if normal is True:
        media = float(np.mean(validos))
        desvio = float(np.std(validos, ddof=1))
        alcance = max(alcance, abs(media) + 3.5 * desvio)
    if n:
        # Faixas iguais; a curva de densidade é escalada para frequência.
        bins = max(6, min(30, classes_histograma(validos)))
        # Não espalhar uma série constante artificialmente pelo eixo.
        if np.ptp(validos) == 0:
            meia = max(limite / 20, 1e-8)
            bordas = np.array([validos[0] - meia, validos[0] + meia])
        else:
            bordas = np.linspace(validos.min(), validos.max(), bins + 1)
        _, bordas, _ = ax.hist(validos, bins=bordas, color="#80A8CF", edgecolor="#6388B0", linewidth=0.65)
        if normal is True:
            xs = np.linspace(-alcance, alcance, 400)
            ax.plot(xs, n * (bordas[1] - bordas[0]) * norm.pdf(xs, media, desvio), color=VERDE, linewidth=2.0)
    else:
        ax.text(0.5, 0.5, "Sem diferenças válidas", transform=ax.transAxes, ha="center", color=MARINHO, fontsize=11)
    for x, rotulo in ((-limite, "LIE"), (0.0, "Alvo"), (limite, "LSE")):
        cor = MARINHO if x == 0 else VERMELHO_FORTE
        ax.axvline(x, color=cor, linestyle="--", linewidth=1.5)
        ax.text(x, 1.025, rotulo, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=10, color=cor)
    ax.set_xlim(-alcance, alcance)
    ax.set_ylim(bottom=0)
    ax.set_xticks([-limite, 0, limite])
    ax.set_xticklabels([f"−{formatar_limite(limite)}", "0", formatar_limite(limite)])
    return fig


def capacidade_ensaio(tabela, nome, limites):
    # Mesma coluna de diferenças e mesma regra de aceitação da carta.
    valores = valores_diferenca(tabela, nome)
    validos = valores[np.isfinite(valores)]
    limite = float(limites[nome])
    n = int(validos.size)
    res = dict(nome=nome, n=n, limite=limite, media=None, desvio=None,
               pp=None, ppk=None, cpm=None, ad=None, p_ad=None, normal=None,
               dentro=None, fora=None, pct_dentro=None, pct_fora=None,
               normalidade_texto="Normalidade não avaliada", normalidade_classe="cap-neutro",
               metodo="Avaliação observada", motivo="Sem diferenças válidas", grafico="")
    if n:
        media = float(np.mean(validos))
        desvio = float(np.std(validos, ddof=1)) if n > 1 else None
        dentro = contar_dentro_limites(validos, limite)
        res.update(media=media, desvio=desvio, dentro=dentro, fora=n-dentro,
                   pct_dentro=100*dentro/n, pct_fora=100*(n-dentro)/n)
        ad, p_ad = anderson_darling_pvalor(validos)
        res.update(ad=ad, p_ad=p_ad)
        if p_ad is None:
            res["motivo"] = "Menos de 5 diferenças válidas" if n < 5 else "Variabilidade nula ou teste indefinido"
        elif p_ad < 0.05:
            res.update(normal=False, normalidade_texto="Normalidade rejeitada",
                       normalidade_classe="cap-alerta", metodo="Avaliação não paramétrica", motivo="")
        else:
            res.update(normal=True, normalidade_texto="Normalidade não rejeitada",
                       normalidade_classe="cap-ok", metodo="Capacidade normal", motivo="")
            if desvio is not None and desvio > 0 and np.isfinite(desvio):
                res.update(pp=(2*limite)/(6*desvio),
                           ppk=min(limite-media, media+limite)/(3*desvio),
                           cpm=(2*limite)/(6*hypot(desvio, media-ALVO)))
    figura = mini_grafico_capacidade(validos, limite, res["normal"])
    imagem = BytesIO()
    figura.savefig(imagem, format="png", dpi=150)
    res["grafico"] = b64encode(imagem.getvalue()).decode("ascii")
    figura.clear()
    return res


def cartoes_capacidade(resultados):
    cartoes = []
    for nome, r in resultados.items():
        linhas = (("Valor-p (AD)", formatar_p_t(r["p_ad"])),
                  ("Pp", formatar_numero(r["pp"], 2)),
                  ("Ppk", formatar_numero(r["ppk"], 2)),
                  ("Cpm", formatar_numero(r["cpm"], 2)))
        metricas = "".join(f'<div class="cap-linha"><span>{rotulo}</span><strong>{valor}</strong></div>' for rotulo, valor in linhas)
        if r["n"]:
            barra = (f'<div class="cap-barra" role="img" aria-label="Dentro: {formatar_percentual(r["pct_dentro"])}; fora: {formatar_percentual(r["pct_fora"])}">'
                     f'<span style="width:{r["pct_dentro"]:.8f}%"></span></div>')
            contagem_d = f'{formatar_inteiro(r["dentro"])} de {formatar_inteiro(r["n"])}'
            contagem_f = f'{formatar_inteiro(r["fora"])} de {formatar_inteiro(r["n"])}'
        else:
            barra = '<div class="cap-barra cap-barra-vazia"></div>'
            contagem_d = contagem_f = "Sem dados"
        motivo = f'<div class="cap-motivo">{r["motivo"]}</div>' if r["motivo"] else ""
        cartoes.append(
            f'<article class="cap-card"><h3>{nome}</h3><div class="cap-card-corpo">'
            f'<div class="cap-grafico-wrap"><img alt="Histograma de {nome} com limites de especificação e alvo zero" src="data:image/png;base64,{r["grafico"]}"></div>'
            f'<div class="cap-status"><div class="cap-normalidade {r["normalidade_classe"]}">{r["normalidade_texto"]}</div>'
            f'<div class="cap-metodo">{r["metodo"]}</div>{motivo}</div>'
            f'<div class="cap-metricas">{metricas}</div>'
            f'<div class="cap-bloco-final"><div class="cap-resumo">Dentro dos limites</div>'
            f'<div class="cap-resumo-valor cap-ok">{formatar_percentual(r["pct_dentro"])}</div>'
            f'<div class="cap-contagem">{contagem_d}</div>{barra}'
            f'<div class="cap-resumo">Fora dos limites</div>'
            f'<div class="cap-resumo-valor cap-alerta">{formatar_percentual(r["pct_fora"])}</div>'
            f'<div class="cap-contagem">{contagem_f}</div></div></div></article>')
    return f'<div class="cap-grid" style="--n-testes:{len(cartoes)}">' + "".join(cartoes) + "</div>"


def consideracoes_capacidade(resultados):
    validos = [r for r in resultados.values() if r["n"]]
    if not validos:
        return "Sem diferenças válidas para avaliar a capacidade nesta seleção. Confira as colunas de diferenças da aba."
    textos = []
    maior = max(r["pct_dentro"] for r in validos)
    melhores = [r["nome"] for r in validos if r["pct_dentro"] == maior]
    textos.append(f"Maior aderência observada: {', '.join(melhores)} ({formatar_percentual(maior)} dentro dos limites).")
    for r in resultados.values():
        nome = r["nome"]
        if not r["n"]:
            textos.append(f"{nome}: sem diferenças válidas.")
        elif r["normal"] is False:
            textos.append(f"{nome}: normalidade rejeitada; avaliação não paramétrica pelo atendimento observado ({formatar_percentual(r['pct_dentro'])} dentro). Pp, Ppk e Cpm não apresentados.")
        elif r["normal"] is None:
            textos.append(f"{nome}: {r['motivo'].lower()}; avaliação somente pelo atendimento observado ({formatar_percentual(r['pct_dentro'])} dentro).")
        elif r["ppk"] is not None:
            ppk = r["ppk"]
            if ppk < 1:
                leitura = "desempenho global insuficiente; avaliar dispersão e centralização"
            elif ppk < 1.33:
                leitura = "desempenho global marginal"
            elif ppk < 1.67:
                leitura = "desempenho global satisfatório pela referência gerencial"
            else:
                leitura = "desempenho global elevado pela referência gerencial"
            textos.append(f"{nome}: Ppk = {formatar_numero(ppk, 2)}, {leitura}.")
    textos.append("Anderson-Darling a 5% (valor-p aproximado). Percentuais calculados diretamente nas diferenças originais, incluindo os valores nos limites. Os índices normais descrevem o período; a estabilidade estatística não foi verificada.")
    return " ".join(textos)


def porcentagem(fracao):
    return f"{100 * fracao:.1f}%".replace(".", ",")



def posicao_pico(valores):
    frequencias, bordas = np.histogram(valores, bins=classes_histograma(valores))
    picos = np.flatnonzero(frequencias == frequencias.max())
    if len(picos) > 1:
        return "com empate entre faixas"
    i = picos[0]
    if bordas[i] > 0:
        return "à direita do zero"
    if bordas[i + 1] < 0 or (bordas[i + 1] == 0 and i < len(frequencias) - 1):
        return "à esquerda do zero"
    return "na faixa que inclui zero"



def consideracoes(tabela, ensaios, limites=LIMITES):
    ajustes, aderencias, sinais, picos = {}, {}, {}, {}
    for nome in ensaios:
        x, y = pares_correlacao(tabela, nome)
        if len(x) >= 2 and np.ptp(x) > 0 and np.ptp(y) > 0:
            ajustes[nome] = round(float(np.corrcoef(x, y)[0, 1] ** 2), 4)
        valores = valores_diferenca(tabela, nome)
        v = valores[np.isfinite(valores)]
        if not len(v):
            continue
        dentro = contar_dentro_limites(v, limites[nome])
        aderencias[nome] = (dentro, len(v))
        contagens = {"negativas": (v < 0).sum(), "positivas": (v > 0).sum(), "iguais a zero": (v == 0).sum()}
        maiores = [s for s, n in contagens.items() if n == max(contagens.values())]
        sinais[nome] = " e ".join(maiores) + " (" + porcentagem(max(contagens.values()) / len(v))
        sinais[nome] += " cada)" if len(maiores) > 1 else ")"
        picos[nome] = posicao_pico(v)

    textos = {}
    if ajustes:
        lista = ", ".join(f"{n} ({decimal(r)})" for n, r in ajustes.items())
        melhores = " e ".join(n for n, r in ajustes.items() if r == max(ajustes.values()))
        destaque = f"Maior R² observado em {melhores} ({decimal(max(ajustes.values()))})"
        textos["correlacao"] = f"R² no período: {lista}. "
        if len(ajustes) == 1:
            textos["correlacao"] += "Somente esse ensaio apresentou R² definido."
        elif len(set(ajustes.values())) == 1:
            textos["correlacao"] += "Os ensaios com R² definido apresentaram o mesmo valor na precisão exibida."
        else:
            textos["correlacao"] += f"O ajuste linear explicou a maior parcela da variação do NIR em {melhores}."
    else:
        destaque = "R² indefinido nos ensaios selecionados"
        textos["correlacao"] = "O R² está indefinido nos ensaios selecionados. Os pares disponíveis não permitem comparar os ajustes lineares."
    if not aderencias:
        for chave in ("series", "histogramas", "cartas"):
            textos[chave] = "Sem diferenças válidas para avaliar esta seleção. Confira as colunas de diferenças da aba."
        textos["final"] = destaque + ". Confira as colunas de diferenças para avaliar a aderência aos limites."
        return textos

    textos["series"] = "Categorias mais frequentes: " + "; ".join(f"{n}: {s}" for n, s in sinais.items()) + ". "
    textos["series"] += "Diferenças negativas indicam leitura maior no NIR, e positivas indicam leitura maior no convencional."
    textos["histogramas"] = "Posição das barras mais altas: " + "; ".join(f"{n}: {p}" for n, p in picos.items()) + ". "
    textos["histogramas"] += "Essas barras identificam as faixas de diferença mais frequentes no período."
    taxas = {n: round(100 * d / total, 1) for n, (d, total) in aderencias.items()}
    menores = [n for n in taxas if taxas[n] == min(taxas.values())]
    alvos = " e ".join(menores)
    if max(limites.values()) < 0.3:
        resumo = ", ".join(
            f"{n} (±{limites[n]:.{casas_limite(limites[n])}f} p.p.)".replace(".", ",", 1) + f": {porcentagem(d/t)} ({d} de {t})"
            for n, (d, t) in aderencias.items()
        )
    else:
        resumo = ", ".join(f"{n} {porcentagem(d/t)} ({d} de {t})" for n, (d, t) in aderencias.items())
    textos["cartas"] = f"Dentro dos limites de cada ensaio: {resumo}. "
    ha_desvios = any(d < t for d, t in aderencias.values())
    if not ha_desvios:
        leitura = "Todas as diferenças válidas ficaram dentro da tolerância"
    elif len(set(taxas.values())) == 1:
        leitura = "A aderência exibida foi de " + porcentagem(min(taxas.values()) / 100) + " em " + alvos
    else:
        leitura = "Menor aderência em " + alvos + " (" + porcentagem(min(taxas.values()) / 100) + ")"
    textos["cartas"] += leitura + "."
    alvo = menores[0]
    foco = f"Em {alvo}, as diferenças mais frequentes foram {sinais[alvo]}, com o pico do histograma {picos[alvo]}."
    sugestao = "Verifique na carta se as ocorrências fora dos limites se concentram em uma sequência de amostras." if ha_desvios else "Acompanhe nas próximas quinzenas se a aderência se mantém."
    textos["final"] = f"{destaque}; {leitura[0].lower() + leitura[1:]}. {foco} {sugestao}"
    return textos


ESTILO = """
.nota {background:white;border:1px solid #CBD3DC;border-left:3px solid #004881;
border-radius:8px;padding:12px 16px;margin:10px 0 16px;color:#143257;line-height:1.45}
.nota p {margin:4px 0 0}

.cabecalho {background:linear-gradient(118deg,#00983A,#004881 64%,#083050);
color:white;border-radius:12px;padding:22px 28px;margin-bottom:18px}
.cabecalho h1 {color:white;font:700 30px Arial;margin:0;padding:0}
.cabecalho p {color:white;font:18px Arial;margin:6px 0 0}
h2.secao {text-align:center;font:600 24px Arial;color:#143257;margin:18px 0 6px}
.subsecao {text-align:center;color:#425466;font:400 14px Arial;margin:0 0 18px}
.teste-t-grid,.cap-grid {display:grid;grid-template-columns:repeat(var(--n-testes,3),minmax(0,1fr));gap:12px;margin:0 0 16px}
.teste-t-card,.cap-card {background:white;border:1px solid #CBD3DC;border-radius:9px;overflow:hidden;color:#143257;
font-family:Arial,sans-serif;min-width:0;box-sizing:border-box}
.teste-t-card h3,.cap-card h3 {font:700 23px Arial;color:#143257;margin:0;padding:12px 16px;border-bottom:1px solid #CBD3DC}
.teste-t-corpo {padding:12px 16px 16px}
.teste-t-status {font:700 19px/1.25 Arial;color:#143257;min-height:2.5em;display:flex;align-items:center;margin-bottom:8px}
.teste-t-linha,.cap-linha {display:flex;justify-content:space-between;align-items:baseline;gap:8px;padding:9px 0;
border-top:1px solid #E0E5EA;font:400 16px/1.3 Arial;color:#143257}
.teste-t-linha span:last-child,.cap-linha span:last-child {text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
.cap-card {display:flex;flex-direction:column}
.cap-card-corpo {padding:10px 16px 16px;display:flex;flex-direction:column;flex:1}
.cap-grafico-wrap {width:100%;margin-bottom:10px;display:flex;align-items:center;justify-content:center}
.cap-grafico-wrap img {display:block;width:100%;height:auto;border:0;border-radius:0}
.cap-status {border-top:1px solid #CBD3DC;border-bottom:1px solid #CBD3DC;padding:12px 0;min-height:75px}
.cap-normalidade {font:700 16px/1.3 Arial}
.cap-metodo {font:400 15px/1.3 Arial;color:#143257;margin-top:5px}
.cap-motivo {font:400 12px/1.3 Arial;color:#6C7A89;margin-top:4px}
.cap-metricas {padding:7px 0 10px}
.cap-linha {border-top:0;padding:5px 0;font-size:15px}
.cap-linha strong {text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;color:#143257}
.cap-ok {color:#008A32}
.cap-alerta {color:#B72C35}
.cap-neutro {color:#6C7A89}
.cap-bloco-final {margin-top:auto;padding-top:12px;border-top:1px solid #CBD3DC;text-align:center}
.cap-resumo {font:400 15px Arial;color:#143257;margin:3px 0}
.cap-resumo-valor {font:700 28px Arial;margin:5px 0 2px}
.cap-contagem {font:400 12px Arial;color:#52647B;margin:2px 0 5px}
.cap-barra {height:7px;background:#B72C35;border-radius:2px;overflow:hidden;margin:10px 0}
.cap-barra span {display:block;height:100%;background:#008A32}
.cap-barra-vazia {background:#E0E5EA}
@media(max-width:760px) {.teste-t-grid,.cap-grid {grid-template-columns:1fr}.teste-t-status {min-height:0}}
"""



def montar_paineis(conteudo):
    paineis = {}
    avisos = []
    with pd.ExcelFile(BytesIO(conteudo), engine="openpyxl") as livro:
        for aba in livro.sheet_names:
            if "".join(aba.casefold().split()) not in {"nircp1", "nircp2", "nircaldo"}:
                continue
            caldo = "".join(aba.casefold().split()) == "nircaldo"
            ensaios = ("Brix", "Pol") if caldo else tuple(ENSAIOS)
            limites = LIMITES_CALDO if caldo else LIMITES
            try:
                tabela = preparar_aba(livro.parse(aba), caldo)
            except ValueError as erro:
                avisos.append(f"{aba}: {erro}")
                continue
            if tabela.empty:
                avisos.append(f"{aba}: sem registros com quinzena preenchida.")
                continue
            paineis[aba] = {}
            quinzenas = tabela.groupby("Quinzena", sort=False)
            for periodo, bloco in chain(quinzenas, [("", tabela)]):
                grupos = {}
                for chave, desenhar in (("correlacao", grafico), ("series", serie_temporal), ("histogramas", histograma), ("cartas", carta_controle)):
                    imagens = {}
                    for nome in ensaios:
                        figura = desenhar(bloco, nome, limites) if chave == "cartas" else desenhar(bloco, nome)
                        imagem = BytesIO()
                        figura.savefig(imagem, format="png", dpi=120)
                        imagens[nome] = b64encode(imagem.getvalue()).decode("ascii")
                    grupos[chave] = imagens
                resultados_t = {nome: teste_t_pareado(bloco, nome) for nome in ensaios}
                resultados_cap = {nome: capacidade_ensaio(bloco, nome, limites) for nome in ensaios}
                notas = consideracoes(bloco, ensaios, limites)
                notas["teste_t"] = consideracoes_teste_t(resultados_t)
                notas["capacidade"] = consideracoes_capacidade(resultados_cap)
                paineis[aba][periodo] = {
                    "graficos": grupos,
                    "notas": notas,
                    "teste_t": cartoes_teste_t(resultados_t),
                    "capacidade": cartoes_capacidade(resultados_cap),
                }
    return paineis, avisos



def relatorio_html(paineis, aba, quinzena):
    dados = json.dumps([paineis, aba, quinzena], ensure_ascii=False).replace("<", r"\u003c")
    return f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITULO}</title>
<style>{ESTILO}
* {{box-sizing:border-box}} body {{margin:auto;padding:24px;max-width:1600px;background:{FUNDO};font-family:Arial,sans-serif;color:#143257}}
.filtros,.graficos {{display:grid;gap:12px}} .filtros {{grid-template-columns:1fr 1fr}}
select {{display:block;width:100%;padding:9px;margin-top:5px;color:#143257;background:white;border:1px solid #cbd3dc;border-radius:6px}}
.graficos {{grid-template-columns:repeat(var(--n-ensaios,3),minmax(0,1fr))}}
img {{width:100%;border-radius:10px;border:1px solid #E0E5EA}}
@media(max-width:760px) {{.graficos,.filtros {{grid-template-columns:1fr}}}}
</style></head><body>{CABECALHO}
<div class="filtros"><label>Aba da planilha<select id="aba"></select></label>
<label>Período<select id="periodo"></select></label></div><main>{SECAO}<div class="graficos" id="correlacao"></div>{caixa("correlacao")}
{SECAO_SERIES}<div class="graficos" id="series"></div>{caixa("series")}
{SECAO_HISTOGRAMAS}<div class="graficos" id="histogramas"></div>{caixa("histogramas")}
{SECAO_CARTAS}<div class="graficos" id="cartas"></div>{caixa("cartas")}
{SECAO_TESTE_T}<div id="teste-t-cartoes"></div>{caixa("teste_t")}
{SECAO_CAPACIDADE}<div id="capacidade-cartoes"></div>{caixa("capacidade")}{caixa("final")}</main>
<script type="application/json" id="dados">{dados}</script>""" + """
<script>
const [paineis, abaInicial, quinzenaInicial] = JSON.parse(document.querySelector('#dados').textContent);
const aba = document.querySelector('#aba');
const periodo = document.querySelector('#periodo');
function opcoes(campo, valores) { campo.replaceChildren(...valores.map(valor => new Option(valor || 'Todos', valor))); }
function mostrar() {
  const selecao = paineis[aba.value][periodo.value];
  document.getElementById('teste-t-cartoes').innerHTML = selecao.teste_t;
  document.getElementById('capacidade-cartoes').innerHTML = selecao.capacidade;
  for (const [chave, texto] of Object.entries(selecao.notas)) {
    document.getElementById('nota-' + chave).textContent = texto;
  }
  for (const [grupo, dados] of Object.entries(selecao.graficos)) {
    const imagens = Object.entries(dados).map(([nome, png]) => {
      const img = new Image();
      img.alt = nome + ' — ' + document.getElementById(grupo).previousElementSibling.textContent;
      img.src = 'data:image/png;base64,' + png;
      return img;
    });
    const painel = document.getElementById(grupo);
    painel.style.setProperty('--n-ensaios', imagens.length);
    painel.replaceChildren(...imagens);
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

    st.set_page_config(page_title=TITULO, layout="wide")
    css = """
    [data-testid="stImage"] img {border-radius:12px;border:1px solid #D9E2E8}
    .stApp {background:#E9EDF1;color:#143257;font-family:Arial,sans-serif}
    [data-testid="stDownloadButton"] button,[data-testid="stDownloadButton"] a {
      width:100%;min-height:48px;border:0;border-radius:7px;background:#143257;color:white;font-weight:600}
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
    selecao = paineis[aba][quinzena]
    for chave, titulo in (("correlacao", SECAO), ("series", SECAO_SERIES), ("histogramas", SECAO_HISTOGRAMAS), ("cartas", SECAO_CARTAS)):
        st.markdown(titulo, unsafe_allow_html=True)
        for coluna, png in zip(st.columns(len(selecao["graficos"][chave])), selecao["graficos"][chave].values()):
            with coluna:
                st.image(b64decode(png), use_container_width=True)
        st.markdown(caixa(chave, selecao["notas"][chave]), unsafe_allow_html=True)
    st.markdown(SECAO_TESTE_T + selecao["teste_t"] + caixa("teste_t", selecao["notas"]["teste_t"]), unsafe_allow_html=True)
    st.markdown(SECAO_CAPACIDADE + selecao["capacidade"] + caixa("capacidade", selecao["notas"]["capacidade"]), unsafe_allow_html=True)
    st.markdown(caixa("final", selecao["notas"]["final"]), unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**Exportação**")
        st.caption("Baixe um HTML interativo com filtros de aba e período.")
        st.download_button("Baixar relatório (HTML)", relatorio_html(paineis, aba, quinzena), file_name="desempenho_nirs.html", mime="text/html", use_container_width=True)


if __name__ == "__main__":
    main()
