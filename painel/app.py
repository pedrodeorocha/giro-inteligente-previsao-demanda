"""Giro Inteligente — painel de resultados da modelagem.

Lê os arquivos que a seção 2.10 do notebook GS_GiroInteligente_Completo.ipynb salva em resultados/
e mostra as métricas, as previsões, a importância das variáveis, o ARIMA e um simulador de reposição.

Para rodar:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Giro Inteligente — Resultados", page_icon="📦", layout="wide")

PASTA = Path(__file__).parent / "resultados"

# Uma cor fixa por modelo (paleta validada para daltonismo); a média é a referência neutra
CORES = {
    "Real": "#1f1f1f",
    "Média do treino": "#8c8c8c",
    "Regressão Linear": "#2a78d6",
    "Random Forest": "#eb6834",
    "ARIMA": "#1baf7a",
    "Ingênuo (venda de ontem)": "#eda100",
    "Média móvel 7 dias": "#e87ba4",
}
MODELOS = ["Média do treino", "Ingênuo (venda de ontem)", "Média móvel 7 dias", "Regressão Linear", "Random Forest"]
METRICAS = {
    "MAE": "Erro absoluto médio, em unidades por item por dia (menor é melhor)",
    "RMSE": "Raiz do erro quadrático médio: pesa mais os erros grandes, os dias de pico (menor é melhor)",
    "WAPE (%)": "Erro absoluto somado ÷ volume vendido (menor é melhor)",
    "R²": "Parcela da variação das vendas explicada pelo modelo (maior é melhor; 0 = igual à média)",
    "Viés": "Erro médio (previsto − real): positivo superestima (excesso), negativo subestima (ruptura)",
}
LAYOUT = dict(template="plotly_white", font=dict(family="sans-serif", size=13),
              margin=dict(l=10, r=10, t=95, b=10), hoverlabel=dict(bgcolor="white"),
              legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))


def titulo(texto):
    """Título alinhado à esquerda, acima da legenda."""
    return dict(text=f"<b>{texto}</b>", x=0, xanchor="left", y=0.98, yanchor="top", font=dict(size=16))


def br(valor, casas=1):
    """Formata número no padrão brasileiro (1.234,5)."""
    if pd.isna(valor):
        return "—"
    return f"{valor:,.{casas}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def tabela_br(df, casas=2):
    return df.style.format(lambda v: br(v, casas) if isinstance(v, (int, float, np.floating)) else v)


# ------------------------------------------------------------------ dados
@st.cache_data
def carregar():
    info = json.loads((PASTA / "info.json").read_text(encoding="utf-8"))
    dados = {
        "cv": pd.read_csv(PASTA / "metricas_cv.csv"),
        "teste": pd.read_csv(PASTA / "metricas_teste.csv").set_index("Modelo"),
        "agregado": pd.read_csv(PASTA / "metricas_agregado.csv").set_index("Modelo"),
        "grade": pd.read_csv(PASTA / "grade_random_forest.csv"),
        "prev": pd.read_csv(PASTA / "previsoes_teste.csv", parse_dates=["data"]),
        "serie": pd.read_csv(PASTA / "serie_mercearia_arima.csv", parse_dates=["data"]),
        "imp": pd.read_csv(PASTA / "importancias.csv"),
        "quantis": pd.read_csv(PASTA / "quantis_erros_cv.csv").set_index("nivel"),
    }
    return info, dados


if not (PASTA / "info.json").exists():
    st.error("Pasta `resultados/` não encontrada. Rode o notebook GS_GiroInteligente_Completo.ipynb até a seção 2.10 "
             "e coloque `app.py` na mesma pasta que `resultados/`.")
    st.stop()

info, D = carregar()
ESCOLHIDO = info["modelo_escolhido"]
prev = D["prev"]

# ------------------------------------------------------------------ cabeçalho
st.title("📦 Giro Inteligente — resultados da modelagem")
st.caption(f"Global Solution 2026 · CitizenTech · Previsão de vendas por loja × produto × dia · "
           f"Treino {pd.Timestamp(info['treino'][0]):%d/%m/%Y} a {pd.Timestamp(info['treino'][1]):%d/%m/%Y} "
           f"({br(info['linhas_treino'], 0)} linhas) · Teste {pd.Timestamp(info['teste'][0]):%d/%m/%Y} a "
           f"{pd.Timestamp(info['teste'][1]):%d/%m/%Y} ({br(info['linhas_teste'], 0)} linhas)")

abas = st.tabs(["Visão geral", "Comparação de modelos", "Real × previsto",
                "Importância das variáveis", "ARIMA — Mercearia", "Simulador de reposição"])

# ================================================================== 1. visão geral
with abas[0]:
    t = D["teste"]
    mae_esc, mae_media = t.loc[ESCOLHIDO, "MAE"], t.loc["Média do treino", "MAE"]
    q90 = max(0.0, D["quantis"].loc[0.9, ESCOLHIDO])
    atendido_90 = np.mean(prev["vendas"] <= prev[ESCOLHIDO] + q90)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"MAE — {ESCOLHIDO}", f"{br(mae_esc, 2)} un.",
              f"{br(100 * (mae_media - mae_esc) / mae_media, 2)}% vs média", help=METRICAS["MAE"])
    c2.metric("MAE — prever a média", f"{br(mae_media, 2)} un.", help="Baseline mais simples")
    c3.metric("WAPE do modelo escolhido", f"{br(t.loc[ESCOLHIDO, 'WAPE (%)'], 1)}%", help=METRICAS["WAPE (%)"])
    c4.metric("Atendimento com segurança de 90%", f"{br(100 * atendido_90, 1)}%",
              f"segurança de {br(q90, 0)} un.", delta_color="off",
              help="Dias do teste em que previsão + estoque de segurança cobriram a venda real")

    st.info(f"**Principal achado:** na base usada (sintética), **nenhum modelo supera de forma relevante "
            f"a média do treino**. A {ESCOLHIDO} foi escolhida pela validação cruzada e pela estabilidade, "
            f"mas o ganho é de {br(100 * (mae_media - mae_esc) / mae_media, 2)}%. "
            f"O que funciona é a medida da incerteza: o estoque de segurança calculado na validação "
            f"cumpriu no teste o nível de atendimento prometido.")

    comp = pd.concat([
        D["cv"].groupby("Modelo")[["MAE"]].mean().assign(Etapa="Validação cruzada (média dos 5 folds)"),
        t[["MAE"]].assign(Etapa="Teste (últimos 90 dias)"),
    ]).reset_index()
    fig = px.bar(comp, y="Modelo", x="MAE", color="Etapa", barmode="group", orientation="h",
                 category_orders={"Modelo": MODELOS}, text=comp["MAE"].map(lambda v: br(v, 1)),
                 color_discrete_sequence=["#a8c8f0", "#2a78d6"])
    fig.add_vline(x=mae_media, line_dash="dash", line_color="#1f1f1f", line_width=1)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="MAE da média do treino (teste)",
                             line=dict(color="#1f1f1f", dash="dash", width=1)))
    fig.update_traces(textposition="outside", cliponaxis=False,
                      hovertemplate="<b>%{y}</b><br>MAE: %{x:.2f}<extra>%{fullData.name}</extra>",
                      selector=dict(type="bar"))
    fig.update_layout(**LAYOUT, height=420, title=titulo("MAE por modelo: menor é melhor"),
                      xaxis_title="MAE (unidades por item por dia)", yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

# ================================================================== 2. comparação
with abas[1]:
    metrica = st.radio("Métrica", list(METRICAS), horizontal=True)
    st.caption(METRICAS[metrica])

    col_a, col_b = st.columns([3, 2])
    with col_a:
        cv = D["cv"].copy()
        fig = go.Figure()
        for m in MODELOS:
            d = cv[cv["Modelo"] == m]
            fig.add_trace(go.Scatter(x=d["Fold"], y=d[metrica], mode="lines+markers", name=m,
                                     line=dict(color=CORES[m], width=2), marker=dict(size=9),
                                     hovertemplate=f"<b>{m}</b><br>Fold %{{x}}<br>{metrica}: %{{y:.2f}}<extra></extra>"))
        fig.update_layout(**LAYOUT, height=420, title=titulo(f"{metrica} em cada fold da validação cruzada"),
                          xaxis=dict(title="Fold (janelas de 90 dias, do mais antigo ao mais recente)", dtick=1),
                          yaxis_title=metrica, hovermode="x unified")
        st.plotly_chart(fig, width="stretch")
    with col_b:
        resumo = (D["cv"].groupby("Modelo")[metrica].agg(["mean", "std"]).loc[MODELOS]
                  .rename(columns={"mean": "Média (validação)", "std": "Desvio entre folds"}))
        resumo["Teste"] = D["teste"].loc[MODELOS, metrica]
        st.markdown(f"**{metrica}: validação × teste**")
        st.dataframe(tabela_br(resumo), width="stretch")
        st.markdown("**Ajuste da Random Forest (busca em grade)**")
        st.dataframe(tabela_br(D["grade"].set_index(["max_depth", "min_samples_leaf"])), width="stretch")
        st.caption("A combinação mais regularizada venceu. A árvore profunda erra menos no treino e mais na "
                   "validação: ela decorou ruído.")

    st.markdown("**Todas as métricas no teste**")
    st.dataframe(tabela_br(D["teste"]), width="stretch")

# ================================================================== 3. real × previsto
with abas[2]:
    f1, f2, f3 = st.columns([1, 1, 3])
    lojas = ["Todas"] + sorted(prev["loja"].unique())
    loja = f1.selectbox("Loja", lojas)
    base = prev if loja == "Todas" else prev[prev["loja"] == loja]
    produtos = ["Todos"] + sorted(base["produto"].unique())
    produto = f2.selectbox("Produto", produtos)
    base = base if produto == "Todos" else base[base["produto"] == produto]
    modelos_sel = f3.multiselect("Modelos", MODELOS, default=["Média do treino", "Regressão Linear", "Random Forest"])

    agregado = len(base["produto"].unique()) > 1 or loja == "Todas"
    serie = base.groupby("data")[["vendas"] + MODELOS].sum() if agregado else base.set_index("data")
    alvo_txt = "soma da seleção" if agregado else f"loja {loja}, produto {produto}"

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=serie.index, y=serie["vendas"], name="Real", mode="lines+markers" if not agregado else "lines",
                             line=dict(color=CORES["Real"], width=2), marker=dict(size=5)))
    for m in modelos_sel:
        fig.add_trace(go.Scatter(x=serie.index, y=serie[m], name=m, mode="lines",
                                 line=dict(color=CORES[m], width=2, dash="dash" if m == "Média do treino" else "solid")))
    fig.update_layout(**LAYOUT, height=430, title=titulo(f"Vendas reais e previstas no teste ({alvo_txt})"),
                      yaxis_title="Unidades por dia", xaxis_title=None, hovermode="x unified")
    fig.update_xaxes(tickformat="%d/%m/%y")
    st.plotly_chart(fig, width="stretch")

    col_a, col_b = st.columns([2, 3])
    with col_a:
        linhas = []
        for m in modelos_sel:
            erro = base[m] - base["vendas"]
            linhas.append({"Modelo": m, "MAE": erro.abs().mean(),
                           "WAPE (%)": 100 * erro.abs().sum() / base["vendas"].sum(), "Viés": erro.mean()})
        if linhas:
            st.markdown(f"**Métricas por item/dia na seleção** ({br(len(base), 0)} linhas)")
            st.dataframe(tabela_br(pd.DataFrame(linhas).set_index("Modelo")), width="stretch")
    with col_b:
        modelo_cm = st.selectbox("Matriz de confusão por faixa de demanda", MODELOS, index=MODELOS.index(ESCOLHIDO))
        lim = info["tercis_treino"]
        rot = ["Baixa", "Média", "Alta"]
        cortar = lambda v: pd.cut(v, [-np.inf, lim[0], lim[1], np.inf], labels=rot)
        cm = pd.crosstab(cortar(base["vendas"]), cortar(base[modelo_cm]), normalize="index", dropna=False) \
               .reindex(index=rot, columns=rot, fill_value=0) * 100
        acerto = np.mean(cortar(base["vendas"]).astype(str) == cortar(base[modelo_cm]).astype(str))
        fig = px.imshow(cm, text_auto=".0f", color_continuous_scale="Blues", zmin=0, zmax=100,
                        labels=dict(x="Faixa prevista", y="Faixa real", color="% da faixa real"), aspect="auto")
        fig.update_layout(**{**LAYOUT, "legend": {}}, height=330, coloraxis_showscale=False,
                          title=titulo(f"{modelo_cm}: acerto de faixa {br(100 * acerto, 0)}%"))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Faixas pelos tercis do treino: baixa ≤ {br(lim[0], 0)}, média até {br(lim[1], 0)}, "
                   "alta acima disso (unidades por item por dia).")

# ================================================================== 4. importância
with abas[3]:
    c1, c2 = st.columns([1, 3])
    modelo_imp = c1.radio("Modelo", ["Regressão Linear", "Random Forest"],
                          index=["Regressão Linear", "Random Forest"].index(ESCOLHIDO))
    top_n = c1.slider("Variáveis exibidas", 5, 28, 12)
    imp = D["imp"][D["imp"]["modelo"] == modelo_imp].nlargest(top_n, "Aumento do MAE").iloc[::-1]
    mae_ref = D["teste"].loc[modelo_imp, "MAE"]
    fig = go.Figure(go.Bar(x=imp["Aumento do MAE"], y=imp["variavel"], orientation="h",
                           error_x=dict(type="data", array=imp["dp"], color="#8c8c8c", thickness=1),
                           marker=dict(color=CORES[modelo_imp]),
                           customdata=100 * imp["Aumento do MAE"] / mae_ref,
                           hovertemplate="<b>%{y}</b><br>Aumento do MAE: %{x:.3f} un.<br>"
                                         "= %{customdata:.2f}% do MAE<extra></extra>"))
    fig.add_vline(x=0, line_color="#1f1f1f", line_width=1)
    fig.update_layout(**LAYOUT, height=max(380, 28 * top_n), showlegend=False,
                      title=titulo(f"{modelo_imp}: quanto o MAE piora ao embaralhar cada variável"),
                      xaxis_title="Aumento do MAE no teste (unidades)", yaxis_title=None)
    c2.plotly_chart(fig, width="stretch")
    maior = imp["Aumento do MAE"].max()
    c1.metric("Maior importância", f"{br(maior, 3)} un.", f"{br(100 * maior / mae_ref, 2)}% do MAE", delta_color="off")
    c1.caption("Valores perto de zero indicam que nenhuma variável muda a previsão de forma relevante, "
               "como a Parte 1 já tinha antecipado.")

# ================================================================== 5. ARIMA
with abas[4]:
    s = D["serie"]
    ordem = "ARIMA(" + ", ".join(map(str, info["ordem_arima"])) + ")"
    col_arima = [c for c in s.columns if c.startswith("ARIMA(") and "limite" not in c][0]
    dias_hist = st.slider("Dias de histórico do treino exibidos", 30, 640, 120, step=10)
    tr = s[s["conjunto"] == "treino"].tail(dias_hist)
    te = s[s["conjunto"] == "teste"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=te["data"], y=te["ARIMA limite superior 80%"], line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=te["data"], y=te["ARIMA limite inferior 80%"], line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(27,175,122,0.15)", name="Intervalo de 80%",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=tr["data"], y=tr["real"], name="Real (treino)",
                             line=dict(color="#8c8c8c", width=1.5)))
    fig.add_trace(go.Scatter(x=te["data"], y=te["real"], name="Real (teste)", line=dict(color=CORES["Real"], width=2)))
    fig.add_trace(go.Scatter(x=te["data"], y=te[col_arima], name=f"{col_arima}: um passo à frente",
                             line=dict(color=CORES["ARIMA"], width=2.5)))
    fig.add_vline(x=te["data"].min(), line_dash="dash", line_color="#1f1f1f", line_width=1)
    fig.update_layout(**LAYOUT, height=450, hovermode="x unified",
                      title=titulo("Mercearia: vendas diárias (todas as lojas) e previsão do ARIMA"),
                      yaxis_title="Unidades por dia", xaxis_title=None)
    fig.update_xaxes(tickformat="%d/%m/%y")
    st.plotly_chart(fig, width="stretch")

    dentro = np.mean((te["real"] >= te["ARIMA limite inferior 80%"]) & (te["real"] <= te["ARIMA limite superior 80%"]))
    c1, c2, c3 = st.columns(3)
    c1.metric("Ordem escolhida (menor AIC)", ordem)
    c2.metric(f"MAE do {ordem}", f"{br(D['agregado'].loc[col_arima, 'MAE'], 1)} un./dia")
    c3.metric("Dias do teste dentro do intervalo de 80%", f"{br(100 * dentro, 0)}%")
    st.markdown(f"A série não tem autocorrelação (ruído branco), e por isso o melhor ARIMA é o {ordem}, que "
                "prevê a média. O intervalo de 80%, porém, contém 80% dos dias do teste: o modelo mede bem a "
                "própria incerteza.")
    st.markdown("**Comparação no nível agregado (Mercearia por dia, teste)**")
    st.dataframe(tabela_br(D["agregado"]), width="stretch")
    st.caption("A Regressão Linear e a Random Forest somadas só parecem melhores porque \"sabem\" quantos itens "
               "foram classificados como Mercearia em cada dia (a categoria é sorteada nesta base). A linha "
               "\"média por item × nº de itens\" chega ao mesmo erro.")

# ================================================================== 6. simulador
with abas[5]:
    st.markdown("**Pedido sugerido = máx(0, previsão + estoque de segurança − estoque atual).** "
                "O estoque de segurança é o quantil dos erros da validação cruzada para o nível de "
                "atendimento escolhido. O teste mostra se a promessa foi cumprida.")
    c1, c2 = st.columns([1, 3])
    modelo_sim = c1.selectbox("Modelo de previsão", MODELOS, index=MODELOS.index(ESCOLHIDO))
    nivel = c1.slider("Nível de atendimento desejado", 0.50, 0.99, 0.90, step=0.01, format="%.2f")
    seguranca = max(0.0, D["quantis"].loc[round(nivel, 2), modelo_sim])

    y, p = prev["vendas"].to_numpy(), prev[modelo_sim].to_numpy()
    atingido = np.mean(y <= p + seguranca)
    c1.metric("Estoque de segurança (por item)", f"{br(seguranca, 0)} un.")
    c1.metric("Atendimento atingido no teste", f"{br(100 * atingido, 1)}%",
              f"{br(100 * (atingido - nivel), 1)} p.p. vs alvo", delta_color="off")
    c1.metric("Falta média (por item/dia)", f"{br(np.mean(np.clip(y - p - seguranca, 0, None)), 1)} un.")
    c1.metric("Sobra média (por item/dia)", f"{br(np.mean(np.clip(p + seguranca - y, 0, None)), 1)} un.")

    # Curva de troca entre falta e sobra para todos os níveis
    curva = []
    for nv in D["quantis"].index:
        sg = max(0.0, D["quantis"].loc[nv, modelo_sim])
        curva.append({"nível": nv, "Falta média": np.mean(np.clip(y - p - sg, 0, None)),
                      "Sobra média": np.mean(np.clip(p + sg - y, 0, None))})
    curva = pd.DataFrame(curva)
    fig = go.Figure()
    for col, cor in [("Sobra média", "#2a78d6"), ("Falta média", "#eb6834")]:
        fig.add_trace(go.Scatter(x=100 * curva["nível"], y=curva[col], name=f"{col} (excesso)" if "Sobra" in col else f"{col} (ruptura)",
                                 line=dict(color=cor, width=2.5),
                                 hovertemplate="Nível %{x:.0f}%<br>%{y:.1f} un.<extra>" + col + "</extra>"))
    fig.add_vline(x=100 * nivel, line_dash="dash", line_color="#1f1f1f", line_width=1,
                  annotation_text=f"escolhido: {100 * nivel:.0f}%", annotation_position="top left")
    fig.update_layout(**LAYOUT, height=400, hovermode="x unified",
                      title=titulo("Troca entre falta e sobra conforme o nível de atendimento (teste)"),
                      xaxis_title="Nível de atendimento desejado (%)", yaxis_title="Unidades por item por dia")
    c2.plotly_chart(fig, width="stretch")
    sem_seg = np.mean(y <= p)
    c2.caption(f"Só a previsão, sem estoque de segurança, já atende {br(100 * sem_seg, 0)}% dos dias. Por isso a "
               "curva fica plana nos níveis mais baixos. Cada ponto acima disso custa sobra: é o preço de não "
               "conseguir antecipar os picos de venda.")

    st.divider()
    st.markdown("#### Pedido sugerido para um dia")
    d1, d2 = st.columns(2)
    loja_sim = d1.selectbox("Loja ", sorted(prev["loja"].unique()))
    datas = sorted(prev["data"].dt.date.unique())
    dia = d2.selectbox("Dia", datas, index=len(datas) - 1, format_func=lambda d: f"{d:%d/%m/%Y}")
    rec = prev[(prev["loja"] == loja_sim) & (prev["data"].dt.date == dia)][["produto", "categoria", "estoque_lag_1", modelo_sim]]
    rec = rec.rename(columns={"estoque_lag_1": "Estoque atual", modelo_sim: "Previsão"}).reset_index(drop=True)
    rec["Estoque atual"] = rec["Estoque atual"].round().astype(int)
    st.caption("Edite a coluna **Estoque atual** com o estoque contado na loja; o pedido é recalculado. "
               "O valor inicial é o último estoque conhecido (dia anterior).")
    editado = st.data_editor(rec, disabled=["produto", "categoria", "Previsão"], hide_index=True,
                             width="stretch", key=f"ed_{loja_sim}_{dia}",
                             column_config={"Previsão": st.column_config.NumberColumn(format="%.1f"),
                                            "Estoque atual": st.column_config.NumberColumn(min_value=0, step=1)})
    editado["Previsão + segurança"] = editado["Previsão"] + seguranca
    editado["Pedido sugerido"] = np.ceil(np.clip(editado["Previsão + segurança"] - editado["Estoque atual"], 0, None)).astype(int)
    st.markdown(f"**Pedido sugerido** (estoque de segurança de {br(seguranca, 0)} un. por item)")
    st.dataframe(editado[["produto", "Previsão + segurança", "Estoque atual", "Pedido sugerido"]],
                 hide_index=True, width="stretch",
                 column_config={"Previsão + segurança": st.column_config.NumberColumn(format="%.0f"),
                                "Pedido sugerido": st.column_config.ProgressColumn(
                                    format="%d un.", min_value=0,
                                    max_value=int(max(1, editado["Pedido sugerido"].max())))})
    st.metric("Total a pedir", f"{br(editado['Pedido sugerido'].sum(), 0)} unidades",
              f"{(editado['Pedido sugerido'] > 0).sum()} de {len(editado)} produtos", delta_color="off")
    st.download_button("Baixar pedido (CSV)", editado.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       file_name=f"pedido_{loja_sim}_{dia:%Y%m%d}.csv", mime="text/csv")

st.divider()
st.caption("Fonte dos dados: Retail Store Inventory Forecasting Dataset (Anirudh Singh Chauhan, Kaggle, CC0), base "
           "sintética. Resultados gerados pelo notebook GS_GiroInteligente_Completo.ipynb · "
           "[Código no GitHub](https://github.com/pedrodeorocha/giro-inteligente-previsao-demanda)")
