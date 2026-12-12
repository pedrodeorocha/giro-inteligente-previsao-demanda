# Giro Inteligente — previsão de demanda e recomendação de reposição

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pedrodeorocha/giro-inteligente-previsao-demanda/blob/main/GS_GiroInteligente_Completo.ipynb)
[![Abrir o painel](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://giro-inteligente.streamlit.app/)

Projeto de Data Science que transforma o histórico de vendas e estoque de pequenos comércios em uma **previsão da venda do dia seguinte** e em um **pedido de reposição sugerido**, com estoque de segurança calibrado pelo erro do próprio modelo.

## O problema

Mercearias de bairro e pequenos comércios costumam decidir quanto comprar com base na memória e na intuição. O erro aparece de dois jeitos:

- **Ruptura:** o produto acaba, a venda é perdida e o cliente precisa comprar em outro lugar.
- **Excesso:** capital de giro parado e, nos perecíveis, desperdício de alimentos.

O Giro Inteligente é uma proposta *CitizenTech*: levar ao pequeno comerciante uma ferramenta de análise que hoje só grandes redes têm. A ideia não é substituir quem decide, e sim ajudar essa pessoa a decidir melhor. O projeto se relaciona com a **ODS 12** (meta 12.3, redução do desperdício de alimentos) e a **ODS 9**.

## A solução

```
histórico de vendas  →  previsão D+1 por loja × produto  →  estoque de segurança (nível de serviço)  →  pedido sugerido
```

$$\text{pedido sugerido} = \max\big(0,\; \text{previsão} + \text{estoque de segurança} - \text{estoque atual}\big)$$

O estoque de segurança é o quantil empírico dos erros que o modelo cometeu na validação cruzada. O lojista escolhe o nível de serviço por tipo de produto: por exemplo, 95% para itens essenciais e 80% para perecíveis.

## Dados

[*Retail Store Inventory Forecasting Dataset*](https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset) (Kaggle, licença CC0). São 73.100 registros diários de 5 lojas × 20 produtos, de 01/01/2022 a 01/01/2024, com vendas, estoque, preço, desconto, promoção, clima e preço do concorrente. É uma **base sintética**, usada para validar o método.

## Método

| Etapa | O que foi feito |
|---|---|
| Qualidade | Nulos, duplicatas, completude das 100 séries e regras de negócio (nada precisou ser removido) |
| Vazamento | `Demand Forecast` removida (correlação de 0,997 com a venda); estoque e pedidos do próprio dia trocados pelo valor do dia anterior |
| Atributos | Lags de 1/7/14/28 dias e médias móveis com `shift(1)` por loja × produto, preço efetivo e relativo, calendário com codificação cíclica (seno/cosseno) |
| Divisão | Temporal: os últimos 90 dias são o teste; `TimeSeriesSplit` (5 folds de 90 dias, cortados por data) só no treino |
| Pré-processamento | `ColumnTransformer` dentro de `Pipeline` (imputação, padronização, one-hot), ajustado só no treino de cada fold |
| Modelos | Baselines (média, venda de ontem, média móvel de 7 dias), Regressão Linear, Random Forest (busca em grade) e ARIMA na série agregada de Mercearia |
| Métricas | MAE, RMSE, R², WAPE e viés |

## Principais resultados

| Modelo | MAE no teste | WAPE | R² |
|---|---|---|---|
| Média do treino (baseline) | 88,52 | 64,6% | 0,00 |
| Venda de ontem (baseline) | 119,64 | 87,3% | −1,00 |
| Regressão Linear | 88,48 | 64,6% | 0,00 |
| **Random Forest** (escolhido) | 88,50 | 64,6% | 0,00 |

- **A base não tem sinal preditivo.** Autocorrelação ≈ 0, promoção sem efeito (−0,1%), nenhuma variável com correlação acima de 0,01. Os modelos empatam com a média, e a análise mostra por quê, por quatro caminhos independentes.
- **Copiar a venda de ontem é a pior regra:** 35% mais erro que a média.
- **A incerteza foi bem medida.** Os níveis de serviço de 80%, 90% e 95%, calculados só com erros da validação, atingiram **79,9%, 90,2% e 95,3%** no teste.
- **Escolha da Random Forest:** melhor resultado na validação cruzada entre os supervisionados e sem risco de extrapolar valores absurdos.

O notebook discute também as limitações (base sintética e não brasileira, demanda censurada pela ruptura, horizonte de um dia) e os vieses que poderiam prejudicar justamente as lojas menores e menos digitalizadas, com propostas de mitigação.

## Estrutura

```
├── GS_GiroInteligente_Completo.ipynb   notebook principal: EDA, preparação, modelagem e painel
├── dados/
│   └── retail_store_inventory.csv      base original do Kaggle
├── .streamlit/config.toml             tema do painel
├── painel/                             painel interativo em Streamlit
│   ├── app.py
│   ├── requirements.txt              dependências do painel
│   └── resultados/                     métricas e previsões que o painel lê
└── requirements.txt
```

## Como executar

**No Google Colab:** clique no botão *Abrir no Colab* acima e use *Ambiente de execução → Executar tudo*. Quando o notebook pedir, envie o arquivo `dados/retail_store_inventory.csv`.

**No computador:**

```bash
git clone https://github.com/pedrodeorocha/giro-inteligente-previsao-demanda.git
cd giro-inteligente-previsao-demanda
pip install -r requirements.txt
jupyter notebook GS_GiroInteligente_Completo.ipynb
```

**Painel:** a versão online está em **https://giro-inteligente.streamlit.app/**. Para rodar no computador:

```bash
pip install -r painel/requirements.txt
streamlit run painel/app.py
```

O painel lê os arquivos de `painel/resultados/`, gerados pela seção 2.10 do notebook. Para atualizá-los, rode o notebook de novo a partir da pasta do repositório.

## Tecnologias

Python · pandas · NumPy · scikit-learn · statsmodels · Matplotlib · seaborn · Streamlit · Plotly

## Próximos passos

- Aplicar o mesmo pipeline a dados reais de vendas (PDV ou planilha do lojista), mudando só o mapeamento de colunas da seção 1.2.
- Calcular o estoque de segurança por item ou categoria, e não um valor único.
- Prever a demanda acumulada até a entrega, quando o fornecedor leva mais de um dia.

## Licença

Código distribuído sob a licença [MIT](LICENSE). A base de dados em `dados/` é do Kaggle, publicada sob [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (domínio público).

---

*Desenvolvido originalmente como trabalho em grupo na Global Solution 2026 (FIAP). Este repositório reúne e organiza a versão final do projeto.*
