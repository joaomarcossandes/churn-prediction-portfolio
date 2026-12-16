# Análise e Predição de Churn — Telecom

Projeto de ponta a ponta: análise exploratória orientada por hipóteses, modelo preditivo de cancelamento e estimativa do retorno financeiro de uma campanha de retenção.

**Notebook completo (com gráficos e saídas):** [`notebooks/analise_churn.ipynb`](notebooks/analise_churn.ipynb)

## Contexto
Em telecom, reter um cliente costuma ser mais barato do que adquirir outro. A pergunta do projeto: **quem tem maior risco de cancelar, por quê, e vale a pena abordar quem o modelo aponta?**

**Base:** [Telco Customer Churn (IBM)](https://github.com/IBM/telco-customer-churn-on-icp4d) — 7.043 clientes, taxa de churn de **26,5%**.

## Principais achados (EDA)
| Fator | Churn |
|---|---|
| Contrato mensal / 1 ano / 2 anos | **42,7%** / 11,3% / 2,8% |
| Cliente com 0–6 meses / 49–72 meses | **52,9%** / 9,5% |
| Internet sem suporte técnico / com suporte | **41,6%** / 15,2% |
| Pagamento por cheque eletrônico / cartão automático | **45,3%** / 15,2% |
| Fibra óptica / DSL | **41,9%** / 19,0% |
| Fibra sem suporte nem segurança online (variável criada) | **55,0%** vs 17,0% dos demais |

![EDA](outputs/eda_churn_overview.png)

## Modelagem
- Split estratificado 80/20 e `Pipeline` com `StandardScaler` + `OneHotEncoder` dentro de `StratifiedKFold` (5 folds), sem *data leakage*.
- Modelos comparados: Regressão Logística, Random Forest e LightGBM.
- Variáveis criadas: `n_servicos_extras`, `fibra_sem_protecao`, `pagamento_automatico`, `ticket_vs_tenure`.

| Modelo (CV 5-fold) | ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|---|
| Random Forest | 0,847 | 0,660 | 0,790 | 0,526 |
| Regressão Logística | 0,845 | 0,658 | 0,801 | 0,520 |
| LightGBM | 0,845 | 0,658 | 0,766 | 0,536 |

Os modelos empatam na prática. Foi escolhida a **Regressão Logística** por parcimônia (mais simples e interpretável).

**Teste (1.409 clientes):** ROC-AUC **0,842** · PR-AUC **0,633** (baseline aleatório: 0,265).

## Impacto financeiro (premissas ilustrativas)
Premissas: contato custa US$ 5; 30% aceitam a oferta de 20% de desconto por 12 meses; falsos positivos que aceitam também ganham o desconto (custo).

| Estratégia (conjunto de teste) | Ganho líquido |
|---|---|
| Não fazer nada | US$ 0 |
| Abordar todos os clientes | US$ 25.912 |
| **Abordar por score do modelo (limiar 0,38, 52% da base)** | **US$ 46.617** |

Nesse limiar o modelo captura **89% dos cancelamentos** (recall) com 46% de precisão. Direcionar a campanha pelo score gera cerca de **80% mais retorno** que abordar todos.

![Avaliação](outputs/avaliacao_teste.png)

## Explicabilidade (SHAP)
Tempo de casa, contrato mensal, mensalidade/total gasto, fibra óptica e ausência de segurança online/suporte são os fatores que mais pesam.

![SHAP](outputs/shap_summary.png)

## Plano de ação
1. Migrar contratos mensais para anuais com incentivo, priorizando clientes de maior score.
2. Régua de onboarding nos primeiros 6 meses.
3. Oferecer suporte técnico/segurança online (teste gratuito) a clientes de internet sem esses serviços, principalmente fibra.
4. Incentivar pagamento automático para quem usa cheque eletrônico.
5. Abordar apenas clientes acima do limiar ótimo.

## Limitações
- Base de um único momento (sem datas): não há validação temporal nem análise de sobrevivência.
- Premissas financeiras são ilustrativas e devem vir de testes A/B em um caso real.
- Os achados são associações, não causas.

## Como executar
```bash
git clone <https://github.com/joaomarcossandes/churn-prediction-portfolio.git>
cd churn-prediction-portfolio
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook notebooks/analise_churn.ipynb
```

## Estrutura
```
├── data/telco_churn.csv
├── notebooks/analise_churn.ipynb
├── outputs/                # gráficos exportados
├── requirements.txt
└── README.md
```
