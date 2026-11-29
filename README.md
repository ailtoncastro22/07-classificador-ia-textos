# 🤖 Classificador de Avaliações de Clientes com IA

🇧🇷 Português · [🇺🇸 English](README.en.md)

Classifica automaticamente avaliações de clientes de uma operadora de internet em **assunto** (Conexão, Cobrança, Atendimento, Instalação) e **sentimento** (negativo, neutro, positivo), gerando um painel para o time de experiência do cliente priorizar ações.

![Resumo](outputs/resumo_offline.png)

## 🖥️ Demo interativa
**[Abrir a demo →](https://ailtoncastro22.github.io/demos/classificador.html)**: digite uma avaliação e veja assunto, sentimento e as palavras que pesaram; o modelo roda em JavaScript, com as mesmas previsões do Python (checado nas 320 avaliações).

Para gerar localmente: `python src/demo_web.py` cria [`outputs/demo.html`](outputs/demo.html), um HTML autocontido que abre direto no navegador.

## 🎯 Desafio
Centenas de avaliações chegam por semana em texto livre. Ler e etiquetar uma a uma não escala. O objetivo é responder em minutos: **do que os clientes mais reclamam?**

## 🧠 Dois métodos, mesma avaliação
| | Modo `claude` | Modo `offline` |
|---|---|---|
| Como funciona | LLM (Claude Opus 5.5) com **saída estruturada** validada por Pydantic | **TF-IDF + Regressão Logística** (scikit-learn) |
| Precisa de dados rotulados? | Não (instruções em linguagem natural) | Sim (treino com 75% dos dados) |
| Extra | Gera um **resumo de até 10 palavras** por avaliação | — |
| Custo | Por uso da API | Grátis, roda sem internet |

Os dois são medidos no **mesmo conjunto de teste** (80 avaliações nunca vistas no treino), com relatório em `outputs/avaliacao_<modo>.md`.

### Detalhes do modo Claude
- Envia **lotes de 25 avaliações** por chamada (menos chamadas, menor custo)
- O schema de resposta é definido com **Pydantic** + `Literal`, então a API só pode devolver categorias válidas
- `effort: "low"`: classificação é uma tarefa simples, então menos raciocínio = mais rápido e barato
- Trata recusas (`stop_reason == "refusal"`) e usa o fallback automático da API

## 📊 Resultados (modo offline)
| Tarefa | Acurácia no teste |
|---|---|
| Assunto | **93,8%** |
| Sentimento | **100%** |

- **Cobrança** é o assunto com maior proporção de avaliações negativas (58%).

> ⚠️ Os textos são **sintéticos** (gerados por `src/gerar_dados.py` a partir de frases-modelo), por isso a acurácia é alta. Com avaliações reais (ex.: Reclame Aqui, Google Reviews, dataset [B2W-Reviews](https://github.com/americanas-tech/b2w-reviews01)) espera-se acurácia menor no modo offline — é justamente aí que o LLM tende a se destacar, por entender contexto, ironia e textos com mais de um assunto.

## ▶️ Como rodar
```bash
pip install -r requirements.txt
python src/gerar_dados.py
python src/classificar.py --modo offline

# Com a API do Claude:
cp .env.example .env   # e coloque sua ANTHROPIC_API_KEY
python src/classificar.py --modo claude
```

## 🛠️ Tecnologias
Python · Claude API (Anthropic SDK, structured outputs) · Pydantic · scikit-learn · pandas · Matplotlib
