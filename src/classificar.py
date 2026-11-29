"""Classifica avaliações de clientes em categoria + sentimento.

Dois modos:
  --modo claude   usa a API do Claude com saída estruturada (precisa de ANTHROPIC_API_KEY no .env)
  --modo offline  usa TF-IDF + Regressão Logística (scikit-learn), sem internet

Em ambos os modos, a acurácia é medida no conjunto de teste (25% dos dados, nunca vistos no treino)."""
import argparse
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

import estilo

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"
CATEGORIAS = ["Conexão/Velocidade", "Cobrança", "Atendimento", "Instalação/Técnico"]
SENTIMENTOS = ["negativo", "neutro", "positivo"]
MODELO_CLAUDE = "claude-opus-5-5"
LOTE = 25  # avaliações por chamada à API

# ------------------------------------------------------------------ modo Claude
Categoria = Literal["Conexão/Velocidade", "Cobrança", "Atendimento", "Instalação/Técnico"]
Sentimento = Literal["negativo", "neutro", "positivo"]


class Classificacao(BaseModel):
    id: int
    categoria: Categoria
    sentimento: Sentimento
    resumo: str  # até ~10 palavras, útil para o time de CX


class Lote(BaseModel):
    resultados: list[Classificacao]


INSTRUCOES = f"""Você classifica avaliações de clientes de uma operadora de internet.
Para cada avaliação, devolva:
- categoria: o assunto PRINCIPAL ({", ".join(CATEGORIAS)}). Se houver mais de um assunto, use o primeiro mencionado.
- sentimento: negativo, neutro (dúvidas e pedidos sem elogio ou reclamação) ou positivo.
- resumo: até 10 palavras em português descrevendo o ponto central.
Devolva exatamente um resultado por avaliação, com o mesmo id."""


def classificar_claude(df: pd.DataFrame) -> pd.DataFrame:
    import anthropic
    from dotenv import load_dotenv

    load_dotenv(BASE / ".env")
    client = anthropic.Anthropic()
    saida = []
    for ini in range(0, len(df), LOTE):
        lote = df.iloc[ini:ini + LOTE]
        texto = "\n".join(f"[id={r.id}] {r.texto}" for r in lote.itertuples())
        try:
            resp = chamar_api(client, texto)
        except (TypeError, anthropic.AuthenticationError):
            raise SystemExit("Credencial inválida ou ausente: copie .env.example para .env e preencha "
                             "ANTHROPIC_API_KEY (ou rode com --modo offline).")
        if resp.stop_reason == "refusal":
            print(f"  lote {ini // LOTE + 1}: recusado, pulando")
            continue
        saida += [r.model_dump() for r in resp.parsed_output.resultados]
        print(f"  lote {ini // LOTE + 1}: {len(lote)} avaliações classificadas")
    res = pd.DataFrame(saida).rename(columns={"categoria": "categoria_prevista", "sentimento": "sentimento_previsto"})
    return df.merge(res, on="id", how="left")


def chamar_api(client, texto: str):
    return client.beta.messages.parse(
        model=MODELO_CLAUDE,
        max_tokens=16000,
        system=INSTRUCOES,
        output_config={"effort": "low"},  # classificação simples: esforço baixo = mais rápido e barato
        # Se o modelo recusar por política, a própria API tenta de novo com um modelo de fallback
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": f"Classifique as avaliações:\n\n{texto}"}],
        output_format=Lote,
    )


# ------------------------------------------------------------------ modo offline
def classificar_offline(treino: pd.DataFrame, teste: pd.DataFrame) -> pd.DataFrame:
    def modelo():
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode"),
                             LogisticRegression(max_iter=2000, C=5))
    teste = teste.copy()
    for alvo, col in (("categoria_real", "categoria_prevista"), ("sentimento_real", "sentimento_previsto")):
        m = modelo().fit(treino.texto, treino[alvo])
        teste[col] = m.predict(teste.texto)
    return teste


# ------------------------------------------------------------------ avaliação e gráficos
def avaliar(res: pd.DataFrame, modo: str) -> None:
    linhas = [f"# Avaliação — modo {modo}\n", f"Conjunto de teste: {len(res)} avaliações\n"]
    for real, prev, nome in (("categoria_real", "categoria_prevista", "Categoria"),
                             ("sentimento_real", "sentimento_previsto", "Sentimento")):
        ok = res[prev].notna()
        acc = accuracy_score(res.loc[ok, real], res.loc[ok, prev])
        print(f"{nome}: acurácia {acc:.1%}")
        linhas += [f"## {nome} — acurácia {acc:.1%}\n", "```",
                   classification_report(res.loc[ok, real], res.loc[ok, prev], zero_division=0), "```\n"]
    (OUT / f"avaliacao_{modo}.md").write_text("\n".join(linhas), encoding="utf-8")

    estilo.aplicar()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    tab = pd.crosstab(res.categoria_prevista, res.sentimento_previsto).reindex(columns=SENTIMENTOS, fill_value=0)
    tab = tab.loc[tab.sum(axis=1).sort_values().index]
    tab.plot.barh(stacked=True, ax=axes[0], color=[estilo.VERMELHO, "#C8C4B6", estilo.VERDE], width=0.7)
    axes[0].set(title="Assuntos e sentimento das avaliações", ylabel="", xlabel="nº de avaliações")
    axes[0].legend(frameon=False, loc="lower right")
    neg = (res.sentimento_previsto == "negativo").groupby(res.categoria_prevista).mean().sort_values()
    axes[1].barh(neg.index, neg.values * 100, color=estilo.VERMELHO, height=0.6)
    for y, v in enumerate(neg.values):
        axes[1].text(v * 100, y, f" {v:.0%}", va="center", fontsize=9, fontweight="bold", color=estilo.TINTA)
    axes[1].set(title="% de avaliações negativas", xlim=(0, 100))
    axes[1].xaxis.set_major_formatter(estilo.fmt_pct())
    for ax in axes:
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Classificação automática de avaliações (modo {modo})", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / f"resumo_{modo}.png", dpi=150)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modo", choices=["claude", "offline"], default="offline")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(BASE / "data" / "avaliacoes.csv")
    treino, teste = train_test_split(df, test_size=0.25, random_state=42, stratify=df.categoria_real)
    print(f"Modo {args.modo}: classificando {len(teste)} avaliações de teste...")
    res = classificar_claude(teste) if args.modo == "claude" else classificar_offline(treino, teste)
    res.to_csv(OUT / f"classificacoes_{args.modo}.csv", index=False, encoding="utf-8-sig")
    avaliar(res, args.modo)


if __name__ == "__main__":
    main()
