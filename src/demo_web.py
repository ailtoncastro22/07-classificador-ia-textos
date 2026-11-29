"""Gera a demo web do classificador (outputs/demo.html).

O modelo offline (TF-IDF + regressão logística) é exportado para JSON e roda em JavaScript no
navegador: o visitante digita uma avaliação e vê assunto, sentimento, probabilidades e as palavras
que mais pesaram na decisão. A página também traz um explorador das 320 avaliações, com as
previsões feitas em validação cruzada (cada texto classificado por um modelo que não o viu).

Uso:  python src/demo_web.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from classificar import CATEGORIAS, SENTIMENTOS
from painel import gerar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

RAIZ = Path(__file__).resolve().parents[1]

# Reproduz o TfidfVectorizer + LogisticRegression do scikit-learn em JavaScript
JS_MODELO = r"""
function tokens(texto) {
  const t = texto.toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "");
  return t.match(/[\p{L}\p{N}_]{2,}/gu) || [];
}
function vetorizar(texto, M) {
  const tk = tokens(texto), cont = new Map();
  const termos = [...tk, ...tk.slice(1).map((t, i) => tk[i] + " " + t)];
  for (const t of termos) { const j = M.vocab[t]; if (j !== undefined) cont.set(j, (cont.get(j) || 0) + 1); }
  const x = new Map(); let norma = 0;
  for (const [j, c] of cont) { const v = (1 + Math.log(c)) * M.idf[j]; x.set(j, v); norma += v * v; }
  norma = Math.sqrt(norma) || 1;
  for (const [j, v] of x) x.set(j, v / norma);
  return x;
}
function prever(texto, M, alvo) {
  const x = vetorizar(texto, M), m = M[alvo];
  const z = m.classes.map((_, k) => { let s = m.intercepto[k]; for (const [j, v] of x) s += v * m.coef[k][j]; return s; });
  const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b, 0);
  const prob = e.map((v) => v / t), k = prob.indexOf(Math.max(...prob));
  const pesos = [...x].map(([j, v]) => [M.termos[j], v * m.coef[k][j]]).sort((a, b) => b[1] - a[1]);
  return { classe: m.classes[k], prob, classes: m.classes, pesos };
}
"""


def treinar(textos, rotulos):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode"),
                         LogisticRegression(max_iter=2000, C=5)).fit(textos, rotulos)


def main():
    df = pd.read_csv(RAIZ / "data" / "avaliacoes.csv")
    modelo = {}
    for alvo, col in (("categoria", "categoria_real"), ("sentimento", "sentimento_real")):
        pipe = treinar(df.texto, df[col])
        vec, lr = pipe.named_steps["tfidfvectorizer"], pipe.named_steps["logisticregression"]
        if "vocab" not in modelo:
            termos = vec.get_feature_names_out().tolist()
            modelo.update(termos=termos, vocab={t: i for i, t in enumerate(termos)}, idf=np.round(vec.idf_, 4).tolist())
        assert vec.get_feature_names_out().tolist() == modelo["termos"]
        modelo[alvo] = {"classes": lr.classes_.tolist(), "coef": np.round(lr.coef_, 4).tolist(),
                        "intercepto": np.round(lr.intercept_, 4).tolist()}
        df[alvo + "_prevista"] = cross_val_predict(
            make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode"),
                          LogisticRegression(max_iter=2000, C=5)), df.texto, df[col], cv=5)

    # O JS precisa dar a mesma resposta que o Python: confere nas 320 avaliações antes de publicar
    import json, subprocess, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "m.json").write_text(json.dumps(modelo), encoding="utf-8")
        (Path(tmp) / "t.json").write_text(json.dumps(df.texto.tolist()), encoding="utf-8")
        (Path(tmp) / "t.js").write_text(JS_MODELO + """
const fs = require("fs"), M = JSON.parse(fs.readFileSync(process.argv[2])), T = JSON.parse(fs.readFileSync(process.argv[3]));
console.log(JSON.stringify(T.map((t) => [prever(t, M, "categoria").classe, prever(t, M, "sentimento").classe])));""", encoding="utf-8")
        try:
            js = json.loads(subprocess.run(["node", str(Path(tmp) / "t.js"), str(Path(tmp) / "m.json"), str(Path(tmp) / "t.json")],
                                           capture_output=True, text=True, encoding="utf-8", check=True).stdout)
            py = list(zip(treinar(df.texto, df.categoria_real).predict(df.texto), treinar(df.texto, df.sentimento_real).predict(df.texto)))
            iguais = sum(tuple(a) == tuple(b) for a, b in zip(js, py))
            print(f"Paridade Python × JavaScript: {iguais}/{len(df)} previsões iguais")
        except FileNotFoundError:
            print("(node não encontrado: pulei a checagem de paridade Python × JavaScript)")

    dados = {"modelo": modelo, "categorias": CATEGORIAS, "sentimentos": SENTIMENTOS,
             "avaliacoes": df[["texto", "categoria_real", "sentimento_real", "categoria_prevista", "sentimento_prevista"]].values.tolist(),
             "exemplos": ["A internet cai toda noite e ninguém resolve, já liguei três vezes.",
                          "Fui cobrado duas vezes na fatura deste mês, quero o estorno.",
                          "O técnico chegou no horário e deixou tudo funcionando, muito educado!",
                          "Gostaria de saber como mudo a data de vencimento do boleto."]}

    css = """
.entrada{width:100%;min-height:90px;font-size:1rem;padding:10px;resize:vertical}
.res{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:12px}
@media (max-width:700px){.res{grid-template-columns:1fr}}
.prob{display:grid;grid-template-columns:150px 1fr 48px;gap:6px;align-items:center;font-size:.85rem;margin:4px 0}
.prob .b{height:10px;border-radius:5px;background:var(--grid);overflow:hidden}
.prob .b i{display:block;height:100%;border-radius:5px;background:var(--s1);transition:width .2s}
.prob.top{font-weight:650}
.rotulo{font-size:1.3rem;font-weight:650;margin:2px 0 8px}
.palavras{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.palavras span{font-size:.8rem;border-radius:6px;padding:2px 8px;background:var(--hover);border:1px solid var(--line)}
.ex{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.ex button{font-size:.78rem;padding:4px 9px}
"""
    corpo = """
<div class="grade">
  <div class="cartao largo"><h2>Teste o classificador</h2>
    <p class="nota">Escreva uma avaliação de cliente de uma operadora de internet. O modelo roda no seu navegador, sem servidor e sem API.</p>
    <textarea class="entrada" id="texto" placeholder="Ex.: A conexão está lenta desde ontem e o suporte não atende."></textarea>
    <div class="ex" id="exemplos"></div>
    <div class="res">
      <div><span class="dica">Assunto</span><div class="rotulo" id="r-cat">–</div><div id="p-cat"></div></div>
      <div><span class="dica">Sentimento</span><div class="rotulo" id="r-sent">–</div><div id="p-sent"></div></div>
    </div>
    <p class="dica" style="margin:12px 0 0">Palavras que mais pesaram para o assunto escolhido:</p><div class="palavras" id="palavras"></div>
  </div>
</div>
<h2 style="margin:26px 0 8px">Explorar as 320 avaliações</h2>
<div class="filtros">
  <label>Assunto<select id="f-cat"></select></label>
  <label>Sentimento<select id="f-sent"></select></label>
  <label>Resultado<select id="f-acerto"><option value="">Todos</option><option value="1">Acertos</option><option value="0">Erros do modelo</option></select></label>
  <label>Buscar<input type="search" id="f-busca" placeholder="palavra no texto"></label>
</div>
<section class="kpis" id="kpis"></section>
<div class="grade">
  <div class="cartao"><h2>Assunto × sentimento</h2><p class="nota">Rótulos reais, no filtro atual</p><div class="area-grafico"><canvas id="g-mix"></canvas></div></div>
  <div class="cartao"><h2>Acerto do modelo por assunto</h2><p class="nota">Validação cruzada (5 partes)</p><div class="area-grafico"><canvas id="g-acerto"></canvas></div></div>
  <div class="cartao largo"><div class="tabela-wrap" id="tabela"></div></div>
</div>"""

    script = JS_MODELO + r"""
const M = D.modelo;
const corSent = { negativo: "--crit", neutro: "--text2", positivo: "--good" };
$("#exemplos").innerHTML = D.exemplos.map((e, i) => `<button class="botao" data-e="${i}">${esc(e.slice(0, 42))}…</button>`).join("");
$$("[data-e]").forEach((b) => b.addEventListener("click", () => { $("#texto").value = D.exemplos[+b.dataset.e]; classificar(); }));
function barras(sel, r) {
  const k = r.classes.indexOf(r.classe);
  $(sel).innerHTML = r.classes.map((c, i) => `<div class="prob ${i === k ? "top" : ""}"><span>${esc(c)}</span><div class="b"><i style="width:${(100 * r.prob[i]).toFixed(1)}%"></i></div><span style="text-align:right">${pct(100 * r.prob[i], 0)}</span></div>`).join("");
}
function classificar() {
  const t = $("#texto").value.trim();
  if (!t) { $("#r-cat").textContent = $("#r-sent").textContent = "–"; $("#p-cat").innerHTML = $("#p-sent").innerHTML = $("#palavras").innerHTML = ""; return; }
  const c = prever(t, M, "categoria"), s = prever(t, M, "sentimento");
  $("#r-cat").textContent = c.classe; $("#r-sent").innerHTML = selo(s.classe, corSent[s.classe]).replace('class="selo"', 'class="selo" style="font-size:1rem;--c:var(' + corSent[s.classe] + ')"');
  barras("#p-cat", c); barras("#p-sent", s);
  const pos = c.pesos.filter((p) => p[1] > 0).slice(0, 8);
  $("#palavras").innerHTML = pos.length ? pos.map(([t]) => `<span>${esc(t)}</span>`).join("") : '<span class="dica">nenhuma palavra conhecida pelo modelo</span>';
}
$("#texto").addEventListener("input", classificar);

const [TXT, CR, SR, CP, SP] = [0, 1, 2, 3, 4];
opcoes("#f-cat", D.categorias); opcoes("#f-sent", D.sentimentos);
function atualizar() {
  const fc = $("#f-cat").value, fs = $("#f-sent").value, fa = $("#f-acerto").value, b = $("#f-busca").value.trim().toLowerCase(), s = SERIES();
  const ls = D.avaliacoes.filter((a) => (!fc || a[CR] === fc) && (!fs || a[SR] === fs) && (!b || a[TXT].toLowerCase().includes(b)) &&
    (fa === "" || +(a[CR] === a[CP] && a[SR] === a[SP]) === +fa));
  const acC = ls.filter((a) => a[CR] === a[CP]).length, acS = ls.filter((a) => a[SR] === a[SP]).length;
  kpis("#kpis", [{ rotulo: "Avaliações", valor: nf(ls.length) }, { rotulo: "Acerto no assunto", valor: ls.length ? pct(100 * acC / ls.length) : "–" },
    { rotulo: "Acerto no sentimento", valor: ls.length ? pct(100 * acS / ls.length) : "–" },
    { rotulo: "Negativas", valor: ls.length ? pct(100 * ls.filter((a) => a[SR] === "negativo").length / ls.length) : "–" }]);
  const corS = { negativo: cor("--crit"), neutro: cor("--axis"), positivo: cor("--good") };
  grafico("g-mix", { type: "bar", data: { labels: D.categorias, datasets: D.sentimentos.map((se) => ({ label: se, backgroundColor: corS[se],
      data: D.categorias.map((c) => ls.filter((a) => a[CR] === c && a[SR] === se).length), borderColor: cor("--surface"), borderWidth: { top: 2 } })) },
    options: { indexAxis: "y", scales: { x: { stacked: true }, y: { stacked: true, grid: { display: false } } } } });
  grafico("g-acerto", { type: "bar", data: { labels: D.categorias, datasets: [
      { label: "assunto", backgroundColor: s[0], data: D.categorias.map((c) => { const g = ls.filter((a) => a[CR] === c); return g.length ? 100 * g.filter((a) => a[CP] === c).length / g.length : null; }) },
      { label: "sentimento", backgroundColor: s[1], data: D.categorias.map((c) => { const g = ls.filter((a) => a[CR] === c); return g.length ? 100 * g.filter((a) => a[SR] === a[SP]).length / g.length : null; }) }] },
    options: { scales: { y: { min: 0, max: 100, ticks: { callback: (v) => v + "%" } }, x: { grid: { display: false } } },
      plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${pct(c.raw)}` } } } } });
  tabela("#tabela", [{ chave: "texto", rotulo: "Avaliação", html: (l) => `<span style="white-space:normal;display:block;min-width:280px">${esc(l.texto)}</span>` },
    { chave: "cr", rotulo: "Assunto (real)" }, { chave: "cp", rotulo: "Assunto (modelo)", html: (l) => (l.cp === l.cr ? esc(l.cp) : selo(l.cp, "--crit")) },
    { chave: "sr", rotulo: "Sentimento (real)" }, { chave: "sp", rotulo: "Sentimento (modelo)", html: (l) => (l.sp === l.sr ? esc(l.sp) : selo(l.sp, "--crit")) },
    { chave: "testar", rotulo: "", html: () => '<span style="color:var(--accent)">testar ↑</span>' }],
    ls.map((a) => ({ texto: a[TXT], cr: a[CR], cp: a[CP], sr: a[SR], sp: a[SP] })),
    { aoClicar: (l) => { $("#texto").value = l.texto; classificar(); scrollTo({ top: 0, behavior: "smooth" }); } });
}
$$(".filtros select, .filtros input").forEach((e) => e.addEventListener("input", atualizar));
atualizar();
if (location.hash === "#exemplo") { $("#texto").value = D.exemplos[0]; classificar(); }
"""
    destino = gerar(RAIZ / "outputs" / "demo.html", "Classificador de Avaliações: demo",
                    "Modelo offline (TF-IDF + regressão logística) exportado para rodar no navegador. "
                    "No projeto, a mesma tarefa também pode ser feita pela Claude API, com saída estruturada.",
                    dados, corpo, script, repo="07-classificador-ia-textos", css_extra=css)
    print(f"Demo salva em {destino} ({destino.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
