"""Gera avaliações de clientes fictícias de uma operadora de internet, com rótulos
(categoria e sentimento) para treinar o modelo offline e medir a acurácia dos dois métodos."""
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(5)
DATA = Path(__file__).resolve().parents[1] / "data"

FRASES = {
    "Conexão/Velocidade": {
        "negativo": ["a internet cai toda noite", "a velocidade não chega nem na metade do contratado",
                     "o wi-fi fica oscilando o tempo todo", "não consigo fazer chamada de vídeo, trava muito",
                     "ping altíssimo, impossível jogar online"],
        "positivo": ["a conexão é estável mesmo no horário de pico", "a velocidade entregue é exatamente a contratada",
                     "a fibra é muito rápida, download voando", "nunca mais tive queda de sinal"],
    },
    "Cobrança": {
        "negativo": ["cobraram um valor diferente do combinado", "veio uma taxa que eu nunca autorizei na fatura",
                     "pedi cancelamento e continuaram cobrando", "a fatura chegou em dobro esse mês"],
        "positivo": ["a fatura é clara e sem surpresas", "consegui um desconto fácil pelo app",
                     "o preço é justo pelo que entregam", "o débito automático funciona sem problemas"],
    },
    "Atendimento": {
        "negativo": ["fiquei uma hora esperando no telefone", "o atendente foi grosso e desligou na minha cara",
                     "abri três protocolos e ninguém resolveu", "o chat só responde com mensagens automáticas"],
        "positivo": ["o atendente foi muito educado e resolveu na hora", "o suporte pelo WhatsApp é rápido",
                     "me explicaram tudo com paciência", "fui atendido em menos de cinco minutos"],
    },
    "Instalação/Técnico": {
        "negativo": ["o técnico não apareceu no dia agendado", "remarcaram a instalação três vezes",
                     "o técnico deixou fios soltos pela casa", "a instalação demorou duas semanas"],
        "positivo": ["o técnico chegou no horário e foi caprichoso", "a instalação foi rápida e organizada",
                     "o técnico configurou tudo e explicou o roteador", "instalaram no dia seguinte à contratação"],
    },
}
NEUTRO = {
    "Conexão/Velocidade": ["queria saber se existe plano com mais velocidade", "a conexão é ok, nada demais"],
    "Cobrança": ["gostaria de mudar a data de vencimento da fatura", "onde vejo a segunda via do boleto?"],
    "Atendimento": ["qual o horário de funcionamento da central?", "atendimento normal, dentro do esperado"],
    "Instalação/Técnico": ["preciso mudar o roteador de cômodo, como faço?", "vou me mudar e quero transferir a instalação"],
}
ABERTURAS = ["", "Sinceramente, ", "Olha, ", "Sou cliente há 3 anos e ", "Mais uma vez: ", "Bom, ", "Pessoal, "]
FECHOS = {"negativo": [". Péssimo.", ". Vou cancelar!", ". Estou muito insatisfeito.", ".", "!!!", ". Decepcionante."],
          "positivo": [". Recomendo!", ". Parabéns!", ".", ". Muito satisfeito.", " 👏", ". Nota 10."],
          "neutro": [".", "?", ". Obrigado."]}


def main(n: int = 320) -> None:
    DATA.mkdir(exist_ok=True)
    linhas = []
    for i in range(n):
        cat = RNG.choice(list(FRASES))
        sent = RNG.choice(["negativo", "positivo", "neutro"], p=[0.5, 0.33, 0.17])
        base = RNG.choice(NEUTRO[cat] if sent == "neutro" else FRASES[cat][sent])
        # Às vezes o cliente menciona um segundo assunto (deixa a tarefa menos trivial)
        if sent != "neutro" and RNG.random() < 0.25:
            outra = RNG.choice([c for c in FRASES if c != cat])
            extra = RNG.choice(FRASES[outra][sent])
            base = f"{base}, e além disso {extra}"
        texto = (RNG.choice(ABERTURAS) + base + RNG.choice(FECHOS[sent])).strip()
        texto = texto[0].upper() + texto[1:]
        linhas.append((i + 1, texto, cat, sent))
    df = pd.DataFrame(linhas, columns=["id", "texto", "categoria_real", "sentimento_real"])
    df.to_csv(DATA / "avaliacoes.csv", index=False)
    print(f"{len(df)} avaliações salvas em {DATA / 'avaliacoes.csv'}")


if __name__ == "__main__":
    main()
