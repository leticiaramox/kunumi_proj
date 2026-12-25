"""
Algoritmo genético com RELAÇÕES entre métricas.

Além de decidir quais métricas entram e com que peso (como em ag_metricas.py),
cada indivíduo carrega REGRAS: uma métrica extra só entra na resposta quando o
resultado parcial de outra passa de um limiar.

Cromossomo de um indivíduo:
    base   : incluir[j] (0/1) e peso[j]      → termos que sempre contam
    regras : lista de (gatilho, sentido, limiar, alvo, peso)

    Regra "SE Vendi < 0.40 ENTÃO + 0.6·MTLD" quer dizer: nos conjuntos em que o
    Vendi é baixo, o MTLD passa a contar; nos outros, não.

    O gatilho pode ser uma métrica ou o PARCIAL, isto é, a resposta que os termos
    de base já deram. Ex.: "SE PARCIAL > 0.7 ENTÃO + 0.3·QuaseDuplicados".

    resposta = Σ incluir_j·peso_j·m_j  +  Σ_regras [condição]·peso·m_alvo

A cada geração, além de incluir/excluir métricas e ajustar pesos, a mutação pode
CRIAR uma regra, APAGAR uma regra, mover o limiar ou trocar o gatilho/alvo.
A elite garante que a melhor resposta nunca piora.

Uso:
    python ag_metricas_regras.py              # dados sintéticos com uma interação escondida
    python ag_metricas_regras.py dados.npz    # seus dados: X, y, tam

Requer: pip install numpy scipy
"""

import sys
import numpy as np
from scipy.stats import spearmanr

METRICAS = ["MTLD", "Compressao", "CompressaoPOS", "Vendi",
            "EntropiaTematica", "QuaseDuplicados", "Tamanho"]
PARCIAL = -1             # índice especial: o gatilho é a resposta parcial dos termos de base
SEMENTE = 7
POPULACAO = 80
GERACOES = 80
ELITE = 4
MAX_REGRAS = 3
P_INCLUIR = 0.12
P_PESO = 0.3
PASSO = 0.15
P_NOVA_REGRA = 0.25
P_APAGA_REGRA = 0.10
CUSTO_METRICA = 0.01     # por métrica de base
CUSTO_REGRA = 0.015      # por regra (uma regra precisa "pagar" o próprio custo)
PENAL_TAMANHO = 0.5

rng = np.random.default_rng(SEMENTE)


# ============================================================== indivíduo
def nova_regra(n_met):
    gatilho = rng.choice([PARCIAL] + list(range(n_met)))
    return {"gatilho": int(gatilho), "sentido": rng.choice(["<", ">"]),
            "limiar": float(rng.uniform(0.2, 0.8)), "alvo": int(rng.integers(n_met)),
            "peso": float(rng.uniform(0, 1))}


def novo_individuo(n_met):
    incl = np.zeros(n_met, dtype=int)
    incl[rng.choice(n_met, rng.integers(1, 3), replace=False)] = 1
    return {"incl": incl, "pesos": rng.uniform(0, 1, n_met), "regras": []}


def copiar(ind):
    return {"incl": ind["incl"].copy(), "pesos": ind["pesos"].copy(),
            "regras": [dict(r) for r in ind["regras"]]}


# ============================================================== resposta e fitness
def normalizar(v):
    amp = np.ptp(v)
    return (v - v.min()) / amp if amp > 1e-12 else np.zeros_like(v)


def resposta(ind, X):
    parcial = X @ (ind["incl"] * ind["pesos"])
    total = parcial.copy()
    parcial_n = normalizar(parcial)               # o limiar do PARCIAL é em escala 0–1
    for r in ind["regras"]:
        g = parcial_n if r["gatilho"] == PARCIAL else X[:, r["gatilho"]]
        cond = g < r["limiar"] if r["sentido"] == "<" else g > r["limiar"]
        total += cond * r["peso"] * X[:, r["alvo"]]
    return total


def fitness(ind, X, y, tam):
    if ind["incl"].sum() == 0:
        return -1.0
    r = resposta(ind, X)
    if np.std(r) < 1e-9:
        return -1.0
    validade = spearmanr(r, y).correlation
    dep_tam = abs(spearmanr(r, tam).correlation)
    return (validade - PENAL_TAMANHO * dep_tam
            - CUSTO_METRICA * ind["incl"].sum() - CUSTO_REGRA * len(ind["regras"]))


# ============================================================== operadores
def cruzar(a, b):
    m = rng.random(len(a["incl"])) < 0.5
    filho = {"incl": np.where(m, a["incl"], b["incl"]),
             "pesos": np.where(m, a["pesos"], b["pesos"]),
             "regras": [dict(r) for r in a["regras"] + b["regras"] if rng.random() < 0.5]}
    filho["regras"] = filho["regras"][:MAX_REGRAS]
    return filho


def mutar(ind, n_met):
    ind = copiar(ind)
    vira = rng.random(n_met) < P_INCLUIR
    ind["incl"][vira] = 1 - ind["incl"][vira]
    aj = rng.random(n_met) < P_PESO
    ind["pesos"][aj] = np.clip(ind["pesos"][aj] + rng.normal(0, PASSO, aj.sum()), 0, 1)

    for r in ind["regras"]:                        # ajustes finos nas regras existentes
        if rng.random() < 0.3:
            r["limiar"] = float(np.clip(r["limiar"] + rng.normal(0, 0.1), 0, 1))
        if rng.random() < 0.3:
            r["peso"] = float(np.clip(r["peso"] + rng.normal(0, PASSO), 0, 1))
        if rng.random() < 0.05:
            r["alvo"] = int(rng.integers(n_met))
        if rng.random() < 0.05:
            r["gatilho"] = int(rng.choice([PARCIAL] + list(range(n_met))))
        if rng.random() < 0.05:
            r["sentido"] = "<" if r["sentido"] == ">" else ">"

    # Poda: peso quase zero = a métrica ou a regra não faz nada, então sai.
    ind["incl"][ind["pesos"] < 0.05] = 0
    ind["regras"] = [r for r in ind["regras"] if r["peso"] >= 0.05]

    if ind["regras"] and rng.random() < P_APAGA_REGRA:
        ind["regras"].pop(int(rng.integers(len(ind["regras"]))))
    if len(ind["regras"]) < MAX_REGRAS and rng.random() < P_NOVA_REGRA:
        ind["regras"].append(nova_regra(n_met))
    return ind


def torneio(fit, k=3):
    c = rng.choice(len(fit), k, replace=False)
    return c[np.argmax(fit[c])]


def descrever(ind, nomes):
    partes = [f"{ind['pesos'][j]:.2f}·{nomes[j]}" for j in np.flatnonzero(ind["incl"])]
    texto = " + ".join(partes) if partes else "(nada)"
    for r in ind["regras"]:
        g = "PARCIAL" if r["gatilho"] == PARCIAL else nomes[r["gatilho"]]
        texto += (f"\n      SE {g} {r['sentido']} {r['limiar']:.2f} "
                  f"ENTÃO + {r['peso']:.2f}·{nomes[r['alvo']]}")
    return texto


# ============================================================== evolução
def evoluir(X, y, tam, nomes):
    n_met = X.shape[1]
    pop = [novo_individuo(n_met) for _ in range(POPULACAO)]
    ultimo = None
    for g in range(1, GERACOES + 1):
        fit = np.array([fitness(i, X, y, tam) for i in pop])
        ordem = np.argsort(-fit)
        melhor = pop[ordem[0]]
        desc = descrever(melhor, nomes)
        if desc != ultimo:                          # só imprime quando a melhor medida muda
            print(f"geração {g:>2}  melhor = {fit[ordem[0]]:+.3f}\n      {desc}")
            ultimo = desc
        nova = [copiar(pop[i]) for i in ordem[:ELITE]]
        while len(nova) < POPULACAO:
            nova.append(mutar(cruzar(pop[torneio(fit)], pop[torneio(fit)]), n_met))
        pop = nova
    fit = np.array([fitness(i, X, y, tam) for i in pop])
    return pop[int(np.argmax(fit))]


# ============================================================== dados de exemplo
def dados_sinteticos(n=300):
    """Diversidade 'verdadeira' com uma INTERAÇÃO escondida:
         0,5·Vendi + 0,2·Entropia, e o MTLD só conta quando o Vendi é baixo (< 0,4)."""
    tam = rng.uniform(1_000, 20_000, n)
    vendi, mtld, ent = rng.uniform(0, 1, (3, n))
    y = 0.5 * vendi + 0.2 * ent + 0.6 * mtld * (vendi < 0.4) + rng.normal(0, 0.03, n)
    comp = 0.6 * mtld + 0.4 * rng.uniform(0, 1, n)
    comp_pos, dup = rng.uniform(0, 1, (2, n))
    tam_norm = (tam - tam.min()) / np.ptp(tam)
    X = np.column_stack([mtld, comp, comp_pos, vendi, ent, dup, tam_norm])
    return X, y, tam


def main():
    if len(sys.argv) > 1:
        d = np.load(sys.argv[1])
        X, y, tam = d["X"], d["y"], d["tam"]
    else:
        print("Sem arquivo de dados: usando conjuntos sintéticos com uma interação escondida.\n")
        X, y, tam = dados_sinteticos()

    idx = rng.permutation(len(y))
    corte = int(0.7 * len(y))
    tr, te = idx[:corte], idx[corte:]
    nomes = METRICAS[:X.shape[1]]

    melhor = evoluir(X[tr], y[tr], tam[tr], nomes)

    print("\nMedida final:\n      " + descrever(melhor, nomes))
    rho = spearmanr(resposta(melhor, X[te]), y[te]).correlation
    sem_regras = dict(copiar(melhor), regras=[])
    rho_sem = spearmanr(resposta(sem_regras, X[te]), y[te]).correlation
    print(f"\nTESTE: ρ = {rho:+.3f} com as regras  |  ρ = {rho_sem:+.3f} sem as regras")


if __name__ == "__main__":
    main()
