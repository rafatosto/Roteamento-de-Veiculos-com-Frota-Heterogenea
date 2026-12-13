"""
Resolução Exata do HFVRP (variante HVRPFD) via PLIM — Formulação VRP3 + MTZ
Referência base: Toth & Vigo (2014), Seções 1.2.2, 1.3.4 e 9.3; Miller, Tucker & Zemlin (1960).
"""
import pulp

# 1. Dados da Instância (1 depósito + 5 clientes, 3 veículos heterogêneos)
V = [0, 1, 2, 3, 4, 5]          # 0 = depósito; 1..5 = clientes
N = [1, 2, 3, 4, 5]
COORDS = {
    0: (0, 0), 1: (3, 4), 2: (6, 0),
    3: (-4, 3), 4: (-8, 0), 5: (-4, -3),
}
DEMAND = {0: 0, 1: 3, 2: 3, 3: 4, 4: 3, 5: 2}  # demanda total = 15 paletes

# Matriz simétrica de distâncias d_ij (em km)
DIST = {
    0: {0: 0,  1: 5,  2: 6,  3: 5,  4: 8,  5: 5},
    1: {0: 5,  1: 0,  2: 5,  3: 7,  4: 12, 5: 10},
    2: {0: 6,  1: 5,  2: 0,  3: 10, 4: 14, 5: 10},
    3: {0: 5,  1: 7,  2: 10, 3: 0,  4: 5,  5: 6},
    4: {0: 8,  1: 12, 2: 14, 3: 5,  4: 0,  5: 5},
    5: {0: 5,  1: 10, 2: 10, 3: 6,  4: 5,  5: 0},
}

# Verificar simetria e desigualdade triangular da matriz de distâncias
for i in V:
    for j in V:
        assert DIST[i][j] == DIST[j][i], f"Assimetria em ({i},{j})"
        for m in V:
            assert DIST[i][j] <= DIST[i][m] + DIST[m][j], f"Desig. triangular violada ({i},{m},{j})"

# Frota heterogênea K = {1, 2, 3}: capacidade Q_k, custo fixo FC_k, custo/km alpha_k
FLEET = {
    1: {"nome": "Van Leve",        "Q": 6,  "FC": 60.0,  "alpha": 2.0},
    2: {"nome": "Caminhão Médio",  "Q": 10, "FC": 110.0, "alpha": 3.0},
    3: {"nome": "Caminhão Pesado", "Q": 16, "FC": 210.0, "alpha": 4.5},
}


def solve_hvrpfd(fleet_keys, label="HVRPFD"):
    """Constrói e resolve o PLIM de 3 índices com restrições MTZ."""
    prob = pulp.LpProblem(label, pulp.LpMinimize)
    K = list(fleet_keys)

    # Variáveis de decisão binárias e contínuas (MTZ)
    x = {
        (i, j, k): prob.add_variable(f"x_{i}_{j}_{k}", cat="Binary")
        for i in V for j in V if i != j for k in K
    }
    y = {
        (i, k): prob.add_variable(f"y_{i}_{k}", cat="Binary")
        for i in V for k in K
    }
    u = {
        (i, k): prob.add_variable(f"u_{i}_{k}", lowBound=DEMAND[i], upBound=FLEET[k]["Q"])
        for i in N for k in K
    }

    # Função objetivo: custos fixos de ativação + custos variáveis por arco e veículo
    prob += (
        pulp.lpSum(FLEET[k]["FC"] * y[0, k] for k in K)
        + pulp.lpSum(
            FLEET[k]["alpha"] * DIST[i][j] * x[i, j, k]
            for i in V for j in V if i != j for k in K
        ),
        "Custo_Total",
    )

    # (1) Cada cliente é atendido por exatamente um veículo
    for i in N:
        prob += pulp.lpSum(y[i, k] for k in K) == 1, f"Visita_Unica_{i}"

    # (2)-(3) Conservação de fluxo e acoplamento para clientes
    for k in K:
        for i in N:
            prob += pulp.lpSum(x[i, j, k] for j in V if j != i) == y[i, k], f"Saida_{i}_{k}"
            prob += pulp.lpSum(x[j, i, k] for j in V if j != i) == y[i, k], f"Entrada_{i}_{k}"

        # (4) Saída e retorno ao depósito (uso opcional do veículo k)
        prob += pulp.lpSum(x[0, j, k] for j in N) == y[0, k], f"Dep_Saida_{k}"
        prob += pulp.lpSum(x[i, 0, k] for i in N) == y[0, k], f"Dep_Retorno_{k}"

        # (5) Eliminação de sub-rotas e capacidade (MTZ)
        Qk = FLEET[k]["Q"]
        for i in N:
            for j in N:
                if i != j:
                    prob += (
                        u[i, k] - u[j, k] + Qk * x[i, j, k] <= Qk - DEMAND[j],
                        f"MTZ_{i}_{j}_{k}",
                    )

    # Resolução exata com solver HiGHS (Branch-and-Cut)
    solver = pulp.getSolver("HiGHS", msg=False)
    stats = prob.solve(solver)
    status = stats.status_str
    assert status == "Optimal", f"Solver não atingiu otimalidade: {status}"

    # Extração das rotas, custos e verificação explícita das restrições
    routes = {}
    total_dist = 0
    recomputed_cost = 0.0
    visited_all = []

    for k in K:
        used = round(pulp.value(y[0, k])) == 1
        if not used:
            routes[k] = None
            continue
        seq = [0]
        curr = 0
        while True:
            nxt = [j for j in V if j != curr and round(pulp.value(x[curr, j, k])) == 1]
            assert len(nxt) == 1, f"Erro de fluxo em {curr} para veículo {k}"
            curr = nxt[0]
            seq.append(curr)
            if curr == 0:
                break
        clientes_rota = seq[1:-1]
        visited_all.extend(clientes_rota)
        carga = sum(DEMAND[c] for c in clientes_rota)
        dist_rota = sum(DIST[seq[idx]][seq[idx + 1]] for idx in range(len(seq) - 1))
        custo_fixo = FLEET[k]["FC"]
        custo_var = FLEET[k]["alpha"] * dist_rota
        assert carga <= FLEET[k]["Q"], f"Capacidade excedida no veículo {k}"
        total_dist += dist_rota
        recomputed_cost += custo_fixo + custo_var
        routes[k] = {
            "seq": seq,
            "carga": carga,
            "dist": dist_rota,
            "fixo": custo_fixo,
            "variavel": custo_var,
            "total": custo_fixo + custo_var,
            "u_vals": {c: round(pulp.value(u[c, k]), 4) for c in clientes_rota},
        }

    assert sorted(visited_all) == N, f"Clientes atendidos incorretos: {visited_all}"
    obj_val = pulp.value(prob.objective)
    assert abs(obj_val - recomputed_cost) < 1e-6, "Divergência na função objetivo"

    return status, stats, obj_val, total_dist, routes


if __name__ == "__main__":
    print("=== CENÁRIO 1: FROTA HETEROGÊNEA (HVRPFD - K = {1, 2, 3}) ===")
    st_h, stats_h, obj_h, dist_h, routes_h = solve_hvrpfd([1, 2, 3], "HVRPFD_Heterogeneo")
    gap_pct = (stats_h.gap_rel or 0.0) * 100.0
    print(
        f"Status: {st_h} (comprovadamente ótima, gap = {gap_pct:.2f}%, "
        f"limitante inferior = R$ {stats_h.best_bound:.2f})"
    )
    print(f"Custo Total Z* = R$ {obj_h:.2f} | Distância Total = {dist_h} km")
    for k, info in routes_h.items():
        if info is None:
            print(f"  Veículo {k} ({FLEET[k]['nome']}): NÃO UTILIZADO")
        else:
            rota_str = " -> ".join(map(str, info["seq"]))
            print(
                f"  Veículo {k} ({FLEET[k]['nome']}): Rota [{rota_str}] | "
                f"Carga: {info['carga']}/{FLEET[k]['Q']} | Dist: {info['dist']} km | "
                f"Fixo: R$ {info['fixo']:.2f} + Var: R$ {info['variavel']:.2f} = R$ {info['total']:.2f} | "
                f"MTZ u: {info['u_vals']}"
            )

    print("\n=== CENÁRIO 2: BASELINE HOMOGÊNEO (Apenas k=3 Caminhão Pesado) ===")
    st_b, stats_b, obj_b, dist_b, routes_b = solve_hvrpfd([3], "CVRP_Homogeneo_Pesado")
    print(f"Status: {st_b} | Custo Total Z_hom* = R$ {obj_b:.2f} | Distância Total = {dist_b} km")
    for k, info in routes_b.items():
        if info is not None:
            rota_str = " -> ".join(map(str, info["seq"]))
            print(
                f"  Veículo {k} ({FLEET[k]['nome']}): Rota [{rota_str}] | "
                f"Carga: {info['carga']}/{FLEET[k]['Q']} | Dist: {info['dist']} km | "
                f"Fixo: R$ {info['fixo']:.2f} + Var: R$ {info['variavel']:.2f} = R$ {info['total']:.2f}"
            )
    economia = obj_b - obj_h
    print(f"\nEconomia obtida com a frota heterogênea: R$ {economia:.2f} ({100 * economia / obj_b:.2f}%)")
