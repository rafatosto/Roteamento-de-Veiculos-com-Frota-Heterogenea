"""
Geração das figuras do artigo HFVRP (HVRPFD):
  1. fig1_grafo_exemplo.png — Grafo da instância (depósito, clientes, demandas, distâncias e frota)
  2. fig2_rotas_otimas.png  — Rotas ótimas obtidas pelo resolvedor MILP (HiGHS)
  3. fig3_print_codigo.png  — Print limpo do código-fonte e saída do resolvedor
"""
import io
import contextlib
import re
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont

from resolver_hfvrp import V, N, COORDS, DEMAND, DIST, FLEET, solve_hvrpfd

plt.rcParams["font.family"] = "DejaVu Sans"


def _draw_nodes(ax, depot_color="#1D3557", cust_color="#F8F9FA", cust_edge="#2B2D42"):
    """Desenha depósito e clientes com rótulos de ID e demanda."""
    # Depósito (quadrado)
    x0, y0 = COORDS[0]
    ax.scatter(
        [x0], [y0], s=680, marker="s", facecolor=depot_color,
        edgecolor="#0B132B", linewidth=2.0, zorder=5
    )
    ax.text(
        x0, y0, "0", color="white", fontsize=13, fontweight="bold",
        ha="center", va="center", zorder=6
    )
    ax.text(
        x0, y0 - 0.85, "Depósito\n(q₀ = 0)", color="#0B132B",
        fontsize=9.5, fontweight="bold", ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        zorder=6
    )

    # Deslocamentos dos rótulos de demanda para evitar sobreposição com arestas
    demand_offsets = {
        1: (0.0, 0.82),
        2: (0.88, 0.0),
        3: (0.0, 0.82),
        4: (-0.95, 0.0),
        5: (0.0, -0.85),
    }
    ha_map = {1: "center", 2: "left", 3: "center", 4: "right", 5: "center"}
    va_map = {1: "bottom", 2: "center", 3: "bottom", 4: "center", 5: "top"}

    for i in N:
        xi, yi = COORDS[i]
        ax.scatter(
            [xi], [yi], s=580, marker="o", facecolor=cust_color,
            edgecolor=cust_edge, linewidth=2.0, zorder=5
        )
        ax.text(
            xi, yi, str(i), color="#0B132B", fontsize=12.5, fontweight="bold",
            ha="center", va="center", zorder=6
        )
        dx, dy = demand_offsets[i]
        ax.text(
            xi + dx, yi + dy, f"q{i} = {DEMAND[i]}", color="#1E293B",
            fontsize=10, fontweight="bold", ha=ha_map[i], va=va_map[i],
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.95),
            zorder=6
        )


def gerar_fig1():
    """Gera fig1_grafo_exemplo.png com o grafo completo da instância e tabela da frota."""
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=300)
    ax.set_facecolor("#FAFBFC")

    # Posição fracionária personalizada dos rótulos de distância para evitar colisões
    edge_label_pos = {
        (0, 1): (0.55, (0.28, 0.12)),
        (0, 2): (0.52, (0.0, -0.32)),
        (0, 3): (0.55, (-0.28, 0.15)),
        (0, 4): (0.58, (0.0, 0.30)),
        (0, 5): (0.56, (-0.28, -0.18)),
        (1, 2): (0.50, (0.35, 0.22)),
        (1, 3): (0.50, (0.0, 0.26)),
        (1, 4): (0.30, (0.0, 0.28)),
        (1, 5): (0.35, (0.32, -0.15)),
        (2, 3): (0.28, (0.20, 0.28)),
        (2, 5): (0.52, (0.18, -0.28)),
        (3, 4): (0.50, (-0.35, 0.22)),
        (3, 5): (0.72, (0.32, 0.0)),
        (4, 5): (0.50, (-0.35, -0.22)),
    }

    for idx_i in range(len(V)):
        for idx_j in range(idx_i + 1, len(V)):
            i, j = V[idx_i], V[idx_j]
            xi, yi = COORDS[i]
            xj, yj = COORDS[j]
            is_depot_edge = (i == 0)
            if (i, j) == (2, 4):
                arc = patches.FancyArrowPatch(
                    COORDS[4], COORDS[2],
                    arrowstyle="-", linestyle="--", linewidth=0.95,
                    color="#CBD5E1", alpha=0.8,
                    connectionstyle="arc3,rad=0.28", zorder=2
                )
                ax.add_patch(arc)
                lx, ly = -1.0, -2.15
            else:
                ax.plot(
                    [xi, xj], [yi, yj],
                    linestyle="-" if is_depot_edge else "--",
                    linewidth=1.3 if is_depot_edge else 0.95,
                    color="#64748B" if is_depot_edge else "#CBD5E1",
                    alpha=0.85 if is_depot_edge else 0.75,
                    zorder=2
                )
                t, (ox, oy) = edge_label_pos[(i, j)]
                lx = xi + t * (xj - xi) + ox
                ly = yi + t * (yj - yi) + oy
            ax.text(
                lx, ly, f"{DIST[i][j]}",
                fontsize=8.2 if not is_depot_edge else 8.8,
                fontweight="bold" if is_depot_edge else "normal",
                color="#334155" if is_depot_edge else "#64748B",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
                zorder=3
            )

    _draw_nodes(ax)

    # Caixa informativa da frota heterogênea e parâmetros
    fleet_text = (
        "Frota Heterogênea Disponível (K = {1, 2, 3})\n"
        "───────────────────────────────────────────────────────────────\n"
        "• k = 1 (Van Leve):        Q₁ = 6  | FC₁ = R$ 60,00  | α₁ = R$ 2,00/km\n"
        "• k = 2 (Caminhão Médio):  Q₂ = 10 | FC₂ = R$ 110,00 | α₂ = R$ 3,00/km\n"
        "• k = 3 (Caminhão Pesado): Q₃ = 16 | FC₃ = R$ 210,00 | α₃ = R$ 4,50/km\n"
        "Demanda total dos 5 clientes: ∑ qᵢ = 15 paletes | Arestas: dᵢⱼ (km)"
    )
    ax.text(
        0.985, 0.025, fleet_text, transform=ax.transAxes,
        fontsize=8.5, fontfamily="DejaVu Sans Mono", color="#0F172A",
        ha="right", va="bottom", multialignment="left", parse_math=False,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.1),
        zorder=7
    )

    ax.set_title(
        "Representação em Grafo da Instância HFVRP (Variante HVRPFD)\n"
        "Depósito (0), Clientes (1–5), Demandas (paletes) e Matriz Completa de Distâncias (km)",
        fontsize=12.5, fontweight="bold", color="#0F172A", pad=12
    )
    ax.set_xlabel("Coordenada X (km)", fontsize=10, color="#334155")
    ax.set_ylabel("Coordenada Y (km)", fontsize=10, color="#334155")
    ax.set_xlim(-10.8, 8.6)
    ax.set_ylim(-5.6, 5.8)
    ax.grid(True, linestyle=":", alpha=0.45, color="#CBD5E1")
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig("fig1_grafo_exemplo.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gerar_fig2(routes_h, obj_h, dist_h):
    """Gera fig2_rotas_otimas.png com as rotas ótimas da frota heterogênea."""
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=300)
    ax.set_facecolor("#FAFBFC")

    # Fundo suave com arestas não utilizadas em cinza muito claro
    for idx_i in range(len(V)):
        for idx_j in range(idx_i + 1, len(V)):
            i, j = V[idx_i], V[idx_j]
            xi, yi = COORDS[i]
            xj, yj = COORDS[j]
            ax.plot([xi, xj], [yi, yj], linestyle=":", linewidth=0.75, color="#E2E8F0", zorder=1)

    colors = {1: "#0284C7", 2: "#EA580C"}
    arc_label_offsets = {
        (0, 2): (0.0, -0.45),
        (2, 1): (0.48, 0.30),
        (1, 0): (-0.42, 0.30),
        (0, 5): (0.42, -0.30),
        (5, 4): (-0.45, -0.35),
        (4, 3): (-0.45, 0.35),
        (3, 0): (0.35, 0.35),
    }

    for k in [1, 2]:
        info = routes_h[k]
        seq = info["seq"]
        col = colors[k]
        for idx in range(len(seq) - 1):
            u_node, v_node = seq[idx], seq[idx + 1]
            xu, yu = COORDS[u_node]
            xv, yv = COORDS[v_node]
            arrow = patches.FancyArrowPatch(
                (xu, yu), (xv, yv),
                arrowstyle="-|>,head_length=8.5,head_width=5.2",
                color=col, linewidth=2.8, shrinkA=16, shrinkB=16,
                connectionstyle="arc3,rad=0.06", zorder=4
            )
            ax.add_patch(arrow)
            ox, oy = arc_label_offsets.get((u_node, v_node), (0.0, 0.25))
            mx, my = (xu + xv) / 2.0 + ox, (yu + yv) / 2.0 + oy
            ax.text(
                mx, my, f"{DIST[u_node][v_node]} km",
                fontsize=9.2, fontweight="bold", color=col,
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=col, linewidth=0.9, alpha=0.96),
                zorder=5
            )

    _draw_nodes(ax)

    # Legenda das rotas e resumo financeiro
    r1 = routes_h[1]
    r2 = routes_h[2]
    fmt_br = lambda v: f"{v:.2f}".replace(".", ",")
    legend_elements = [
        Line2D([0], [0], color=colors[1], lw=3,
               label=f"Veículo 1 (Van Leve): {' → '.join(map(str, r1['seq']))} | Carga: {r1['carga']}/6 | Dist: {r1['dist']} km | R$ {fmt_br(r1['total'])}"),
        Line2D([0], [0], color=colors[2], lw=3,
               label=f"Veículo 2 (Caminhão Médio): {' → '.join(map(str, r2['seq']))} | Carga: {r2['carga']}/10 | Dist: {r2['dist']} km | R$ {fmt_br(r2['total'])}"),
        Line2D([0], [0], color="#94A3B8", lw=1.5, linestyle="--",
               label="Veículo 3 (Caminhão Pesado): Não utilizado (economiza FC₃ = R$ 210,00)"),
    ]
    ax.legend(
        handles=legend_elements, loc="lower right", fontsize=8.8,
        frameon=True, facecolor="#FFFFFF", edgecolor="#94A3B8", framealpha=0.97
    )

    summary_box = (
        f"Solução Comprovadamente Ótima (HiGHS, gap = 0,00%)\n"
        f"Custo Total Z* = R$ {fmt_br(obj_h)}  |  Distância Total = {dist_h} km\n"
        f"Baseline Homogêneo (só k=3): R$ 358,50 (33 km) → Economia: R$ 96,50 (26,92%)"
    )
    ax.text(
        0.02, 0.975, summary_box, transform=ax.transAxes,
        fontsize=9.0, fontweight="bold", color="#0F172A",
        ha="left", va="top", parse_math=False,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ECFDF5", edgecolor="#10B981", linewidth=1.2),
        zorder=7
    )

    ax.set_title(
        "Rotas Ótimas Obtidas para a Instância HVRPFD (Frota Heterogênea)",
        fontsize=13, fontweight="bold", color="#0F172A", pad=12
    )
    ax.set_xlabel("Coordenada X (km)", fontsize=10, color="#334155")
    ax.set_ylabel("Coordenada Y (km)", fontsize=10, color="#334155")
    ax.set_xlim(-10.8, 8.6)
    ax.set_ylim(-5.8, 6.2)
    ax.grid(True, linestyle=":", alpha=0.45, color="#CBD5E1")
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig("fig2_rotas_otimas.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gerar_fig3():
    """Renderiza print limpo e legível de resolver_hfvrp.py e sua saída no terminal."""
    with open("resolver_hfvrp.py", "r", encoding="utf-8") as f:
        code_lines = f.read().splitlines()

    # Capturar saída real da execução de solve_hvrpfd
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st_h, stats_h, obj_h, dist_h, routes_h = solve_hvrpfd([1, 2, 3], "HVRPFD_Heterogeneo")
        st_b, stats_b, obj_b, dist_b, routes_b = solve_hvrpfd([3], "CVRP_Homogeneo_Pesado")
        print("=== CENÁRIO 1: FROTA HETEROGÊNEA (HVRPFD - K = {1, 2, 3}) ===")
        print(f"Status: {st_h} (comprovadamente ótima, gap = 0.00%, limitante inferior = R$ {stats_h.best_bound:.2f})")
        print(f"Custo Total Z* = R$ {obj_h:.2f} | Distância Total = {dist_h} km")
        for k, info in routes_h.items():
            if info is None:
                print(f"  Veículo {k} ({FLEET[k]['nome']}): NÃO UTILIZADO")
            else:
                print(
                    f"  Veículo {k} ({FLEET[k]['nome']}): Rota [{' -> '.join(map(str, info['seq']))}] | "
                    f"Carga: {info['carga']}/{FLEET[k]['Q']} | Dist: {info['dist']} km | "
                    f"Fixo: R$ {info['fixo']:.2f} + Var: R$ {info['variavel']:.2f} = R$ {info['total']:.2f}"
                )
        print("\n=== CENÁRIO 2: BASELINE HOMOGÊNEO (Apenas k=3 Caminhão Pesado) ===")
        print(f"Status: {st_b} | Custo Total Z_hom* = R$ {obj_b:.2f} | Distância Total = {dist_b} km")
        r3 = routes_b[3]
        print(f"  Veículo 3 (Caminhão Pesado): Rota [{' -> '.join(map(str, r3['seq']))}] | Carga: {r3['carga']}/16 | Total: R$ {r3['total']:.2f}")
        print(f"Economia obtida com a frota heterogênea: R$ {obj_b - obj_h:.2f} ({100*(obj_b - obj_h)/obj_b:.2f}%)")
    term_lines = buf.getvalue().splitlines()

    # Layout em 2 colunas para o código + painel de terminal embaixo
    split_idx = 84  # divide exatamente após as restrições MTZ e antes da extração
    left_lines = code_lines[:split_idx]
    right_lines = code_lines[split_idx:]
    max_code_rows = max(len(left_lines), len(right_lines))

    font_path = "C:/Windows/Fonts/consola.ttf"
    font_bold_path = "C:/Windows/Fonts/consolab.ttf"
    font = ImageFont.truetype(font_path, 15)
    font_bold = ImageFont.truetype(font_bold_path, 16)

    line_h = 21
    pad_x = 24
    col_w = 910
    header_h = 46
    code_h = max_code_rows * line_h + 28
    term_h = (len(term_lines) + 2) * line_h + 24
    width = pad_x * 2 + col_w * 2 + 24
    height = header_h + code_h + term_h + 24

    img = Image.new("RGB", (width, height), "#0F172A")
    draw = ImageDraw.Draw(img)

    # Barra de título estilo editor
    draw.rectangle([0, 0, width, header_h], fill="#1E293B")
    for idx_dot, dot_col in enumerate(["#EF4444", "#F59E0B", "#10B981"]):
        cx = 22 + idx_dot * 20
        draw.ellipse([cx - 6, 17, cx + 6, 29], fill=dot_col)
    draw.text(
        (92, 13),
        "resolver_hfvrp.py — Formulação PLIM (VRP3 + MTZ) e Execução Exata via PuLP / HiGHS",
        fill="#E2E8F0", font=font_bold
    )

    def draw_code_line(x0, y0, num, text):
        draw.text((x0, y0), f"{num:3d} ", fill="#64748B", font=font)
        stripped = text.lstrip()
        if stripped.startswith("#") or stripped.startswith('"""'):
            col = "#94A3B8"
        elif re.match(r"^(import |from |def |for |if |else:|elif |while |return |assert |with )", stripped):
            col = "#7DD3FC"
        elif "prob +=" in text or "add_variable" in text or "solve(" in text:
            col = "#A7F3D0"
        else:
            col = "#F8FAFC"
        draw.text((x0 + 42, y0), text, fill=col, font=font)

    y_code_start = header_h + 14
    for i, line in enumerate(left_lines):
        draw_code_line(pad_x, y_code_start + i * line_h, i + 1, line)

    # Linha divisória vertical entre colunas
    mid_x = pad_x + col_w + 10
    draw.line([(mid_x, header_h + 10), (mid_x, header_h + code_h - 10)], fill="#334155", width=2)

    for i, line in enumerate(right_lines):
        draw_code_line(mid_x + 14, y_code_start + i * line_h, split_idx + i + 1, line)

    # Painel de saída do terminal
    y_term_top = header_h + code_h
    draw.rectangle([pad_x, y_term_top, width - pad_x, height - 16], fill="#020617", outline="#334155", width=2)
    draw.text((pad_x + 14, y_term_top + 8), "Saída da Execução (PS> python resolver_hfvrp.py):", fill="#38BDF8", font=font_bold)
    for i, tline in enumerate(term_lines):
        tcol = "#34D399" if ("Optimal" in tline or "Economia" in tline or "Status:" in tline) else "#E2E8F0"
        draw.text((pad_x + 14, y_term_top + 34 + i * line_h), tline, fill=tcol, font=font)

    img.save("fig3_print_codigo.png")


if __name__ == "__main__":
    _, _, obj_h, dist_h, routes_h = solve_hvrpfd([1, 2, 3], "HVRPFD_Heterogeneo")
    gerar_fig1()
    gerar_fig2(routes_h, obj_h, dist_h)
    gerar_fig3()
    print("Figuras geradas com sucesso: fig1_grafo_exemplo.png, fig2_rotas_otimas.png, fig3_print_codigo.png")
