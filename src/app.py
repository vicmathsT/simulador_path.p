"""
Interface interativa do Planejador de Trajetórias para Drones (Streamlit).

Uso:
    streamlit run src/app.py

A interface só recebe parâmetros e desenha. Todo o cálculo vem dos módulos
terreno.py, calculo.py e planejador.py, os mesmos usados por main.py.
"""

import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

from astar import AStarPlanner2D  # noqa: E402
from calculo import (comprimento_de_arco, comprimento_de_arco_3d, curvatura,  # noqa: E402
                     derivada_direcional, energia_do_voo, gradiente_numerico, integral_de_linha,
                     integral_dupla, suavizar_bezier)
from main import (ALTITUDE_MAX, DESTINO, INICIO, MASSA, MORROS, POTENCIA_VOO,  # noqa: E402
                  VELOCIDADE_AR, vento)
from planejador import PlanejadorGradiente  # noqa: E402
from terreno import Terreno  # noqa: E402

LADO = 10.0  # mapa de 10 x 10 m

st.set_page_config(page_title="Planejador de Trajetórias para Drones", layout="wide")


def _pagina_principal():
    """A página principal é o restante deste arquivo; nada a fazer aqui."""


# Duas páginas: a solução final (este arquivo) e o protótipo da AV1 (prototipo_av1.py).
pagina = st.navigation([
    st.Page(_pagina_principal, title="Planejador (AV2)", default=True),
    st.Page(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prototipo_av1.py"),
            title="Protótipo AV1 (A*)", url_path="prototipo_av1"),
])
if pagina.title != "Planejador (AV2)":
    pagina.run()
    st.stop()


# ===========================================================================
# Cálculos (com cache: só refaz quando algum parâmetro muda)
# ===========================================================================
def campo_vento(fator):
    """Vento de main.py multiplicado pelo fator de intensidade escolhido na tela."""
    def w(x, y):
        P, Q = vento(x, y)
        return fator * P, fator * Q
    return w


def criar_planejador(morros, C, k_atr, k_rep, mu, margem, passo, momento, busca, fator, V,
                     potencia, massa, k_E):
    return PlanejadorGradiente(Terreno(list(morros)), k_atr=k_atr, k_rep=k_rep, mu=mu,
                               altitude_max=C, margem=margem, passo=passo, momento=momento,
                               busca_linear=busca, vento=campo_vento(fator) if fator > 0 else None,
                               velocidade_ar=V, potencia=potencia, massa=massa, k_energia=k_E)


@st.cache_data(show_spinner=False)
def planejar(morros, inicio, destino, economico, bezier, *params):
    gd = criar_planejador(morros, *params)
    t0 = time.perf_counter()
    candidatos, escolhido = [], None
    if economico:
        caminho, normas, chegou, cands, escolhido = gd.planejar_economico(inicio, destino, suavizar=bezier)
        candidatos = [{"Peso k_E": c["k_energia"], "Energia (J)": round(c["energia"], 1),
                       "Tempo de voo (s)": round(c["tempo"], 2), "Altitude máx.": round(c["fmax"], 3),
                       "Chegou": c["chegou"]} for c in cands]
    else:
        caminho, normas, chegou = gd.planejar(inicio, destino)
    tempo = time.perf_counter() - t0
    return caminho, np.array(normas), chegou, tempo, np.array(gd.passos), candidatos, escolhido


@st.cache_data(show_spinner=False)
def planejar_astar(morros, inicio, destino, C):
    terreno = Terreno(list(morros))
    astar = AStarPlanner2D(LADO, LADO, 0.2)
    astar.obstaculos_do_terreno(terreno, C)
    t0 = time.perf_counter()
    caminho = astar.planning(inicio, destino)
    return caminho, time.perf_counter() - t0


@st.cache_data(show_spinner=False)
def volume_relevo(morros):
    terreno = Terreno(list(morros))
    return integral_dupla(terreno.altura, 0, LADO, 0, LADO, n=120)


def metricas(caminho, terreno, w, V, potencia, massa):
    alturas = terreno.altura(caminho[:, 0], caminho[:, 1])
    voo = energia_do_voo(caminho, terreno, w, V, potencia, massa)
    return {
        "L": comprimento_de_arco(caminho),
        "L3": comprimento_de_arco_3d(caminho, terreno.altura),
        "W": integral_de_linha(w, caminho),
        "fmax": float(alturas.max()),
        "kmax": float(curvatura(caminho).max()),
        "voo": voo,
    }


# ===========================================================================
# Barra lateral: cenário e parâmetros
# ===========================================================================
st.sidebar.header("Cenário")

c1, c2 = st.sidebar.columns(2)
ax_ = c1.number_input("A: x", 0.0, LADO, float(INICIO[0]), 0.5)
ay_ = c2.number_input("A: y", 0.0, LADO, float(INICIO[1]), 0.5)
bx_ = c1.number_input("B: x", 0.0, LADO, float(DESTINO[0]), 0.5)
by_ = c2.number_input("B: y", 0.0, LADO, float(DESTINO[1]), 0.5)
C = st.sidebar.slider("Altitude máxima C", 0.2, 2.0, float(ALTITUDE_MAX), 0.05)

st.sidebar.caption("Morros (centro, altura A e largura s). Adicione ou remova linhas.")
tabela = st.sidebar.data_editor(
    [{"cx": cx, "cy": cy, "A": A, "s": s} for cx, cy, A, s in MORROS],
    num_rows="dynamic",
    column_config={
        "cx": st.column_config.NumberColumn("cx", min_value=0.0, max_value=LADO, step=0.1),
        "cy": st.column_config.NumberColumn("cy", min_value=0.0, max_value=LADO, step=0.1),
        "A": st.column_config.NumberColumn("A", min_value=0.0, max_value=5.0, step=0.1),
        "s": st.column_config.NumberColumn("s", min_value=0.1, max_value=5.0, step=0.1),
    },
    key="morros",
)
if hasattr(tabela, "to_dict"):  # algumas versões devolvem um DataFrame
    tabela = tabela.to_dict("records")
morros = tuple(
    (float(m["cx"]), float(m["cy"]), float(m["A"]), float(m["s"]))
    for m in tabela
    if all(m.get(c) is not None and m.get(c) == m.get(c) for c in ("cx", "cy", "A", "s")) and m["s"] > 0
)

st.sidebar.header("Gradiente descendente")
k_atr = st.sidebar.slider("k_atr (atração ao destino)", 0.1, 5.0, 1.0, 0.1)
k_rep = st.sidebar.slider("k_rep (repulsão do relevo)", 0.0, 20.0, 4.0, 0.5)
mu = st.sidebar.slider("μ (peso da penalidade)", 0.0, 300.0, 150.0, 5.0)
margem = st.sidebar.slider("Margem de segurança", 0.0, 0.5, 0.15, 0.01)
passo = st.sidebar.slider("Passo máximo α_max (m)", 0.01, 0.30, 0.05, 0.01)
momento = st.sidebar.slider("Momento", 0.0, 0.95, 0.7, 0.05)
busca = st.sidebar.checkbox("Busca linear do passo (seção áurea)", value=True,
                            help="Escolhe α_k minimizando U ao longo da direção. Desligada, α_k = α_max.")
bezier = st.sidebar.checkbox("Suavizar as rotas com Bézier", value=True)
comparar = st.sidebar.checkbox("Comparar com o A*", value=True)

st.sidebar.header("Vento e bateria")
fator = st.sidebar.slider("Intensidade do vento", 0.0, 2.0, 1.0, 0.1,
                          help="0 desliga o vento; 1 é o campo definido em main.py.")
V = st.sidebar.slider("Velocidade do drone no ar V (m/s)", 3.0, 10.0, float(VELOCIDADE_AR), 0.5)
potencia = st.sidebar.slider("Potência de voo P_voo (W)", 50.0, 300.0, float(POTENCIA_VOO), 10.0)
massa = st.sidebar.slider("Massa do drone (kg)", 0.5, 5.0, float(MASSA), 0.1)
economico = st.sidebar.checkbox("Escolher a rota de menor energia", value=True,
                                help="Gera rotas com pesos k_E = 0; 0,5; 1 e 2 e fica com a de menor "
                                     "energia que respeita C.")
k_E = st.sidebar.slider("Peso da energia k_E", 0.0, 3.0, 0.0, 0.25, disabled=economico,
                        help="Usado quando a escolha automática está desligada.")

# ===========================================================================
# Execução
# ===========================================================================
inicio = (ax_, ay_)
destino = (bx_, by_)
terreno = Terreno(list(morros))
w = campo_vento(fator)
params = (C, k_atr, k_rep, mu, margem, passo, momento, busca, fator, V, potencia, massa, k_E)
gd = criar_planejador(morros, *params)
m_as = None

with st.spinner("Calculando a rota..."):
    caminho, normas, chegou, tempo, passos, candidatos, escolhido = planejar(
        morros, inicio, destino, economico, bezier, *params)
    final = suavizar_bezier(caminho) if bezier else caminho
    m_gd = metricas(final, terreno, w, V, potencia, massa)
    kmax_bruto = float(curvatura(caminho).max())
    if comparar:
        caminho_as, tempo_as = planejar_astar(morros, inicio, destino, C)
        if len(caminho_as):
            final_as = suavizar_bezier(caminho_as) if bezier else caminho_as
            m_as = metricas(final_as, terreno, w, V, potencia, massa)

st.title("Planejador de Trajetórias para Drones")
st.write(
    "O drone vai de **A** até **B** descendo pelo campo potencial "
    "U = ½·k_atr·|p − B|² + k_rep·f(x, y) + ½·μ·max(0, f − C̃)², "
    "com C̃ = C − margem. A cada iteração o tamanho do passo sai de uma minimização em uma "
    "variável, o vento empurra o drone e a iteração seguinte corrige a rota. No fim, a rota é "
    "suavizada com curvas de Bézier. Mude o cenário e os parâmetros na barra lateral."
)

if not chegou:
    st.warning(f"O gradiente descendente não chegou ao destino em {len(normas)} iterações "
               "(provável mínimo local). Tente outro passo, momento ou k_rep.")
if comparar and m_as is None:
    st.info("O A* não encontrou caminho: A ou B está dentro de uma região com f(x, y) > C.")

# Métricas principais
def comparacao(chave, unidade, casas=2):
    if not m_as:
        return None
    return f"{m_gd[chave] - m_as[chave]:+.{casas}f} {unidade} vs A*"


cols = st.columns(6)
cols[0].metric("Comprimento da rota", f"{m_gd['L']:.2f} m", comparacao("L", "m"),
               delta_color="inverse")
cols[1].metric("Altitude máxima", f"{m_gd['fmax']:.3f}",
               "dentro do limite" if m_gd["fmax"] <= C else f"{m_gd['fmax'] - C:+.3f} acima de C",
               delta_color="normal" if m_gd["fmax"] <= C else "inverse")
cols[2].metric("Tempo de voo", f"{m_gd['voo']['tempo']:.2f} s")
cols[3].metric("Energia gasta ∫P dt", f"{m_gd['voo']['energia']:.0f} J",
               f"{m_gd['voo']['energia'] - m_as['voo']['energia']:+.0f} J vs A*" if m_as else None,
               delta_color="inverse")
cols[4].metric("Trabalho do vento ∫F·dr", f"{m_gd['W']:+.2f} J")
cols[5].metric("Iterações", f"{len(normas)}", f"{tempo * 1000:.0f} ms de cálculo", delta_color="off")

# ===========================================================================
# Posição do drone, iteração por iteração
# ===========================================================================
k = st.slider("Posição do drone (iteração)", 0, len(caminho) - 1, len(caminho) - 1)
p = caminho[k]
destino_arr = np.array(destino, dtype=float)
grad_f = terreno.gradiente(p[0], p[1])
grad_U = gd.gradiente_potencial(p, destino_arr)
w_p = np.array(w(p[0], p[1])) if fator > 0 else np.zeros(2)
alfa_k = passos[k] if k < len(passos) else None
_, inclinacao = terreno.plano_tangente(p[0], p[1])
rumo = destino_arr - p
taxa_subida = derivada_direcional(grad_f, rumo)

xs = np.linspace(0, LADO, 140)
X, Y = np.meshgrid(xs, xs)
Z = terreno.altura(X, Y)

aba_mapa, aba_3d, aba_conv, aba_voo, aba_calc = st.tabs(
    ["Mapa e campo −∇U", "Superfície 3D", "Convergência e altitude", "Velocidade e energia",
     "Cálculos no ponto"])

with aba_mapa:
    col_fig, col_info = st.columns([3, 1])
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.contourf(X, Y, Z, levels=20, cmap="terrain", alpha=0.6)
    if Z.max() > C:
        ax.contour(X, Y, Z, levels=[C], colors="k", linewidths=1.8, linestyles="--")
    xq = np.linspace(0.25, LADO - 0.25, 18)
    Xq, Yq = np.meshgrid(xq, xq)
    U_x = np.zeros_like(Xq)
    U_y = np.zeros_like(Yq)
    for i in range(Xq.shape[0]):
        for j in range(Xq.shape[1]):
            g = gd.gradiente_potencial(np.array([Xq[i, j], Yq[i, j]]), destino_arr)
            n = np.hypot(g[0], g[1]) + 1e-9
            U_x[i, j], U_y[i, j] = -g[0] / n, -g[1] / n
    ax.quiver(Xq, Yq, U_x, U_y, color="gray", alpha=0.55, width=0.003)
    if fator > 0:
        xv = np.linspace(0.5, LADO - 0.5, 8)
        Xv, Yv = np.meshgrid(xv, xv)
        Pv, Qv = w(Xv, Yv)
        ax.quiver(Xv, Yv, Pv, Qv, color="teal", alpha=0.6, width=0.004, scale=12, label="vento w")
    if m_as:
        ax.plot(final_as[:, 0], final_as[:, 1], "b--", lw=1.6, label="A*")
    ax.plot(caminho[:, 0], caminho[:, 1], color="r", lw=1.2, alpha=0.35)
    ax.plot(caminho[:k + 1, 0], caminho[:k + 1, 1], "r-", lw=3.0, label="Gradiente descendente")
    if bezier:
        ax.plot(final[:, 0], final[:, 1], "m-", lw=1.4, label="Rota final (Bézier)")
    ax.plot(*p, marker="o", color="orange", ms=11, mec="k", label="Drone")
    ng = np.hypot(grad_U[0], grad_U[1])
    if ng > 1e-3 and np.hypot(*rumo) > passo:  # no destino ∇U ≈ 0 e a seta não tem direção
        ax.arrow(p[0], p[1], -0.8 * grad_U[0] / ng, -0.8 * grad_U[1] / ng, width=0.05,
                 color="orange", ec="k", length_includes_head=True)
    ax.plot(*inicio, "go", ms=12, label="Início (A)")
    ax.plot(*destino, "bo", ms=12, label="Destino (B)")
    ax.set_xlim(0, LADO)
    ax.set_ylim(0, LADO)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Curvas de nível, −∇U e restrição f(x, y) = {C:.2f} (tracejado)")
    ax.legend(loc="upper left", fontsize=8)
    col_fig.pyplot(fig)
    plt.close(fig)

    col_info.subheader(f"Iteração {k}")
    col_info.markdown(
        f"- **Posição:** ({p[0]:.2f}; {p[1]:.2f})\n"
        f"- **Altitude f(x, y):** {float(terreno.altura(p[0], p[1])):.3f}\n"
        f"- **∇f:** ({grad_f[0]:+.3f}; {grad_f[1]:+.3f})\n"
        f"- **∇U:** ({grad_U[0]:+.3f}; {grad_U[1]:+.3f})\n"
        f"- **|∇U|:** {ng:.3f}\n"
        f"- **Inclinação máxima |∇f|:** {inclinacao:.3f}\n"
        f"- **Subida rumo a B (∇f · u):** {taxa_subida:+.3f}\n"
        f"- **Vento w(p):** ({w_p[0]:+.2f}; {w_p[1]:+.2f}) m/s\n"
        f"- **Passo α_k escolhido:** " + (f"{alfa_k:.3f} m" if alfa_k is not None else "chegada")
    )
    col_info.caption("A seta laranja é −∇U: a direção do próximo passo, antes do custo de energia, do momento e do vento.")
    if m_as:
        col_info.subheader("A*")
        col_info.markdown(
            f"- **Comprimento:** {m_as['L']:.2f} m\n"
            f"- **Altitude máxima:** {m_as['fmax']:.3f}\n"
            f"- **Tempo de voo:** {m_as['voo']['tempo']:.2f} s\n"
            f"- **Energia:** {m_as['voo']['energia']:.0f} J\n"
            f"- **Trabalho do vento:** {m_as['W']:+.2f} J\n"
            f"- **Tempo de cálculo:** {tempo_as * 1000:.1f} ms"
        )

with aba_3d:
    fig = plt.figure(figsize=(9, 6.5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, Z, cmap="terrain", alpha=0.7, linewidth=0)
    zc = terreno.altura(caminho[:k + 1, 0], caminho[:k + 1, 1]) + 0.05
    ax.plot(caminho[:k + 1, 0], caminho[:k + 1, 1], zc, "r-", lw=2.5)
    ax.scatter([p[0]], [p[1]], [float(terreno.altura(p[0], p[1])) + 0.05], color="orange", s=60)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z = f(x, y)")
    ax.set_title("Superfície do terreno e trajetória sobre o relevo")
    st.pyplot(fig)
    plt.close(fig)

with aba_conv:
    col1, col2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(normas, color="purple")
    ax.axvline(min(k, len(normas) - 1), color="orange", ls=":")
    ax.set_title("Norma do gradiente |∇U| por iteração")
    ax.set_xlabel("iteração")
    ax.set_ylabel("|∇U|")
    ax.grid(True, ls="--", alpha=0.5)
    col1.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    s_gd = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(caminho, axis=0).T))])
    ax.plot(s_gd, terreno.altura(caminho[:, 0], caminho[:, 1]), "r-", alpha=0.5, label="GD, rota bruta")
    if bezier:
        s_f = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(final, axis=0).T))])
        ax.plot(s_f, terreno.altura(final[:, 0], final[:, 1]), "m-", label="Rota final (Bézier)")
    if m_as:
        s_as = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(final_as, axis=0).T))])
        ax.plot(s_as, terreno.altura(final_as[:, 0], final_as[:, 1]), "b--", label="A*")
    ax.axhline(C, color="k", ls=":", label="limite C")
    ax.axvline(s_gd[k], color="orange", ls=":")
    ax.set_title("Altitude do relevo sob o drone")
    ax.set_xlabel("distância percorrida s [m]")
    ax.set_ylabel("f(x(s), y(s))")
    ax.legend(fontsize=8)
    ax.grid(True, ls="--", alpha=0.5)
    col2.pyplot(fig)
    plt.close(fig)

with aba_voo:
    st.caption("Velocidade em relação ao solo v(t) = r′(t) ≈ Δr/Δt. Cada Δt vem da equação "
               "|Δr − w·Δt| = V·Δt: o drone mantém V em relação ao ar e corrige o rumo contra o vento.")
    col1, col2 = st.columns(2)
    rotas = [("Rota final GD", m_gd, "m-")] + ([("A*", m_as, "b--")] if m_as else [])
    fig, ax = plt.subplots(figsize=(6, 4))
    for nome, m, estilo in rotas:
        t_ = np.cumsum(m["voo"]["dts"])
        ax.plot(t_, np.hypot(*m["voo"]["v"].T), estilo, label=nome)
    ax.axhline(V, color="k", ls=":", label="V (sem vento)")
    ax.set_title("Velocidade em relação ao solo |v(t)|")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("|v| [m/s]")
    ax.legend(fontsize=8)
    ax.grid(True, ls="--", alpha=0.5)
    col1.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for nome, m, estilo in rotas:
        t_ = np.cumsum(m["voo"]["dts"])
        ax.plot(t_, np.cumsum(m["voo"]["potencia"] * m["voo"]["dts"]), estilo, label=nome)
    ax.set_title("Energia acumulada E(t) = ∫₀ᵗ P dτ")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("E [J]")
    ax.legend(fontsize=8)
    ax.grid(True, ls="--", alpha=0.5)
    col2.pyplot(fig)
    plt.close(fig)
    subida = m_gd["voo"]["energia"] - potencia * m_gd["voo"]["tempo"]
    st.markdown(
        f"- **Potência:** P(t) = P_voo + m·g·max(0, dz/dt), com dz/dt = ∇f · r′(t) (regra da cadeia)\n"
        f"- **Energia da rota final:** {m_gd['voo']['energia']:.1f} J, sendo "
        f"{potencia * m_gd['voo']['tempo']:.1f} J para voar e {subida:.1f} J para subir o relevo"
    )

    if candidatos:
        st.subheader("Rotas candidatas")
        st.caption("O rumo econômico só olha o próximo passo, então o planejador compara rotas inteiras: "
                   "para cada peso k_E calcula E = ∫P dt e escolhe a menor entre as que respeitam C.")
        for i, c in enumerate(candidatos):
            c["Escolhida"] = "✔" if i == escolhido else ""
        st.dataframe(candidatos, hide_index=True)

with aba_calc:
    g_num = gradiente_numerico(terreno.altura, p[0], p[1])
    st.subheader("Gradiente analítico x numérico no ponto atual")
    st.markdown(
        f"- **Analítico (regra da cadeia):** ({grad_f[0]:+.6f}; {grad_f[1]:+.6f})\n"
        f"- **Numérico (diferenças centrais, h = 10⁻⁵):** ({g_num[0]:+.6f}; {g_num[1]:+.6f})\n"
        f"- **Diferença:** {np.hypot(*(grad_f - g_num)):.2e}"
    )
    st.subheader("Integrais")
    volume = volume_relevo(morros)
    exato = sum(2 * np.pi * A * s ** 2 for _, _, A, s in morros)
    st.markdown(
        f"- **Volume de relevo ∬f dA (soma de Riemann, 120 × 120):** {volume:.3f} m³\n"
        f"- **Referência Σ 2π·A·s²** (exata se os morros estiverem inteiros dentro do mapa): {exato:.3f} m³\n"
        f"- **Comprimento de arco acompanhando o relevo:** {m_gd['L3']:.3f} m"
    )

    st.subheader("Busca linear do passo na iteração atual")
    if alfa_k is not None and k + 1 < len(caminho):
        e_k = (caminho[k + 1] - caminho[k]) / alfa_k
        alfas = np.linspace(0, passo, 80)
        phis = [float(gd.potencial(*(p + a * e_k), destino_arr)) for a in alfas]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.plot(alfas, phis, color="purple")
        ax.axvspan(0, 0.1 * passo, color="gray", alpha=0.2, label="fora do intervalo")
        ax.axvline(alfa_k, color="orange", ls="--", label=f"α_k = {alfa_k:.4f}")
        ax.set_xlabel("α [m]")
        ax.set_ylabel("φ(α) = U(p_k + α·e_k)")
        ax.legend(fontsize=8)
        ax.grid(True, ls="--", alpha=0.5)
        st.pyplot(fig, width="content")
        plt.close(fig)
        st.caption("A seção áurea procura o mínimo de φ em [α_max/10, α_max]. Quando o mínimo cai "
                   "no fim do intervalo, o terreno à frente está livre; quando cai antes, o passo "
                   "encolhe para não subir o morro. Na saída de mínimos locais o passo é α_max.")
    else:
        st.write("O drone já chegou ao destino nesta iteração.")

    st.subheader("Suavização com Bézier")
    st.markdown(
        f"- **Curvatura máxima κ = |dθ/ds| da rota bruta:** {kmax_bruto:.2f} rad/m\n"
        f"- **Curvatura máxima da rota final:** {m_gd['kmax']:.2f} rad/m\n"
        "- Cada quina vira B(t) = (1 − t)²·M₀ + 2t(1 − t)·P + t²·M₁; nas junções as derivadas "
        "B′ têm a mesma direção, então a rota não tem bicos."
    )
