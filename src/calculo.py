"""
Núcleo numérico de Cálculo I, II e III implementado pela equipe.

Nenhuma função aqui usa rotinas prontas de derivação/integração
(np.gradient, np.trapz, scipy.integrate...). O NumPy é usado apenas
para aritmética básica de vetores.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Cálculo III: derivadas parciais numéricas (diferenças centrais)
# ---------------------------------------------------------------------------
def derivada_parcial(f, x, y, var, h=1e-5):
    """
    ∂f/∂x ≈ [f(x+h, y) - f(x-h, y)] / 2h      (erro O(h²))
    ∂f/∂y ≈ [f(x, y+h) - f(x, y-h)] / 2h
    """
    if var == "x":
        return (f(x + h, y) - f(x - h, y)) / (2 * h)
    return (f(x, y + h) - f(x, y - h)) / (2 * h)


def gradiente_numerico(f, x, y, h=1e-5):
    """∇f ≈ (∂f/∂x, ∂f/∂y) por diferenças centrais."""
    return np.array([derivada_parcial(f, x, y, "x", h),
                     derivada_parcial(f, x, y, "y", h)])


def derivada_direcional(grad, direcao):
    """D_u f = ∇f · u, com u unitário: taxa de subida do terreno na direção do voo."""
    u = np.asarray(direcao, dtype=float)
    norma = np.hypot(u[0], u[1])
    if norma == 0:
        return 0.0
    return float(grad[0] * u[0] / norma + grad[1] * u[1] / norma)


# ---------------------------------------------------------------------------
# Cálculo I: comprimento de arco  L = ∫ sqrt((dx/dt)² + (dy/dt)²) dt
# ---------------------------------------------------------------------------
def comprimento_de_arco(caminho):
    """
    Trajetória discreta r(t_k) = (x_k, y_k) com t_k = k e Δt = 1.
    Em cada intervalo, r'(t) ≈ (x_{k+1} - x_k, y_{k+1} - y_k) / Δt (diferença progressiva),
    e a integral vira a soma de Riemann  L ≈ Σ |r'(t_k)| Δt.
    """
    p = np.asarray(caminho, dtype=float)
    dt = 1.0
    total = 0.0
    for k in range(len(p) - 1):
        vx = (p[k + 1, 0] - p[k, 0]) / dt
        vy = (p[k + 1, 1] - p[k, 1]) / dt
        total += np.sqrt(vx ** 2 + vy ** 2) * dt
    return float(total)


def comprimento_de_arco_3d(caminho, f):
    """
    Comprimento do voo acompanhando o relevo (drone a altura constante do solo):
        L = ∫ sqrt(x'² + y'² + z'²) dt,   com z(t) = f(x(t), y(t))
    """
    p = np.asarray(caminho, dtype=float)
    total = 0.0
    for k in range(len(p) - 1):
        dx = p[k + 1, 0] - p[k, 0]
        dy = p[k + 1, 1] - p[k, 1]
        dz = f(p[k + 1, 0], p[k + 1, 1]) - f(p[k, 0], p[k, 1])
        total += np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    return float(total)


# ---------------------------------------------------------------------------
# Cálculo III: integral de linha  W = ∫_C F · dr  (trabalho do vento)
# ---------------------------------------------------------------------------
def integral_de_linha(campo, caminho):
    """
    W = ∫ P dx + Q dy, aproximada pelo ponto médio de cada segmento.
    W > 0: o vento ajudou o drone; W < 0: o drone gastou energia contra o vento.
    """
    p = np.asarray(caminho, dtype=float)
    W = 0.0
    for k in range(len(p) - 1):
        xm = (p[k, 0] + p[k + 1, 0]) / 2
        ym = (p[k, 1] + p[k + 1, 1]) / 2
        P, Q = campo(xm, ym)
        W += P * (p[k + 1, 0] - p[k, 0]) + Q * (p[k + 1, 1] - p[k, 1])
    return float(W)


# ---------------------------------------------------------------------------
# Cálculo III: integral dupla  V = ∬_R f(x, y) dA  (soma de Riemann, ponto médio)
# ---------------------------------------------------------------------------
def integral_dupla(f, x0, x1, y0, y1, n=200):
    """
    ∬ f dA ≈ Σ Σ f(x_i*, y_j*) Δx Δy
    Ex.: volume de relevo (terra/obstáculo) dentro da região de voo.
    """
    dx = (x1 - x0) / n
    dy = (y1 - y0) / n
    total = 0.0
    for i in range(n):
        xi = x0 + (i + 0.5) * dx
        for j in range(n):
            yj = y0 + (j + 0.5) * dy
            total += f(xi, yj)
    return float(total * dx * dy)


# ---------------------------------------------------------------------------
# Cálculo I: minimização de uma função de uma variável (busca da seção áurea)
# ---------------------------------------------------------------------------
RAZAO_AUREA = (np.sqrt(5) - 1) / 2   # ≈ 0,618


def minimo_secao_aurea(phi, a, b, tol=1e-4):
    """
    Encontra o α em [a, b] que minimiza φ(α), supondo φ unimodal no intervalo
    (decresce até o mínimo e depois cresce, como numa parábola).

    Compara φ em dois pontos internos c < d e descarta o pedaço que não pode
    conter o mínimo. O intervalo encolhe pelo fator 0,618 a cada passo e, graças
    à razão áurea, um dos pontos antigos é reaproveitado: só uma avaliação nova de φ.
    No mínimo interior vale φ'(α) = 0, a condição de ponto crítico do Cálculo I.
    """
    c = b - RAZAO_AUREA * (b - a)
    d = a + RAZAO_AUREA * (b - a)
    fc, fd = phi(c), phi(d)
    while b - a > tol:
        if fc < fd:            # o mínimo está em [a, d]
            b, d, fd = d, c, fc
            c = b - RAZAO_AUREA * (b - a)
            fc = phi(c)
        else:                  # o mínimo está em [c, b]
            a, c, fc = c, d, fd
            d = a + RAZAO_AUREA * (b - a)
            fd = phi(d)
    return (a + b) / 2


# ---------------------------------------------------------------------------
# Cálculo I e III: tempo de voo com vento, velocidade v(t) = r'(t) e energia
# ---------------------------------------------------------------------------
def tempos_de_voo(caminho, campo, V):
    """
    Duração Δt de cada trecho para um drone que voa com velocidade V em relação ao ar.
    O vento w soma-se à velocidade do drone: v_solo = v_ar + w, com |v_ar| = V.
    Para percorrer o trecho Δr, o drone inclina o rumo contra o vento (correção de rota):

        Δr = (v_ar + w)·Δt   ⇒   |Δr − w·Δt| = V·Δt
        ⇒ (V² − |w|²)·Δt² + 2·(Δr · w)·Δt − |Δr|² = 0

    e Δt é a raiz positiva dessa equação do 2º grau (exige V > |w|).
    Vento a favor (Δr · w > 0) encurta o trecho; vento contra alonga.
    """
    p = np.asarray(caminho, dtype=float)
    dts = np.zeros(max(len(p) - 1, 0))
    for k in range(len(p) - 1):
        dr = p[k + 1] - p[k]
        w = np.array(campo((p[k, 0] + p[k + 1, 0]) / 2, (p[k, 1] + p[k + 1, 1]) / 2), dtype=float)
        a = V ** 2 - (w[0] ** 2 + w[1] ** 2)
        b = 2 * (dr[0] * w[0] + dr[1] * w[1])
        c = -(dr[0] ** 2 + dr[1] ** 2)
        dts[k] = (-b + np.sqrt(b ** 2 - 4 * a * c)) / (2 * a)
    return dts


def velocidade(caminho, dts):
    """v(t_k) = r'(t_k) ≈ Δr / Δt em cada trecho (velocidade em relação ao solo)."""
    p = np.asarray(caminho, dtype=float)
    v = np.zeros((len(dts), 2))
    for k in range(len(dts)):
        if dts[k] > 0:
            v[k] = (p[k + 1] - p[k]) / dts[k]
    return v


def energia_do_voo(caminho, terreno, campo, V, potencia, massa, g=9.81):
    """
    Consumo de bateria E = ∫ P(t) dt, aproximado pela soma de Riemann Σ P_k·Δt_k.

        P(t) = P_voo + m·g·max(0, dz/dt)

    P_voo é a potência para manter o voo a velocidade V. O segundo termo é a potência
    para subir: o drone voa a uma altura fixa acima do relevo, então z(t) = f(x(t), y(t))
    e, pela regra da cadeia, dz/dt = ∇f(r(t)) · r'(t). Na descida não há recuperação.
    """
    p = np.asarray(caminho, dtype=float)
    dts = tempos_de_voo(p, campo, V)
    v = velocidade(p, dts)
    P = np.zeros(len(dts))
    for k in range(len(dts)):
        xm = (p[k, 0] + p[k + 1, 0]) / 2
        ym = (p[k, 1] + p[k + 1, 1]) / 2
        grad = terreno.gradiente(xm, ym)
        dz_dt = grad[0] * v[k, 0] + grad[1] * v[k, 1]
        P[k] = potencia + massa * g * max(0.0, float(dz_dt))
    return {
        "tempo": float(dts.sum()),
        "energia": float((P * dts).sum()),
        "dts": dts,
        "v": v,
        "potencia": P,
    }


# ---------------------------------------------------------------------------
# Cálculo II e III: curvas de Bézier e curvatura
# ---------------------------------------------------------------------------
def bezier_quadratica(P0, P1, P2, t):
    """
    B(t) = (1 − t)²·P0 + 2t(1 − t)·P1 + t²·P2,  0 ≤ t ≤ 1
    B'(t) = 2(1 − t)·(P1 − P0) + 2t·(P2 − P1)
    """
    t = np.asarray(t, dtype=float)[:, None]
    return (1 - t) ** 2 * P0 + 2 * t * (1 - t) * P1 + t ** 2 * P2


def suavizar_bezier(caminho, espacamento=0.5, n=10):
    """
    Suaviza a rota trocando cada "quina" por um arco de Bézier quadrática.

    1) Escolhe pontos de passagem P_0, ..., P_m a cada `espacamento` metros de arco.
    2) Em cada P_i interno, a curva vai do ponto médio M_(i−1) de [P_(i−1), P_i] ao ponto
       médio M_i de [P_i, P_(i+1)], com P_i como ponto de controle.

    Como B'(0) = 2(P_i − M_(i−1)) e B'(1) = 2(M_i − P_i) estão sobre os segmentos da rota,
    arcos vizinhos se encontram com a mesma direção: a rota fica sem quinas (classe C¹).
    """
    p = np.asarray(caminho, dtype=float)
    if len(p) < 3:
        return p.copy()
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    marcos = [0]
    for k in range(1, len(p) - 1):
        if s[k] - s[marcos[-1]] >= espacamento and s[-1] - s[k] >= espacamento / 2:
            marcos.append(k)
    marcos.append(len(p) - 1)
    P = p[marcos]
    if len(P) < 3:
        return P
    t = np.linspace(0, 1, n, endpoint=False)
    partes = [P[:1]]
    for i in range(1, len(P) - 1):
        M0 = (P[i - 1] + P[i]) / 2
        M1 = (P[i] + P[i + 1]) / 2
        partes.append(bezier_quadratica(M0, P[i], M1, t))
    partes.append(((P[-2] + P[-1]) / 2)[None, :])
    partes.append(P[-1:])
    return np.vstack(partes)


def curvatura(caminho):
    """
    κ = |dθ/ds|: quanto a direção de voo gira por metro percorrido.
    Em cada ponto interno, θ é o ângulo entre os trechos vizinhos e Δs a média dos seus
    comprimentos. Curvatura alta exige curvas fechadas, que o drone faz mais devagar.
    """
    p = np.asarray(caminho, dtype=float)
    kappa = np.zeros(len(p))
    for k in range(1, len(p) - 1):
        a = p[k] - p[k - 1]
        b = p[k + 1] - p[k]
        na, nb = np.hypot(*a), np.hypot(*b)
        if na < 1e-12 or nb < 1e-12:
            continue
        cos_t = (a[0] * b[0] + a[1] * b[1]) / (na * nb)
        theta = np.arccos(min(1.0, max(-1.0, cos_t)))
        kappa[k] = theta / ((na + nb) / 2)
    return kappa
