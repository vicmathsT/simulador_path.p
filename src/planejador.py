"""
Planejador por Campo Potencial + Gradiente Descendente  (Cálculo III)

Função potencial (o drone "rola ladeira abaixo" em U):

    U(x, y) = ½·k_atr·|p - B|²                    atração ao destino B
            + k_rep·f(x, y)                       repulsão do relevo
            + ½·μ·max(0, f(x, y) - C̃)²           penalidade da restrição f(x,y) ≤ C

com C̃ = C - margem. A penalidade é "macia": o mínimo penalizado fica um pouco
acima de C̃, por isso a margem de segurança garante que o voo real fique abaixo de C.

Gradiente (derivado à mão, regra da cadeia):

    ∇U = k_atr·(p - B) + k_rep·∇f + μ·max(0, f - C̃)·∇f

Atualização do gradiente descendente:

    d_k     = média móvel (momento) das direções -∇U / |∇U|
    e_k     = d_k + w(p_k) / V           o vento w empurra o drone (V = velocidade no ar)
    α_k     = argmin φ(α) = U(p_k + α·e_k),  α ∈ [α_max/10, α_max]
    p_{k+1} = p_k + α_k · e_k

O tamanho do passo α_k vem de uma minimização em uma variável (busca da seção áurea,
Cálculo I): perto de um morro o passo encolhe antes de entrar na região proibida.
Como o vento desloca o drone, a iteração seguinte recalcula -∇U a partir da posição
real e corrige a rota (realimentação).

Direção com custo de energia (k_energia > 0):
em vez de seguir exatamente -∇U, o drone escolhe o rumo d = (cos θ, sen θ) que minimiza

    J(θ) = -d · (-∇U / |∇U|) + k_energia · ε(θ) / ε_0

ε(θ) é a energia gasta por metro percorrido no solo voando no rumo θ:
com velocidade no solo v = V·d + w,

    ε(θ) = P_voo / |v| + m·g·max(0, ∇f · v / |v|)

(vento a favor aumenta |v| e reduz o tempo por metro; subir o relevo custa m·g por metro
de altura, e ∇f · v/|v| é a derivada direcional na direção do voo). ε_0 = P_voo / V é o custo
por metro sem vento e no plano. O primeiro termo mantém o drone perto de -∇U; o segundo
desvia o rumo para gastar menos bateria. θ é procurado em [θ_U - 90°, θ_U + 90°] pela mesma
busca da seção áurea, outra minimização em uma variável.

Rota de menor energia (planejar_economico):
o rumo econômico só olha o próximo passo e pode levar o drone para o lado errado de
um morro. Por isso o planejador gera rotas candidatas com vários pesos k_energia,
suaviza cada uma com Bézier, calcula a energia total E = ∫ P dt e escolhe a de menor
consumo entre as que respeitam f(x, y) ≤ C.

A penalidade quadrática é a versão numérica da otimização condicionada:
quanto maior μ, mais o caminho respeita a altitude máxima de segurança C
(equivalente ao método de penalidade, irmão dos Multiplicadores de Lagrange).
"""

import numpy as np

from calculo import energia_do_voo, minimo_secao_aurea, suavizar_bezier


class PlanejadorGradiente:
    def __init__(self, terreno, k_atr=1.0, k_rep=4.0, mu=150.0, altitude_max=1.0, margem=0.15,
                 passo=0.05, momento=0.7, max_iter=3000, busca_linear=True, vento=None,
                 velocidade_ar=5.0, k_energia=0.0, potencia=150.0, massa=1.5, g=9.81):
        self.k_energia = k_energia         # peso do custo de energia na escolha do rumo
        self.P = potencia                  # potência de voo P_voo [W]
        self.massa = massa
        self.g = g
        self.terreno = terreno
        self.busca_linear = busca_linear
        self.vento = vento                 # campo w(x, y) ou None
        self.V = velocidade_ar             # velocidade do drone em relação ao ar [m/s]
        self.passos = []                   # α_k usado em cada iteração
        self.momento = momento
        self.k_atr = k_atr
        self.k_rep = k_rep
        self.mu = mu
        self.C = altitude_max - margem   # C̃
        self.C_max = altitude_max         # limite real C
        self.passo = passo
        self.max_iter = max_iter

    def potencial(self, x, y, destino):
        """U(x, y): usado para plotar o campo e as curvas de nível do potencial."""
        f = self.terreno.altura(x, y)
        atr = 0.5 * self.k_atr * ((x - destino[0]) ** 2 + (y - destino[1]) ** 2)
        violacao = np.maximum(0.0, f - self.C)
        return atr + self.k_rep * f + 0.5 * self.mu * violacao ** 2

    def gradiente_potencial(self, p, destino):
        """∇U(p) analítico."""
        f = self.terreno.altura(p[0], p[1])
        grad_f = self.terreno.gradiente(p[0], p[1])
        violacao = max(0.0, float(f) - self.C)
        return (self.k_atr * (p - destino)
                + self.k_rep * grad_f
                + self.mu * violacao * grad_f)

    def energia_por_metro(self, p, d):
        """ε = energia gasta por metro de solo voando no rumo d (unitário) a partir de p."""
        v = self.V * d
        if self.vento is not None:
            v = v + np.array(self.vento(p[0], p[1]), dtype=float)
        rapidez = float(np.hypot(v[0], v[1]))
        if rapidez < 1e-9:
            return np.inf
        grad_f = self.terreno.gradiente(p[0], p[1])
        subida = (grad_f[0] * v[0] + grad_f[1] * v[1]) / rapidez     # derivada direcional
        return self.P / rapidez + self.massa * self.g * max(0.0, float(subida))

    def direcao_economica(self, p, direcao_U):
        """Rumo que equilibra seguir -∇U e gastar pouca energia (minimização em θ)."""
        theta_U = np.arctan2(direcao_U[1], direcao_U[0])
        eps0 = self.P / self.V

        def J(theta):
            d = np.array([np.cos(theta), np.sin(theta)])
            alinhamento = d[0] * direcao_U[0] + d[1] * direcao_U[1]
            return -alinhamento + self.k_energia * self.energia_por_metro(p, d) / eps0

        theta = minimo_secao_aurea(J, theta_U - np.pi / 2, theta_U + np.pi / 2, tol=1e-3)
        return np.array([np.cos(theta), np.sin(theta)])

    def planejar(self, inicio, destino):
        """
        Executa o gradiente descendente de A até B.
        Retorna (caminho, normas_do_gradiente, chegou).
        """
        p = np.array(inicio, dtype=float)
        destino = np.array(destino, dtype=float)
        caminho = [p.copy()]
        normas = []
        escapando = False
        melhor_dist = np.inf
        sem_progresso = 0
        lado = 0.0                  # lado escolhido para contornar um mínimo local
        velocidade = np.zeros(2)    # termo de momento
        self.passos = []

        for _ in range(self.max_iter):
            dist = float(np.hypot(*(p - destino)))
            if dist < self.passo:
                caminho.append(destino.copy())
                return np.array(caminho), normas, True

            g = self.gradiente_potencial(p, destino)
            norma = float(np.hypot(g[0], g[1]))
            normas.append(norma)

            direcao = -g / norma if norma > 1e-9 else np.zeros(2)
            if self.k_energia > 0 and norma > 1e-9:
                direcao = self.direcao_economica(p, direcao)

            # Mínimo local: ∇U ≈ 0 ou o drone parou de se aproximar do destino.
            # Saída: soma uma componente perpendicular à reta até o destino,
            # pelo lado onde o potencial U é menor (contorna o morro pela lateral).
            if dist < melhor_dist - 1e-3:
                melhor_dist = dist
                sem_progresso = 0
                lado = 0.0
            else:
                sem_progresso += 1
            escapando = norma < 1e-3 or sem_progresso > 20
            if escapando:
                alvo = (destino - p) / dist
                perpendicular = np.array([-alvo[1], alvo[0]])
                if lado == 0.0:
                    pe = p + 5 * self.passo * perpendicular
                    pd = p - 5 * self.passo * perpendicular
                    u_e = self.potencial(pe[0], pe[1], destino)
                    u_d = self.potencial(pd[0], pd[1], destino)
                    lado = 1.0 if u_e <= u_d else -1.0
                direcao = direcao + lado * perpendicular

            # Momento (média móvel das direções): amortece o zigue-zague
            # na borda da restrição, como no otimizador "SGD com momentum".
            velocidade = self.momento * velocidade + (1 - self.momento) * direcao
            nv = float(np.hypot(velocidade[0], velocidade[1]))
            if nv > 1e-9:
                e = velocidade / nv
                if self.vento is not None:
                    w = np.array(self.vento(p[0], p[1]), dtype=float)
                    e = e + w / self.V      # deslocamento por unidade de α, já com o vento
                alfa = self.passo
                if self.busca_linear and not escapando:
                    def phi(a):
                        q = p + a * e
                        return float(self.potencial(q[0], q[1], destino))
                    alfa = minimo_secao_aurea(phi, 0.1 * self.passo, self.passo, tol=0.01 * self.passo)
                self.passos.append(alfa)
                p = p + alfa * e
            caminho.append(p.copy())

        return np.array(caminho), normas, False

    def planejar_economico(self, inicio, destino, pesos=(0.0, 0.5, 1.0, 2.0), suavizar=True):
        """
        Gera uma rota para cada peso k_energia e escolhe a de menor energia E = ∫ P dt
        entre as que chegam ao destino e respeitam f(x, y) ≤ C (com a rota já suavizada).
        Retorna (caminho_bruto, normas, chegou, candidatos, indice_escolhido).
        """
        vento = self.vento if self.vento is not None else (lambda x, y: (0.0, 0.0))
        candidatos = []
        for k in pesos:
            self.k_energia = k
            bruto, normas, chegou = self.planejar(inicio, destino)
            final = suavizar_bezier(bruto) if suavizar else bruto
            voo = energia_do_voo(final, self.terreno, vento, self.V, self.P, self.massa, self.g)
            fmax = float(self.terreno.altura(final[:, 0], final[:, 1]).max())
            candidatos.append({"k_energia": k, "bruto": bruto, "normas": normas, "chegou": chegou,
                               "passos": list(self.passos), "energia": voo["energia"],
                               "tempo": voo["tempo"], "fmax": fmax})
        validos = [i for i, c in enumerate(candidatos) if c["chegou"] and c["fmax"] <= self.C_max]
        if validos:
            i = min(validos, key=lambda j: candidatos[j]["energia"])
        else:                     # nenhuma respeita C: fica a que menos viola
            i = min(range(len(candidatos)), key=lambda j: (not candidatos[j]["chegou"], candidatos[j]["fmax"]))
        escolhido = candidatos[i]
        self.k_energia = escolhido["k_energia"]
        self.passos = escolhido["passos"]
        return escolhido["bruto"], escolhido["normas"], escolhido["chegou"], candidatos, i
