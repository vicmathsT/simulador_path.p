# 🚁 Planejador de Trajetórias para Drones via Gradiente Descendente

## 🏫 Informações Institucionais
* **Instituição:** Fundação Universidade Federal de Rondônia (UNIR), DACC
* **Curso:** Bacharelado em Ciência da Computação
* **Disciplina:** Cálculo III (com foco extensionista)
* **Professor:** Rodrigo Duarte de Oliveira Tolêdo
* **Período:** 2º Semestre / 2026
* **Projeto de Extensão:** "Matemática em Código"

### 👥 Integrantes do Grupo
* Deivison Corrêa Lima
* Jean Henrique Cruz Felini
* Marcelo Reis da Cruz
* Sandy Pereira Campos
* Victor Matheus Menezes Teixeira

## 🔍 Visão Geral do Projeto
Um drone precisa ir de um ponto **A** até um ponto **B** sobre um terreno com morros, sem sobrevoar regiões
acima de uma altitude de segurança **C**. O software modela o relevo como uma função de duas variáveis
z = f(x, y), constrói um **campo potencial** que atrai o drone ao destino e o repele do relevo, e encontra a
rota por **Gradiente Descendente**, com o tamanho de cada passo escolhido por uma minimização em uma variável.
O vento empurra o drone e a rota é corrigida a cada iteração; no fim, ela é suavizada com **curvas de Bézier**
e o programa calcula o tempo de voo e o consumo de bateria. O resultado é comparado com o algoritmo A* do
protótipo da AV1.

A **interface interativa** (Streamlit) permite mover A e B, mudar a altitude C, editar os morros, ajustar os
parâmetros do gradiente descendente, do vento e da bateria, e acompanhar o drone iteração por iteração.

Toda a matemática (derivadas parciais, gradiente, comprimento de arco, integrais de linha e dupla) é
implementada pela equipe em [`src/calculo.py`](src/calculo.py), [`src/terreno.py`](src/terreno.py) e
[`src/planejador.py`](src/planejador.py). NumPy é usado só para aritmética de vetores e Matplotlib só para desenhar.

## 📐 Conceitos de Cálculo Aplicados

| Conceito | Disciplina | Onde está no código |
|---|---|---|
| Função de várias variáveis z = f(x, y) | Cálculo II | `Terreno.altura` |
| Curvas de nível f(x, y) = c | Cálculo II | gráfico 2 (`contour`) |
| Derivadas parciais analíticas (regra da cadeia) | Cálculo III | `Terreno.gradiente` |
| Derivadas parciais numéricas (diferenças centrais) | Cálculo III | `calculo.derivada_parcial` |
| Plano tangente e inclinação \|∇f\| | Cálculo III | `Terreno.plano_tangente` |
| Derivada direcional D_u f = ∇f · u | Cálculo III | `calculo.derivada_direcional` |
| Gradiente descendente | Cálculo III | `PlanejadorGradiente.planejar` |
| Otimização condicionada (penalidade) | Cálculo III | `PlanejadorGradiente.gradiente_potencial` |
| Minimização em uma variável (seção áurea) | Cálculo I | `calculo.minimo_secao_aurea` |
| Comprimento de arco | Cálculo I | `calculo.comprimento_de_arco` |
| Velocidade v(t) = r′(t) e tempo de voo com vento | Cálculo I | `calculo.tempos_de_voo`, `calculo.velocidade` |
| Energia E = ∫P dt e dz/dt = ∇f · r′(t) | Cálculo I e III | `calculo.energia_do_voo` |
| Curvas de Bézier e curvatura κ | Cálculo II e III | `calculo.suavizar_bezier`, `calculo.curvatura` |
| Integral de linha ∫F·dr (vento) | Cálculo III | `calculo.integral_de_linha` |
| Integral dupla ∬f dA (volume) | Cálculo III | `calculo.integral_dupla` |

### 1. Modelagem do Terreno
O relevo é uma soma de morros gaussianos:

```text
f(x, y) = Σ Aᵢ · exp( −[(x − cxᵢ)² + (y − cyᵢ)²] / (2·sᵢ²) )
```

Pela regra da cadeia:

```text
∂f/∂x = Σ −(x − cxᵢ)/sᵢ² · Aᵢ · exp(…)
∂f/∂y = Σ −(y − cyᵢ)/sᵢ² · Aᵢ · exp(…)
```

O programa confere o gradiente analítico com as diferenças centrais
`[f(x + h, y) − f(x − h, y)] / 2h` e o erro fica na ordem de 10⁻¹⁰.

### 2. Campo Potencial
```text
U(x, y) = ½·k_atr·|p − B|²             (atração ao destino B)
        + k_rep·f(x, y)                (repulsão do relevo)
        + ½·μ·max(0, f(x, y) − C̃)²     (restrição f ≤ C)
```

```text
∇U = k_atr·(p − B) + k_rep·∇f + μ·max(0, f − C̃)·∇f
```

A restrição f(x, y) ≤ C é tratada pelo **método da penalidade**, a versão numérica da otimização condicionada,
próxima dos Multiplicadores de Lagrange. Como a penalidade é "macia", usamos C̃ = C − margem.

### 3. Gradiente Descendente com Busca Linear e Vento
```text
dₖ   = média móvel (momento) das direções −∇U / |∇U|
eₖ   = dₖ + w(pₖ) / V                      (o vento w empurra o drone; V = velocidade no ar)
αₖ   = argmin φ(α),  φ(α) = U(pₖ + α·eₖ),  α ∈ [α_max/10, α_max]
pₖ₊₁ = pₖ + αₖ · eₖ
```

* **Momento:** amortece o zigue-zague na borda da restrição.
* **Busca linear:** o tamanho do passo sai da minimização de uma função de uma variável, φ(α), pela
  **busca da seção áurea** (o intervalo encolhe pelo fator 0,618 a cada comparação). Perto de um morro o
  passo encolhe antes de entrar na região proibida.
* **Vento:** desloca o drone a cada passo. Como a iteração seguinte recalcula −∇U a partir da posição real,
  a rota é corrigida automaticamente.

**Mínimos locais:** quando A, o centro de um morro e B estão alinhados, o drone fica preso num ponto onde a
atração e a repulsão se anulam (∇U ≈ 0). O planejador detecta a falta de progresso e soma uma componente
perpendicular para o lado de menor potencial, contornando o morro.

### 4. Suavização com Curvas de Bézier
A rota do gradiente descendente tem pequenas quinas. A cada 0,5 m escolhemos um ponto de passagem Pᵢ e
trocamos cada quina por uma Bézier quadrática entre os pontos médios M₀ e M₁ dos segmentos vizinhos:

```text
B(t) = (1 − t)²·M₀ + 2t(1 − t)·Pᵢ + t²·M₁,   0 ≤ t ≤ 1
B′(0) = 2(Pᵢ − M₀),   B′(1) = 2(M₁ − Pᵢ)
```

As derivadas nas junções têm a mesma direção, então a rota fica sem bicos. O efeito é medido pela
**curvatura** κ = |dθ/ds|, que cai de 8,55 para 1,73 rad/m no cenário padrão.

### 5. Velocidade, Tempo de Voo e Energia
O drone voa com velocidade V em relação ao ar, e o vento soma-se a ela: v_solo = v_ar + w. Para percorrer
um trecho Δr, o drone inclina o rumo contra o vento, e o tempo Δt sai de uma equação do 2º grau:

```text
|Δr − w·Δt| = V·Δt   ⇒   (V² − |w|²)·Δt² + 2(Δr · w)·Δt − |Δr|² = 0
```

Com isso obtemos v(t) = r′(t) ≈ Δr/Δt e o consumo de bateria:

```text
E = ∫ P(t) dt,   P(t) = P_voo + m·g·max(0, dz/dt),   dz/dt = ∇f(r(t)) · r′(t)   (regra da cadeia)
```

O drone voa a uma altura fixa acima do relevo, então gasta energia extra nas subidas. Os valores padrão
(V = 5 m/s, P_voo = 150 W, m = 1,5 kg) ficam no topo de `src/main.py`.

### 6. Métricas da Trajetória
* **Comprimento de arco:** L = ∫ √(x′(t)² + y′(t)²) dt, no plano e acompanhando o relevo (com z′(t)).
* **Trabalho do vento:** W = ∫ P dx + Q dy, com w(x, y) = (0,4 − 0,15(y − 5), 0,15(x − 5)).
* **Tempo de voo, energia e curvatura máxima**, descritos nas seções 4 e 5.
* **Volume de relevo:** V = ∬ f dA por soma de Riemann (ponto médio). O valor exato para gaussianas é
  Σ 2π·Aᵢ·sᵢ² ≈ 19,90 e o programa obtém 19,899, o que valida a integração.

## 🛠️ Tecnologias e Dependências
* **Linguagem:** Python 3.10+
* **Plots:** Matplotlib 3.7+
* **Interface interativa:** Streamlit 1.50+
* **Vetores:** NumPy 1.24+

## 📂 Estrutura do Repositório
```text
├── src/
│   ├── app.py          # Interface interativa (Streamlit)
│   ├── main.py         # Versão de terminal: cenário padrão, relatório e gráficos
│   ├── terreno.py      # z = f(x, y), gradiente analítico e plano tangente
│   ├── calculo.py      # Derivadas, seção áurea, arco, integrais, energia, Bézier e curvatura
│   ├── planejador.py   # Campo potencial + gradiente descendente com busca linear e vento
│   └── astar.py        # A* da AV1 (linha de base para comparação)
├── docs/
│   └── resultado.png   # Figura gerada pelo programa
├── Simul_Path.md       # Protótipo original da AV1 (A*)
├── README.md
└── requirements.txt
```

## 🚀 Como Executar o Projeto
### 1. Clonar o Repositório
```bash
git clone https://github.com/vicmathsT/simulador_path.p.git
cd simulador_path.p
```
### 2. Instalar as Dependências
```bash
python -m venv venv
source venv/bin/activate  # No Windows use: venv\Scripts\activate
pip install -r requirements.txt
```
### 3. Rodar a Aplicação
**Interface interativa** (abre no navegador, em http://localhost:8501):
```bash
streamlit run src/app.py
```
Na barra lateral é possível mover A e B, mudar C, editar os morros e ajustar k_atr, k_rep, μ, margem, passo
máximo e momento, ligar ou desligar a busca linear e a suavização com Bézier, e mudar a intensidade do vento,
a velocidade, a potência e a massa do drone. O controle "Posição do drone" mostra a trajetória iteração por
iteração, com a seta −∇U, o vento e o passo escolhido no ponto. As abas mostram a superfície 3D, a
convergência, a velocidade v(t) e a energia ao longo do voo, o gráfico de φ(α) da busca linear e a
comparação entre o gradiente analítico e o numérico.

**Versão de terminal:**
```bash
python src/main.py            # relatório no terminal e janela com os gráficos
python src/main.py --salvar   # salva docs/resultado.png
```
O cenário padrão (morros, A, B e C) fica no topo de `src/main.py`.

## 📈 Exemplos de Uso e Resultados
**Cenário padrão:** mapa 10 × 10 m, três morros, A = (1, 1), B = (9, 9), C = 0,8.

| Métrica | Gradiente Descendente + Bézier | A* (AV1) |
|---|---|---|
| Comprimento de arco no plano | 12,06 m | 12,60 m |
| Comprimento acompanhando o relevo | 12,31 m | 12,88 m |
| Altitude máxima sobrevoada | 0,699 (≤ 0,8 ✔) | 0,774 (≤ 0,8 ✔) |
| Curvatura máxima κ | 1,73 rad/m | 3,25 rad/m |
| Tempo de voo | 2,20 s | 2,33 s |
| Energia gasta ∫P dt | 340,6 J | 362,7 J |
| Trabalho do vento ∫F·dr | +6,07 J | +5,41 J |
| Tempo de cálculo | ~17 ms | ~10 ms |

**Efeito da busca linear** (mesmo cenário, altitude máxima da rota antes da suavização):

| Passo máximo α_max | Passo fixo | Com busca linear |
|---|---|---|
| 0,05 m | 0,736 ✔ | 0,736 ✔ |
| 0,10 m | 0,784 ✔ | 0,758 ✔ |
| 0,20 m | 0,935 ✘ | 0,750 ✔ |
| 0,30 m | 1,000 ✘ | 0,746 ✔ |

Com passos pequenos a busca linear quase não age; com passos grandes ela é o que impede o drone de
invadir a região f(x, y) > C.

![Resultado da simulação](docs/resultado.png)
