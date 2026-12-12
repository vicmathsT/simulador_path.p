"""Protótipo da AV1 com interface em Streamlit (autor: Victor Matheus Menezes Teixeira).

Aberto como a página "Protótipo AV1 (A*)" de src/app.py.
"""
import heapq
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st


class AStarPlanner2D:
    """Planejador de trajetórias em grelha 2D com obstáculos circulares expandidos."""

    def __init__(self, width: float, height: float, resolution: float):
        self.width = width
        self.height = height
        self.res = resolution
        self.obstacles: set[tuple[int, int]] = set()

    def add_obstacle_circle(self, cx: float, cy: float, radius: float) -> None:
        """Adiciona um obstáculo circular expandido no grid 2D."""
        x_vals = np.arange(max(0.0, cx - radius), min(self.width, cx + radius + self.res), self.res)
        y_vals = np.arange(max(0.0, cy - radius), min(self.height, cy + radius + self.res), self.res)

        for x in x_vals:
            for y in y_vals:
                if np.hypot(x - cx, y - cy) <= radius:
                    ix = int(x / self.res)
                    iy = int(y / self.res)
                    self.obstacles.add((ix, iy))

    def heuristic(self, n1: tuple[int, int], n2: tuple[int, int]) -> float:
        """Heurística baseada na distância euclidiana."""
        return float(np.hypot(n1[0] - n2[0], n1[1] - n2[1]))

    def planning(
        self, start_pos: tuple[float, float], goal_pos: tuple[float, float]
    ) -> list[tuple[int, int]]:
        """Executa o algoritmo A* numa grelha 8-conectada."""
        max_x = int(self.width / self.res)
        max_y = int(self.height / self.res)

        start = (
            min(max(0, int(start_pos[0] / self.res)), max_x - 1),
            min(max(0, int(start_pos[1] / self.res)), max_y - 1),
        )
        goal = (
            min(max(0, int(goal_pos[0] / self.res)), max_x - 1),
            min(max(0, int(goal_pos[1] / self.res)), max_y - 1),
        )

        if start in self.obstacles or goal in self.obstacles:
            return []

        movements = [
            (1, 0, 1.0),
            (0, 1, 1.0),
            (-1, 0, 1.0),
            (0, -1, 1.0),
            (1, 1, float(np.sqrt(2))),
            (-1, 1, float(np.sqrt(2))),
            (1, -1, float(np.sqrt(2))),
            (-1, -1, float(np.sqrt(2))),
        ]

        open_set: list[tuple[float, tuple[int, int]]] = []
        heapq.heappush(open_set, (0.0, start))
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {start: 0.0}

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                return path[::-1]

            for dx, dy, cost in movements:
                neighbor = (current[0] + dx, current[1] + dy)

                if neighbor in self.obstacles:
                    continue
                if neighbor[0] < 0 or neighbor[0] >= max_x or neighbor[1] < 0 or neighbor[1] >= max_y:
                    continue

                tentative_g = g_score[current] + cost
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, neighbor))

        return []


def compute_arc_length(coords: np.ndarray) -> float:
    """Aproxima numericamente o comprimento de arco L ao longo da trajetória discreta."""
    if len(coords) < 2:
        return 0.0
    diffs = np.diff(coords, axis=0)
    segment_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    return float(np.sum(segment_lengths))


def main() -> None:
    st.set_page_config(page_title="Planejador de Trajetórias 2D para Drones", layout="wide")
    st.title("Planejador de Trajetórias 2D para Drones")
    st.caption("Protótipo da AV1 | Ação de Extensão: Aplicação do Cálculo como Ferramenta Computacional (UNIR)")
    st.info(
        "Esta é a versão da AV1, mantida para mostrar o ponto de partida do projeto: o A* numa grade, "
        "com obstáculos circulares em um mapa plano. A solução final, com relevo z = f(x, y), "
        "gradiente descendente, vento e energia, está na página Planejador (AV2)."
    )

    with st.sidebar:
        st.header("Parâmetros do Cenário")
        width = st.number_input("Largura do mapa (m)", min_value=5.0, max_value=50.0, value=10.0, step=1.0)
        height = st.number_input("Altura do mapa (m)", min_value=5.0, max_value=50.0, value=10.0, step=1.0)
        resolution = st.selectbox("Resolução da grelha (m/célula)", options=[0.5, 0.25, 0.2, 0.1], index=2)

        st.subheader("Pontos de Navegação")
        start_x = st.slider("Início X (m)", 0.0, float(width), 1.0, 0.5)
        start_y = st.slider("Início Y (m)", 0.0, float(height), 1.0, 0.5)
        goal_x = st.slider("Destino X (m)", 0.0, float(width), float(width) - 2.0, 0.5)
        goal_y = st.slider("Destino Y (m)", 0.0, float(height), float(height) - 2.0, 0.5)

        st.subheader("Obstáculo 1")
        obs1_x = st.slider("Centro X1 (m)", 0.0, float(width), 5.0, 0.5)
        obs1_y = st.slider("Centro Y1 (m)", 0.0, float(height), 5.0, 0.5)
        obs1_r = st.slider("Raio 1 (m)", 0.2, 5.0, 1.5, 0.1)

        st.subheader("Obstáculo 2")
        obs2_x = st.slider("Centro X2 (m)", 0.0, float(width), 3.0, 0.5)
        obs2_y = st.slider("Centro Y2 (m)", 0.0, float(height), 7.0, 0.5)
        obs2_r = st.slider("Raio 2 (m)", 0.2, 5.0, 1.0, 0.1)

    planner = AStarPlanner2D(width=float(width), height=float(height), resolution=float(resolution))
    planner.add_obstacle_circle(obs1_x, obs1_y, obs1_r)
    planner.add_obstacle_circle(obs2_x, obs2_y, obs2_r)

    start = (start_x, start_y)
    goal = (goal_x, goal_y)
    path = planner.planning(start, goal)

    straight_dist = float(np.hypot(goal[0] - start[0], goal[1] - start[1]))

    fig, ax = plt.subplots(figsize=(7, 7))
    if planner.obstacles:
        obs_arr = np.array([[o[0] * resolution, o[1] * resolution] for o in planner.obstacles])
        ax.scatter(obs_arr[:, 0], obs_arr[:, 1], c="gray", s=15, alpha=0.75, label="Obstáculos Expandidos")

    if path:
        path_coords = np.array([[p[0] * resolution, p[1] * resolution] for p in path])
        arc_length = compute_arc_length(path_coords)
        ax.plot(path_coords[:, 0], path_coords[:, 1], "-r", linewidth=2.5, label="Trajetória Ótima (A*)")
    else:
        arc_length = 0.0
        st.warning("Não foi encontrado um caminho livre de obstáculos entre o início e o destino.")

    ax.plot(start[0], start[1], "go", markersize=10, label="Início (A)")
    ax.plot(goal[0], goal[1], "bo", markersize=10, label="Destino (B)")
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Eixo X [m]")
    ax.set_ylabel("Eixo Y [m]")
    ax.set_title("Planejador de Trajetória 2D — Algoritmo A*")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.5)

    col_plot, col_metrics = st.columns([2, 1])
    with col_plot:
        st.pyplot(fig)

    with col_metrics:
        st.subheader("Métricas da Rota")
        st.metric("Distância em linha reta", f"{straight_dist:.2f} m")
        st.metric("Comprimento de arco (L)", f"{arc_length:.2f} m" if path else "N/D")
        st.metric("Nós no caminho", f"{len(path)}" if path else "0")


if __name__ == "__main__":
    main()