import numpy as np


def solve_feynman_kac(A, b, q, f, x_init, t, num_simulations, N):
    """
    Resuelve v(t, x) = E^x[ exp(-int_0^t q(X_s) ds) f(X_t) ] para la EDP parabolica

        dv/dt = L v - q v,   v(0, x) = f(x)

    cuyo generador L tiene termino de segundo orden definido por A (es decir,
    L v = sum_ij A_ij d2v/dxidxj + b . grad v), usando la representacion
    probabilistica de Feynman-Kac: X es la difusion dX_s = b ds + sigma dW_s,
    con sigma tal que sigma @ sigma^T = 2*A.

    q y f deben ser vectorizadas: reciben un array (M, d) de puntos y
    devuelven un array (M,) de valores.

    Parameters
    ----------
    A : ndarray (d, d)
        Matriz (simetrica definida positiva) de la forma bilineal de segundo orden.
    b : ndarray (d,)
        Vector de deriva.
    q : callable
        Potencial q(X) -> ndarray (M,), X de forma (M, d).
    f : callable
        Condicion inicial f(X) -> ndarray (M,), X de forma (M, d).
    x_init : ndarray (d,)
        Punto espacial inicial x.
    t : float
        Tiempo final de evaluacion.
    num_simulations : int
        Numero de trayectorias Monte Carlo (M).
    N : int
        Numero de pasos de discretizacion temporal.

    Returns
    -------
    float
        Estimacion Monte Carlo de v(t, x).
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    x_init = np.asarray(x_init, dtype=float)
    d = x_init.shape[0]

    # A = (1/2) sigma sigma^T  =>  sigma sigma^T = 2A
    sigma = np.linalg.cholesky(2.0 * A)

    dt = t / N
    sqrt_dt = np.sqrt(dt)

    X = np.tile(x_init, (num_simulations, 1))          # (M, d)
    potential_integral = np.zeros(num_simulations)       # (M,)

    for _ in range(N):
        potential_integral += q(X) * dt                  # suma de Riemann

        dW = np.random.normal(0.0, sqrt_dt, size=(num_simulations, d))
        # (sigma @ dW.T).T == dW @ sigma.T, vectorizado sobre las M trayectorias
        X = X + b * dt + dW @ sigma.T

    return np.mean(np.exp(-potential_integral) * f(X))


def solve_feynman_kac_grid(A, b, q, f, x_range, grid_size, t_final, num_simulations_per_point, N):
    """
    Version 2D de solve_feynman_kac evaluada simultaneamente en una malla
    grid_size x grid_size sobre x_range x x_range, devolviendo v(t_n, x)
    para CADA paso temporal t_n = n * t_final/N (no solo el t final).

    Esto no requiere resimular nada por cada instante: al simular hacia
    adelante desde cada punto de la malla, exp(-integral hasta t_n) * f(X_{t_n})
    es, para cualquier n, un estimador insesgado de v(t_n, x) -- se obtiene
    "gratis" en el mismo paso del bucle temporal que ya recorre solve_feynman_kac.

    Returns
    -------
    xs, ys : ndarray (grid_size,)
    t_values : ndarray (N + 1,)
        Instantes t_0 = 0, ..., t_N = t_final.
    v_frames : ndarray (N + 1, grid_size, grid_size)
        v_frames[n] es la estimacion de v(t_values[n], .) sobre la malla.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    d = 2

    sigma = np.linalg.cholesky(2.0 * A)

    xs = np.linspace(x_range[0], x_range[1], grid_size)
    ys = np.linspace(x_range[0], x_range[1], grid_size)
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])  # (G, 2)
    G = grid_points.shape[0]
    M = num_simulations_per_point

    X = np.repeat(grid_points, M, axis=0)          # (G*M, 2), M trayectorias por punto
    potential_integral = np.zeros(G * M)

    dt = t_final / N
    sqrt_dt = np.sqrt(dt)

    v_frames = np.empty((N + 1, grid_size, grid_size))
    v_frames[0] = f(X).reshape(G, M).mean(axis=1).reshape(grid_size, grid_size)

    for n in range(N):
        potential_integral += q(X) * dt

        dW = np.random.normal(0.0, sqrt_dt, size=(G * M, d))
        X = X + b * dt + dW @ sigma.T

        v_n = (np.exp(-potential_integral) * f(X)).reshape(G, M).mean(axis=1)
        v_frames[n + 1] = v_n.reshape(grid_size, grid_size)

    t_values = np.linspace(0.0, t_final, N + 1)
    return xs, ys, t_values, v_frames


def animate_solution_heatmap(xs, ys, t_values, v_frames, interval_ms=150):
    """Anima v_frames como mapa de calor sobre [xs[0],xs[-1]] x [ys[0],ys[-1]]."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    vmin, vmax = v_frames.min(), v_frames.max()

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(
        v_frames[0], origin='lower',
        extent=[xs[0], xs[-1], ys[0], ys[-1]],
        vmin=vmin, vmax=vmax, cmap='inferno',
    )
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    title = ax.set_title(f't = {t_values[0]:.3f}')
    fig.colorbar(im, ax=ax, label='v(t, x)')

    def update(n):
        im.set_data(v_frames[n])
        title.set_text(f't = {t_values[n]:.3f}')
        return im, title

    anim = FuncAnimation(
        fig, update, frames=len(t_values), interval=interval_ms,
        blit=False, repeat=False,
    )
    plt.show()
    return anim


if __name__ == '__main__':
    np.random.seed(0)

    # EDP 2D con A no diagonal (para verificar Cholesky), deriva constante,
    # potencial constante r y f lineal, de modo que v(t,x) tiene solucion
    # analitica cerrada:
    #   E[f(X_t)] = f(x) + (b1+b2) t   (f lineal => difusion no aporta media)
    #   v(t,x) = exp(-r t) * E[f(X_t)]
    A = np.array([[1.0, 0.3],
                  [0.3, 0.8]])
    b = np.array([0.05, -0.02])
    r = 0.03
    x_init = np.array([1.0, 2.0])
    t = 1.0
    num_simulations = 200_000
    N = 1000

    q = lambda X: r * np.ones(X.shape[0])
    f = lambda X: X[:, 0] + X[:, 1]

    v_mc = solve_feynman_kac(A, b, q, f, x_init, t, num_simulations, N)

    v_exact = np.exp(-r * t) * (f(x_init.reshape(1, -1))[0] + b.sum() * t)

    print(f"v(t,x) Monte Carlo : {v_mc:.6f}")
    print(f"v(t,x) analitico   : {v_exact:.6f}")
    print(f"error absoluto     : {abs(v_mc - v_exact):.6f}")

    # Mapa de calor animado de v(t, x) en [-1,1]x[-1,1], actualizado en cada
    # paso de la discretizacion temporal hasta t=1. Caso: difusion pura
    # (ecuacion del calor, A = 0.5*I, b=0, q=0) con f = indicador de un disco,
    # para visualizar como el nucleo del calor va suavizando la condicion inicial.
    print()
    print("Generando mapa de calor animado v(t, x) para x en [-1,1]x[-1,1] ...")
    A_heat = 0.5 * np.eye(2)
    b_heat = np.zeros(2)
    q_heat = lambda X: np.zeros(X.shape[0])
    f_heat = lambda X: (X[:, 0] ** 2 + X[:, 1] ** 2 <= 0.25).astype(float)

    xs, ys, t_values, v_frames = solve_feynman_kac_grid(
        A_heat, b_heat, q_heat, f_heat,
        x_range=(-1.0, 1.0), grid_size=41,
        t_final=1.0, num_simulations_per_point=400, N=40,
    )
    anim = animate_solution_heatmap(xs, ys, t_values, v_frames)
