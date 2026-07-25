import os

import numpy as np


def feynman_kac_solver(a, b, g, phi, x_eval, domain_constraint,
                        N=1000, T=100.0, dt=0.01, seed=None, verbose=True):
    """
    Solve the combined Dirichlet-Poisson problem using Feynman-Kac representation.

    Parameters:
    -----------
    a : callable or numpy.ndarray
        Diffusion matrix function a(x) -> numpy.ndarray of shape (n, n)
        or a constant matrix if a is an array.
        Must be positive semi-definite.

    b : callable
        Drift coefficient function b(x) -> numpy.ndarray of shape (n,)
        Must accept arrays of shape (M, n) and return (M, n).

    g : callable
        Source term function g(x) -> float.
        Must accept arrays of shape (M, n) and return (M,).

    phi : callable
        Boundary condition function phi(x) -> float.
        Must accept arrays of shape (M, n) and return (M,).

    x_eval : numpy.ndarray of shape (n,)
        Point where we want to evaluate the solution u(x_eval)

    domain_constraint : callable
        Function that returns True if x is inside the domain D.
        Must accept arrays of shape (M, n) and return a boolean array of shape (M,).

    N : int, default=1000
        Number of Itô diffusion paths to simulate

    T : float, default=100.0
        Maximum simulation time (should be large enough for exit)

    dt : float, default=0.01
        Time step for Euler-Maruyama discretization

    seed : int or None, default=None
        Seed for the random number generator, for reproducibility.

    verbose : bool, default=True
        If True, print progress and warnings.

    Returns:
    --------
    u_hat : float
        Approximate solution u(x_eval) using Feynman-Kac.

    std_error : float
        Estimated Monte Carlo standard error (u_hat ± std_error).
    """
    x_eval = np.asarray(x_eval, dtype=float)
    n = x_eval.shape[0]

    # If a is a constant matrix, wrap it as a function for uniformity
    if not callable(a):
        a_const = np.asarray(a, dtype=float)
        a = lambda x: a_const

    # Allow functions to work with both single points and batches
    if not hasattr(b, '__call__'):
        b_const = np.asarray(b, dtype=float)
        b = lambda x: np.tile(b_const, (len(x), 1))

    n_steps = int(np.ceil(T / dt))
    rng = np.random.default_rng(seed)

    # --- Initial state for all N paths ---
    X = np.tile(x_eval, (N, 1))                 # shape (N, n)
    exited = np.zeros(N, dtype=bool)
    exit_value = np.zeros(N, dtype=float)
    integral_acc = np.zeros(N, dtype=float)

    sqrt_dt = np.sqrt(dt)

    # --- Helper to compute sigma(x) such that 0.5 * sigma * sigma^T = a(x) ---
    def compute_sigma(a_mat):
        """Compute sigma = chol(2*a) with regularization if needed."""
        target = 2.0 * a_mat
        try:
            return np.linalg.cholesky(target)
        except np.linalg.LinAlgError:
            eps = 1e-10
            return np.linalg.cholesky(target + eps * np.eye(a_mat.shape[0]))

    if verbose:
        print(f"Starting Monte Carlo with N={N} paths, T={T}, dt={dt}")

    for step in range(n_steps):
        if np.all(exited):
            break

        alive = ~exited
        n_alive = np.count_nonzero(alive)

        # --- Evaluate coefficients for alive paths (batch mode) ---
        X_alive = X[alive]

        # a(x) must be computed per path because it may be position-dependent
        sigma_alive = np.empty((n_alive, n, n))
        for k in range(n_alive):
            sigma_alive[k] = compute_sigma(a(X_alive[k]))

        b_alive = b(X_alive)  # expects shape (n_alive, n)
        g_alive = g(X_alive)  # expects shape (n_alive,)

        # --- Accumulate Poisson integral ---
        integral_acc[alive] += g_alive * dt

        # --- Euler-Maruyama step ---
        dW = rng.standard_normal(size=(n_alive, n)) * sqrt_dt

        # X_new = X + b*dt + sigma @ dW
        # sigma has shape (n_alive, n, n); dW has (n_alive, n)
        # We need to compute sigma @ dW for each path
        sigma_dW = np.einsum('ijk,ik->ij', sigma_alive, dW)
        X_new = X_alive + b_alive * dt + sigma_dW

        X[alive] = X_new

        # --- Check for exit ---
        inside = domain_constraint(X_new)  # boolean array of shape (n_alive,)
        exited_now = ~inside

        if np.any(exited_now):
            # Mark paths that just exited and evaluate phi in a single batch
            # call (phi expects shape (M, n) -> (M,), per the API contract).
            alive_indices = np.flatnonzero(alive)
            exited_global_idx = alive_indices[exited_now]
            exited[exited_global_idx] = True
            exit_value[exited_global_idx] = phi(X_new[exited_now])

    # --- Handle paths that never exited by time T ---
    still_inside = ~exited
    if np.any(still_inside):
        X_final = X[still_inside]
        exit_value[still_inside] = phi(X_final)
        if verbose:
            n_inside = np.count_nonzero(still_inside)
            print(f"Warning: {n_inside} paths ({100*n_inside/N:.1f}%) never exited by T={T}.")
            print("         Truncating tau_D = T and using phi(X_T).")
            print("         Consider increasing T or checking domain_constraint.")

    # --- Feynman-Kac estimator ---
    per_path_estimate = exit_value + integral_acc
    u_hat = np.mean(per_path_estimate)
    std_error = np.std(per_path_estimate, ddof=1) / np.sqrt(N)

    if verbose:
        print(f"Monte Carlo estimate: u({x_eval}) = {u_hat:.6f} ± {std_error:.6f}")

    return u_hat, std_error


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Comparacion FEM (FreeFEM++, ver BVPUSC.edp) vs Feynman-Kac (Monte
    # Carlo) para el problema de Dirichlet:
    #
    #     a = I,  b(x) = (1, 2),  g(x) = 2*pi^2*sin(pi*x1)*sin(pi*x2)
    #     phi = 0,  D = (-1, 1) x (-1, 1)
    #
    # BVPUSC.edp resuelve el mismo problema por elementos finitos P1 y
    # escribe la solucion en una grilla de 7x7 puntos interiores en
    # fem_solution.txt (columnas: x1, x2, u_fem). Aqui se evalua
    # feynman_kac_solver en esos mismos puntos, se compara con la
    # solucion FEM en norma L2 y se grafican ambas soluciones.
    # ------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    here_dir = os.path.dirname(os.path.abspath(__file__))
    fem_path = os.path.join(here_dir, "fem_solution.txt")

    fem_data = np.loadtxt(fem_path)         # columnas: x1, x2, u_fem(x1, x2)
    points = fem_data[:, :2]
    u_fem = fem_data[:, 2]

    # --- Datos del problema (identicos a los de BVPUSC.edp) ---
    a = np.eye(2)

    def b(x):
        return np.array([1., 2.])

    def g(x):
        return 2.0 * np.pi**2 * np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1])

    def phi(x):
        return np.zeros(len(x))

    def domain_constraint(x):
        return (x[:, 0] > -1.0) & (x[:, 0] < 1.0) & (x[:, 1] > -1.0) & (x[:, 1] < 1.0)

    # --- Solucion de Feynman-Kac (Monte Carlo) en cada punto de la grilla FEM ---
    u_mc = np.empty(len(points))
    mc_std_err = np.empty(len(points))
    for i, x_eval in enumerate(points):
        u_mc[i], mc_std_err[i] = feynman_kac_solver(
            a, b, g, phi, x_eval, domain_constraint,
            N=2000, T=15.0, dt=0.01, seed=0, verbose=False,
        )
        print(f"({x_eval[0]:+.3f}, {x_eval[1]:+.3f})  "
              f"FEM = {u_fem[i]:+.4f}   FK = {u_mc[i]:+.4f} ± {mc_std_err[i]:.4f}")

    # --- Error en norma L2 entre ambas soluciones ---
    # Aproximacion de ||u_fem - u_mc||_{L2(D)} mediante un promedio cuadratico
    # sobre la grilla, escalado por el area del dominio D = (-1,1)x(-1,1).
    area_D = 4.0
    diff = u_fem - u_mc
    l2_error = np.sqrt(area_D * np.mean(diff**2))
    print(f"\nError en norma L2 (FEM vs Feynman-Kac): {l2_error:.6f}")

    # --- Representacion grafica de ambas soluciones ---
    vmin = min(u_fem.min(), u_mc.min())
    vmax = max(u_fem.max(), u_mc.max())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    for ax, values, title in zip(
        axes[:2], (u_fem, u_mc),
        ("Elementos finitos (FreeFEM++)", "Feynman-Kac (Monte Carlo)"),
    ):
        tpc = ax.tricontourf(points[:, 0], points[:, 1], values,
                              levels=20, vmin=vmin, vmax=vmax, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_aspect("equal")
        fig.colorbar(tpc, ax=ax, shrink=0.85)

    tpc_diff = axes[2].tricontourf(points[:, 0], points[:, 1], np.abs(diff),
                                    levels=20, cmap="magma")
    axes[2].set_title(f"|u_FEM - u_FK|  (L2 err = {l2_error:.4f})")
    axes[2].set_xlabel("x1")
    axes[2].set_ylabel("x2")
    axes[2].set_aspect("equal")
    fig.colorbar(tpc_diff, ax=axes[2], shrink=0.85)

    fig.suptitle(r"$-\Delta u - b\cdot\nabla u = g,\ u=0$ en $\partial D$: FEM vs Feynman-Kac")

    out_png = os.path.join(here_dir, "fem_vs_feynman_kac.png")
    fig.savefig(out_png, dpi=150)
    print(f"Figura guardada en: {out_png}")

