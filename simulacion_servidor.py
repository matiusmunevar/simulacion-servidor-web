#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Proyecto Final - Procesos Estocasticos
Simulacion de la carga de un servidor web (difusion de Ornstein-Uhlenbeck + Monte Carlo).

Ejecucion:  python simulacion_servidor.py
Salidas:    fig_trayectorias.pdf, fig_validacion_mc.pdf y resultados numericos por consola.
Semilla fija: np.random.default_rng(42)  -> resultados reproducibles.
"""
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 0. Parametros del enunciado
# ----------------------------------------------------------------------------
SEED = 42
T, DT = 600.0, 0.1
N_STEPS = int(round(T / DT))            # 6000 pasos
TH, SIG = 1.0 / 60.0, 0.04              # theta [1/s], sigma [1/sqrt(s)]
VAR_EST = SIG**2 / (2 * TH)             # varianza estacionaria = 0.048
N_TRAJ = 1000                           # trayectorias Monte Carlo
Z95 = 1.96
C_LIST = [2, 3, 4, 5, 6, 7]
T_GRID = np.arange(N_STEPS + 1) * DT    # 6001 instantes t_k = k*dt

plt.rcParams.update({"font.family": "serif", "font.size": 8,
                     "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 300, "savefig.dpi": 300})


# ----------------------------------------------------------------------------
# 1. Funciones del modelo
# ----------------------------------------------------------------------------
def m_base(t):
    """Curva base determinista m(t) [pet/s]."""
    return 8.0 + 17.0 * np.exp(-((t - 180.0) / 120.0) ** 2)


def simular_ou(n, rng):
    """
    Euler-Maruyama: X_{n+1} = X_n - theta*X_n*dt + sigma*sqrt(dt)*Z_n,
    con X_0 ~ N(0, sigma^2/(2 theta)).  Devuelve matriz (n, N_STEPS+1).
    """
    X = np.empty((n, N_STEPS + 1))
    X[:, 0] = rng.normal(0.0, np.sqrt(VAR_EST), size=n)
    Z = rng.standard_normal((n, N_STEPS))
    a, b = 1.0 - TH * DT, SIG * np.sqrt(DT)
    for k in range(N_STEPS):
        X[:, k + 1] = a * X[:, k] + b * Z[:, k]
    return X


def wilson(k, n, z=Z95):
    """Intervalo de Wilson para una proporcion (k exitos de n)."""
    ph = k / n
    centro = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centro - half, centro + half


def ic_normal(x, z=Z95):
    """Media e IC normal: xbar +/- z*s/sqrt(N)."""
    xb, s = x.mean(), x.std(ddof=1)
    h = z * s / np.sqrt(len(x))
    return xb, xb - h, xb + h


# ----------------------------------------------------------------------------
# 2. Parte 1: Euler-Maruyama, varianza muestral y Figura 1
# ----------------------------------------------------------------------------
def parte1(rng):
    print("=" * 70, "\nPARTE 1: Difusion OU (Euler-Maruyama)\n", "=" * 70, sep="")
    X = simular_ou(N_TRAJ, rng)
    ref = np.sqrt(2.0 / N_TRAJ)
    print(f"Varianza estacionaria teorica sigma^2/(2 theta) = {VAR_EST:.6f}")
    print(f"Error relativo esperado sqrt(2/N)              = {ref:.4f}")
    for ts in (300.0, 600.0):
        k = int(round(ts / DT))
        v = X[:, k].var(ddof=1)
        er = abs(v - VAR_EST) / VAR_EST
        print(f"t = {ts:5.0f} s: var muestral = {v:.6f} | error relativo = "
              f"{er:.4f} | cociente err/sqrt(2/N) = {er/ref:.2f}")

    # Figura 1: 5 trayectorias de lambda(t) sobre m(t)
    lam = m_base(T_GRID)[None, :] * np.exp(X[:5])
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    for i in range(5):
        ax.plot(T_GRID, lam[i], lw=0.6, alpha=0.9, label=rf"$\lambda_{i+1}(t)$")
    ax.plot(T_GRID, m_base(T_GRID), "k--", lw=1.4, label=r"$m(t)$")
    ax.set_xlabel("Tiempo $t$ [s]")
    ax.set_ylabel("Tasa de peticiones [pet/s]")
    ax.set_xlim(0, T)
    ax.legend(ncol=3, fontsize=6, loc="lower center", framealpha=0.9)
    fig.tight_layout(pad=0.3)
    fig.savefig("fig_trayectorias.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 3. Parte 2A: validacion de Monte Carlo y Figura 2
# ----------------------------------------------------------------------------
def parte2a(rng):
    print("\n" + "=" * 70 + "\nPARTE 2A: Validacion Monte Carlo\n" + "=" * 70)
    # Se usa la distribucion estacionaria exacta: X(600) ~ N(0, sigma^2/(2 theta))
    # (con X_0 estacionario, X(t) es estacionario para todo t).
    M = 10**5
    x600 = rng.normal(0.0, np.sqrt(VAR_EST), size=M)
    p = 1.0 - norm.cdf(0.2 / np.sqrt(VAR_EST))
    print(f"Metodo: muestreo exacto de la distribucion estacionaria N(0, {VAR_EST})")
    print(f"p exacto = P(X(600) > 0.2) = {p:.6f}")
    print(f"{'N':>8} {'p_hat':>9} {'Wilson inf':>11} {'Wilson sup':>11} "
          f"{'semiamp.':>9} {'|err|':>9} {'p en IC':>8}")
    Ns = [10, 10**2, 10**3, 10**4, 10**5]
    errs, halves = [], []
    for N in Ns:
        k = int(np.sum(x600[:N] > 0.2))
        ph = k / N
        lo, hi = wilson(k, N)
        h, e = (hi - lo) / 2, abs(ph - p)
        errs.append(e); halves.append(h)
        print(f"{N:8d} {ph:9.5f} {lo:11.5f} {hi:11.5f} {h:9.5f} {e:9.5f} "
              f"{str(lo <= p <= hi):>8}")
    Ns_a, errs_a, halves_a = np.array(Ns), np.array(errs), np.array(halves)
    pend_h = np.polyfit(np.log(Ns_a), np.log(halves_a), 1)[0]
    pend_e = np.polyfit(np.log(Ns_a), np.log(np.maximum(errs_a, 1e-12)), 1)[0]
    print(f"Pendiente log-log semiamplitud = {pend_h:.3f} | error absoluto = {pend_e:.3f}")

    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    ax.loglog(Ns_a, errs_a, "o-", ms=3, lw=0.9, label=r"Error absoluto $|\hat p_N-p|$")
    ax.loglog(Ns_a, halves_a, "s-", ms=3, lw=0.9, label="Semiamplitud IC Wilson")
    ref = halves_a[0] * np.sqrt(Ns_a[0]) / np.sqrt(Ns_a)
    ax.loglog(Ns_a, ref, "k--", lw=1.0, label=r"Referencia $\propto 1/\sqrt{N}$")
    ax.set_xlabel("Tama\u00f1o de muestra $N$ [adimensional]")
    ax.set_ylabel("Error / semiamplitud [adimensional]")
    ax.legend(fontsize=6)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(pad=0.3)
    fig.savefig("fig_validacion_mc.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. Parte 2B: dimensionamiento de replicas
# ----------------------------------------------------------------------------
def parte2b(rng):
    print("\n" + "=" * 70 + "\nPARTE 2B: Dimensionamiento de replicas c\n" + "=" * 70)
    # Un unico conjunto de N=1000 trayectorias (numeros aleatorios comunes)
    # que se reutiliza para todos los c: la comparacion entre c es consistente.
    X = simular_ou(N_TRAJ, rng)
    lam = m_base(T_GRID)[None, :] * np.exp(X)
    lam_i = lam[:, :-1]                       # suma sobre k = 0..5999 (6000 pasos)
    filas, elegido = [], None
    print(f"{'c':>2} {'umbral':>6} | {'p_hat':>6} [{'Wilson':^15}] | "
          f"{'T_sat [s]':>9} [{'IC95':^17}] | {'Exceso [pet]':>12} [{'IC95':^17}]")
    for c in C_LIST:
        u = 8.0 * c
        sat = lam > u                          # se evalua en los 6001 instantes
        k = int(np.sum(sat.any(axis=1)))
        ph = k / N_TRAJ
        lo, hi = wilson(k, N_TRAJ)
        t_sat = (lam_i > u).sum(axis=1) * DT
        exc = np.maximum(lam_i - u, 0.0).sum(axis=1) * DT
        tm, tl, th_ = ic_normal(t_sat)
        em, el, eh = ic_normal(exc)
        filas.append((c, u, ph, lo, hi, tm, tl, th_, em, el, eh))
        print(f"{c:2d} {u:6.0f} | {ph:6.3f} [{lo:6.4f},{hi:6.4f}] | "
              f"{tm:9.2f} [{tl:7.2f},{th_:7.2f}] | {em:12.2f} [{el:7.2f},{eh:7.2f}]")
        if elegido is None and hi < 0.05:
            elegido = (c, ph, lo, hi)
    print("\nFilas LaTeX (copiar al cuadro):")
    for (c, u, ph, lo, hi, tm, tl, th_, em, el, eh) in filas:
        f = lambda v: f"{v:.2f}" if abs(em) < 10 else f"{v:.1f}"   # decimales segun magnitud
        print(f"{c} & {u:.0f} & {ph:.3f} & [{lo:.3f}, {hi:.3f}] & "
              f"{f(tm)} & [{f(tl)}, {f(th_)}] & {f(em)} & [{f(el)}, {f(eh)}] \\\\")
    if elegido:
        c, ph, lo, hi = elegido
        print(f"\nMenor c con limite superior de Wilson < 5%: c = {c} "
              f"(p_hat = {ph:.3f}, Wilson = [{lo:.4f}, {hi:.4f}])")
    else:
        print("\nNingun c cumple Wilson sup < 5%.")
    print(f"Enfoque determinista: ceil(max m / 8) = {int(np.ceil(m_base(T_GRID).max()/8))}"
          f" (max m = {m_base(T_GRID).max():.2f} pet/s)")


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    parte1(rng)
    parte2a(rng)
    parte2b(rng)
