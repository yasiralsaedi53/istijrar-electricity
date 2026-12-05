"""Sections 3.2-3.5: price model, contract valuation and balanced bounds.

Daily price (time unit: days)
    S_i = f(t_i) + theta + L_{t_i} + X_{t_i} + Z_i
    dL = -kL L dt + sL dW_L                 slow factor
    dX = -kX X dt + sX dW_X                 fast factor
    Z_i = rho Z_{i-1} + sum_{k<=N_i} Y_k      spikes, N_i ~ Poisson(lam)
    Y ~ w Exp(mean eta1) + (1-w) Exp(mean eta2)

Contract: settlement = (1/N) sum_i c(S_i), c(x) = min(max(x, Sl), Su), paid at T.
Decomposition (11): V = VA - VC + VF.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from scipy.optimize import brentq


@dataclass
class Params:
    theta: float
    kL: float
    sL: float
    kX: float
    sX: float
    lam: float
    rho: float
    w: float
    eta1: float
    eta2: float

    @property
    def mean_jump(self):                       # eta-bar
        return self.w * self.eta1 + (1 - self.w) * self.eta2

    def long_run_mean(self):                   # equation (6)
        return self.theta + self.lam * self.mean_jump / (1 - self.rho)

    def with_(self, **kw):
        return replace(self, **kw)


class Model:
    """Valuation of the bounded-average Istijrar contract.

    `state` is (L0, X0, Z0) at the valuation date; `fseas` holds f(t_j) at the monitoring dates.
    """

    def __init__(self, p: Params, fseas=None):
        self.p, self.fseas = p, fseas

    # ---------- Lemma 1: conditional moments and characteristic function ----------
    def _gauss(self, state, tau, n):
        p = self.p; L0, X0, Z0 = state
        m = p.theta + L0 * np.exp(-p.kL * tau) + X0 * np.exp(-p.kX * tau) + Z0 * p.rho ** n
        v = (p.sL ** 2 * (1 - np.exp(-2 * p.kL * tau)) / (2 * p.kL)
             + p.sX ** 2 * (1 - np.exp(-2 * p.kX * tau)) / (2 * p.kX))
        return m, v

    def mean(self, state, tau):
        """Equation (13), non-seasonal part."""
        n = int(round(tau)); m, _ = self._gauss(state, tau, n)
        if self.p.lam == 0:
            return m
        return m + self.p.lam * self.p.mean_jump * (1 - self.p.rho ** n) / (1 - self.p.rho)

    def cf(self, u, state, tau):
        """Equation (14), non-seasonal part."""
        p = self.p; n = int(round(tau)); m, v = self._gauss(state, tau, n)
        uw = u * p.rho ** np.arange(n)
        jump = p.lam * np.sum(p.w / (1 - 1j * uw * p.eta1) + (1 - p.w) / (1 - 1j * uw * p.eta2) - 1)
        return np.exp(1j * u * m - 0.5 * u * u * v + jump)

    # ---------- Propositions 2 and 3: E[(S-K)^+] ----------
    def call(self, K, state, tau):
        """E[(S0 - K)^+] for the non-seasonal price S0 (closed form if lam = 0, Fourier otherwise)."""
        n = int(round(tau))
        if self.p.lam == 0:                                    # Proposition 2, eq. (15)
            m, v = self._gauss(state, tau, n); s = np.sqrt(v); b = (K - m) / s
            return (m - K) * norm.sf(b) + s * norm.pdf(b)
        M = self.mean(state, tau); _, v = self._gauss(state, tau, n)   # Proposition 3, eq. (17)
        umax = np.sqrt(120.0 / v)                              # |phi| <= exp(-60) beyond umax
        f = lambda u: (1 - np.real(np.exp(-1j * u * K) * self.cf(u, state, tau))) / u ** 2
        integral = quad(f, 0, umax, limit=2000, epsabs=1e-10)[0] + 1 / umax   # tail added analytically
        return 0.5 * (M - K) + integral / np.pi

    # ---------- Decomposition (11) ----------
    def value(self, state, Sl, Su, taus, r_annual=0.0):
        """Returns VA, VC (buyer), VF (supplier) and V = VA - VC + VF, per MWh, discounted to the valuation date."""
        f = self.fseas if self.fseas is not None else np.zeros(len(taus))
        disc = np.exp(-r_annual * taus[-1] / 365.0)
        A = Cc = F = 0.0
        for fj, t in zip(f, taus):
            M = self.mean(state, t)
            A += fj + M
            Cc += self.call(Su - fj, state, t)                             # E[(S - Su)^+]
            F += self.call(Sl - fj, state, t) - (M - (Sl - fj))            # E[(Sl - S)^+] by parity
        n = len(taus)
        VA, VC, VF = disc * A / n, disc * Cc / n, disc * F / n
        return {"VA": VA, "VC": VC, "VF": VF, "V": VA - VC + VF, "disc": disc}

    # ---------- Proposition 4 ----------
    def balanced_lower_bound(self, state, Su, taus, r_annual=0.0, xtol=1e-3):
        VC = self.value(state, 0.0, Su, taus, r_annual)["VC"]
        g = lambda l: self.value(state, l, Su, taus, r_annual)["VF"] - VC
        return brentq(g, 0.0, Su - 1e-3, xtol=xtol)

    # ---------- Exact daily simulation ----------
    def simulate(self, state, N, npaths, seed=None, rng=None):
        """Price matrix (npaths x N) for days 1..N after the valuation date."""
        p = self.p; rng = rng if rng is not None else np.random.default_rng(seed)
        f = self.fseas if self.fseas is not None else np.zeros(N)
        L = np.full(npaths, float(state[0])); X = np.full(npaths, float(state[1])); Z = np.full(npaths, float(state[2]))
        aL, aX = np.exp(-p.kL), np.exp(-p.kX)
        dL = np.sqrt(p.sL ** 2 * (1 - aL ** 2) / (2 * p.kL)); dX = np.sqrt(p.sX ** 2 * (1 - aX ** 2) / (2 * p.kX))
        out = np.empty((npaths, N))
        for i in range(N):
            L = L * aL + dL * rng.standard_normal(npaths)
            X = X * aX + dX * rng.standard_normal(npaths)
            Z = Z * p.rho
            if p.lam > 0:
                K = rng.poisson(p.lam, npaths)
                for k in range(1, K.max() + 1):
                    idx = K >= k; nn = idx.sum()
                    Z[idx] += rng.exponential(np.where(rng.random(nn) < p.w, p.eta1, p.eta2))
            out[:, i] = f[i] + p.theta + L + X + Z
        return out


def gbm_value(S0, Sl, Su, taus, sigma, r_annual):
    """GBM benchmark (Section 3.7): lognormal call/put at each monitoring date, drift r under Q."""
    A = Cc = F = 0.0
    for t in taus:
        mu = np.log(S0) + (r_annual / 365 - sigma ** 2 / 2) * t; s = sigma * np.sqrt(t); M = S0 * np.exp(r_annual / 365 * t)
        d1 = (mu - np.log(Su)) / s + s; Cc += M * norm.cdf(d1) - Su * norm.cdf(d1 - s)
        e1 = (np.log(Sl) - mu) / s; F += Sl * norm.cdf(e1) - M * norm.cdf(e1 - s)
        A += M
    n = len(taus); disc = np.exp(-r_annual * taus[-1] / 365)
    VA, VC, VF = disc * A / n, disc * Cc / n, disc * F / n
    return {"VA": VA, "VC": VC, "VF": VF, "V": VA - VC + VF, "disc": disc}
