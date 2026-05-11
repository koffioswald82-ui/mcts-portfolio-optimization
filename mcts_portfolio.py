"""
MCTS Portfolio Optimization
Monte Carlo Tree Search with UCB1 for portfolio construction.
Compared against Markowitz MVO and random search.
"""

import math
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from copy import deepcopy

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# 1. Geometric Brownian Motion simulator
# ─────────────────────────────────────────────

class GeometricBrownianMotion:
    """Simulates asset price paths using GBM: dS = mu*S*dt + sigma*S*dW"""

    def __init__(self, mu: float, sigma: float, s0: float = 100.0):
        self.mu = mu
        self.sigma = sigma
        self.s0 = s0

    def simulate(self, n_days: int = 252, n_paths: int = 1) -> np.ndarray:
        """Returns array of shape (n_paths, n_days+1) with price paths."""
        dt = 1.0 / 252
        paths = np.zeros((n_paths, n_days + 1))
        paths[:, 0] = self.s0
        for t in range(1, n_days + 1):
            Z = np.random.standard_normal(n_paths)
            paths[:, t] = paths[:, t - 1] * np.exp(
                (self.mu - 0.5 * self.sigma ** 2) * dt
                + self.sigma * math.sqrt(dt) * Z
            )
        return paths


# ─────────────────────────────────────────────
# 2. Portfolio — weights + Sharpe computation
# ─────────────────────────────────────────────

N_ASSETS = 10
RISK_FREE_RATE = 0.02

# Synthetic asset parameters (mu, sigma) for 10 assets
ASSET_PARAMS = [
    (0.10, 0.18), (0.12, 0.22), (0.08, 0.15), (0.15, 0.28),
    (0.07, 0.12), (0.11, 0.20), (0.09, 0.17), (0.14, 0.25),
    (0.06, 0.10), (0.13, 0.23),
]


def simulate_portfolio_sharpe(weights: np.ndarray,
                               n_days: int = 252,
                               n_paths: int = 50,
                               risk_free: float = RISK_FREE_RATE) -> float:
    """Monte Carlo estimate of portfolio Sharpe ratio."""
    portfolio_returns = np.zeros(n_paths)
    for _ in range(n_paths):
        port_return = 0.0
        for i, w in enumerate(weights):
            if w < 1e-6:
                continue
            mu, sigma = ASSET_PARAMS[i]
            gbm = GeometricBrownianMotion(mu, sigma)
            paths = gbm.simulate(n_days=n_days, n_paths=1)
            r = (paths[0, -1] - paths[0, 0]) / paths[0, 0]
            port_return += w * r
        portfolio_returns[_] = port_return

    mean_r = portfolio_returns.mean()
    std_r = portfolio_returns.std()
    if std_r < 1e-9:
        return 0.0
    return (mean_r - risk_free) / std_r


def random_weights(n: int = N_ASSETS) -> np.ndarray:
    """Random portfolio weights that sum to 1, no short-selling."""
    w = np.random.dirichlet(np.ones(n))
    return w


def discretize_weights(continuous: np.ndarray, buckets: int = 5) -> np.ndarray:
    """Quantize weights into multiples of 1/buckets for tree branching."""
    buckets_arr = np.round(continuous * buckets) / buckets
    s = buckets_arr.sum()
    if s < 1e-9:
        return np.ones(len(continuous)) / len(continuous)
    return buckets_arr / s


# ─────────────────────────────────────────────
# 3. MCTS Node
# ─────────────────────────────────────────────

class MCTSNode:
    """Node in the MCTS tree representing a partial portfolio decision."""

    def __init__(self, weights: np.ndarray, parent=None, depth: int = 0):
        self.weights = weights.copy()
        self.parent = parent
        self.depth = depth
        self.children: list = []
        self.visits: int = 0
        self.total_value: float = 0.0

    @property
    def mean_value(self) -> float:
        return self.total_value / self.visits if self.visits > 0 else 0.0

    def ucb_score(self, C: float = 1.41) -> float:
        """UCB1 = exploitation term + exploration term."""
        if self.visits == 0:
            return float('inf')
        if self.parent is None or self.parent.visits == 0:
            return self.mean_value
        exploit = self.mean_value
        explore = C * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploit + explore

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def expand(self, n_children: int = 5):
        """Create child nodes by perturbing current weights."""
        for _ in range(n_children):
            perturbation = np.random.dirichlet(np.ones(N_ASSETS) * 2.0)
            alpha = random.uniform(0.2, 0.8)
            new_weights = alpha * self.weights + (1 - alpha) * perturbation
            new_weights = discretize_weights(new_weights)
            child = MCTSNode(new_weights, parent=self, depth=self.depth + 1)
            self.children.append(child)

    def backpropagate(self, value: float):
        """Propagate simulation result back to root."""
        node = self
        while node is not None:
            node.visits += 1
            node.total_value += value
            node = node.parent


# ─────────────────────────────────────────────
# 4. MCTS Optimizer
# ─────────────────────────────────────────────

class MCTSOptimizer:
    """Runs MCTS to find the portfolio with the best Sharpe ratio."""

    def __init__(self, n_simulations: int = 300, C: float = 1.41,
                 rollout_paths: int = 30):
        self.n_simulations = n_simulations
        self.C = C
        self.rollout_paths = rollout_paths
        self.best_sharpe = -float('inf')
        self.best_weights = None
        self.sharpe_history: list = []

    def _select(self, node: MCTSNode) -> MCTSNode:
        """Traverse tree using UCB1 until a leaf."""
        while not node.is_leaf():
            node = max(node.children, key=lambda c: c.ucb_score(self.C))
        return node

    def _rollout(self, weights: np.ndarray) -> float:
        """Monte Carlo simulation to estimate Sharpe ratio."""
        return simulate_portfolio_sharpe(weights, n_paths=self.rollout_paths)

    def run(self, verbose: bool = True) -> tuple:
        """Execute MCTS and return (best_weights, best_sharpe, history)."""
        root_weights = np.ones(N_ASSETS) / N_ASSETS
        root = MCTSNode(root_weights)

        for sim in range(self.n_simulations):
            # Selection
            node = self._select(root)

            # Expansion
            if node.visits > 0:
                node.expand(n_children=4)
                if node.children:
                    node = random.choice(node.children)

            # Simulation (rollout)
            sharpe = self._rollout(node.weights)

            # Backpropagation
            node.backpropagate(sharpe)

            # Track best
            if sharpe > self.best_sharpe:
                self.best_sharpe = sharpe
                self.best_weights = node.weights.copy()

            self.sharpe_history.append(self.best_sharpe)

            if verbose and (sim + 1) % 50 == 0:
                print(f"  Simulation {sim+1:3d}/{self.n_simulations} | "
                      f"Best Sharpe: {self.best_sharpe:.4f}")

        return self.best_weights, self.best_sharpe, self.sharpe_history


# ─────────────────────────────────────────────
# 5. Markowitz Mean-Variance Optimizer
# ─────────────────────────────────────────────

class MarkowitzOptimizer:
    """
    Markowitz Mean-Variance optimization via Monte Carlo grid search.
    Finds the portfolio maximizing the Sharpe ratio on the efficient frontier.
    """

    def __init__(self, n_portfolios: int = 2000):
        self.n_portfolios = n_portfolios

    def _expected_return_and_vol(self, weights: np.ndarray) -> tuple:
        """Analytical expected return and volatility from ASSET_PARAMS."""
        mu_vec = np.array([p[0] for p in ASSET_PARAMS])
        sigma_vec = np.array([p[1] for p in ASSET_PARAMS])
        # Assume zero correlation for simplicity
        expected_r = np.dot(weights, mu_vec)
        variance = np.dot(weights ** 2, sigma_vec ** 2)
        vol = math.sqrt(variance)
        return expected_r, vol

    def run(self) -> tuple:
        """Return (best_weights, best_sharpe, all_results)."""
        best_sharpe = -float('inf')
        best_weights = None
        results = []

        for _ in range(self.n_portfolios):
            w = random_weights()
            r, vol = self._expected_return_and_vol(w)
            sharpe = (r - RISK_FREE_RATE) / vol if vol > 1e-9 else 0.0
            results.append((w, r, vol, sharpe))
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_weights = w.copy()

        return best_weights, best_sharpe, results


# ─────────────────────────────────────────────
# 6. Random Search baseline
# ─────────────────────────────────────────────

def random_search(n_trials: int = 300, rollout_paths: int = 30) -> tuple:
    """Random portfolio search as baseline comparison."""
    best_sharpe = -float('inf')
    best_weights = None
    history = []

    for _ in range(n_trials):
        w = random_weights()
        sharpe = simulate_portfolio_sharpe(w, n_paths=rollout_paths)
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_weights = w.copy()
        history.append(best_sharpe)

    return best_weights, best_sharpe, history


# ─────────────────────────────────────────────
# 7. Visualization
# ─────────────────────────────────────────────

def plot_convergence(mcts_history: list, random_history: list,
                     markowitz_sharpe: float, save_path: str = "convergence.png"):
    """Plot Sharpe convergence over simulations."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: convergence curves
    ax = axes[0]
    ax.plot(mcts_history, label=f"MCTS (final: {mcts_history[-1]:.4f})",
            color="steelblue", linewidth=2)
    ax.plot(random_history, label=f"Random (final: {random_history[-1]:.4f})",
            color="salmon", linewidth=2, linestyle="--")
    ax.axhline(y=markowitz_sharpe, color="green", linestyle=":",
               linewidth=2, label=f"Markowitz: {markowitz_sharpe:.4f}")
    ax.set_xlabel("Simulation budget")
    ax.set_ylabel("Best Sharpe ratio found")
    ax.set_title("Convergence: MCTS vs Random Search vs Markowitz")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: best portfolio weights
    ax2 = axes[1]
    mcts_w, rand_w = mcts_history, random_history
    # Re-run to get final best weights for bar chart
    mcts_opt = MCTSOptimizer(n_simulations=50, rollout_paths=20)
    w_mcts, _, _ = mcts_opt.run(verbose=False)
    mkt_opt = MarkowitzOptimizer(n_portfolios=500)
    w_mkt, _, _ = mkt_opt.run()

    x = np.arange(N_ASSETS)
    width = 0.35
    ax2.bar(x - width/2, w_mcts, width, label="MCTS", color="steelblue", alpha=0.8)
    ax2.bar(x + width/2, w_mkt, width, label="Markowitz", color="green", alpha=0.8)
    ax2.set_xlabel("Asset index")
    ax2.set_ylabel("Weight")
    ax2.set_title("Portfolio Weights: MCTS vs Markowitz")
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nGraph saved: {save_path}")


def print_portfolio_summary(name: str, weights: np.ndarray, sharpe: float):
    """Print formatted portfolio summary."""
    print(f"\n{'-'*50}")
    print(f"  {name}")
    print(f"{'-'*50}")
    print(f"  Sharpe Ratio : {sharpe:.4f}")
    print(f"  Weights      :")
    for i, w in enumerate(weights):
        bar = "#" * int(w * 30)
        print(f"    Asset {i+1:2d}: {w:.3f}  {bar}")


# ─────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  MCTS PORTFOLIO OPTIMIZATION")
    print("=" * 60)
    print(f"\nAssets: {N_ASSETS}  |  Risk-free rate: {RISK_FREE_RATE:.1%}")
    print("\nAsset parameters (mu=expected return, sigma=volatility):")
    for i, (mu, sigma) in enumerate(ASSET_PARAMS):
        print(f"  Asset {i+1:2d}: mu={mu:.2f}, sigma={sigma:.2f}")

    N_SIMS = 300
    ROLLOUT_PATHS = 30

    # ── MCTS ──────────────────────────────────
    print(f"\n[1/3] Running MCTS ({N_SIMS} simulations)...")
    mcts_opt = MCTSOptimizer(n_simulations=N_SIMS, rollout_paths=ROLLOUT_PATHS)
    w_mcts, sharpe_mcts, mcts_history = mcts_opt.run(verbose=True)

    # ── Random search ─────────────────────────
    print(f"\n[2/3] Running Random Search ({N_SIMS} trials)...")
    w_rand, sharpe_rand, rand_history = random_search(
        n_trials=N_SIMS, rollout_paths=ROLLOUT_PATHS
    )

    # ── Markowitz ─────────────────────────────
    print(f"\n[3/3] Running Markowitz MVO (2000 random portfolios)...")
    markowitz_opt = MarkowitzOptimizer(n_portfolios=2000)
    w_mkt, sharpe_mkt, _ = markowitz_opt.run()

    # ── Results ───────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULTS COMPARISON")
    print("=" * 60)
    print_portfolio_summary("MCTS (UCB1 + Monte Carlo rollouts)", w_mcts, sharpe_mcts)
    print_portfolio_summary("Markowitz Mean-Variance (analytical)", w_mkt, sharpe_mkt)
    print_portfolio_summary("Random Search (baseline)", w_rand, sharpe_rand)

    print(f"\n  MCTS improvement over Random : "
          f"{((sharpe_mcts - sharpe_rand) / abs(sharpe_rand + 1e-9)) * 100:+.1f}%")
    print(f"  MCTS vs Markowitz            : "
          f"{((sharpe_mcts - sharpe_mkt) / abs(sharpe_mkt + 1e-9)) * 100:+.1f}%")

    # ── Convergence analysis ──────────────────
    print(f"\n  Budget efficiency (MCTS): "
          f"Sharpe={mcts_history[49]:.4f} at 50 sims | "
          f"{mcts_history[149]:.4f} at 150 sims | "
          f"{mcts_history[-1]:.4f} at {N_SIMS} sims")

    # ── Visualization ─────────────────────────
    print("\n[Saving visualization...]")
    try:
        plot_convergence(mcts_history, rand_history, sharpe_mkt,
                        save_path="mcts_convergence.png")
    except Exception as e:
        print(f"  (Could not save graph: {e})")

    print("\n" + "=" * 60)
    print("  DONE")
    print("=" * 60)
