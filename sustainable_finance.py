import numpy as np
import matplotlib.pyplot as plt

# ------------------------------
# Inputs from the user
# ------------------------------
r_h = float(input("Asset 1 Expected Return (%) [e.g., 5]: ")) / 100
sd_h = float(input("Asset 1 Standard Deviation (%) [e.g., 9]: ")) / 100

r_f = float(input("Asset 2 Expected Return (%) [e.g., 12]: ")) / 100
sd_f = float(input("Asset 2 Standard Deviation (%) [e.g., 20]: ")) / 100

rho_hf = float(input("Correlation between Asset 1 and 2 [-1 to 1, e.g., -0.2]: "))

r_free = float(input("Risk-Free Rate (%) [e.g., 2]: ")) / 100

gamma = float(input("Risk Aversion (γ) [e.g., 5]: "))

esg_h = float(input("Asset 1 ESG Score [e.g., 80]: "))
esg_f = float(input("Asset 2 ESG Score [e.g., 55]: "))

lambda_esg = float(input("ESG Preference (λ) [e.g., 2]: "))

# ------------------------------
# Functions
# ------------------------------
def portfolio_ret(w1, r1, r2):
    return w1 * r1 + (1 - w1) * r2

def portfolio_sd(w1, sd1, sd2, rho):
    return np.sqrt(w1**2 * sd1**2 + (1-w1)**2 * sd2**2 + 2 * rho * w1 * (1-w1) * sd1 * sd2)

def portfolio_esg(w1, esg1, esg2):
    return w1 * esg1 + (1 - w1) * esg2

# ------------------------------
# ESG Portfolio Selection
# ------------------------------
weights = np.linspace(0, 1, 1000)

sharpe_ratios = []
utility_scores = []
esg_scores = []

for w in weights:
    ret = portfolio_ret(w, r_h, r_f)
    sd = portfolio_sd(w, sd_h, sd_f, rho_hf)
    esg = portfolio_esg(w, esg_h, esg_f)

    esg_scores.append(esg)

    if sd > 0:
        sharpe = (ret - r_free) / sd
        sharpe_ratios.append(sharpe)
    else:
        sharpe_ratios.append(-np.inf)

    utility = ret - 0.5 * gamma * sd**2 + lambda_esg * (esg / 100)
    utility_scores.append(utility)

max_idx = np.argmax(utility_scores)
w1_esg = weights[max_idx]
w2_esg = 1 - w1_esg

ret_esg = portfolio_ret(w1_esg, r_h, r_f)
sd_esg = portfolio_sd(w1_esg, sd_h, sd_f, rho_hf)
esg_portfolio = portfolio_esg(w1_esg, esg_h, esg_f)

if sd_esg > 0:
    sharpe_esg = (ret_esg - r_free) / sd_esg
else:
    sharpe_esg = 0

# ------------------------------
# Optimal Portfolio
# ------------------------------
if sd_esg > 0:
    w_esg_optimal = (ret_esg - r_free) / (gamma * sd_esg**2)
else:
    w_esg_optimal = 0

w1_optimal = w_esg_optimal * w1_esg
w2_optimal = w_esg_optimal * w2_esg
w_rf_optimal = 1 - w_esg_optimal

ret_optimal = r_free + w_esg_optimal * (ret_esg - r_free)
sd_optimal = abs(w_esg_optimal) * sd_esg
esg_optimal = w_esg_optimal * esg_portfolio

# ------------------------------
# Display results
# ------------------------------
print("\nOptimal Portfolio Weights:")
print(f"Risk-Free Asset: {w_rf_optimal*100:.2f}%")
print(f"Asset 1: {w1_optimal*100:.2f}%")
print(f"Asset 2: {w2_optimal*100:.2f}%")
print(f"Expected Return: {ret_optimal*100:.2f}%")
print(f"Portfolio Risk (Std Dev): {sd_optimal*100:.2f}%")
print(f"Sharpe Ratio: {sharpe_esg:.4f}")
print(f"Portfolio ESG Score: {esg_optimal:.2f}")

# ------------------------------
# Plot ESG Opportunity Set
# ------------------------------
weights_plot = np.linspace(0, 1, 200)
esg_frontier = [portfolio_esg(w, esg_h, esg_f) for w in weights_plot]
sharpe_frontier = []

for w in weights_plot:
    ret = portfolio_ret(w, r_h, r_f)
    sd = portfolio_sd(w, sd_h, sd_f, rho_hf)
    if sd > 0:
        sharpe_frontier.append((ret - r_free) / sd)
    else:
        sharpe_frontier.append(0)

fig, ax = plt.subplots(figsize=(8, 5))

# ESG opportunity set
ax.plot(esg_frontier, sharpe_frontier, 'b-', linewidth=2, label='ESG Opportunity Set')

# ESG optimal portfolio
ax.scatter(esg_portfolio, sharpe_esg, color='red', s=100, marker='*', label='Optimal ESG Portfolio')

ax.set_xlabel('Portfolio ESG Score')
ax.set_ylabel('Sharpe Ratio')
ax.set_title('ESG Portfolio Optimisation')
ax.legend()
ax.grid(True, alpha=0.3)
plt.show()