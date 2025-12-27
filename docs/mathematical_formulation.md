## 1. Physical Assumptions

We assume that the ionized gas is in **photoionization equilibrium** and **thermal equilibrium**. Under these conditions, the electron temperature $T_e$ is *not* a free parameter. Instead, it is determined self-consistently by the balance between radiative heating and cooling processes.

Therefore, $T_e$ is a **derived quantity** produced by the forward model and not inferred independently.

---

## 2. Independent Physical Parameter Vector

Given the equilibrium assumptions, the independent parameter space is defined as

$$
\boldsymbol{\theta} = { \log U,; \log(Z/Z_{\odot}),; \log n_e,; \alpha }
$$

where:

* $U$ is the ionization parameter,
* $Z$ is the gas metallicity,
* $n_e$ is the electron density,
* $\alpha$ parametrizes the spectral shape of the ionizing SED.

Logarithmic parametrization reflects the scale-invariant nature of these quantities in astrophysical systems.

---

## 3. Forward Model and Emulator Approximation

Let the true physical forward model be

$$
\mathcal{F}(\lambda \mid \boldsymbol{\theta})
$$

which maps physical parameters to emitted flux at wavelength $\lambda$.

Because direct evaluation of $\mathcal{F}$ is computationally expensive, we introduce a machine-learning emulator

$$
\mathcal{F}_{\mathrm{emu}}(\lambda \mid \boldsymbol{\theta}) \approx \mathcal{F}(\lambda \mid \boldsymbol{\theta})
$$

The observed flux at wavelength $\lambda_i$ is modeled as

$$
F_{\lambda_i} = \mathcal{F}*{\mathrm{emu}}(\lambda_i \mid \boldsymbol{\theta}) + \epsilon*{\mathrm{emu}, i} + \epsilon_{\mathrm{obs}, i}
$$

---

## 4. Total Uncertainty Model

Both observational noise and emulator error are assumed to be Gaussian and independent:

$$
\epsilon_{\mathrm{obs}, i} \sim \mathcal{N}(0, \sigma_{\mathrm{obs}, i}^2)
$$

$$
\epsilon_{\mathrm{emu}, i} \sim \mathcal{N}(0, \sigma_{\mathrm{emu}, i}^2)
$$

Thus, the total variance is

$$
\Sigma_i^2 = \sigma_{\mathrm{obs}, i}^2 + \sigma_{\mathrm{emu}, i}^2
$$

and the total noise term satisfies

$$
\epsilon_{\mathrm{tot}, i} \sim \mathcal{N}(0, \Sigma_i^2)
$$

---

## 5. Likelihood Function

We partition the data into detected lines $\mathcal{D}$ and upper limits $\mathcal{U}$.

### 5.1 Detected Emission Lines

For detections, the likelihood is Gaussian:

$$
P(F_i \mid \boldsymbol{\theta}) = \frac{1}{\sqrt{2\pi \Sigma_i^2}}
$$
$$
\exp\left[ -\frac{\left(F_i - \mathcal{F}_{\mathrm{emu}, i}(\boldsymbol{\theta})\right)^2}{2\Sigma_i^2} \right]
$$

---

### 5.2 Upper Limits (Censored Data)

For non-detections, the true flux is constrained by

$$
F_j < F_{\mathrm{lim}, j}
$$

The likelihood contribution is given by the Gaussian cumulative distribution function:

$$
P(F_j < F_{\mathrm{lim}, j} \mid \boldsymbol{\theta}) =
\Phi\left( \frac{F_{\mathrm{lim}, j} - \mathcal{F}_{\mathrm{emu}, j}(\boldsymbol{\theta})}{\Sigma_j} \right)
$$

where $\Phi(x)$ is the standard normal CDF.

---

## 6. Total Log-Likelihood

The full log-likelihood is

$$
\log \mathcal{L}(\boldsymbol{\theta}) = \sum_{i \in \mathcal{D}} \left[-\frac{1}{2}\log(2\pi \Sigma_i^2)
-\frac{(F_i - \mathcal{F}_{\mathrm{emu}, i}(\boldsymbol{\theta}))^2}{2\Sigma_i^2}
\right]
$$

$$\sum_{j \in \mathcal{U}}
  \log \Phi\left( \frac{F_{\mathrm{lim}, j} - \mathcal{F}_{\mathrm{emu}, j}(\boldsymbol{\theta})}{\Sigma_j} \right)
  $$

---

## 7. Bayesian Posterior

Applying Bayes’ theorem, the posterior distribution is

$$
P(\boldsymbol{\theta} \mid \mathbf{F}) \propto \mathcal{L}(\boldsymbol{\theta}) , P(\boldsymbol{\theta})
$$

where $P(\boldsymbol{\theta})$ encodes physically motivated priors.

Posterior exploration is performed using **Hamiltonian Monte Carlo (HMC)** due to strong parameter correlations and curved degeneracies.

---

## 8. Consistency Guarantees

This formulation:

* Respects photoionization and thermal equilibrium physics,
* Correctly treats non-detections via censored likelihoods,
* Accounts for emulator uncertainty,
* Produces statistically calibrated posterior distributions.

