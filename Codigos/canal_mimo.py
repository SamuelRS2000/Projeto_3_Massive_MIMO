"""
canal_mimo.py
Modelagem do cenário de única célula, desvanecimento em larga escala (modelo CI),
potências de ruído e estimação MMSE de canal para MIMO Massivo em TDD.
"""

import numpy as np


C_LUZ = 3.0e8


def db_para_linear(valor_db):
    return 10.0 ** (np.asarray(valor_db, dtype=float) / 10.0)


def linear_para_db(valor_lin):
    return 10.0 * np.log10(np.asarray(valor_lin, dtype=float))


def sortear_posicoes_anel(K, R=500.0, r_min=35.0, rng=None):
    """
    Posiciona K terminais de forma uniforme na área do anel r_min <= r <= R.
    Retorna distâncias r, ângulos theta e coordenadas cartesianas (x, y).
    """
    if rng is None:
        rng = np.random.default_rng()

    u = rng.uniform(0.0, 1.0, size=K)
    v = rng.uniform(0.0, 1.0, size=K)

    r = np.sqrt(r_min**2 + u * (R**2 - r_min**2))
    theta = 2.0 * np.pi * v
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return r, theta, x, y


def sortear_posicoes_raio_uniforme(K, R=500.0, r_min=35.0, rng=None):
    """
    Sorteio uniforme no raio (concentra pontos próximos à BS), usado apenas
    para comparação geométrica com a distribuição uniforme na área.
    """
    if rng is None:
        rng = np.random.default_rng()

    r = rng.uniform(r_min, R, size=K)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=K)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return r, theta, x, y


def perda_percurso_ci_db(d, fc=2.0e9, n=3.0, d0=1.0):
    """
    Perda de percurso pelo modelo close-in (CI) com referência em d0 = 1 m.
    """
    d_arr = np.asarray(d, dtype=float)
    fspl_db = 20.0 * np.log10(4.0 * np.pi * d0 * fc / C_LUZ)
    return fspl_db + 10.0 * n * np.log10(d_arr / d0)


def gerar_larga_escala(d, fc=2.0e9, n=3.0, sigma_sh=8.0, d0=1.0, rng=None):
    """
    Calcula os coeficientes de desvanecimento em larga escala beta_k (linear)
    combinando perda de percurso CI e sombreamento log-normal independente.
    """
    if rng is None:
        rng = np.random.default_rng()

    pl_db = perda_percurso_ci_db(d, fc=fc, n=n, d0=d0)
    z_db = rng.normal(0.0, sigma_sh, size=np.shape(pl_db)) if sigma_sh > 0 else 0.0
    beta_db = -pl_db + z_db
    return db_para_linear(beta_db), beta_db


def potencia_ruido_dbm(B=20.0e6, NF_db=9.0):
    """
    Potência térmica de ruído no receptor em dBm.
    """
    return -174.0 + 10.0 * np.log10(B) + NF_db


def snrs_normalizadas(Pd_dbm=40.0, Pu_dbm=23.0, B=20.0e6, NF_db=9.0):
    """
    Retorna rho_d e rho_u em escala linear a partir das potências em dBm.
    """
    ruido_dbm = potencia_ruido_dbm(B=B, NF_db=NF_db)
    rho_d = db_para_linear(Pd_dbm - ruido_dbm)
    rho_u = db_para_linear(Pu_dbm - ruido_dbm)
    return float(rho_d), float(rho_u)


def rho_d_por_snr_borda(snr_borda_db, R=500.0, fc=2.0e9, n=3.0, d0=1.0):
    """
    Define rho_d linear para fixar a SNR média de downlink na borda da célula
    (sem sombreamento) igual a snr_borda_db.
    """
    pl_borda_db = float(perda_percurso_ci_db(R, fc=fc, n=n, d0=d0))
    return float(db_para_linear(snr_borda_db + pl_borda_db))


def variancia_estimativa_mmse(beta, tau_p, rho_u):
    """
    Variância gamma_k da estimativa MMSE com pilotos ortogonais:
    gamma_k = (tau_p * rho_u * beta_k^2) / (1 + tau_p * rho_u * beta_k).
    """
    beta_arr = np.asarray(beta, dtype=float)
    snr_piloto = tau_p * rho_u * beta_arr
    return (snr_piloto * beta_arr) / (1.0 + snr_piloto)


def gerar_gaussiana_complexa(shape, rng=None):
    """
    Gera matriz complexa com entradas i.i.d. CN(0, 1).
    """
    if rng is None:
        rng = np.random.default_rng()

    re = rng.standard_normal(shape)
    im = rng.standard_normal(shape)
    return (re + 1j * im) / np.sqrt(2.0)


def gerar_canais_mmse_direto(M, beta, gamma, Nr, rng=None):
    """
    Gera Nr realizações de (G_hat, G) pela decomposição direta MMSE:
    G_hat = H1 * D_gamma^(1/2), G_tilde = H2 * D_(beta-gamma)^(1/2), G = G_hat + G_tilde.
    Dimensão retornada: (Nr, M, K).
    """
    if rng is None:
        rng = np.random.default_rng()

    beta_arr = np.asarray(beta, dtype=float)
    gamma_arr = np.asarray(gamma, dtype=float)
    erro_var = np.maximum(beta_arr - gamma_arr, 0.0)
    K = beta_arr.size

    H1 = gerar_gaussiana_complexa((Nr, M, K), rng=rng)
    H2 = gerar_gaussiana_complexa((Nr, M, K), rng=rng)

    G_hat = H1 * np.sqrt(gamma_arr)[None, None, :]
    G_tilde = H2 * np.sqrt(erro_var)[None, None, :]
    G = G_hat + G_tilde
    return G_hat, G


def gerar_canais_via_observacao(M, beta, tau_p, rho_u, Nr, rng=None):
    """
    Gera Nr realizações de (G_hat, G) pela observação de-espalhada de pilotos:
    Y'_p = sqrt(tau_p * rho_u) * G + W'_p, G_hat = Y'_p * D_c.
    """
    if rng is None:
        rng = np.random.default_rng()

    beta_arr = np.asarray(beta, dtype=float)
    K = beta_arr.size

    H = gerar_gaussiana_complexa((Nr, M, K), rng=rng)
    W_p = gerar_gaussiana_complexa((Nr, M, K), rng=rng)

    G = H * np.sqrt(beta_arr)[None, None, :]
    Y_p = np.sqrt(tau_p * rho_u) * G + W_p
    c_k = (np.sqrt(tau_p * rho_u) * beta_arr) / (1.0 + tau_p * rho_u * beta_arr)
    G_hat = Y_p * c_k[None, None, :]
    return G_hat, G
