import numpy as np

def get_extinction_curve(wave_angstrom, Rv=3.1):
    """
    Implementa a lei de extinção de Cardelli, Clayton, & Mathis (1989).
    Retorna k(lambda).
    """
    x = 10000.0 / wave_angstrom # 1/um
    y = x - 1.82
    a = 1 + 0.17699*y - 0.50447*y**2 - 0.02427*y**3 + 0.72085*y**4 + 0.01979*y**5 - 0.77530*y**6 + 0.32999*y**7
    b = 1.41338*y + 2.28305*y**2 + 1.07233*y**3 - 5.38434*y**4 - 0.62251*y**5 + 5.30260*y**6 - 2.09002*y**7
    return a + b/Rv

def kauffmann_cut(log_NII_Ha):
    """
    Retorna o valor limite de log([OIII]/Hb) para uma dada log([NII]/Ha)
    conforme Kauffmann et al. (2003).
    """
    # A curva é assintótica em 0.05, evitamos divisão por zero
    with np.errstate(divide='ignore', invalid='ignore'):
        return 0.61 / (log_NII_Ha - 0.05) + 1.3
