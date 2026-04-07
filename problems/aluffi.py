import numpy as np

def fitness_aluffi_pentini(individuo):
    x, y = individuo
    return 0.25*x**4 - 0.5*x**2 + 0.1*x + 0.5*y**2

DIMENSAO = 2
LIMITES = (-2, 2)
VALOR_OTIMO = -0.352386  # ótimo global conhecido
