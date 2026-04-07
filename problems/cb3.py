import numpy as np

def fitness_three_hump_camel(individuo):
    x, y = individuo
    return 2*x**2 - 1.05*x**4 + (x**6)/6 + x*y + y**2

DIMENSAO = 2
LIMITES = (-5, 5)
VALOR_OTIMO = 0.0     # ótimo global conhecido
