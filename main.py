from algorithms.sbx import algoritmo_genetico_sbx
from algorithms.de import algoritmo_genetico_de
from problems import aluffi, cb3

def rodar_experimentos(algoritmo, problema, repeticoes=10):
    resultados_nfe = []
    sucessos = 0

    # pega automaticamente a função de fitness
    funcao_fitness = [getattr(problema, attr) for attr in dir(problema) if attr.startswith("fitness_")][0]

    for i in range(repeticoes):
        solucao, fitness, nfe, sucesso = algoritmo(
            funcao_fitness,
            dimensao=problema.DIMENSAO,
            tamanho_populacao=50,
            maximo_geracoes=200,
            limites=problema.LIMITES,
            valor_otimo=problema.VALOR_OTIMO
        )
        resultados_nfe.append(nfe)
        if sucesso:
            sucessos += 1
        print(f"Execução {i+1}: Melhor fitness = {fitness:.6f}, NFE = {nfe}, Sucesso = {sucesso}")

    nfe_medio = sum(resultados_nfe) / repeticoes
    taxa_sucesso = sucessos / repeticoes

    print("\nResumo Final:")
    print(f"NFE médio = {nfe_medio:.2f}")
    print(f"Taxa de Sucesso (SR) = {taxa_sucesso*100:.2f}%")

    return nfe_medio, taxa_sucesso


if __name__ == "__main__":
    print("\nRodando AG SBX no problema Aluffi-Pentini...")
    rodar_experimentos(algoritmo_genetico_sbx, aluffi)

    print("\nRodando AG DE no problema Three-Hump Camel (CB3)...")
    rodar_experimentos(algoritmo_genetico_de, cb3)
