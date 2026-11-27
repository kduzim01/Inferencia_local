import json
import requests
from pathlib import Path
from datetime import datetime

# Configuracoes do Ollama
url = "http://localhost:11434/api/generate"
modelo = "qwen2.5-coder:7b"


# Validacao do prompt
def ler_prompt():
    while True:
        valor = input("Digite o prompt: ").strip()

        if valor:
            return valor

        print("Erro: o prompt nao pode estar vazio.")


# Validacao de numeros decimais
def ler_decimal(mensagem, minimo, maximo):
    while True:
        try:
            valor = float(input(mensagem).replace(",", "."))

            if minimo <= valor <= maximo:
                return valor

            print(f"Erro: informe um valor entre {minimo} e {maximo}.")

        except ValueError:
            print("Erro: informe um numero valido.")


# Validacao do limite de tokens
def ler_num_predict():
    while True:
        try:
            valor = int(input("Digite o num_predict: "))

            if valor > 0:
                return valor

            print("Erro: informe um numero inteiro positivo.")

        except ValueError:
            print("Erro: informe um numero inteiro valido.")


try:
    print("=" * 60)
    print("LABORATORIO DE INFERENCIA LOCAL - OLLAMA")
    print("=" * 60)
    print(f"Modelo: {modelo}\n")

    # Configuracao dinamica
    prompt = ler_prompt()

    temperature = ler_decimal(
        "Digite a temperatura (0.0 a 2.0): ", 0.0, 2.0
    )

    top_p = ler_decimal(
        "Digite o top_p (0.0 a 1.0): ", 0.0, 1.0
    )

    num_predict = ler_num_predict()

    # Configuracao do payload
    payload = {
        "model": modelo,
        "prompt": prompt,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": num_predict,
        },
        "stream": True,
    }

    # Configuracao do armazenamento
    pasta_resultados = Path("resultados")
    pasta_resultados.mkdir(exist_ok=True)

    data_execucao = datetime.now()
    timestamp = data_execucao.strftime("%Y%m%d_%H%M%S_%f")

    arquivo_saida = pasta_resultados / f"resposta_{timestamp}.txt"
    arquivo_metricas = pasta_resultados / f"metricas_{timestamp}.json"

    resposta_completa = ""
    geracao_concluida = False

    # Comunicacao com a API local
    with requests.post(
        url,
        json=payload,
        stream=True,
        timeout=(10, 120)
    ) as response:

        response.raise_for_status()

        print("\n--- Iniciando Geracao do Modelo (Streaming) ---\n")

        for chunk in response.iter_lines():

            if not chunk:
                continue

            data = json.loads(chunk.decode("utf-8"))

            if "error" in data:
                raise RuntimeError(data["error"])

            token_text = data.get("response", "")
            print(token_text, end="", flush=True)

            resposta_completa += token_text

            if data.get("done", False):

                tokens_gerados = data.get("eval_count", 0)
                tokens_entrada = data.get("prompt_eval_count")

                duracao_total_ns = data.get("total_duration")
                duracao_geracao_ns = data.get("eval_duration")

                motivo_finalizacao = data.get(
                    "done_reason", "Nao informado"
                )

                tempo_total = (
                    duracao_total_ns / 1_000_000_000
                    if duracao_total_ns is not None
                    else None
                )

                tempo_geracao = (
                    duracao_geracao_ns / 1_000_000_000
                    if duracao_geracao_ns is not None
                    else None
                )

                tokens_por_segundo = (
                    tokens_gerados / tempo_geracao
                    if tempo_geracao and tempo_geracao > 0
                    else None
                )

                # Registro das metricas
                metricas = {
                    "data_execucao": data_execucao.isoformat(),
                    "modelo": modelo,
                    "prompt": prompt,
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_predict": num_predict,
                    "tokens_entrada": tokens_entrada,
                    "tokens_gerados": tokens_gerados,
                    "tempo_total_segundos": tempo_total,
                    "tempo_geracao_segundos": tempo_geracao,
                    "tokens_por_segundo": tokens_por_segundo,
                    "motivo_finalizacao": motivo_finalizacao,
                    "arquivo_resposta": str(arquivo_saida),
                }

                # Salvamento automatico em TXT
                arquivo_saida.write_text(
                    resposta_completa,
                    encoding="utf-8"
                )

                # Salvamento das metricas em JSON
                arquivo_metricas.write_text(
                    json.dumps(
                        metricas,
                        ensure_ascii=False,
                        indent=4
                    ),
                    encoding="utf-8"
                )

                geracao_concluida = True

                # Resumo da execucao
                print("\n\n--- Geracao Concluida ---")
                print(f"Modelo: {modelo}")
                print(f"Temperatura: {temperature}")
                print(f"Top_p: {top_p}")
                print(f"Num_predict: {num_predict}")
                print(f"Total de tokens gerados: {tokens_gerados}")

                if tempo_total is not None:
                    print(f"Tempo total: {tempo_total:.2f} segundos")

                if tokens_por_segundo is not None:
                    print(
                        f"Velocidade: "
                        f"{tokens_por_segundo:.2f} tokens/s"
                    )

                print(f"Motivo da finalizacao: {motivo_finalizacao}")
                print(f"Resposta salva em: {arquivo_saida}")
                print(f"Metricas salvas em: {arquivo_metricas}")

                if motivo_finalizacao == "length":
                    print(
                        "Aviso: limite de tokens atingido. "
                        "A resposta pode estar incompleta."
                    )

                break

        if not geracao_concluida:
            raise RuntimeError(
                "O streaming terminou antes da conclusao da geracao."
            )

except requests.exceptions.Timeout:
    print("\nErro: tempo limite da requisicao excedido.")

except requests.exceptions.ConnectionError:
    print(
        "\nErro: nao foi possivel conectar ao Ollama. "
        "Verifique se o servico esta em execucao."
    )

except requests.exceptions.HTTPError as e:
    print(f"\nErro HTTP na comunicacao com o Ollama: {e}")

except requests.exceptions.RequestException as e:
    print(f"\nErro durante a comunicacao: {e}")

except json.JSONDecodeError:
    print("\nErro: resposta JSON invalida recebida da API.")

except OSError as e:
    print(f"\nErro ao acessar ou salvar os arquivos: {e}")

except KeyboardInterrupt:
    print("\nExecucao interrompida pelo usuario.")

except RuntimeError as e:
    print(f"\nErro de geracao: {e}")

except Exception as e:
    print(f"\nOcorreu um erro inesperado: {e}")
