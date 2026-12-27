# Ribbon Ingestion Lab

Campanha independente de construção da memória estruturada, usando o Qwen2.5-14B-Instruct que já está servido no DL-28. A memória não estruturada é o episódio original. A estruturada mantém dardos ancorados em spans, fitas ordenadas, discos referenciais e sugestões de ligação explicitamente não confirmadas.

**Não é uma campanha de QA ou recuperação.** Avalia a hipótese de que melhorar a ingestão e a resolução de identidade produz uma representação mais útil para posterior busca. O legado pode obter mais cobertura unindo entidades incorretamente: cobertura de pontes não é precisão de identidade. Não se usa gold para construir os discos; a seleção da amostra é enriquecida com suporte, portanto não é recuperação em corpus aberto. O gazetteer de títulos vê os títulos do conjunto inteiro (transdutivo); as decisões interepisódicas só observam discos de episódios anteriores.

## DL-28

Pré-requisitos: Python 3.10–3.12, serviço vLLM já ativo em localhost:8620, tokenizer correspondente ao checkpoint Qwen, corpus original ORBIT. Não inicie outro vLLM nem Ollama. Não existe flag --gpu porque este código é cliente HTTP; o servidor já fixa sua GPU.

```bash
git clone https://github.com/RodrigoFlexa/ribbon-ingestion-lab.git
cd ribbon-ingestion-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m unittest discover -s tests -v
curl -fsS http://127.0.0.1:8620/v1/models
bash run_dl28.sh --out runs/doctor --doctor
```

O tokenizer padrão é `Qwen/Qwen2.5-14B-Instruct`. Se o servidor não tiver internet, indique a pasta local do checkpoint/tokenizer, por exemplo `--tokenizer /caminho/qwen --offline-tokenizer`. Use os mesmos argumentos no doctor, smoke e campanha. Use `--revision` para registrar uma identificação estável do checkpoint/quantização servida; vLLM não disponibiliza garantia de hash dos pesos pela API. Se mudar checkpoint, prompt, código, dados ou modo JSON use outra pasta de saída. A chave da API é o placeholder local `none`. Autodetectamos suporte a JSON schema, JSON object ou prompt JSON e congelamos o modo no manifesto. O limite de contexto é 8192, com margem e tokenizer do modelo. Requisições truncadas são repetidas com orçamento maior quando possível; falha explícita caso não caiba. Pares de decisão muito grandes são divididos; se um único par não couber, ele é registrado como não avaliável (abstenção). Não há truncamento silencioso de evidência integral.

### Dados

Use os JSONs que correspondem ao ORBIT original. O repositório não inclui corpus, perguntas, respostas, caches nem resultados.

```bash
export ORBIT_ROOT="$HOME/orbit-assets"
mkdir -p "$ORBIT_ROOT/data"
find "$HOME/RibbonRAG" "$ORBIT_ROOT" -type f \( -name 'musique_q.json' -o -name 'musique_corpus.json' -o -name '2wikimultihopqa_q.json' -o -name '2wikimultihopqa_corpus.json' \) 2>/dev/null
ls -lh "$ORBIT_ROOT/data/"{musique,2wikimultihopqa}_{q,corpus}.json
```

Se faltarem arquivos, copie do desktop (PowerShell; substitua SERVIDOR pelo host SSH real):

```powershell
$root = "$env:USERPROFILE\OneDrive\Documentos\GitHub\AIIMS\papers\RibbonRAG\ORBIT\data"
scp "$root\musique_q.json" "$root\musique_corpus.json" "$root\2wikimultihopqa_q.json" "$root\2wikimultihopqa_corpus.json" rodrigo.flexa@SERVIDOR:~/orbit-assets/data/
```

`--profile reference` verifica os SHA-256 e reproduz exatamente os IDs e a ordem dos episódios anteriores (MuSiQue 100 questões, 306 episódios, 165 pontes; 2Wiki 50 questões, 155 episódios, 47 pontes). `--profile scaled` usa seleção estratificada proporcional com 25% de distratores adicionais aproximadamente, mínimo 20, seed configurável; não deve ser apresentado como replicação estrita da amostra anterior.

### Execução recomendada

```bash
# Teste real com 5 episódios sintéticos, todas as 14 variantes
bash run_dl28.sh --profile smoke --out runs/smoke --suite all --workers 4

# Campanha prioritária; 20 probes e 100 MuSiQue, todos os métodos
tmux new -s ribbon-ingestion
bash run_dl28.sh --data-root "$ORBIT_ROOT" --out runs/musique_reference_qwen14b --profile reference --datasets challenge musique --suite all --workers 8

# 2Wiki: separado para não atrasar o MuSiQue (outro terminal, após a campanha prioritária)
bash run_dl28.sh --data-root "$ORBIT_ROOT" --out runs/2wiki_reference_qwen14b --profile reference --datasets 2wikimultihopqa --suite all --workers 8
```

Oito workers = até oito braços independentes concorrentes; cada registro de memória no braço é cronológico. A API suporta até 64 pedidos simultâneos, mas o número útil também depende dos braços, CPU e carga do servidor compartilhado. `--workers 12` ou 13 pode aproveitar mais concorrência sem iniciar outro modelo. Oracle usa workers para pares independentes. Não execute a mesma pasta de resultados em paralelo. Destaque do protocolo: todos os braços usam exatamente os mesmos episódios, não mudamos o leitor nem buscamos respostas.

Para escalar depois, pré-registre o conjunto de métodos antes de ver resultados, e use outra pasta:

```bash
bash run_dl28.sh --data-root "$ORBIT_ROOT" --out runs/musique_500_qwen14b --profile scaled --datasets challenge musique --n-musique 500 --seed 172 --suite core --workers 8
```

### Métodos (14)

| Arm | Extração e consolidação |
|---|---|
| legacy | Builder ORBIT original, liberal; múltiplos discos por dardo |
| deterministic | spaCy + títulos + regras conservadoras |
| llm_extract_rule | LLM livre ancorado em spans; regras de ligação |
| llm_full | LLM livre na extração e na escolha de candidatos (protocolo antigo) |
| anchored_r3 | Anchored Ribbon original, grupos anotados e julgamentos pareados de contexto curto |
| anchored_short | referência controlada: janela curta, 4 candidatos por similaridade de nome |
| anchored_full | igual ao short, mas episódio completo atual e primeiro episódio histórico do disco |
| anchored_relevant | contexto completo atual e até três episódios históricos selecionados por similaridade lexical contextual |
| anchored_wide | relevante, até 12 candidatos e ranking combinado nome/contexto |
| anchored_adaptive | curto primeiro; reavaliação com mais candidatos/contexto relevante se ambíguo |
| anchored_hybrid | adaptativo + atalho determinístico conservador por nome/contexto |
| anchored_local_full | igual a relevant, mas maior janela de anotação local (3500 caracteres e até 48 propostas por lote) |
| llm_open_relevant | extração aberta pelo LLM + consolidação histórica relevante, sem exigir lattice de propostas |
| anchored_referential | igual a relevant, com propostas de descrições definidas e revisão de classificações ATTR (grupos, línguas, instituições), sem criar discos de pronomes/descritores |

O ranking contextual é cosseno lexical de contagens, não Nomic ou outro embedding. A variante original neural/hybrid com Nomic não foi reproduzida, pois o servidor informado serve apenas chat. O híbrido novo usa evidência lexical e LLM. Uma alteração de cada vez é testada em short/full/relevant e relevant/local_full. Wide altera tanto amplitude quanto ordenação; não é uma ablação unifatorial. Pares relevantes são selecionados apenas entre candidatos de bloqueio lexical, não entre todos os discos. A variante r3 congelada preserva a política anterior; as demais guardam histórico de contextos. A resolução pode abster-se e criar disco provisório; sugestões não são união de discos nem fechamento transitivo. Citações literais são necessárias, não suficientes para provar identidade semântica.

### Diagnóstico de contexto / oracle

Teste de pares isolado: controla o par apresentado ao LLM e varia a quantidade de contexto (curto vs. episódio integral). No conjunto sintético, usa positivos e homônimos/nomes semelhantes negativos explicitamente rotulados. Nos benchmarks, usa pontes de anotação com ocorrência textual literal em ambos os lados (até 120 por dataset); são proxies de compatibilidade, não gold completo de identidade. Não influencia nenhum braço. A resposta fornecida ao modelo não contém a classe gold. Útil para separar erro de decisão de falta de candidato, mas não estima end-to-end. Arquivo `<dataset>/oracle/summary.json` traz a matriz same/different/unknown e custos.

### Monitorar, retomar, comparar

```bash
python report.py --out runs/musique_reference_qwen14b
watch -n 15 'python report.py --out runs/musique_reference_qwen14b'
cat runs/musique_reference_qwen14b/comparison.txt
cat runs/musique_reference_qwen14b/challenge/oracle/summary.json
cat runs/musique_reference_qwen14b/musique/oracle/summary.json
```

Para retomar, interrompa com Ctrl+C, então repita o mesmo comando com o mesmo out. SQLite WAL armazena chamadas exatas, JSONL grava episódios completos e a ordem é validada. A configuração impede misturar dados, código e modelo distintos. O cache é compartilhado entre braços; custos lógicos de cada método e custos físicos de cache misses são separados. As chamadas de probe inicial e eventuais retries de transporte não entram no total de episódios. O arquivo comparison.txt é atualizado quando um dataset termina; report.py lê progresso ao vivo. Somente braços completos são pontuados. O relatório inclui P/R/F1 de identidade dos casos controlados, resolução pronominal, cobertura de âncoras, ponte e cadeia conectadas (proxy de recall), disponibilidade do candidato entre âncoras, acesso soft de um único salto, fan-out lexical, ruído, uso de LLM e tokens. Bootstrap pareado por questão para diferença de conectividade média por questão (não a média ponderada por arestas); não se faz inferência sobre precisão de identidade usando apenas pontes de benchmark.

Depois de identificar configurações promissoras, a próxima campanha deve congelar ORBIT e comparar recuperação e QA com a mesma memória, RAG Dense e IRCoT Dense; isso deliberadamente não faz parte desta campanha de ingestão.

## Segunda etapa: QA sobre todos os exemplos

A campanha independente de memória × recuperação está implementada em `qa/`.
Consulte [QA_FULL.md](QA_FULL.md) para expandir a ingestão ao corpus completo,
cruzar as memórias selecionadas com ORBIT Original, b0, τ Lexical, τ Vector,
Meet, PlanOnly e PlanReader, e avaliar todos os exemplos exportados dos dois
benchmarks com RAG Dense e IRCoT Dense. Os scripts do piloto permanecem intactos.
