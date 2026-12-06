<!--en:8fb4d2dc-->
# Ferramentas para Aprendizado Profundo

<!--en:8b1ec08f-->
Um notebook que roda em um laptop pode falhar assim que o modelo, o lote ou o
contexto cresce. A próxima decisão não é comprar automaticamente o acelerador
com a maior taxa de processamento anunciada. Primeiro determine se a carga de trabalho
cabe na memória, se o gargalo está no cálculo ou na movimentação de dados, e quanto
custará um experimento completo. O treinamento e o serviço de inferência impõem então restrições
diferentes: o treinamento distribuído incorre em custos de comunicação entre aceleradores, ao passo que
o serviço precisa cumprir metas de latência e vazão enquanto mantém em memória o estado
persistente do modelo e do cache.

<!--en:4bf478ec-->
Esta parte desenvolve essas decisões desde um único notebook até um sistema implantado em produção.
Use a tabela a seguir para encontrar a seção relevante para o seu problema.

<!--en:4b99a004-->
| Tarefa | Seção | Pergunta principal |

<!--en:73f42508-->
| Executar e inspecionar o livro localmente | :numref:`sec_interactive_development` | Como organizar código, estado e saídas para iteração reprodutível? |

<!--en:2303e278-->
| Começar sem instalação local | :numref:`sec_hosted_notebooks` | Qual ambiente hospedado oferece o framework e o acelerador necessários? |

<!--en:2f8f4438-->
| Alugar computação | :numref:`sec_cloud_instances` | Qual é o custo total por execução concluída, incluindo configuração e transferência de dados? |

<!--en:39e3be02-->
| Escolher hardware | :numref:`sec_hardware_buyers` | A carga cabe na memória, e o limite será computação, largura de banda de memória ou interconexão? |

<!--en:0f6cb96f-->
| Encontrar modelos, conjuntos de dados e evidências | :numref:`sec_software_ecosystem` | Qual modelo publicado, implementação ou benchmark pode ser reproduzido com confiança? |

<!--en:25872e60-->
| Escalar o treinamento | :numref:`sec_training_systems` | Como particionar parâmetros, ativações, dados e comunicação? |

<!--en:3b9484b4-->
| Servir um modelo | :numref:`sec_model_serving` | Como formação de lotes, latência, vazão e memória de cache interagem? |

<!--en:68228702-->
| Contribuir para o livro | :numref:`sec_developers_guide` | Como as alterações são testadas e mantidas consistentes nos quatro frameworks? |

<!--en:c6cbd04f-->
| Consultar utilitários do livro | :numref:`sec_utils` e :numref:`sec_d2l` | Onde uma classe ou função está definida e documentada? |

<!--en:d3bb345c-->
Leitores construindo um sistema completo podem percorrer a tabela de cima para baixo. Leitores com
uma dúvida operacional específica podem consultar diretamente a seção
correspondente. Nomes de hardware, preços, interfaces de nuvem e versões de bibliotecas mudam
rapidamente; por isso, as seções indicadas datam esses fatos e priorizam medições que
permanecem úteis quando os produtos mudam. As páginas de utilitários e da API `d2l` são
referências de consulta, e não parte da sequência didática.
