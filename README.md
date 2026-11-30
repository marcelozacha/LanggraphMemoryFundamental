# Langgraph framework e memória

Framework de construção de agentes de IA, que fazem inferência e tomam decisões, utilizando arquitetura de grafos, permitindo modelar fluxo adiante, retroceder, decidir, ramificar e loops de raciocínio e reflexão.

É o modo estratégico com:
- Persistência e controle de estado: o agente tem memória lembrando o que aconteceu e pode tomar decisões melhores recuperando as informações passadas.
- Reflexão e tomada de decisão com uso de ferramentas e contexto.

Nós representam tarefas e arestas representam rotas entre tarefas. Os nós recebem um estado(informações) executa uma tarefa e retorna uma novo estado para ser utilizado por outros nós, os nós podem fazer tarefas diferentes como
chamar um API, chamar um LLM, consultar um Banco de dados, recuperar documentos por similaridade (RAG), processar documentos, tomar decisões baseadas em regras de negócios.

Arestas levam para alguma lugar, um próximo passo ou tarefa, podem ser uma condicional de decisão, então baseado numa tarefa pode seguir um ou outro caminho.

O que torna essas coisas diferentes de sistemas que não lembram é o uso de memória e conhecimento/ informação prévios para tomar decisões e executar fluxos, o agente aprende com suas próprias ações lembrando o que fizeram ou decidiram.
O langgraph permite ter vários tipos de estados como curto ou longo prazo

# Gerenciamento de memória no LangGraph

Componente importante de todo agente: a memória. 
Porque ela dá o contexto necessário pra um agente ser mais robusto e confiável. 

Existem diferentes maneiras de gerenciar a memória nos nossos agentes.

# Armazenamento externo de pontos de verificação

O state é o elemento mais importante no LangGraph e, claro, tem várias maneiras de guardar o estado fora da memória como arquivos por exemplo.
Alguns dos dispositivos de armazenamento externo mais populares são:
- SQLite
- PostgreSQL
- Amazon S3
- Armazenamento de blobs do Azure
- Google Cloud Storage
- Mem0



Temos aqui agente react e sequencial com tratamento de meória
- longo prazo
- curto prazo
- summarize de memória
- visibilidade de estapas
- exclusão seletiva
- memória com sqllite
