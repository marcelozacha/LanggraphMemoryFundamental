# Gerenciamento de memória no LangGraph

Componente importante de todo agente: a memória. 
Porque ela dá o contexto necessário pra um agente ser mais robusto e confiável. 

Existem diferentes maneiras de gerenciar a memória nos nossos agentes.

#Armazenamento externo de pontos de verificação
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
