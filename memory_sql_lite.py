'''
usar sqlite para salvar o estado do agente, para que ele possa lembrar de conversas anteriores.
- O SqliteSaver é uma ferramenta que permite salvar o estado do agente em um banco de dados SQLite, permitindo que o agente persista os dados de conversa
- A persistência é útil para agentes que precisam lembrar de informações entre sessões, como histórico de conversas, preferências do usuário ou qualquer outro dado relevante de contexto.
- Guardando e atualizando o 'State' 

API recomendada atualmente (LangChain 1.x / LangGraph 1.x)
Projeto novo, usar a API atual, porque o create_react_agent foi deprecated e substituído pelo create_agent do LangChain. 
Ele continua utilizando LangGraph internamente.
'''
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

'''
Ao definir o “State” para sistemas agenticos mais complicados e robustos, é uma boa ideia usar funções redutoras ou simplesmente “reducers”. 
“reducers” são anotações de dados que garantem que, cada vez que um nó retorna uma mensagem, ela é anexada à lista existente no estado, em vez de sobrescrever o valor anterior. 
Isso permite que o nosso estado crie o contexto.
'''
# State with reducer function
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages] #código junta a função redutora add com o estado, garantindo que todas as mensagens sejam guardadas.


llm = ChatOllama(model="gemma4:e4b")


def chat_node(state: State) -> dict:
    reply = llm.invoke(state["messages"])
    return {"messages": [reply]}


builder = StateGraph(State)
builder.add_node("chat", chat_node)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)

config = {"configurable": {"thread_id": "sessao-01"}}

with SqliteSaver.from_conn_string("checkpoints.sqlite") as memory:
    graph = builder.compile(checkpointer=memory)

    r1 = graph.invoke({"messages": [HumanMessage(content="Oi, meu nome é Marcelo.")]}, config=config)
    print("Turno 1:", r1["messages"][-1].content)

    # Em outra chamada (ou após reiniciar o script), ele lembra pelo mesmo thread_id
    r2 = graph.invoke({"messages": [HumanMessage(content="Qual é o meu nome?")]}, config=config)
    print("Turno 2:", r2["messages"][-1].content)
