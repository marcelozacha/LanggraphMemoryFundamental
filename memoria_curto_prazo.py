'''
A memória de curto prazo permite que nossos agentes lembrem o histórico das mensagens durante uma sessão, o que é útil para conversas com várias respostas.
- O InMemorySaver é uma ferramenta que permite salvar o estado do agente em memória, permitindo que o agente persista os dados de conversa durante a execução do programa.
- thread_id é um identificador único para a sessão de conversa, permitindo que o agente lembre do histórico de mensagens durante a execução do programa.
- Quando usar: testes locais, protótipos, notebooks, scripts CLI rápidos ou instâncias únicas onde perder o histórico ao reiniciar o processo é aceitável.
- Os dados ficam apenas na RAM do processo atual ( se reiniciar, escalar para multiplas instancias/workers, perde)
Trade-offs:
- se quiser persistir o histórico entre reinicializações, use um checkpointer de memória de longo prazo como o RedisSaver ou o SQLiteSaver.
- Conversas muito longas em uma única thread_id aumentam o custo de tokens/contexto a cada chamada — nesses cenários, costuma-se combinar resumo (summarization), poda/janela de mensagens (trim_messages) ou um checkpointer persistente (SqliteSaver / Postgres).

uv add langchain-core langchain-ollama langgraph
uv run python memoria_curto_prazo.py
'''
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    # add_messages anexa novas mensagens ao histórico da thread em vez de sobrescrever
    messages: Annotated[list[AnyMessage], add_messages]


llm = ChatOllama(model="gemma4:e4b", temperature=0)


# O nó do grafo recebe o estado, invoca o modelo e retorna a nova mensagem para ser anexada ao histórico da thread
def assistant_node(state: ChatState) -> dict:
    reply = llm.invoke(state["messages"])
    return {"messages": [reply]}

# Configuração do checkpointer com memória de curto prazo
checkpointer = InMemorySaver() # guarda o histórico de cada thread_id (ex.: "session_42") em memória durante o ciclo de vida do processo Python.


# Construção do grafo de estado com memória de curto prazo
builder = StateGraph(ChatState)
builder.add_node("assistant", assistant_node)
builder.add_edge(START, "assistant")
builder.add_edge("assistant", END)

graph = builder.compile(checkpointer=checkpointer)

# Exemplo de uso do grafo com memória de curto prazo
config = {"configurable": {"thread_id": "session_42"}}

# Turno 1: envia a primeira mensagem na thread "session_42"
r1 = graph.invoke(
    {"messages": [HumanMessage(content="Oi, estou em Curitiba e quero anotar: reunião às 15h.")]},
    config=config,
)
print("Resposta 1:", r1["messages"][-1].content)

# Turno 2: mesma thread_id -> o checkpointer carrega o contexto anterior automaticamente
r2 = graph.invoke(
    {"messages": [HumanMessage(content="Que horas eu anotei para a reunião?")]},
    config=config,
)
print("Resposta 2:", r2["messages"][-1].content)

# Turno 3: outra thread_id -> conversa isolada (não compartilha a "session_42") outra sessão, sem histórico anterior
r3 = graph.invoke(
    {"messages": [HumanMessage(content="Que horas eu anotei para a reunião?")]},
    config={"configurable": {"thread_id": "session_99"}},
)
print("Resposta 3 (outra sessão):", r3["messages"][-1].content)
