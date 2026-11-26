'''
Exemplo de exclusão seletiva de mensagens de ferramenta do estado do agente.
Agente com ToolMessage e limpeza com RemoveMessage
O objetivo é manter o histórico de mensagens do agente limpo, removendo mensagens de ferramenta após o agente ter formulado a resposta final, mas mantendo o histórico de mensagens do usuário e do agente.
Cuidado com a ordem no ciclo ReAct:
Se você remover ToolMessage antes de o modelo processar o resultado da ferramenta e gerar a resposta final, o agente perde a resposta da tool no meio do raciocínio. O momento ideal para limpar payloads pesados de ToolMessage é após o agente concluir a resposta daquele turno (ou em um nó de limpeza dedicado).

Trade-offs do RemoveMessage
Vantagem: limpa payloads grandes ou temporários (logs brutos, JSONs extensos de API, resultados intermediários) diretamente do estado persistido no checkpointer, mantendo a memória enxuta.
Cuidado: ao remover ToolMessage, você apaga o registro bruto daquela chamada de ferramenta do histórico da thread — se precisar auditar exatamente o que a ferramenta devolveu depois, salve um resumo estruturado em outro campo do estado antes de remover ou mantenha logs fora do estado do grafo.

uv add langchain-core langchain-ollama langgraph
uv run python exclusao_seletiva.py
'''

from typing import Annotated, TypedDict

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


class CleanAgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


@tool
def fetch_server_logs(service_name: str) -> str:
    """Busca logs brutos de um serviço para diagnóstico.

    Args:
        service_name: Nome do serviço (ex.: 'auth-api', 'worker-fila').
    """
    # Simula um retorno verboso que não precisa ficar poluindo o histórico longo
    return (
        f"[RAW LOGS {service_name}] 2026-11-26 00:10:01 INFO healthcheck ok | "
        f"00:10:05 WARN retry backoff=200ms on {service_name} | "
        f"00:10:09 INFO recovered connection pool (active=4, idle=12)"
    )


tools = [fetch_server_logs]
llm = ChatOllama(model="gemma4:e4b", temperature=0).bind_tools(tools)
tool_node = ToolNode(tools)

SYSTEM_PROMPT = SystemMessage(
    content=(
        "Você é um engenheiro de suporte em português. "
        "Use `fetch_server_logs` quando o usuário pedir diagnóstico de logs e entregue um resumo objetivo."
    )
)


def agent_node(state: CleanAgentState) -> dict:
    response = llm.invoke([SYSTEM_PROMPT] + state["messages"])
    return {"messages": [response]}


def should_use_tools(state: CleanAgentState) -> str:
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "cleanup"


def clean_tool_messages(state: CleanAgentState) -> dict:
    # Remove mensagens de ferramenta após o agente já ter formulado a resposta
    to_remove = [
        RemoveMessage(id=msg.id)
        for msg in state["messages"]
        if msg.id and (isinstance(msg, ToolMessage) or getattr(msg, "type", None) == "tool")
    ]
    if to_remove:
        print(f"  [CLEANUP] Removendo {len(to_remove)} ToolMessage(s) do estado.")
    return {"messages": to_remove}


checkpointer = InMemorySaver()

builder = StateGraph(CleanAgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)
builder.add_node("cleanup", clean_tool_messages)

builder.add_edge(START, "agent")
builder.add_conditional_edges(
    "agent",
    should_use_tools,
    {
        "tools": "tools",
        "cleanup": "cleanup",
    },
)
# Após executar a tool, volta para o agent gerar a resposta final usando o output da tool
builder.add_edge("tools", "agent")
builder.add_edge("cleanup", END)

graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "cleanup-demo-01"}}

result = graph.invoke(
    {"messages": [HumanMessage(content="Verifica os logs do serviço auth-api e resume o status.")]},
    config=config,
)

print("\nResposta final:", result["messages"][-1].content)
print("Tipos de mensagens restantes no estado:", [type(m).__name__ for m in result["messages"]])
