'''

Visibilidade real sobre transições (qual nó executou e por qual aresta saiu) e rotas (qual condição decidiu o próximo destino), o StateGraph explícito é a abordagem ideal: você define cada nó, escreve uma função de roteamento pura e visível, e registra os eventos de execução.

Arquitetura do StateGraph explícito com roteamento visível

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 230" width="100%" role="img" aria-label="Fluxo de StateGraph explícito com roteamento condicional para ferramentas ou encerramento">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="currentColor" />
    </marker>
  </defs>

  
  <rect x="20" y="85" width="90" height="44" rx="8" fill="currentColor" fill-opacity="0.08" stroke="currentColor" stroke-width="1.5" />
  <text x="65" y="112" text-anchor="middle" font-size="13" fill="currentColor">START</text>

  
  <rect x="165" y="75" width="170" height="64" rx="8" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="1.8" />
  <text x="250" y="102" text-anchor="middle" font-size="13" font-weight="bold" fill="currentColor">agent (LLM)</text>
  <text x="250" y="122" text-anchor="middle" font-size="12" fill="currentColor">bind_tools([send_email])</text>

  
  <rect x="395" y="75" width="160" height="64" rx="8" fill="currentColor" fill-opacity="0.08" stroke="currentColor" stroke-width="1.5" stroke-dasharray="5 3" />
  <text x="475" y="102" text-anchor="middle" font-size="13" font-weight="bold" fill="currentColor">route_after_agent()</text>
  <text x="475" y="122" text-anchor="middle" font-size="12" fill="currentColor">tem tool_calls?</text>

  
  <rect x="395" y="168" width="160" height="46" rx="8" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="1.5" />
  <text x="475" y="196" text-anchor="middle" font-size="13" fill="currentColor">tools (ToolNode)</text>

  
  <rect x="625" y="85" width="110" height="44" rx="8" fill="currentColor" fill-opacity="0.08" stroke="currentColor" stroke-width="1.5" />
  <text x="680" y="112" text-anchor="middle" font-size="13" fill="currentColor">END</text>

  
  <line x1="110" y1="107" x2="163" y2="107" stroke="currentColor" stroke-width="1.5" fill="none" marker-end="url(#arrow)" />
  <line x1="335" y1="107" x2="393" y2="107" stroke="currentColor" stroke-width="1.5" fill="none" marker-end="url(#arrow)" />

  
  <line x1="475" y1="139" x2="475" y2="166" stroke="currentColor" stroke-width="1.5" fill="none" marker-end="url(#arrow)" />
  <text x="525" y="157" text-anchor="middle" font-size="12" fill="currentColor">sim -&gt; "tools"</text>

  
  <path d="M 395 191 L 250 191 L 250 141" stroke="currentColor" stroke-width="1.5" fill="none" marker-end="url(#arrow)" />
  <text x="320" y="183" text-anchor="middle" font-size="12" fill="currentColor">retorna ToolMessage</text>

  
  <line x1="555" y1="107" x2="623" y2="107" stroke="currentColor" stroke-width="1.5" fill="none" marker-end="url(#arrow)" />
  <text x="590" y="98" text-anchor="middle" font-size="12" fill="currentColor">não -&gt; END</text>
</svg>

Quatro formas práticas de dar visibilidade

1. Rastro no estado (last_route / visited_nodes):
    Além de messages, você pode incluir campos de telemetria no AgentState (com operator.add para histórico de transições) e atualizar cada nó/roteador com a decisão tomada.

2. Função de roteamento explícita com add_conditional_edges:
    Em vez de deixar a decisão escondida dentro de um helper interno, route_after_agent(state) inspeciona last_message.tool_calls, registra a rota escolhida e retorna "tools" ou "end".

3. Execução com .stream(..., stream_mode="updates"):
    Em vez de usar apenas .invoke(...) (que retorna só o estado final), stream(stream_mode="updates") emite um dicionário {nome_do_no: delta_de_estado} a cada passo concluído — mostrando a ordem exata das transições.

4. Inspeção pós-execução com graph.get_state(config):
    Com SqliteSaver, você pode consultar state.next (qual será o próximo nó, se houver) e state.values (o snapshot atual do estado).

Trade-offs do StateGraph explícito
Vantagem: você enxerga cada salto, valida entradas/saídas entre nós, aplica regras de negócio antes ou depois de ToolNode (como Human-in-the-Loop ou guardrails) e mantém route_trace auditável no estado.
Custo: mais linhas de código e responsabilidade de manter o ciclo (tools -> agent) e as condições bem testadas, em troca de não depender de comportamentos implícitos de abstrações de alto nível.

uv add langchain-core langchain-ollama langgraph langgraph-checkpoint-sqlite

uv run python agente_stategraph_visivel.py
'''

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    # Registra cada transição/rota tomada para depuração e auditoria
    route_trace: Annotated[list[str], operator.add]


@tool
def send_email(email_address: str, email_content: str) -> str:
    """Sends an email to a specified recipient with the given content.

    Args:
        email_address: The recipient's email address.
        email_content: The body of the email message to be sent.
    """
    return f"Email queued for {email_address}."


tools = [send_email]
llm = ChatOllama(model="gemma4:e4b", temperature=0).bind_tools(tools)
tool_node = ToolNode(tools)

SYSTEM_PROMPT = SystemMessage(
    content="You are my AI assistant with access to tools. Use tools only when needed."
)


def agent_node(state: AgentState) -> dict:
    # Garante a instrução do sistema no início sem duplicar no histórico persistido
    messages_to_send = [SYSTEM_PROMPT] + state["messages"]
    response = llm.invoke(messages_to_send)
    return {
        "messages": [response],
        "route_trace": ["node:agent"],
    }


def route_after_agent(state: AgentState) -> Literal["tools", "end"]:
    last_message = state["messages"][-1]
    has_tool_calls = isinstance(last_message, AIMessage) and bool(last_message.tool_calls)

    if has_tool_calls:
        tool_names = [tc["name"] for tc in last_message.tool_calls]
        print(f"  [ROTA] agent -> tools ({', '.join(tool_names)})")
        return "tools"

    print("  [ROTA] agent -> END (resposta direta)")
    return "end"


def traced_tool_node(state: AgentState) -> dict:
    result = tool_node.invoke(state)
    return {
        "messages": result["messages"],
        "route_trace": ["node:tools -> node:agent"],
    }


builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", traced_tool_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges(
    "agent",
    route_after_agent,
    {
        "tools": "tools",
        "end": END,
    },
)
builder.add_edge("tools", "agent")

config = {"configurable": {"thread_id": "email-explicit-1"}}

with SqliteSaver.from_conn_string(":memory:") as memory:
    graph = builder.compile(checkpointer=memory)

    inputs = {
        "messages": [HumanMessage(content="Send an email to test@example.com saying Hello")],
        "route_trace": ["START -> node:agent"],
    }

    print("=== Transições em tempo real (stream_mode='updates') ===")
    for step_update in graph.stream(inputs, config=config, stream_mode="updates"):
        for node_name, delta in step_update.items():
            print(f"  [TRANSIÇÃO] Nó concluído: '{node_name}' | trace={delta.get('route_trace', [])}")

    snapshot = graph.get_state(config)
    print("\n=== Estado final inspecionado ===")
    print("Próximos nós (next):", snapshot.next)
    print("Histórico de rotas:", snapshot.values.get("route_trace"))
    print("Última mensagem:", snapshot.values["messages"][-1].content)
