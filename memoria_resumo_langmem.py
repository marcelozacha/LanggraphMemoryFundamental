'''
Resumo de Mensagens para Agentes LangGraph

Quando o histórico ultrapassa max_tokens_before_summary, ele gera um resumo compacto (max_summary_tokens) e mantém as mensagens recentes dentro do orçamento total (max_tokens), preservando o contexto relevante sem estourar a janela.

O SummarizationNode costuma ler mensagens do estado (ex.: messages ou context["messages"]) e escrever o resumo/mensagens condensadas em campos como context (ou llm_input_messages / running_summary, conforme a configuração). Usar um AgentState com messages e context: dict[str, Any] evita conflitos com o histórico completo salvo no checkpointer.
Ordem no fluxo:
Uma arquitetura comum é: START -> summarize -> agent -> (tools -> summarize -> agent ou END). Assim, antes de chamar o agent, o histórico já passou pela condensação quando o limite de tokens é atingido.
Você pode usar um modelo leve ou o mesmo ChatOllama(model="gemma4:e4b", temperature=0) para gerar o resumo de forma local e determinística.


Resumo (SummarizationNode): 
    preserva fatos e decisões antigas em forma condensada, mas adiciona latência e chamadas extras ao LLM quando max_tokens_before_summary é ultrapassado — e o resumo em si pode perder algum detalhe específico se for comprimido demais.
Corte (trim_messages): 
    não faz chamada extra ao modelo e é previsível/rápido, mas descarta mensagens antigas de vez, podendo esquecer informações ditas no início de uma conversa longa.

uv add langmem langchain-core langchain-ollama langgraph langmem
uv run python memoria_resumo_langmem.py
'''
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langmem.short_term import SummarizationNode


class SummaryAgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    context: dict[str, Any] # O campo context é usado para armazenar o resumo condensado das mensagens, permitindo que o agente acesse informações relevantes sem precisar carregar todo o histórico de mensagens.


summary_llm = ChatOllama(model="gemma4:e4b", temperature=0) # poderia ser qualquer outro modelo local leve, mas usamos o mesmo do agente para consistência
chat_llm = ChatOllama(model="gemma4:e4b", temperature=0) # o modelo principal do agente, que responde às mensagens do usuário com base no contexto resumido e nas mensagens recentes

summarization_node = SummarizationNode(
    model=summary_llm,
    max_tokens=1200,                # orçamento total da janela condensada
    max_tokens_before_summary=500,  # gatilho para iniciar o resumo
    max_summary_tokens=300,         # folga maior para o resumo caber sem estourar
    token_counter=count_tokens_approximately,
    input_messages_key="messages",
    output_messages_key="context",
)

def summarize_step(state: SummaryAgentState) -> dict:
    # Garante que context seja sempre um dict antes de invocar o SummarizationNode
    safe_state: dict[str, Any] = dict(state)
    current_ctx = safe_state.get("context")
    if not isinstance(current_ctx, dict):
        safe_state["context"] = {}

    result = summarization_node.invoke(safe_state)

    # Normaliza o retorno para manter context como dict
    if isinstance(result, dict):
        ctx_out = result.get("context", {})
        if isinstance(ctx_out, list):
            return {"context": {"messages": ctx_out}}
        return result

    if isinstance(result, list):
        return {"context": {"messages": result}}

    return {"context": {}}


SYSTEM_PROMPT = SystemMessage(
    content=(
        "Você é um assistente técnico objetivo em português. "
        "Use o resumo de contexto e as mensagens recentes para responder com precisão."
    )
)


def assistant_node(state: SummaryAgentState) -> dict:
    ctx = state.get("context")
    if isinstance(ctx, dict):
        condensed_messages = ctx.get("messages") or state["messages"]
    elif isinstance(ctx, list):
        condensed_messages = ctx
    else:
        condensed_messages = state["messages"]

    response = chat_llm.invoke([SYSTEM_PROMPT] + condensed_messages)
    return {"messages": [response]}


checkpointer = InMemorySaver()

builder = StateGraph(SummaryAgentState)
builder.add_node("summarize", summarize_step)
builder.add_node("agent", assistant_node)

builder.add_edge(START, "summarize")
builder.add_edge("summarize", "agent")
builder.add_edge("agent", END)

graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "resumo-sessao-01"}}

turns = [
    "Estou revisando LangGraph e anotando decisões de arquitetura: o banco de checkpoints inicial será SQLite.",
    "Definimos também que o agente vai rodar localmente com Ollama usando o modelo gemma4:e4b.",
    "Outro ponto importante: vamos separar memória de curto prazo por thread_id e memória de longo prazo por user_id.",
    "Com base no que conversamos, qual banco escolhemos para checkpoints e qual modelo local estamos usando?",
]

for idx, text in enumerate(turns, start=1):
    print(f"\n--- Turno {idx} ---")
    result = graph.invoke(
        {"messages": [HumanMessage(content=text)]},
        config=config,
    )
    ctx = result.get("context")
    ctx_msgs = ctx.get("messages", []) if isinstance(ctx, dict) else (ctx or [])
    print(f"Mensagens no estado completo: {len(result['messages'])} | No context resumido: {len(ctx_msgs)}")
    print(f"AI: {result['messages'][-1].content}")
