'''
A memória de longo prazo 
fica guardada mesmo depois de várias sessões e é perfeita pra lembrar coisas como nomes, objetivos ou configurações - coisas importantes que a gente precisa lembrar em várias sessões.
A nossa conversa pode ficar grande, precisamos de uma maneira de limitar o histórico das nossas mensagens. É aí que entra o corte.
removendo tokens do início do histórico de mensagens (por causa da linha: strategy="first") para que, depois de cortar, fiquemos com no máximo 150 tokens.

strategy="first" mantém as primeiras mensagens e descarta as mais recentes.


Trade-offs importantes nessa arquitetura
InMemoryStore vs. banco persistente: 
    InMemoryStore é excelente para testes locais e revisão de conceitos, mas perde as memórias ao encerrar o processo Python. Em aplicações reais, troca-se por um store persistente compatível ou extração estruturada antes de gravar (para evitar salvar ruído ou duplicatas).
count_tokens_approximately + trim_messages: 
    é rápido e não exige carregar tokenizer externo, porém é uma estimativa; se o modelo local tiver janela apertada ou respostas longas, vale testar o limite real de max_tokens e inspecionar quantas mensagens sobraram após o corte.
Decisão do modelo vs. salvamento automático: 
    deixar o ReAct decidir via tool (save_user_memory) é flexível, mas modelos menores às vezes esquecem de chamar a tool; em fluxos críticos, você pode gravar ou validar fatos essenciais diretamente em um nó explícito do grafo.

Como o ReAct usa a memória de longo prazo:
Podemos expor ferramentas (save_user_memory e recall_user_memories) para o agente ReAct salvar e buscar nomes e objetivos no store quando fizer sentido, ou ler/gravar via config (user_id).

Agente ReAct com trim_messages + InMemoryStore
uv add langchain-core langchain-ollama langgraph
uv run python react_curto_longo_prazo.py
'''
import uuid
from contextvars import ContextVar
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore


class ReActState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


short_term_memory = InMemorySaver()
long_term_store = InMemoryStore()

# ContextVar simples para identificar o usuário ativo sem poluir o schema da tool
_current_user_id: ContextVar[str] = ContextVar("current_user_id", default="default_user")


def _get_user_namespace(user_id: str | None = None) -> tuple[str, ...]:
    uid = user_id or _current_user_id.get()
    return ("users", uid, "memories")


@tool
def save_user_memory(category: str, content: str) -> str:
    """Salva uma informação persistente do usuário na memória de longo prazo.

    Args:
        category: Categoria da memória, por exemplo 'nome' ou 'objetivo'.
        content: Fato a ser lembrado entre sessões (ex.: 'Nome: Lucas', 'Objetivo: dominar LangGraph').
    """
    namespace = _get_user_namespace()
    memory_id = f"{category}_{uuid.uuid4().hex[:8]}"
    long_term_store.put(namespace, memory_id, {"category": category, "content": content})
    return f"Memória salva [{category}]: {content}"


@tool
def recall_user_memories(query: str) -> str:
    """Busca informações salvas na memória de longo prazo do usuário (como nome e objetivos).

    Args:
        query: Palavra-chave ou tema para buscar (ex.: 'nome', 'objetivos').
    """
    namespace = _get_user_namespace()
    items = long_term_store.search(namespace, query=query, limit=10)
    if not items:
        return "Nenhuma memória encontrada para esse usuário."

    linhas = [
        f"- [{item.value.get('category', 'geral')}] {item.value.get('content', '')}"
        for item in items
    ]
    return "Memórias encontradas:\n" + "\n".join(linhas)


tools = [save_user_memory, recall_user_memories]
llm = ChatOllama(model="gemma4:e4b", temperature=0).bind_tools(tools)
tool_node = ToolNode(tools)


def react_agent_node(state: ReActState) -> dict:
    namespace = _get_user_namespace()
    existing_memories = long_term_store.search(namespace, limit=10)
    memory_summary = (
        "\n".join(
            f"- ({m.value.get('category')}) {m.value.get('content')}" for m in existing_memories
        )
        if existing_memories
        else "Nenhuma registrada ainda."
    )

    system_msg = SystemMessage(
        content=(
            "Você é um assistente ReAct em português. "
            "Use `save_user_memory` quando o usuário informar seu nome ou objetivos importantes. "
            "Use `recall_user_memories` quando precisar lembrar nome, objetivos ou preferências.\n\n"
            f"Memórias conhecidas do usuário:\n{memory_summary}"
        )
    )

    trimmed_history = trim_messages(
        messages=state["messages"],
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=300,
        include_system=False,
        allow_partial=False,
        start_on="human",
    )

    response = llm.invoke([system_msg] + trimmed_history)
    return {"messages": [response]}


def should_continue(state: ReActState) -> str:
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return END


builder = StateGraph(ReActState)
builder.add_node("agent", react_agent_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")

agent = builder.compile(checkpointer=short_term_memory, store=long_term_store)


def invoke_for_user(user_id: str, thread_id: str, user_text: str) -> str:
    token = _current_user_id.set(user_id)
    try:
        config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
        result = agent.invoke(
            {"messages": [HumanMessage(content=user_text)]},
            config=config,
        )
        return result["messages"][-1].content
    finally:
        _current_user_id.reset(token)


# --- Sessão 1 (thread-1): informa nome e objetivo ---
out_1 = invoke_for_user(
    user_id="aluno_01",
    thread_id="thread-1",
    user_text="Oi! Meu nome é Lucas e meu objetivo é dominar LangGraph e agentes até o fim do mês.",
)
print("Sessão 1:", out_1)

# --- Sessão 2 (thread-2): nova thread, mesmo user_id ---
out_2 = invoke_for_user(
    user_id="aluno_01",
    thread_id="thread-2",
    user_text="Qual é o meu nome e quais são os meus objetivos?",
)
print("Sessão 2:", out_2)
