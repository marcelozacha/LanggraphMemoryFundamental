'''
Agente com memória de estado, usando checkpointer para persistência entre turnos.
- O checkpointer InMemorySaver é apenas para estudo; em produção, você pode usar arquivos persistentes ou banco de dados, como InMemorySaver -> FileSaver ou RedisSaver.
- limitar a memória de curto prazo (trim_messages) para não estourar a janela de contexto.
    Dentro do nó do assistente, trim_messages seleciona apenas as mensagens mais recentes que cabem em um limite (por contagem de mensagens ou contagem de tokens via token_counter), 
    preservando SystemMessage se houver (include_system=True).
    O trim_messages atua sobre o recorte enviado ao llm.invoke(...), não apaga o histórico salvo no checkpointer a menos que você altere o estado explicitamente.

Trade-offs ao limitar memória com trim_messages
Cortar mensagens antigas (strategy="last"): 
    reduz latência e evita estourar o contexto, mas o modelo esquece fatos antigos que ficaram fora da janela (como você vai observar se o código 7741 sair do recorte após vários turnos).
Resumo incremental (summarization): 
    mais trabalhoso (exige uma chamada extra para resumir trechos antigos), porém preserva informações importantes de início de conversa por mais tempo.
Usar token_counter=len vs. contagem real de tokens: 
    contar mensagens é ótimo para testes rápidos e determinísticos, mas mensagens longas podem ocupar muitos tokens mesmo em poucas unidades; para limites rígidos de contexto, vale calibrar com contagem de tokens real.

    uv add langchain-core langchain-ollama langgraph
    uv run python memoria_curto_prazo_avancada.py
'''

from typing import Annotated, TypedDict

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    trim_messages,
)
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


llm = ChatOllama(model="gemma4:e4b", temperature=0)

SYSTEM_MSG = SystemMessage(
    content="Você é um assistente técnico direto e objetivo. Responda em português."
)

# Mantém apenas as últimas mensagens dentro do limite definido.
# Como modelos locais nem sempre têm tokenizer exato integrado no client,
# usar len (quantidade de mensagens) é simples e previsível para estudos;
# em produção, você pode passar um token_counter customizado ou de tokenizer.
trimmer = trim_messages(
    max_tokens=6,  # aqui funciona como máximo de mensagens quando token_counter=len
    strategy="last",
    token_counter=len,
    include_system=True,
    allow_partial=False,
    start_on="human",
)


def assistant_node(state: ChatState) -> dict:
    # Monta a lista com system prompt e aplica o corte antes de chamar o LLM
    candidate_messages = [SYSTEM_MSG] + state["messages"]
    trimmed_messages = trimmer.invoke(candidate_messages)

    print(
        f"  [MEMÓRIA] Estado total: {len(state['messages'])} msgs | "
        f"Enviadas ao LLM após trim: {len(trimmed_messages)} msgs"
    )

    reply = llm.invoke(trimmed_messages)
    return {"messages": [reply]}


checkpointer = InMemorySaver()

builder = StateGraph(ChatState)
builder.add_node("assistant", assistant_node)
builder.add_edge(START, "assistant")
builder.add_edge("assistant", END)

graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "session_42"}}

# Simulando vários turnos na mesma sessão
turns = [
    "Oi, estou fazendo revisão de LangGraph e anotei o código 7741.",
    "Lembrete: o deploy do serviço de fila fica para sexta às 10h.",
    "Qual é o código que eu anotei no primeiro turno?",
    "E quando ficou o deploy do serviço de fila?",
]

for idx, text in enumerate(turns, start=1):
    print(f"\n--- Turno {idx} ---")
    result = graph.invoke(
        {"messages": [HumanMessage(content=text)]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")

# 1. Inspecionando o snapshot atual do estado salvo no checkpointer
current_state = graph.get_state(config)
print("\n=== Inspeção com get_state() ===")
print("Total de mensagens persistidas na thread:", len(current_state.values["messages"]))
print("Próximos nós pendentes (next):", current_state.next)

for i, msg in enumerate(current_state.values["messages"], start=1):
    preview = str(msg.content).replace("\n", " ")[:90]
    print(f"  [{i}] ({msg.type}): {preview}")

# 2. Inspecionando o histórico de checkpoints (super-steps) da thread
print("\n=== Histórico de checkpoints com get_state_history() ===")
history = list(graph.get_state_history(config))
print("Quantidade de checkpoints registrados:", len(history))
for snap in history[:4]:
    step = snap.metadata.get("step")
    msg_count = len(snap.values.get("messages", []))
    print(f"  step={step} | next={snap.next} | msgs_no_estado={msg_count}")
