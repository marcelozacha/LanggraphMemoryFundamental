from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()

# 1. Instanciamos o LLM fora do TypedDict de estado
llm = ChatOllama(model="gemma4:e4b")


# 2. O estado guarda apenas dados; add_messages acumula o histórico automaticamente
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# 3. O nó recebe o estado, invoca o modelo e retorna a nova mensagem para ser anexada
def process(state: AgentState) -> dict:
    response = llm.invoke(state["messages"])
    ai_message = AIMessage(content=response.content)
    print(f"\nAI: {response.content} \n\n")
    return {"messages": [ai_message]}


# 4. Construção e compilação do grafo sequencial
graph = StateGraph(AgentState)
graph.add_node("process_node", process)
graph.add_edge(START, "process_node")
graph.add_edge("process_node", END)
agent = graph.compile()


# 5. Loop acumulando o histórico da conversa a cada turno
conversation_history: list[BaseMessage] = []

user_input = input("Enter: ").strip()
while user_input.lower() != "exit":
    if user_input:
        conversation_history.append(HumanMessage(content=user_input))
        result = agent.invoke({"messages": conversation_history})
        # Atualiza o histórico local com todas as mensagens (incluindo a resposta da AI)
        conversation_history = result["messages"]
    user_input = input("Enter: ").strip()
