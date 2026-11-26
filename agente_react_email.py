'''
Agentes React são comuns em aplicações de IA, onde o agente pode reagir a entradas do usuário e executar ações específicas.
Agente React Email Exemplo simples com LangChain, Ollama e SqliteSaver.
- o langgraph tem suporte para agentes React, que podem reagir a entradas do usuário e executar ações específicas.
- Este exemplo demonstra como criar um agente React simples que pode enviar e-mails usando LangChain, Ollama e SqliteSaver. 
- O agente é capaz de processar mensagens do usuário, invocar ferramentas para enviar e-mails e manter o histórico da conversa em um banco de dados SQLite.
- Salva em memória para fins de demonstração, mas você pode alterar para um arquivo SQLite persistente se desejar.
- A tool poderia ser utilizada para enviar e-mails reais, mas aqui apenas simula o envio de e-mails para fins de demonstração.
- a tool poderia ser:
        from langchain_google_community import GmailToolkit 
        mas aqui apenas simula o envio de e-mails para fins de demonstração.
'''

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver


@tool  # <-- é isso que torna a função uma ferramenta que o agente pode usar e observe o docstring explicativo, ele é importante para o agente é o que diz o que a ferramenta faz (contexto)
def send_email(email_address: str, email_content: str) -> str:
    """Sends an email to a specified recipient with the given content.

    Args:
        email_address: The recipient's email address.
        email_content: The body of the email message to be sent.
    Returns:
        str: A confirmation message indicating the email has been queued.
    Example:
        >>> send_email('john.doe@example.com', 'Hello John, just checking in!')
        'Email queued for john.doe@example.com.'
    """
    return f"Email queued for {email_address}."


tools = [send_email]
llm = ChatOllama(model="gemma4:e4b", temperature=0)

with SqliteSaver.from_conn_string(":memory:") as memory:
    agent = create_agent(
        model=llm,
        tools=tools,
        checkpointer=memory,
        system_prompt=(
            "You are my AI assistant that has access to certain tools. "
            "Use the tools to help me with my tasks."
        ),
    )

    config = {"configurable": {"thread_id": "email-agent-1"}}
    result = agent.invoke(
        {"messages": [HumanMessage(content="Send an email to test@example.com saying Hello")]},
        config=config,
    )
    print(result["messages"][-1].content)
