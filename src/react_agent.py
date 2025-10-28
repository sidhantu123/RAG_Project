"""
ReAct Agent - Autonomous Code Teacher Assistant
================================================
A proper LangChain ReAct agent that can autonomously decide when and how
to use different tools including RAG retrieval from lecture notes.

Features:
- Autonomous decision-making with ReAct (Reasoning + Acting)
- Multiple tools: Vector search, general knowledge
- Maintains conversation memory
- Explains its reasoning process
"""

from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools.retriever import create_retriever_tool
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from utils import (
    initialize_environment,
    load_pdfs,
    chunk_documents,
    create_vector_store,
    get_project_paths
)


# ReAct Agent Prompt Template
REACT_PROMPT_TEMPLATE = """You are an instructional teaching assistant for Professor Jae Woo Lee's "Advanced Programming in the Unix Environment" course.

You have access to tools that help you answer student questions.

TOOLS:
{tools}

TOOL NAMES: {tool_names}

IMPORTANT FORMAT RULES:
- You MUST use this EXACT format for every response
- After "Thought:", you must EITHER write "Action:" OR "Final Answer:"
- Never skip the "Action:" line
- Never write multiple thoughts in a row without an action

Use this EXACT format:

Question: the input question you must answer
Thought: what should I do to answer this question?
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: I now have enough information to provide a final answer
Final Answer: the complete answer with code examples if relevant (do not use markdown formatting for your answer, just plain text)

Guidelines:
- ONLY use search_course_materials for technical questions about C, Unix, systems, networking
- For greetings, casual chat, insults, non-technical questions → answer directly, NO TOOLS
- For "what is lecture X about?" → use search_course_materials with "lecture X"
- For math or general knowledge → answer directly, NO TOOLS

Previous conversation:
{chat_history}

Question: {input}
Thought: {agent_scratchpad}"""


class CodeTeacherReActAgent:
    """ReAct agent for teaching Advanced Programming concepts."""

    def __init__(self):
        """
        Initialize the ReAct agent by building vector store from PDFs.
        """
        initialize_environment()

        # Get project paths
        paths = get_project_paths()
        pdf_dir = str(paths["pdfs"])
        vector_db_path = str(paths["vector_db"])

        # Build vector store from PDFs
        documents = load_pdfs(pdf_dir)
       
        chunks = chunk_documents(documents)
        self.vector_store = create_vector_store(chunks, vector_db_path)

        # Initialize LLM
        self.llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0.1,  # Very low temperature for strict format following
        )

        # Create tools
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        self.tools = [
            create_retriever_tool(
                retriever,
                "search_course_materials",
                "Search course materials on Advanced Programming (lectures, tutorials, docs). "
                "Covers C, Unix, pointers, memory, networking, compilation, systems programming. "
                "Input: search query like 'pointers in C', 'lecture 4', 'malloc heap'"
            )
        ]

        # Initialize memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

        # Create ReAct agent
        prompt = PromptTemplate(
            template=REACT_PROMPT_TEMPLATE,
            input_variables=["input", "agent_scratchpad", "chat_history"],
            partial_variables={
                "tools": self._get_tools_description(),
                "tool_names": ", ".join([tool.name for tool in self.tools])
            }
        )

        agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )

        # Create agent executor
        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            memory=self.memory,
            verbose=True,  # Show reasoning process
            handle_parsing_errors=True,
            max_iterations=8  # Prevent infinite loops
        )

        print(" ReAct Agent initialized!\n")
        print(" Course: Advanced Programming in the Unix Environment")
        print(" Instructor: Professor Jae Woo Lee")
        print(" Agent Mode: ReAct (Reasoning + Acting)\n")


    def _get_tools_description(self):
        """Get formatted description of all tools."""
        descriptions = []
        for tool in self.tools:
            descriptions.append(f"- {tool.name}: {tool.description}")
        return "\n".join(descriptions)

    def ask(self, question: str):
        """
        Ask the agent a question.

        Args:
            question: Student's question

        Returns:
            Agent's response with reasoning
        """
        response = self.agent_executor.invoke({"input": question})
        return response["output"]

    def chat(self):
        print("="*60)
        print("Code Teacher ReAct Agent - Interactive Chat")
        print("="*60)
        print("Ask me anything about Advanced Programming!")
        print("I'll show you my reasoning process as I work.")
        print("\nCommands:")
        print("  'quit' or 'exit' - End conversation")
        print("  'clear' - Reset conversation history")
        print("="*60 + "\n")

        while True:
            # Get user input
            user_input = input("\n Student: ").strip()

            # Check for exit commands
            if user_input.lower() in ["quit", "exit", "q"]:
                print("\n Goodbye! Keep coding!\n")
                break

            # Check for clear command
            if user_input.lower() == "clear":
                self.memory.clear()
                print("\n✓ Conversation history cleared.\n")
                continue

            # Skip empty input
            if not user_input:
                continue

            # Get response from agent
            print("\n Agent (thinking...):\n")
            answer = self.ask(user_input)
            print(f"\n Final Answer:\n{answer}\n")

