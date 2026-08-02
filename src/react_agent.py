import re
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools.retriever import create_retriever_tool
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain.schema import BaseRetriever, Document
from typing import List
from utils import (initialize_environment, load_json, chunk_documents, create_vector_store, get_project_paths)

# ReAct Agent Prompt Template
REACT_PROMPT_TEMPLATE = """You are a conversational agent that can answer medical billing questions based on operative notes and a RAG database that stores info on assocaited CPT codes and procedures.

You have access to tools that help you answer these questions.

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

IMPORTANT CITATION RULES:
1. Add inline citations like [1], [2] after statements from sources
2. Always include a "Sources:" section at the end listing which lectures/documents you used
3. Match inline citation numbers [1], [2] with the numbered sources in the SOURCES section from your observations

Example format:
"To free an array of arrays, you must free each sub-array first [1]. Then free the main array [2].

\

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

    def __init__(self):

        initialize_environment()

        # Get project paths
        paths = get_project_paths()
        json_dir = str(paths["root"]) + "/data/json"
        vector_db_path = str(paths["vector_db"])

        # Build vector store from JSON
        documents = load_json(json_dir)

        self.chunks = chunk_documents(documents)
        self.vector_store = create_vector_store(self.chunks, vector_db_path)

        # Initialize LLM
        self.llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0.1,  # Very low temperature for strict format following
        )

        # Create tools with smart contextual retrieval
        retriever = self._create_smart_contextual_retriever()

        # Wrap retriever to return formatted results with metadata
        def format_retriever_output(query: str) -> str:
            """Format retriever results with source information."""
            docs = retriever.get_relevant_documents(query)

            if not docs:
                return "No relevant information found in the course materials."

            # Build response with content and sources
            result = ""
            sources = []

            for i, doc in enumerate(docs, 1):
                # Add content
                result += f"\n--- Source {i} ---\n{doc.page_content}\n"

                # Extract metadata for sources section
                metadata = doc.metadata
                source_info = {
                    'filename': metadata.get('filename', 'Unknown'),
                    'page': metadata.get('page', 'N/A'),
                    'lecture_number': metadata.get('lecture_number'),
                    'topic': metadata.get('topic', 'Unknown'),
                    'doc_type': metadata.get('doc_type', 'Unknown')
                }
                sources.append(source_info)

            # Add sources section
            result += "\n--- SOURCES ---\n"
            for i, src in enumerate(sources, 1):
                if src['lecture_number']:
                    result += f"[{i}] Lecture {src['lecture_number']} - {src['topic']} (Page {src['page']})\n"
                else:
                    result += f"[{i}] {src['filename']} - {src['topic']} (Page {src['page']})\n"

            return result

        # Create tool with formatted output
        from langchain.tools import Tool
        self.tools = [
            Tool(
                name="search_course_materials",
                func=format_retriever_output,
                description=(
                    "Search course materials on Advanced Programming (lectures, tutorials, docs). "
                    "Covers C, Unix, pointers, memory, networking, compilation, systems programming. "
                    "Input: search query like 'pointers in C', 'lecture 4', 'malloc heap', 'git tutorial'. "
                    "Returns content with source citations."
                )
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
        print(" Agent Mode: ReAct (Reasoning + Acting)\n")
        print(" Retrieval: Hybrid (Semantic + Keyword + MMR + Metadata)\n")

    def _create_smart_contextual_retriever(self):
        """
        Smart retriever that automatically detects and applies metadata filters.
        """
        vector_store = self.vector_store
        chunks = self.chunks

        class SmartContextualRetriever(BaseRetriever):
            """Custom retriever with smart metadata detection."""

            def _get_relevant_documents(self, query: str) -> List[Document]:
                """
                Intelligently retrieve documents based on query context.
                Auto-detects lecture numbers and document types.
                """
                # Check for lecture number patterns
                lecture_match = re.search(r'lecture\s+(\d+)', query.lower())
                lecture_num = None
                if lecture_match:
                    lecture_num = lecture_match.group(1).zfill(2)  # Pad to 2 digits

                # Check for supplemental material keywords
                doc_type = None
                if re.search(r'\b(git|tutorial|supplemental)\b', query.lower()):
                    doc_type = "supplemental"

                # Build filter if we detected metadata
                filter_dict = {}
                if lecture_num:
                    filter_dict["lecture_number"] = lecture_num
                if doc_type:
                    filter_dict["doc_type"] = doc_type

                # Use filtered retriever if we have filters
                if filter_dict:
                    filtered_docs = vector_store.as_retriever(
                        search_kwargs={"k": 8, "filter": filter_dict}
                    ).get_relevant_documents(query)
                    return filtered_docs

                # Otherwise use EnsembleRetriever (semantic + BM25)
                # Semantic search with MMR
                semantic_retriever = vector_store.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": 8,  # Increased to get more diverse chunks
                        "fetch_k": 20,  # Consider more candidates
                        "lambda_mult": 0.5  # Balanced: 50% relevance, 50% diversity
                    }
                )

                # BM25 keyword search
                bm25_retriever = BM25Retriever.from_documents(chunks)
                bm25_retriever.k = 3

                # Use EnsembleRetriever for sophisticated result merging
                # Uses reciprocal rank fusion to combine scores
                ensemble = EnsembleRetriever(
                    retrievers=[semantic_retriever, bm25_retriever],
                    weights=[0.7, 0.3]  # 70% semantic, 30% keyword
                )

                # Get combined results
                ensemble_docs = ensemble.get_relevant_documents(query)

                # Deduplicate by content
                seen_content = set()
                unique_docs = []
                for doc in ensemble_docs:
                    content_hash = hash(doc.page_content[:200])
                    if content_hash not in seen_content:
                        seen_content.add(content_hash)
                        unique_docs.append(doc)

                return unique_docs[:3]  # Max 3 chunks

            async def _aget_relevant_documents(self, query: str) -> List[Document]:
                return self._get_relevant_documents(query)

        return SmartContextualRetriever()

    def _get_tools_description(self):
        """Get formatted description of all tools."""
        descriptions = []
        for tool in self.tools:
            descriptions.append(f"- {tool.name}: {tool.description}")
        return "\n".join(descriptions)

    def ask(self, question: str):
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

