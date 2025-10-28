"""
CLI Chat Interface for ReAct Agent
===================================
Simple command-line interface to chat with the ReAct agent.

Usage:
    python chat_react.py
"""

import sys

# Add src to path
sys.path.insert(0, 'src')

from src.react_agent import CodeTeacherReActAgent


def main():
    """Run the interactive chat interface."""
    print("\n🚀 Initializing ReAct Agent...\n")
    agent = CodeTeacherReActAgent()
    agent.chat()


if __name__ == "__main__":
    main()
