"""Tools available to the autonomous agent."""

from tools.calculator import calculator
from tools.file_reader import file_reader
from tools.web_search import web_search

ALL_TOOLS = [web_search, calculator, file_reader]

__all__ = ["ALL_TOOLS", "calculator", "file_reader", "web_search"]
