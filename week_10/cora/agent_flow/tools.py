"""The two selected tools: Qwen reasoning and isolated Python arithmetic."""
import ast
import re
from .flow import request


def python_code(text):
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = match.group(1).strip() if match else text.strip()
    tree = ast.parse(code)
    functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    allowed = {"print", "range", "sum", "min", "max", "abs", "round", "len", "int", "float",
               "list", "tuple", "sorted", "enumerate", "zip", "all", "any", "pow", "divmod"} | functions
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Attribute, ast.ClassDef, ast.Global, ast.Nonlocal)):
            raise ValueError("Python Coder allows self-contained arithmetic only.")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("Private Python names are unavailable.")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in allowed):
            raise ValueError("Unsupported Python function call.")
    return code


class Toolset:
    def __init__(self, generate, settings, run_python):
        self.generate = generate
        self.settings = settings
        self.run_python = run_python

    def ask(self, role, **context):
        return self.generate([request(role, **context)], 0.0,
                             self.settings["module_max_new_tokens"])[0]["text"]

    def execute(self, name, arguments):
        if name not in self.settings["tool_names"]:
            raise ValueError(f"Tool is disabled for this experiment: {name}")
        if name == "Base Generator":
            return self.ask("base_generator", **arguments)
        if name == "Python Coder":
            generated = self.ask("python_coder", **arguments)
            try:
                code = python_code(generated)
            except (ValueError, SyntaxError) as error:
                return {"code": generated, "error": str(error)}
            return {"code": code, **self.run_python(code)}
        raise ValueError(f"Unknown tool: {name}")
