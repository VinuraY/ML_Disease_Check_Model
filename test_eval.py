import torch
import evaluate

try:
    # Just syntax checking evaluate.py
    compile(open("evaluate.py").read(), "evaluate.py", "exec")
    print("evaluate.py syntax is OK.")
except Exception as e:
    print(f"evaluate.py syntax error: {e}")
