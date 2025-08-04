
import ast
import os
import logging
from io import StringIO
from pyflakes.api import check
from pyflakes.reporter import Reporter
try:
    from pylint.lint import Run
    from pylint.reporters.json_reporter import JSONReporter
    PYLINT_AVAILABLE = True
except ImportError:
    PYLINT_AVAILABLE = False
from transformers import AutoTokenizer, AutoModel
import torch
import chromadb
import json
from ollama_utils import query_ollama, ollama_available  # Import from ollama_utils

# Setup logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize CodeBERT
tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
model = AutoModel.from_pretrained("microsoft/codebert-base")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Initialize ChromaDB
client = chromadb.Client()
collection = client.create_collection("python_code_chunks", get_or_create=True)

class CodeAnalyzer(ast.NodeVisitor):
    def __init__(self, file_path, code_lines):
        self.classes = []
        self.functions = []
        self.methods = []
        self.global_vars = []
        self.imports = []
        self.chunks = []
        self.errors = []
        self.file_path = file_path
        self.code_lines = code_lines
        self.defined_names = set()  # Track defined variables
        self.used_names = set()  # Track used identifiers

    def visit_ClassDef(self, node):
        self.classes.append(node.name)
        self.defined_names.add(node.name)
        start_line = node.lineno - 1
        end_line = node.end_lineno
        chunk = "\n".join(self.code_lines[start_line:end_line]) if end_line <= len(self.code_lines) else ""
        self.chunks.append({
            "type": "class",
            "name": node.name,
            "code": chunk,
            "line_start": node.lineno,
            "line_end": node.end_lineno
        })
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if isinstance(node.parent, ast.ClassDef):
            self.methods.append(node.name)
            chunk_type = "method"
        else:
            self.functions.append(node.name)
            chunk_type = "function"
        self.defined_names.add(node.name)
        start_line = node.lineno - 1
        end_line = node.end_lineno
        chunk = "\n".join(self.code_lines[start_line:end_line]) if end_line <= len(self.code_lines) else ""
        self.chunks.append({
            "type": chunk_type,
            "name": node.name,
            "code": chunk,
            "line_start": node.lineno,
            "line_end": node.end_lineno
        })
        self.generic_visit(node)

    def visit_Assign(self, node):
        if isinstance(node.parent, ast.Module):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.global_vars.append(target.id)
                    self.defined_names.add(target.id)
        self.generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            self.imports.append(alias.name)
            self.defined_names.add(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        for alias in node.names:
            import_name = f"{node.module}.{alias.name}" if node.module else alias.name
            self.imports.append(import_name)
            self.defined_names.add(alias.name)
        self.generic_visit(node)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self.used_names.add(node.id)
            if node.id not in self.defined_names:
                before_line = self.code_lines[node.lineno-2] if node.lineno > 1 and len(self.code_lines) >= node.lineno-1 else ''
                after_line = self.code_lines[node.lineno] if node.lineno < len(self.code_lines) else ''
                # Use LLM for fix suggestion
                if ollama_available:
                    prompt = (
                        f"In a Python project, a NameError was detected in file {self.file_path} at line {node.lineno}:\n"
                        f"Code snippet: {self.code_lines[node.lineno-1] if node.lineno <= len(self.code_lines) else ''}\n"
                        f"Before line: {before_line}\n"
                        f"After line: {after_line}\n"
                        f"Error message: Undefined variable '{node.id}' used.\n"
                        f"Suggest a specific fix for this error, including how to define the variable '{node.id}', and provide the corrected code."
                    )
                    llm_response = query_ollama(prompt)
                    fix_message = llm_response if "Error" not in llm_response else f"Define '{node.id}' before use or check for typos."
                    fixed_code = self.code_lines[node.lineno-1] if node.lineno <= len(self.code_lines) else ''
                    if "Corrected code:" in llm_response:
                        try:
                            fixed_code = llm_response.split("Corrected code:")[1].strip().split('\n')[0]
                        except IndexError:
                            pass
                    elif llm_response.strip():
                        fixed_code = llm_response.strip()
                else:
                    # Fallback to basic fix
                    fixed_code = f"{node.id} = None  # Define {node.id} appropriately\n" + self.code_lines[node.lineno-1]
                    fix_message = f"Define '{node.id}' before use or check for typos."
                self.errors.append({
                    'type': 'NameError',
                    'line': node.lineno,
                    'message': f"Undefined variable '{node.id}' used.",
                    'fix': fix_message,
                    'code_snippet': self.code_lines[node.lineno-1] if node.lineno <= len(self.code_lines) else '',
                    'before_line': before_line,
                    'after_line': after_line,
                    'fixed_code': fixed_code
                })
        self.generic_visit(node)

def get_codebert_embedding(code):
    """Generate CodeBERT embedding for a code snippet."""
    try:
        inputs = tokenizer(code, return_tensors="pt", truncation=True, max_length=512, padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy().tolist()
    except Exception as e:
        logger.error(f"Failed to generate CodeBERT embedding: {str(e)}")
        return []

def fix_syntax_errors(code, code_lines, errors, file_path):
    """Attempt to fix syntax errors using LLM and return corrected code."""
    fixed_code = code_lines[:]
    for error in errors:
        if error['type'] == 'SyntaxError':
            line_no = error['line'] - 1
            if ollama_available:
                prompt = (
                    f"In a Python project, a syntax error was detected in file {file_path} at line {error['line']}:\n"
                    f"Code snippet: {error['code_snippet']}\n"
                    f"Before line: {error['before_line']}\n"
                    f"After line: {error['after_line']}\n"
                    f"Error message: {error['message']}\n"
                    f"Suggest a specific fix for this syntax error and provide the corrected code."
                )
                llm_response = query_ollama(prompt)
                fix_message = llm_response if "Error" not in llm_response else "Correct the syntax error in the code."
                fixed_line = error['code_snippet']
                if "Corrected code:" in llm_response:
                    try:
                        fixed_line = llm_response.split("Corrected code:")[1].strip().split('\n')[0]
                    except IndexError:
                        pass
                elif llm_response.strip():
                    fixed_line = llm_response.strip()
                if line_no < len(fixed_code):
                    fixed_code[line_no] = fixed_line
                error['fix'] = fix_message
                error['fixed_code'] = fixed_line
            else:
                # Fallback to basic fix
                if ';;' in error['code_snippet'] and line_no < len(fixed_code):
                    fixed_code[line_no] = fixed_code[line_no].rstrip(';')
                    error['fixed_code'] = fixed_code[line_no]
                    error['fix'] = "Remove extra semicolons."
    return "\n".join(fixed_code), fixed_code

def analyze_python_project(project_path):
    """Analyze a Python project and return a dictionary with extracted elements and errors."""
    analysis = {}
    if not os.path.exists(project_path):
        logger.error(f"Project path {project_path} does not exist")
        return {'__global__': {
            'classes': [], 'functions': [], 'methods': [], 'global_vars': [], 'imports': [], 'errors': [{
                'type': 'PathError', 'line': 1, 'message': f'Project path {project_path} does not exist.',
                'fix': 'Provide a valid directory path containing .py files.', 'code_snippet': '', 'before_line': '', 'after_line': '', 'fixed_code': ''
            }], 'chunks': []
        }}

    for root, _, files in os.walk(project_path):
        if '__MACOSX' not in root:
            for file in files:
                if file.endswith('.py') and not file.startswith('._'):
                    file_path = os.path.join(root, file)
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            code = f.read()
                            code_lines = code.splitlines()
                        logger.debug(f"Read {len(code)} characters from {file_path}")
                    except (IOError, UnicodeDecodeError) as e:
                        logger.error(f"Failed to read {file_path}: {str(e)}")
                        analysis[file_path] = {
                            'classes': [], 'functions': [], 'methods': [], 'global_vars': [], 'imports': [], 'errors': [{
                                'type': 'FileError', 'line': 1, 'message': f"Failed to read file: {str(e)}",
                                'fix': 'Check file permissions or encoding (must be UTF-8).', 'code_snippet': '', 'before_line': '', 'after_line': '', 'fixed_code': ''
                            }], 'chunks': []
                        }
                        continue

                    # Initialize analysis dictionary
                    analysis[file_path] = {
                        'classes': [], 'functions': [], 'methods': [], 'global_vars': [], 'imports': [], 'errors': [], 'chunks': [], 'used_names': set()
                    }
                    try:
                        tree = ast.parse(code)
                        for node in ast.walk(tree):
                            for child in ast.iter_child_nodes(node):
                                child.parent = node
                        analyzer = CodeAnalyzer(file_path, code_lines)
                        analyzer.visit(tree)
                        analysis[file_path].update({
                            'classes': analyzer.classes,
                            'functions': analyzer.functions,
                            'methods': analyzer.methods,
                            'global_vars': analyzer.global_vars,
                            'imports': analyzer.imports,
                            'errors': analyzer.errors,
                            'chunks': analyzer.chunks,
                            'used_names': analyzer.used_names
                        })
                    except SyntaxError as e:
                        logger.warning(f"Syntax error in {file_path} at line {e.lineno}: {str(e)}")
                        before_line = code_lines[e.lineno-2] if e.lineno > 1 and len(code_lines) >= e.lineno-1 else ''
                        after_line = code_lines[e.lineno] if e.lineno < len(code_lines) else ''
                        # Use LLM for fix suggestion
                        if ollama_available:
                            prompt = (
                                f"In a Python project, a syntax error was detected in file {file_path} at line {e.lineno}:\n"
                                f"Code snippet: {code_lines[e.lineno-1] if e.lineno <= len(code_lines) else ''}\n"
                                f"Before line: {before_line}\n"
                                f"After line: {after_line}\n"
                                f"Error message: {str(e)}\n"
                                f"Suggest a specific fix for this syntax error and provide the corrected code."
                            )
                            llm_response = query_ollama(prompt)
                            fix_message = llm_response if "Error" not in llm_response else "Correct the syntax error in the code."
                            fixed_code_line = code_lines[e.lineno-1] if e.lineno <= len(code_lines) else ''
                            if "Corrected code:" in llm_response:
                                try:
                                    fixed_code_line = llm_response.split("Corrected code:")[1].strip().split('\n')[0]
                                except IndexError:
                                    pass
                            elif llm_response.strip():
                                fixed_code_line = llm_response.strip()
                        else:
                            # Fallback to basic fix
                            fixed_code_line = code_lines[e.lineno-1].rstrip(';') if e.lineno <= len(code_lines) and code_lines[e.lineno-1].endswith(';;') else code_lines[e.lineno-1]
                            fix_message = "Correct the syntax error in the code."
                        analysis[file_path]['errors'].append({
                            'type': 'SyntaxError',
                            'line': e.lineno,
                            'message': str(e),
                            'fix': fix_message,
                            'code_snippet': code_lines[e.lineno-1] if e.lineno <= len(code_lines) else '',
                            'before_line': before_line,
                            'after_line': after_line,
                            'fixed_code': fixed_code_line
                        })
                        # Attempt to fix syntax errors and re-parse
                        fixed_code, fixed_code_lines = fix_syntax_errors(code, code_lines, analysis[file_path]['errors'], file_path)
                        try:
                            tree = ast.parse(fixed_code)
                            for node in ast.walk(tree):
                                for child in ast.iter_child_nodes(node):
                                    child.parent = node
                            analyzer = CodeAnalyzer(file_path, fixed_code_lines)
                            analyzer.visit(tree)
                            analysis[file_path].update({
                                'classes': analyzer.classes,
                                'functions': analyzer.functions,
                                'methods': analyzer.methods,
                                'global_vars': analyzer.global_vars,
                                'imports': analyzer.imports,
                                'chunks': analyzer.chunks,
                                'used_names': analyzer.used_names
                            })
                            # Update errors with fixed code
                            for error in analysis[file_path]['errors']:
                                if error['type'] == 'SyntaxError' and error['line'] <= len(fixed_code_lines):
                                    error['fixed_code'] = fixed_code_lines[error['line']-1]
                        except Exception as fix_e:
                            logger.warning(f"Failed to parse fixed code for {file_path}: {str(fix_e)}")
                    # Check for unused imports without regex
                    for imp in analysis[file_path]['imports']:
                        import_name = imp.split('.')[-1]
                        if import_name not in analysis[file_path]['used_names']:
                            before_line = code_lines[0] if len(code_lines) > 1 else ''
                            after_line = code_lines[1] if len(code_lines) > 1 else ''
                            analysis[file_path]['errors'].append({
                                'type': 'UnusedImport',
                                'line': 1,
                                'message': f"Unused import: {imp}",
                                'fix': f"Remove unused import statement: {imp}",
                                'code_snippet': f"import {imp}",
                                'before_line': before_line,
                                'after_line': after_line,
                                'fixed_code': ''
                            })
                    # Optional pyflakes check
                    if hasattr(check, '__call__'):
                        output = StringIO()
                        reporter = Reporter(output, output)
                        check(code, file_path, reporter)
                        output.seek(0)
                        for line in output.readlines():
                            parts = line.split(':', 2)
                            if len(parts) >= 2:
                                try:
                                    line_no = int(parts[1])
                                    message = parts[2].strip()
                                    before_line = code_lines[line_no-2] if line_no > 1 and len(code_lines) >= line_no-1 else ''
                                    after_line = code_lines[line_no] if line_no < len(code_lines) else ''
                                    # Use LLM for fix suggestion
                                    if ollama_available:
                                        prompt = (
                                            f"In a Python project, a pyflakes error was detected in file {file_path} at line {line_no}:\n"
                                            f"Code snippet: {code_lines[line_no-1] if line_no <= len(code_lines) else ''}\n"
                                            f"Before line: {before_line}\n"
                                            f"After line: {after_line}\n"
                                            f"Error message: {message}\n"
                                            f"Suggest a specific fix for this error and provide the corrected code."
                                        )
                                        llm_response = query_ollama(prompt)
                                        fix_message = llm_response if "Error" not in llm_response else "Check pyflakes warning."
                                        fixed_code = code_lines[line_no-1] if line_no <= len(code_lines) else ''
                                        if "Corrected code:" in llm_response:
                                            try:
                                                fixed_code = llm_response.split("Corrected code:")[1].strip().split('\n')[0]
                                            except IndexError:
                                                pass
                                        elif llm_response.strip():
                                            fixed_code = llm_response.strip()
                                    else:
                                        # Fallback to basic fix
                                        fixed_code = code_lines[line_no-1].rstrip(';') if line_no <= len(code_lines) and code_lines[line_no-1].endswith(';;') else code_lines[line_no-1]
                                        fix_message = "Check pyflakes warning."
                                    analysis[file_path]['errors'].append({
                                        'type': 'PyflakesError',
                                        'line': line_no,
                                        'message': message,
                                        'fix': fix_message,
                                        'code_snippet': code_lines[line_no-1] if line_no <= len(code_lines) else '',
                                        'before_line': before_line,
                                        'after_line': after_line,
                                        'fixed_code': fixed_code
                                    })
                                except ValueError:
                                    continue
                    # Optional pylint check
                    if PYLINT_AVAILABLE:
                        output = StringIO()
                        try:
                            Run([file_path, '--output-format=json'], reporter=JSONReporter(output), exit=False)
                            output.seek(0)
                            try:
                                pylint_results = json.load(output)
                                for issue in pylint_results:
                                    before_line = code_lines[issue['line']-2] if issue['line'] > 1 and len(code_lines) >= issue['line']-1 else ''
                                    after_line = code_lines[issue['line']] if issue['line'] < len(code_lines) else ''
                                    # Use LLM for fix suggestion
                                    if ollama_available:
                                        prompt = (
                                            f"In a Python project, a pylint error was detected in file {file_path} at line {issue['line']}:\n"
                                            f"Code snippet: {code_lines[issue['line']-1] if issue['line'] <= len(code_lines) else ''}\n"
                                            f"Before line: {before_line}\n"
                                            f"After line: {after_line}\n"
                                            f"Error message: {issue['message']}\n"
                                            f"Suggest a specific fix for this error and provide the corrected code."
                                        )
                                        llm_response = query_ollama(prompt)
                                        fix_message = llm_response if "Error" not in llm_response else "Check pylint warning."
                                        fixed_code = code_lines[issue['line']-1] if issue['line'] <= len(code_lines) else ''
                                        if "Corrected code:" in llm_response:
                                            try:
                                                fixed_code = llm_response.split("Corrected code:")[1].strip().split('\n')[0]
                                            except IndexError:
                                                pass
                                        elif llm_response.strip():
                                            fixed_code = llm_response.strip()
                                    else:
                                        # Fallback to basic fix
                                        fixed_code = code_lines[issue['line']-1].rstrip(';') if issue['line'] <= len(code_lines) and code_lines[issue['line']-1].endswith(';;') else code_lines[issue['line']-1]
                                        fix_message = "Check pylint warning."
                                    analysis[file_path]['errors'].append({
                                        'type': issue['type'].capitalize(),
                                        'line': issue['line'],
                                        'message': issue['message'],
                                        'fix': fix_message,
                                        'code_snippet': code_lines[issue['line']-1] if issue['line'] <= len(code_lines) else '',
                                        'before_line': before_line,
                                        'after_line': after_line,
                                        'fixed_code': fixed_code
                                    })
                            except json.JSONDecodeError as json_err:
                                logger.error(f"Pylint JSON parsing failed for {file_path}: {str(json_err)}")
                                before_line = code_lines[0] if len(code_lines) > 0 else ''
                                after_line = code_lines[1] if len(code_lines) > 1 else ''
                                # Use LLM for fix suggestion
                                if ollama_available:
                                    prompt = (
                                        f"In a Python project, a pylint error was detected in file {file_path} at line 1:\n"
                                        f"Code snippet: {code_lines[0] if len(code_lines) > 0 else ''}\n"
                                        f"Before line: {before_line}\n"
                                        f"After line: {after_line}\n"
                                        f"Error message: Pylint JSON parsing failed: {str(json_err)}\n"
                                        f"Suggest a specific fix for this error and provide the corrected code."
                                    )
                                    llm_response = query_ollama(prompt)
                                    fix_message = llm_response if "Error" not in llm_response else "Check pylint configuration or file syntax."
                                    fixed_code = code_lines[0] if len(code_lines) > 0 else ''
                                    if "Corrected code:" in llm_response:
                                        try:
                                            fixed_code = llm_response.split("Corrected code:")[1].strip().split('\n')[0]
                                        except IndexError:
                                            pass
                                    elif llm_response.strip():
                                        fixed_code = llm_response.strip()
                                else:
                                    # Fallback to basic fix
                                    fix_message = "Check pylint configuration or file syntax."
                                    fixed_code = ''
                                analysis[file_path]['errors'].append({
                                    'type': 'PylintError',
                                    'line': 1,
                                    'message': f"Pylint analysis failed: {str(json_err)}",
                                    'fix': fix_message,
                                    'code_snippet': code_lines[0] if len(code_lines) > 0 else '',
                                    'before_line': before_line,
                                    'after_line': after_line,
                                    'fixed_code': fixed_code
                                })
                        except Exception as pylint_err:
                            logger.error(f"Pylint execution failed for {file_path}: {str(pylint_err)}")
                            before_line = code_lines[0] if len(code_lines) > 0 else ''
                            after_line = code_lines[1] if len(code_lines) > 1 else ''
                            # Use LLM for fix suggestion
                            if ollama_available:
                                prompt = (
                                    f"In a Python project, a pylint error was detected in file {file_path} at line 1:\n"
                                    f"Code snippet: {code_lines[0] if len(code_lines) > 0 else ''}\n"
                                    f"Before line: {before_line}\n"
                                    f"After line: {after_line}\n"
                                    f"Error message: Pylint execution failed: {str(pylint_err)}\n"
                                    f"Suggest a specific fix for this error and provide the corrected code."
                                )
                                llm_response = query_ollama(prompt)
                                fix_message = llm_response if "Error" not in llm_response else "Check pylint installation or file syntax."
                                fixed_code = code_lines[0] if len(code_lines) > 0 else ''
                                if "Corrected code:" in llm_response:
                                    try:
                                        fixed_code = llm_response.split("Corrected code:")[1].strip().split('\n')[0]
                                    except IndexError:
                                        pass
                                elif llm_response.strip():
                                    fixed_code = llm_response.strip()
                            else:
                                # Fallback to basic fix
                                fix_message = "Check pylint installation or file syntax."
                                fixed_code = ''
                            analysis[file_path]['errors'].append({
                                'type': 'PylintError',
                                'line': 1,
                                'message': f"Pylint execution failed: {str(pylint_err)}",
                                'fix': fix_message,
                                'code_snippet': code_lines[0] if len(code_lines) > 0 else '',
                                'before_line': before_line,
                                'after_line': after_line,
                                'fixed_code': fixed_code
                            })
                    # Store chunks in ChromaDB
                    for chunk in analysis[file_path]['chunks']:
                        try:
                            embedding = get_codebert_embedding(chunk['code'])
                            if embedding:
                                collection.add(
                                    documents=[chunk['code']],
                                    embeddings=[embedding],
                                    metadatas=[{
                                        "file_path": file_path,
                                        "type": chunk['type'],
                                        "name": chunk['name'],
                                        "line_start": chunk['line_start'],
                                        "line_end": chunk['line_end']
                                    }],
                                    ids=[f"{file_path}_{chunk['type']}_{chunk['name']}"]
                                )
                        except Exception as e:
                            logger.error(f"Failed to store chunk in ChromaDB: {str(e)}")
    logger.debug(f"Analysis complete: {len(analysis)} files processed")
    return analysis

def explain_python_code(project_path):
    """Generate a summary of the Python project structure including errors and chunks."""
    analysis = analyze_python_project(project_path)
    total_classes = sum(len(data['classes']) for data in analysis.values())
    total_functions = sum(len(data['functions']) for data in analysis.values())
    total_methods = sum(len(data['methods']) for data in analysis.values())
    total_globals = sum(len(data['global_vars']) for data in analysis.values())
    total_imports = set(imp for data in analysis.values() for imp in data['imports'])
    total_errors = sum(len(data['errors']) for data in analysis.values())
    total_chunks = sum(len(data['chunks']) for data in analysis.values())
    summary = (
        f"Python project with {total_classes} classes, {total_functions} functions, "
        f"{total_methods} methods, {total_globals} global variables, and {total_chunks} code chunks.\n"
        f"Imported modules: {', '.join(total_imports) if total_imports else 'none'}.\n"
        f"Errors detected: {total_errors}.\n"
    )
    return summary
