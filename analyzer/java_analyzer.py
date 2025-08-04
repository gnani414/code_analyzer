
from tree_sitter import Language, Parser
import os
import platform
from transformers import AutoTokenizer, AutoModel
import torch
import chromadb
import logging
from ollama_utils import query_ollama, ollama_available  # Import from ollama_utils

# Setup logging
logger = logging.getLogger(__name__)

# Determine the appropriate library extension based on the platform
lib_extension = 'dll' if platform.system() == 'Windows' else 'so'
lib_path = os.path.join(os.path.dirname(__file__), '..', 'build', f'my-languages.{lib_extension}')

# Build the language library if it doesn't exist
if not os.path.exists(lib_path):
    Language.build_library(
        lib_path,
        ['vendor/tree-sitter-java']
    )

# Initialize the Java language
JAVA_LANGUAGE = Language(lib_path, 'java')
parser = Parser()
parser.set_language(JAVA_LANGUAGE)

# Initialize CodeBERT
tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
model = AutoModel.from_pretrained("microsoft/codebert-base")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Initialize ChromaDB
client = chromadb.Client()
collection = client.create_collection("java_code_chunks", get_or_create=True)

def get_codebert_embedding(code):
    """Generate CodeBERT embedding for a code snippet."""
    inputs = tokenizer(code, return_tensors="pt", truncation=True, max_length=512, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy().tolist()

def analyze_java_project(project_path):
    """Analyze a Java project and return a dictionary with classes, methods, imports, snippets, and errors."""
    analysis = {}
    processed_errors = set()  # Track processed errors to avoid duplicates
    for root, _, files in os.walk(project_path):
        if '__MACOSX' not in root:
            for file in files:
                if file.endswith('.java') and not file.startswith('._'):
                    file_path = os.path.join(root, file)
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            code = f.read()
                        tree = parser.parse(bytes(code, 'utf-8'))
                        code_lines = code.splitlines()
                        analysis[file_path] = {
                            'classes': [],
                            'methods': [],
                            'imports': [],
                            'errors': [],
                            'chunks': []
                        }
                        root_node = tree.root_node
                        defined_names = set()  # Track defined identifiers
                        used_identifiers = set()  # Track used identifiers
                        # Extract imports
                        for node in root_node.children:
                            if node.type == 'import_declaration':
                                import_text = code[node.start_byte:node.end_byte].strip()
                                package = import_text.replace('import ', '').replace(';', '').strip()
                                if package not in analysis[file_path]['imports']:
                                    analysis[file_path]['imports'].append(package)
                                    used_identifiers.add(package.split('.')[-1])
                        # Extract classes, methods, and errors
                        def traverse(node, current_class=None):
                            error_signature = (file_path, node.start_point[0] + 1)  # (file_path, line_number)
                            if node.type == 'ERROR' and error_signature not in processed_errors:
                                line = code[:node.start_byte].count('\n') + 1
                                snippet = code[node.start_byte:node.end_byte][:100] + '...' if node.end_byte - node.start_byte > 100 else code[node.start_byte:node.end_byte]
                                before_line = code_lines[line-2] if line > 1 and len(code_lines) >= line-1 else ''
                                after_line = code_lines[line] if line < len(code_lines) else ''
                                # Use LLM for fix suggestion
                                if ollama_available:
                                    prompt = (
                                        f"In a Java project, a syntax error was detected in file {file_path} at line {line}:\n"
                                        f"Code snippet: {snippet}\n"
                                        f"Before line: {before_line}\n"
                                        f"After line: {after_line}\n"
                                        f"Error message: Syntax error in code\n"
                                        f"Suggest a specific fix for this error and provide the corrected code."
                                    )
                                    llm_response = query_ollama(prompt)
                                    # Parse LLM response (assuming it returns fix and corrected code)
                                    fix_message = llm_response if "Error" not in llm_response else "Check syntax (e.g., missing semicolons, brackets, or incorrect keywords)."
                                    fixed_code = snippet  # Fallback
                                    if "Corrected code:" in llm_response:
                                        try:
                                            fixed_code = llm_response.split("Corrected code:")[1].strip().split('\n')[0]
                                        except IndexError:
                                            pass
                                    elif llm_response.strip():
                                        fixed_code = llm_response.strip()
                                else:
                                    # Fallback to basic fix if Ollama is unavailable
                                    fixed_code = snippet
                                    fix_message = "Check syntax (e.g., missing semicolons, brackets, or incorrect keywords)."
                                    if snippet.strip() == '}':
                                        fixed_code = ''
                                        fix_message = "Remove stray closing brace or ensure matching opening brace."
                                    elif snippet.strip() == 'timer':
                                        fixed_code = 'timer;'
                                        fix_message = "Add missing semicolon after 'timer'."
                                analysis[file_path]['errors'].append({
                                    'type': 'SyntaxError',
                                    'line': line,
                                    'message': f"Syntax error in code: {snippet}",
                                    'fix': fix_message,
                                    'code_snippet': snippet,
                                    'before_line': before_line,
                                    'after_line': after_line,
                                    'fixed_code': fixed_code
                                })
                                processed_errors.add(error_signature)
                            elif node.type == 'class_declaration':
                                class_name_node = node.child_by_field_name('name')
                                if class_name_node:
                                    class_name = code[class_name_node.start_byte:class_name_node.end_byte]
                                    analysis[file_path]['classes'].append(class_name)
                                    defined_names.add(class_name)
                                    chunk = code[node.start_byte:node.end_byte]
                                    analysis[file_path]['chunks'].append({
                                        'type': 'class',
                                        'name': class_name,
                                        'code': chunk,
                                        'line_start': code[:node.start_byte].count('\n') + 1,
                                        'line_end': code[:node.end_byte].count('\n') + 1
                                    })
                                    current_class = class_name
                            elif node.type == 'method_declaration':
                                method_name_node = node.child_by_field_name('name')
                                parameters_node = node.child_by_field_name('parameters')
                                return_type_node = node.child_by_field_name('type')
                                body_node = node.child_by_field_name('body')
                                params = []
                                if parameters_node:
                                    param_text = code[parameters_node.start_byte:parameters_node.end_byte]
                                    params = [p.strip() for p in param_text[1:-1].split(',') if p.strip()]
                                if method_name_node:
                                    method_name = code[method_name_node.start_byte:method_name_node.end_byte]
                                    defined_names.add(method_name)
                                    used_identifiers.add(method_name)
                                    snippet = code[node.start_byte:node.end_byte][:200] + '...' if node.end_byte - node.start_byte > 200 else code[node.start_byte:node.end_byte]
                                    method_info = {
                                        'name': method_name,
                                        'params': params,
                                        'snippet': snippet,
                                        'class': current_class
                                    }
                                    analysis[file_path]['methods'].append(method_info)
                                    analysis[file_path]['chunks'].append({
                                        'type': 'method',
                                        'name': method_name,
                                        'code': snippet,
                                        'line_start': code[:node.start_byte].count('\n') + 1,
                                        'line_end': code[:node.end_byte].count('\n') + 1
                                    })
                                    if return_type_node and body_node and code[return_type_node.start_byte:return_type_node.end_byte] != 'void':
                                        body_text = code[body_node.start_byte:body_node.end_byte]
                                        if 'return' not in body_text:
                                            line = code[:node.start_byte].count('\n') + 1
                                            error_signature = (file_path, line)  # Unique error signature
                                            if error_signature not in processed_errors:
                                                before_line = code_lines[line-2] if line > 1 and len(code_lines) >= line-1 else ''
                                                after_line = code_lines[line] if line < len(code_lines) else ''
                                                return_type = code[return_type_node.start_byte:return_type_node.end_byte]
                                                # Use LLM for fix suggestion
                                                if ollama_available:
                                                    prompt = (
                                                        f"In a Java project, a semantic error was detected in file {file_path} at line {line}:\n"
                                                        f"Method: {method_name}\n"
                                                        f"Return type: {return_type}\n"
                                                        f"Code snippet: {code_lines[line-1] if line <= len(code_lines) else ''}\n"
                                                        f"Before line: {before_line}\n"
                                                        f"After line: {after_line}\n"
                                                        f"Error message: Non-void method {method_name} lacks a return statement.\n"
                                                        f"Suggest a specific fix for this error, including a return statement matching the return type {return_type}, and provide the corrected code."
                                                    )
                                                    llm_response = query_ollama(prompt)
                                                    fix_message = llm_response if "Error" not in llm_response else f"Add a return statement matching the return type {return_type}."
                                                    fixed_code = code_lines[line-1] if line <= len(code_lines) else ''
                                                    if "Corrected code:" in llm_response:
                                                        try:
                                                            fixed_code = llm_response.split("Corrected code:")[1].strip().split('\n')[0]
                                                        except IndexError:
                                                            pass
                                                    elif llm_response.strip():
                                                        fixed_code = llm_response.strip()
                                                else:
                                                    # Fallback to basic fix
                                                    fix_message = f"Add a return statement matching the return type {return_type}."
                                                    fixed_code = code_lines[line-1] + f"\n    return 0;" if line <= len(code_lines) else "return 0;"
                                                analysis[file_path]['errors'].append({
                                                    'type': 'SemanticError',
                                                    'line': line,
                                                    'message': f"Non-void method {method_name} lacks a return statement.",
                                                    'fix': fix_message,
                                                    'code_snippet': code_lines[line-1] if line <= len(code_lines) else '',
                                                    'before_line': before_line,
                                                    'after_line': after_line,
                                                    'fixed_code': fixed_code
                                                })
                                                processed_errors.add(error_signature)
                            elif node.type == 'variable_declarator':
                                name_node = node.child_by_field_name('name')
                                if name_node:
                                    defined_names.add(code[name_node.start_byte:name_node.end_byte])
                            for child in node.children:
                                traverse(child, current_class)
                        traverse(root_node)
                        # Check for unused imports without regex
                        for imp in analysis[file_path]['imports']:
                            if imp.split('.')[-1] not in used_identifiers:
                                before_line = code_lines[0] if len(code_lines) > 1 else ''
                                after_line = code_lines[1] if len(code_lines) > 1 else ''
                                error_signature = (file_path, 1)  # Line 1 for imports
                                if error_signature not in processed_errors:
                                    analysis[file_path]['errors'].append({
                                        'type': 'UnusedImport',
                                        'line': 1,
                                        'message': f"Unused import: {imp}",
                                        'fix': f"Remove unused import statement: {imp}",
                                        'code_snippet': f"import {imp};",
                                        'before_line': before_line,
                                        'after_line': after_line,
                                        'fixed_code': ''
                                    })
                                    processed_errors.add(error_signature)
                        # Store chunks in ChromaDB
                        for chunk in analysis[file_path]['chunks']:
                            try:
                                embedding = get_codebert_embedding(chunk['code'])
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
                    except Exception as e:
                        analysis[file_path] = {
                            'classes': [],
                            'methods': [],
                            'imports': [],
                            'errors': [{
                                'type': 'FileError',
                                'line': 1,
                                'message': f"Failed to process file: {str(e)}",
                                'fix': 'Check file encoding or syntax.',
                                'code_snippet': '',
                                'before_line': '',
                                'after_line': '',
                                'fixed_code': ''
                            }],
                            'chunks': []
                        }
                        logger.error(f"Error processing {file_path}: {str(e)}")
    return analysis

def explain_java_code(project_path):
    """Generate a summary of the Java project structure including errors and chunks."""
    analysis = analyze_java_project(project_path)
    total_classes = sum(len(data['classes']) for data in analysis.values())
    total_methods = sum(len(data['methods']) for data in analysis.values())
    total_imports = set(imp for data in analysis.values() for imp in data['imports'])
    total_errors = sum(len(data['errors']) for data in analysis.values())
    total_chunks = sum(len(data['chunks']) for data in analysis.values())
    class_details = []
    for file_path, data in analysis.items():
        for cls in data.get('classes', []):
            methods = [m["name"] for m in data.get("methods", []) if m.get("class") == cls]
            class_details.append(f"Class {cls} in {file_path}: {len(methods)} methods ({', '.join(methods) if methods else 'none'})")
    summary = (
        f"Java project with {total_classes} classes, {total_methods} methods, and {total_chunks} code chunks.\n"
        f"Imported packages: {', '.join(total_imports) if total_imports else 'none'}.\n"
        f"Errors found: {total_errors}.\n"
        f"Class details:\n" + "\n".join(class_details) if class_details else "No classes found."
    )
    return summary
