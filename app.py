
import logging
import streamlit as st
from analyzer.python_analyzer import analyze_python_project, explain_python_code
from analyzer.java_analyzer import analyze_java_project, explain_java_code
from ollama_utils import query_ollama, ollama_available  # Import from ollama_utils
import os
import zipfile
import tempfile
import shutil
import pandas as pd
import chromadb
from transformers import AutoTokenizer, AutoModel
import torch

# Optional import for fuzzy matching
try:
    from fuzzywuzzy import fuzz
    FUZZY_AVAILABLE = True
except ImportError:
    FUZZY_AVAILABLE = False

# Setup logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s', filename='code_analyzer.log')
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Code Analyzer", layout="wide")
st.title("🛠 Code Analyzer for Python and Java with CodeBERT & Ollama")

# Initialize CodeBERT for queries
tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
model = AutoModel.from_pretrained("microsoft/codebert-base")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Initialize ChromaDB
client = chromadb.Client()
python_collection = client.get_collection("python_code_chunks")
java_collection = client.get_collection("java_code_chunks")

def get_codebert_embedding(code):
    inputs = tokenizer(code, return_tensors="pt", truncation=True, max_length=512, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy().tolist()

def parse_query(query, analysis, language, python_collection, java_collection):
    """Parse user query using keyword matching and Ollama for responses."""
    q = query.lower().strip()
    logger.debug(f"Processing query: {q}")
    
    # Initialize collection
    collection = python_collection if language == "Python" else java_collection
    
    # Prepare analysis context for Ollama
    if language == "Python":
        classes = [c for data in analysis.values() for c in data.get("classes", [])]
        functions = [f for data in analysis.values() for f in data.get("functions", [])]
        methods = [m for data in analysis.values() for m in data.get("methods", [])]
        global_vars = [g for data in analysis.values() for g in data.get("global_vars", [])]
        imports = [i for data in analysis.values() for i in data.get("imports", [])]
        errors = [e for data in analysis.values() for e in data.get("errors", [])]
        context = (
            f"Python project with {len(classes)} classes ({', '.join(classes) if classes else 'none'}), "
            f"{len(functions)} functions ({', '.join(functions) if functions else 'none'}), "
            f"{len(methods)} methods ({', '.join(methods) if methods else 'none'}), "
            f"{len(global_vars)} global variables ({', '.join(global_vars) if global_vars else 'none'}), "
            f"{len(imports)} imported modules ({', '.join(imports) if imports else 'none'}), "
            f"and {len(errors)} errors detected."
        )
    else:
        classes = [c for v in analysis.values() for c in v.get("classes", [])]
        methods = [m["name"] if isinstance(m, dict) else m for v in analysis.values() for m in v.get("methods", [])]
        imports = [i for v in analysis.values() for i in v.get("imports", [])]
        errors = [e for v in analysis.values() for e in v.get("errors", [])]
        context = (
            f"Java project with {len(classes)} classes ({', '.join(classes) if classes else 'none'}), "
            f"{len(methods)} methods ({', '.join(methods) if methods else 'none'}), "
            f"{len(imports)} imported packages ({', '.join(imports) if imports else 'none'}), "
            f"and {len(errors)} errors detected."
        )
    logger.debug(f"Context prepared: {context[:100]}...")
    
    # Helper function to find file name and associated classes
    def find_file_and_classes(query):
        file_name = None
        for token in query.split():
            if token.endswith(('.java', '.py')):
                file_name = token
                break
        if file_name:
            for file_path, data in analysis.items():
                if file_name in file_path or file_name == os.path.basename(file_path):
                    classes = data.get("classes", [])
                    if classes:
                        return file_path, classes
                    return file_path, None
        return None, None
    
    # 1. Error query
    if any(word in q for word in ['error', 'errors', 'bug', 'bugs', 'issue', 'issues']) and not any(word in q for word in ['how many', 'count', 'number of']):
        logger.debug("Matched error query")
        errors = [e for v in analysis.values() for e in v.get("errors", [])]
        if errors:
            content = []
            for error in errors:
                file_path = next(k for k, v in analysis.items() if error in v.get("errors", []))
                fixed_code = error.get('fixed_code', 'No fixed code provided.')
                before_line = error.get('before_line', '')
                after_line = error.get('after_line', '')
                content.append(
                    f"- **File**: {file_path}\n"
                    f"  **Type**: {error['type']}\n"
                    f"  **Line**: {error['line']}\n"
                    f"  **Message**: {error['message']}\n"
                    f"  **Code**: `{error['code_snippet']}`\n"
                    f"  **Before Line**: `{before_line}`\n"
                    f"  **After Line**: `{after_line}`\n"
                    f"  **Fix**: {error['fix']}\n"
                    f"  **Fixed Code**: `{fixed_code}`\n"
                )
            return {"type": "errors", "content": "\n".join(content)}
        return {"type": "info", "content": "No errors found in the project."}
    
    # 2. Class query
    if any(word in q for word in ['class', 'classes']) and not any(word in q for word in ['how many', 'count', 'number of']):
        logger.debug("Matched class query")
        classes = [c for data in analysis.values() for c in data.get("classes", [])]
        if 'explain' in q or 'describe' in q or 'about' in q:
            class_name = None
            for token in q.split():
                if token in classes:
                    class_name = token
                    break
            if class_name:
                class_info = []
                for file_path, data in analysis.items():
                    if class_name in data.get("classes", []):
                        class_code = next(
                            (chunk["code"] for chunk in data.get("chunks", []) 
                             if chunk.get("type") == "class" and chunk.get("name") == class_name),
                            ""
                        )
                        if class_code:
                            prompt = (
                                f"{context}\n\nClass {class_name} code in {file_path}:\n{class_code}\n\n"
                                f"Query: {query}\n\n"
                                f"Explain the purpose and functionality of the {language} class named {class_name}. "
                                f"Provide a detailed description of what this class does, its methods, and its likely use case."
                            )
                            explanation = query_ollama(prompt)
                            class_info.append(f"Class {class_name} in {file_path}:\n{explanation}")
                if class_info:
                    return {"type": "class_details", "content": "\n\n".join(class_info)}
                return {"type": "error", "content": f"Class {class_name} not found."}
            return {"type": "error", "content": "Please specify a valid class name."}
        return {"type": "info", "content": "Classes: " + ", ".join(classes) if classes else "No classes found."}
    
    # 3. File-specific class explanation
    if any(word in q for word in ['explain', 'describe', 'what', 'about']) and any(token.endswith(('.java', '.py')) for token in q.split()):
        logger.debug("Matched file-specific explanation query")
        file_path, class_names = find_file_and_classes(q)
        if file_path and class_names:
            class_info = []
            for class_name in class_names:
                class_code = next(
                    (chunk["code"] for chunk in analysis[file_path].get("chunks", []) 
                     if chunk.get("type") == "class" and chunk.get("name") == class_name),
                    ""
                )
                if class_code:
                    prompt = (
                        f"{context}\n\nClass {class_name} code in {file_path}:\n{class_code}\n\n"
                        f"Query: {query}\n\n"
                        f"Explain the purpose and functionality of the {language} class named {class_name}. "
                        f"Provide a detailed description of what this class does, its methods, and its likely use case."
                    )
                    explanation = query_ollama(prompt)
                    class_info.append(f"Class {class_name} in {file_path}:\n{explanation}")
            if class_info:
                return {"type": "class_details", "content": "\n\n".join(class_info)}
            return {"type": "error", "content": f"No classes found in {file_name}."}
        return {"type": "error", "content": f"File {file_name} not found in the project."}
    
    # 4. Similar code search
    if any(word in q for word in ['find', 'search', 'similar', 'code']):
        logger.debug("Executing similar code search")
        query_embedding = get_codebert_embedding(query)
        results = collection.query(query_embeddings=[query_embedding], n_results=5)
        content = []
        for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
            content.append(
                f"**Result {i+1}**\n"
                f"- **File**: {metadata['file_path']}\n"
                f"- **Type**: {metadata['type']}\n"
                f"- **Name**: {metadata['name']}\n"
                f"- **Lines**: {metadata['line_start']} to {metadata['line_end']}\n"
                f"- **Code**:\n```{'python' if language == 'Python' else 'java'}\n{doc}\n```"
            )
        return {"type": "similar_code", "content": "\n".join(content)}
    
    # 5. Count classes
    if any(word in q for word in ['how many', 'count', 'number of']) and any(word in q for word in ['class', 'classes']):
        logger.debug("Matched class count query")
        count = sum(len(data.get("classes", [])) for data in analysis.values())
        if any(word in q for word in ['name them', 'present in project', 'list', 'show', 'what', 'which', 'all']):
            classes = [c for data in analysis.values() for c in data.get("classes", [])]
            content = f"Total classes: {count}\nClasses: " + ", ".join(classes) if classes else f"Total classes: {count}\nNo classes found."
        else:
            content = str(count)
        return {"type": "info", "content": content}
    
    # 6. List classes
    if (any(word in q for word in ['name', 'list', 'show', 'what', 'which', 'all']) and any(word in q for word in ['class', 'classes'])) or q == "classes":
        logger.debug("Matched class list query")
        classes = [c for data in analysis.values() for c in data.get("classes", [])]
        content = "Classes: " + ", ".join(classes) if classes else "No classes found."
        return {"type": "info", "content": content}
    
    # 7. Count modules/packages
    if any(word in q for word in ['how many', 'count', 'number of']) and any(word in q for word in ['library', 'libraries', 'module', 'modules', 'package', 'packages']):
        logger.debug("Matched library count query")
        imports = [i for data in analysis.values() for i in data.get("imports", [])]
        unique_imports = sorted(set(imports))
        if any(word in q for word in ['name them', 'present in project', 'list', 'show', 'what', 'which', 'all']):
            content = f"Total {('modules' if language == 'Python' else 'packages')}: {len(unique_imports)}\n{('Modules' if language == 'Python' else 'Packages')}:\n" + "\n".join(unique_imports) if unique_imports else f"Total {('modules' if language == 'Python' else 'packages')}: {len(unique_imports)}\nNo {('modules' if language == 'Python' else 'packages')} found."
        else:
            content = str(len(unique_imports))
        return {"type": "info", "content": content}
    
    # 8. List modules/packages
    if (any(word in q for word in ['name', 'list', 'show', 'what', 'which', 'all']) and any(word in q for word in ['library', 'libraries', 'module', 'modules', 'package', 'packages'])) and not any(word in q for word in ['how many', 'count', 'number of']):
        logger.debug("Matched library list query")
        imports = [i for data in analysis.values() for i in data.get("imports", [])]
        unique_imports = sorted(set(imports))
        content = f"{('Modules' if language == 'Python' else 'Packages')}: " + ", ".join(unique_imports) if unique_imports else f"No {('modules' if language == 'Python' else 'packages')} found."
        return {"type": "info", "content": content}
    
    # 9. Count functions/methods
    if any(word in q for word in ['how many', 'count', 'number of']) and any(word in q for word in ['function', 'functions', 'method', 'methods']):
        logger.debug("Matched function/method count query")
        if language == "Python":
            count = sum(len(data.get("functions", [])) + len(data.get("methods", [])) for data in analysis.values())
            if any(word in q for word in ['name them', 'present in project', 'list', 'show', 'what', 'which', 'all']):
                functions = [f for data in analysis.values() for f in data.get("functions", [])]
                methods = [m for data in analysis.values() for m in data.get("methods", [])]
                content = f"Total functions/methods: {count}\n"
                if functions:
                    content += "Functions: " + ", ".join(functions) + "\n"
                if methods:
                    content += "Methods: " + ", ".join(methods)
                if not (functions or methods):
                    content += "No functions or methods found."
            else:
                content = str(count)
        else:
            count = sum(len(v.get("methods", [])) for v in analysis.values())
            if any(word in q for word in ['name them', 'present in project', 'list', 'show', 'what', 'which', 'all']):
                methods = [m["name"] if isinstance(m, dict) else m for v in analysis.values() for m in v.get("methods", [])]
                content = f"Total methods: {count}\nMethods: " + ", ".join(methods) if methods else f"Total methods: {count}\nNo methods found."
            else:
                content = str(count)
        return {"type": "info", "content": content}
    
    # 10. List functions/methods
    if (any(word in q for word in ['name', 'list', 'show', 'what', 'which', 'all']) and any(word in q for word in ['function', 'functions', 'method', 'methods']) or q in ["methods", "functions"]) and not any(word in q for word in ['how many', 'count', 'number of']):
        logger.debug("Matched function/method list query")
        if language == "Python":
            functions = [f for data in analysis.values() for f in data.get("functions", [])]
            methods = [m for data in analysis.values() for m in data.get("methods", [])]
            content = f"Total functions: {len(functions)}\n"
            if functions:
                content += "Functions: " + ", ".join(functions) + "\n"
            content += f"Total methods: {len(methods)}\n"
            if methods:
                content += "Methods: " + ", ".join(methods)
            if not (functions or methods):
                content += "No functions or methods found."
            return {"type": "info", "content": content}
        else:
            methods = [m["name"] if isinstance(m, dict) else m for v in analysis.values() for m in v.get("methods", [])]
            content = f"Total methods: {len(methods)}\n" + ("Methods: " + ", ".join(methods) if methods else "No methods found.")
            return {"type": "info", "content": content}
    
    # 11. Count global variables (Python only)
    if language == "Python" and any(word in q for word in ['how many', 'count', 'number of']) and any(word in q for word in ['global', 'globals', 'variable', 'variables']):
        logger.debug("Matched global variable count query")
        count = sum(len(data.get("global_vars", [])) for data in analysis.values())
        if any(word in q for word in ['name them', 'present in project', 'list', 'show', 'what', 'which', 'all']):
            global_vars = [g for data in analysis.values() for g in data.get("global_vars", [])]
            content = f"Total global variables: {count}\nGlobal Variables: " + ", ".join(global_vars) if global_vars else f"Total global variables: {count}\nNo global variables found."
        else:
            content = str(count)
        return {"type": "info", "content": content}
    
    # 12. List global variables (Python only)
    if language == "Python" and any(word in q for word in ['name', 'list', 'show', 'what', 'which', 'all']) and any(word in q for word in ['global', 'globals', 'variable', 'variables']) and not any(word in q for word in ['how many', 'count', 'number of']):
        logger.debug("Matched global variable list query")
        global_vars = [g for data in analysis.values() for g in data.get("global_vars", [])]
        content = "Global Variables: " + ", ".join(global_vars) if global_vars else "No global variables found."
        return {"type": "info", "content": content}
    
    # 13. Count errors
    if any(word in q for word in ['how many', 'count', 'number of']) and any(word in q for word in ['error', 'errors', 'bug', 'bugs', 'issue', 'issues']):
        logger.debug("Matched error count query")
        count = sum(len(data.get("errors", [])) for data in analysis.values())
        if any(word in q for word in ['name them', 'present in project', 'list', 'show', 'what', 'which', 'all']):
            errors = [e for data in analysis.values() for e in data.get("errors", [])]
            content = [f"Total errors: {count}"]
            for error in errors:
                file_path = next(k for k, v in analysis.items() if error in v.get("errors", []))
                content.append(
                    f"- **File**: {file_path}\n"
                    f"  **Type**: {error['type']}\n"
                    f"  **Line**: {error['line']}\n"
                    f"  **Message**: {error['message']}"
                )
            content = "\n".join(content) if errors else f"Total errors: {count}\nNo errors found."
        else:
            content = str(count)
        return {"type": "info", "content": content}
    
    # 14. General project explanation
    if any(word in q for word in ['project', 'summary']) or q in ["explain", "what code describes", "describe code", "code explanation"]:
        logger.debug("Matched project explanation query")
        if language == "Python":
            base_explanation = explain_python_code(project_path)
            purpose = "This Python project is likely a code analysis tool or game."
        else:
            base_explanation = explain_java_code(project_path)
            purpose = "This Java project is likely a management system."
        prompt = (
            f"{context}\n\nStructural analysis:\n{base_explanation}\n\n"
            f"Query: {query}\n\n"
            f"Provide a clear, concise explanation of the project's functionality and purpose based strictly on the provided context and analysis. "
            f"Include key classes and their roles if available."
        )
        response = query_ollama(prompt)
        return {"type": "project_explanation", "content": f"{purpose}\n\n{response}"}
    
    # 15. Show extracted elements
    if "show extracted elements" in q or "extracted elements" in q:
        logger.debug("Matched extracted elements query")
        return {"type": "json", "content": analysis}
    
    # Fallback to Ollama
    logger.debug("Falling back to Ollama for unmatched query")
    prompt = (
        f"{context}\n\nQuery: {query}\n\n"
        f"Answer the query based strictly on the project context. "
        f"If it’s about code structure, summarize classes, methods, or imports. If unclear, ask for clarification."
    )
    response = query_ollama(prompt)
    return {"type": "info", "content": f"Ollama Response: {response}"}

language = st.selectbox("Select Language", ["Python", "Java"])
uploaded_file = st.file_uploader("Upload a ZIP file containing your project", type=["zip"], key="zip_uploader")

# Handle ZIP file upload (mandatory)
project_path = None
temp_dir = None
if uploaded_file is None:
    st.error("Please upload a ZIP file containing your project.")
else:
    try:
        temp_dir = tempfile.mkdtemp()
        logger.debug(f"Created temporary directory: {temp_dir}")
        zip_path = os.path.join(temp_dir, uploaded_file.name)
        with open(zip_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
        logger.debug(f"Extracted ZIP file to: {temp_dir}")
        
        # Recursively find .py or .java files, excluding macOS metadata
        code_files = []
        for root, _, files in os.walk(temp_dir):
            if '__MACOSX' not in root:
                for f in files:
                    if f.endswith(('.py', '.java')) and not f.startswith('._'):
                        code_files.append(os.path.join(root, f))
        
        if not code_files:
            st.error("No valid .py or .java files found in the ZIP. Check the file structure.")
            project_path = None
        else:
            project_path = temp_dir
            logger.debug(f"Found code files: {code_files}")
            st.success(f"ZIP file uploaded and extracted. Found {len(code_files)} code files.")
    except Exception as e:
        logger.error(f"Error processing ZIP file: {str(e)}")
        st.error(f"Error processing ZIP file: {str(e)}")
        project_path = None

if project_path and os.path.exists(project_path):
    # Analyze the project
    logger.debug(f"Analyzing project: {project_path} with language {language}")
    analysis = analyze_python_project(project_path) if language == "Python" else analyze_java_project(project_path)

    if not analysis or all(not v for v in analysis.values()):
        logger.error(f"Analysis failed for {project_path}: analysis is {analysis}")
        st.error("Analysis failed. Ensure the ZIP contains valid .py or .java files.")
        analysis = {'__global__': {
            'classes': [], 'functions': [], 'methods': [], 'imports': [], 'errors': [{
                'type': 'AnalysisError', 'line': 1, 'message': 'No valid code files processed.',
                'fix': 'Check ZIP contents for valid code files.', 'code_snippet': '', 'fixed_code': ''
            }], 'chunks': []
        }}
    else:
        logger.debug(f"Analysis result: {list(analysis.keys())}")
        
        # Display summary table
        st.subheader("📊 Project Summary")
        summary_data = {
            'File': [],
            'Classes': [],
            'Functions/Methods': [],
            'Global Vars': [],
            'Imports': [],
            'Errors': [],
            'Chunks': []
        }
        for file_path, data in analysis.items():
            if file_path != '__global__':
                summary_data['File'].append(file_path)
                summary_data['Classes'].append(len(data.get('classes', [])))
                summary_data['Functions/Methods'].append(len(data.get('functions', [])) + len(data.get('methods', [])))
                summary_data['Global Vars'].append(len(data.get('global_vars', [])) if language == "Python" else 0)
                summary_data['Imports'].append(len(data.get('imports', [])))
                summary_data['Errors'].append(len(data.get('errors', [])))
                summary_data['Chunks'].append(len(data.get('chunks', [])))
        if not summary_data['File']:
            st.warning("No valid code files were processed. Check the ZIP file contents.")
        else:
            st.dataframe(pd.DataFrame(summary_data))

        query = st.text_input("Ask a question (e.g., 'find similar code', 'classes', 'show methods', 'explain class [ClassName]', 'check errors'):")

        if query:
            response = parse_query(query, analysis, language, python_collection, java_collection)
            if response["type"] == "class_details":
                st.subheader(f"📝 Class Details")
                st.markdown(response["content"])
            elif response["type"] == "similar_code":
                st.subheader("🔍 Similar Code Chunks")
                st.markdown(response["content"])
            elif response["type"] == "errors":
                st.subheader("🛑 Detected Errors")
                st.markdown(response["content"])
            elif response["type"] == "info":
                st.write(response["content"])
            elif response["type"] == "project_explanation":
                st.subheader("📝 Project Explanation")
                st.markdown(response["content"])
            elif response["type"] == "json":
                st.subheader("📋 Extracted Elements")
                st.json(response["content"])
            else:
                st.error(response["content"])

# Cleanup temporary directory
if temp_dir and os.path.exists(temp_dir):
    try:
        shutil.rmtree(temp_dir)
        logger.debug(f"Cleaned up temporary directory: {temp_dir}")
    except Exception as e:
        logger.error(f"Error cleaning up temporary directory {temp_dir}: {str(e)}")
