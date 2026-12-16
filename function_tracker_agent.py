"""
Function Tracker Agent for CRAFT Project
Tracks function inputs, outputs, and relationships to ensure future changes maintain underlying functionality
"""

import ast
import inspect
import json
import os
import sys
from typing import Dict, List, Any, Callable, Optional
from datetime import datetime
import traceback


class FunctionTracker:
    """Tracks function definitions, calls, inputs, outputs, and relationships"""
    
    def __init__(self, project_root: str):
        self.project_root = project_root
        self.functions_db = {}
        self.calls_db = {}
        self.relationships = {}
        self.tracked_modules = set()
        
    def track_function(self, func: Callable, module_name: str) -> Dict[str, Any]:
        """Extract and store function metadata"""
        try:
            sig = inspect.signature(func)
            source = inspect.getsource(func)
            
            func_info = {
                'name': func.__name__,
                'module': module_name,
                'signature': str(sig),
                'parameters': [
                    {
                        'name': param.name,
                        'kind': str(param.kind),
                        'default': repr(param.default) if param.default != inspect.Parameter.empty else None,
                        'annotation': str(param.annotation) if param.annotation != inspect.Parameter.empty else None
                    }
                    for param in sig.parameters.values()
                ],
                'return_annotation': str(sig.return_annotation) if sig.return_annotation != inspect.Signature.empty else None,
                'source_lines': inspect.getsourcelines(func)[1],
                'source_file': inspect.getfile(func),
                'docstring': inspect.getdoc(func),
                'tracked_at': datetime.now().isoformat()
            }
            
            key = f"{module_name}.{func.__name__}"
            self.functions_db[key] = func_info
            return func_info
            
        except Exception as e:
            print(f"Error tracking function {func.__name__}: {e}")
            return {}
    
    def track_module(self, module_path: str) -> Dict[str, Any]:
        """Track all functions in a module"""
        try:
            # Convert file path to module name
            rel_path = os.path.relpath(module_path, self.project_root)
            module_name = rel_path.replace('/', '.').replace('\\\\', '.').replace('.py', '')
            
            # Import the module
            sys.path.insert(0, self.project_root)
            module = __import__(module_name, fromlist=[''])
            
            # Track all functions in the module
            tracked_funcs = {}
            for name in dir(module):
                obj = getattr(module, name)
                if inspect.isfunction(obj) and obj.__module__ == module_name:
                    func_info = self.track_function(obj, module_name)
                    tracked_funcs[name] = func_info
                    
            self.tracked_modules.add(module_name)
            return tracked_funcs
            
        except Exception as e:
            print(f"Error tracking module {module_path}: {e}")
            traceback.print_exc()
            return {}
    
    def analyze_function_calls(self, module_path: str) -> Dict[str, List[str]]:
        """Analyze function calls within a module"""
        try:
            with open(module_path, 'r') as f:
                source = f.read()
            
            tree = ast.parse(source)
            calls = {}
            
            class CallVisitor(ast.NodeVisitor):
                def __init__(self):
                    self.current_function = None
                
                def visit_FunctionDef(self, node):
                    self.current_function = node.name
                    self.generic_visit(node)
                
                def visit_Call(self, node):
                    if self.current_function:
                        if isinstance(node.func, ast.Name):
                            func_name = node.func.id
                        elif isinstance(node.func, ast.Attribute):
                            func_name = node.func.attr
                        else:
                            func_name = str(node.func)
                            
                        if self.current_function not in calls:
                            calls[self.current_function] = []
                        calls[self.current_function].append(func_name)
                    self.generic_visit(node)
            
            visitor = CallVisitor()
            visitor.visit(tree)
            return calls
            
        except Exception as e:
            print(f"Error analyzing calls in {module_path}: {e}")
            return {}
    
    def build_relationship_map(self) -> Dict[str, Any]:
        """Build a map of function relationships"""
        relationships = {
            'functions': self.functions_db,
            'calls': {},
            'dependencies': {}
        }
        
        # For each tracked module, analyze calls
        for module_name in self.tracked_modules:
            # Find the actual file path
            module_file = None
            for func_key, func_info in self.functions_db.items():
                if func_info['module'] == module_name:
                    module_file = func_info['source_file']
                    break
            
            if module_file and os.path.exists(module_file):
                calls = self.analyze_function_calls(module_file)
                relationships['calls'][module_name] = calls
                
                # Build reverse dependencies
                for caller, callees in calls.items():
                    for callee in callees:
                        if callee not in relationships['dependencies']:
                            relationships['dependencies'][callee] = []
                        relationships['dependencies'][callee].append(f"{module_name}.{caller}")
        
        return relationships
    
    def save_tracking_data(self, output_file: str = "function_tracking.json"):
        """Save tracking data to JSON file"""
        data = {
            'timestamp': datetime.now().isoformat(),
            'project_root': self.project_root,
            'tracked_modules': list(self.tracked_modules),
            'functions': self.functions_db,
            'relationships': self.build_relationship_map()
        }
        
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Function tracking data saved to {output_file}")
    
    def load_tracking_data(self, input_file: str = "function_tracking.json"):
        """Load tracking data from JSON file"""
        try:
            with open(input_file, 'r') as f:
                data = json.load(f)
            
            self.functions_db = data.get('functions', {})
            self.tracked_modules = set(data.get('tracked_modules', []))
            print(f"Loaded tracking data from {input_file}")
            return data
        except FileNotFoundError:
            print(f"Tracking file {input_file} not found")
            return {}
        except Exception as e:
            print(f"Error loading tracking data: {e}")
            return {}
    
    def check_function_signature_changes(self, old_data: Dict, new_data: Dict) -> List[Dict]:
        """Check for changes in function signatures between two tracking datasets"""
        changes = []
        
        old_functions = old_data.get('functions', {})
        new_functions = new_data.get('functions', {})
        
        # Check for removed functions
        for func_key in old_functions:
            if func_key not in new_functions:
                changes.append({
                    'type': 'function_removed',
                    'function': func_key,
                    'details': f"Function {func_key} was removed"
                })
        
        # Check for added functions
        for func_key in new_functions:
            if func_key not in old_functions:
                changes.append({
                    'type': 'function_added',
                    'function': func_key,
                    'details': f"Function {func_key} was added"
                })
        
        # Check for signature changes
        for func_key in old_functions:
            if func_key in new_functions:
                old_func = old_functions[func_key]
                new_func = new_functions[func_key]
                
                # Compare signatures
                if old_func.get('signature') != new_func.get('signature'):
                    changes.append({
                        'type': 'signature_changed',
                        'function': func_key,
                        'old_signature': old_func.get('signature'),
                        'new_signature': new_func.get('signature'),
                        'details': f"Signature changed for {func_key}"
                    })
                
                # Compare parameters
                old_params = {p['name']: p for p in old_func.get('parameters', [])}
                new_params = {p['name']: p for p in new_func.get('parameters', [])}
                
                # Check for removed parameters
                for param_name in old_params:
                    if param_name not in new_params:
                        changes.append({
                            'type': 'parameter_removed',
                            'function': func_key,
                            'parameter': param_name,
                            'details': f"Parameter {param_name} removed from {func_key}"
                        })
                
                # Check for added parameters
                for param_name in new_params:
                    if param_name not in old_params:
                        changes.append({
                            'type': 'parameter_added',
                            'function': func_key,
                            'parameter': param_name,
                            'details': f"Parameter {param_name} added to {func_key}"
                        })
                
                # Check for parameter type changes
                for param_name in old_params:
                    if param_name in new_params:
                        old_param = old_params[param_name]
                        new_param = new_params[param_name]
                        
                        if old_param.get('annotation') != new_param.get('annotation'):
                            changes.append({
                                'type': 'parameter_annotation_changed',
                                'function': func_key,
                                'parameter': param_name,
                                'old_annotation': old_param.get('annotation'),
                                'new_annotation': new_param.get('annotation'),
                                'details': f"Parameter {param_name} annotation changed in {func_key}"
                            })
        
        return changes
    
    def generate_report(self, output_file: str = "function_tracking_report.md"):
        """Generate a human-readable report of tracked functions"""
        relationships = self.build_relationship_map()
        
        with open(output_file, 'w') as f:
            f.write("# Function Tracking Report\n\n")
            f.write(f"Generated at: {datetime.now().isoformat()}\n")
            f.write(f"Project Root: {self.project_root}\n")
            f.write(f"Tracked Modules: {', '.join(self.tracked_modules)}\n\n")
            
            f.write("## Functions Tracked\n\n")
            for func_key, func_info in self.functions_db.items():
                f.write(f"### {func_key}\n")
                f.write(f"- **Module**: {func_info['module']}\n")
                f.write(f"- **Signature**: {func_info['signature']}\n")
                f.write(f"- **Return Annotation**: {func_info['return_annotation']}\n")
                f.write(f"- **Source File**: {func_info['source_file']}:{func_info['source_lines']}\n")
                if func_info['docstring']:
                    f.write(f"- **Docstring**: {func_info['docstring'].split(chr(10))[0][:100]}...\n")
                f.write("\n")
            
            f.write("## Function Calls\n\n")
            for module_name, calls in relationships.get('calls', {}).items():
                f.write(f"### Module: {module_name}\n")
                for caller, callees in calls.items():
                    if callees:  # Only show if there are calls
                        f.write(f"- `{caller}` calls: {', '.join(set(callees))}\n")
                f.write("\n")
            
            f.write("## Dependencies\n\n")
            for func_key, dependents in relationships.get('dependencies', {}).items():
                if dependents:  # Only show if there are dependents
                    f.write(f"- `{func_key}` is used by: {', '.join(set(dependents))}\n")
        
        print(f"Function tracking report generated: {output_file}")


def main():
    """Main function to run the function tracker"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Track functions in the CRAFT project")
    parser.add_argument("--project-root", default=".", help="Root directory of the project")
    parser.add_argument("--modules", nargs="+", help="Specific modules to track (default: all .py files)")
    parser.add_argument("--output", default="function_tracking.json", help="Output file for tracking data")
    parser.add_argument("--report", action="store_true", help="Generate a human-readable report")
    parser.add_argument("--load", help="Load previous tracking data for comparison")
    
    args = parser.parse_args()
    
    tracker = FunctionTracker(args.project_root)
    
    # If specific modules are provided, track only those
    if args.modules:
        for module in args.modules:
            module_path = os.path.join(args.project_root, module.replace('.', '/') + '.py')
            if os.path.exists(module_path):
                tracker.track_module(module_path)
            else:
                print(f"Warning: Module {module} not found at {module_path}")
    else:
        # Track all Python files in the project, excluding venv and test directories
        for root, dirs, files in os.walk(args.project_root):
            # Skip __pycache__, venv, and other hidden directories
            dirs[:] = [d for d in dirs if not d.startswith('_') and not d.startswith('.') and d != 'venv' and d != '__pycache__']
            
            for file in files:
                if file.endswith('.py') and not file.startswith('_') and 'test' not in file.lower():
                    module_path = os.path.join(root, file)
                    tracker.track_module(module_path)
    
    # Save tracking data
    tracker.save_tracking_data(args.output)
    
    # Generate report if requested
    if args.report:
        tracker.generate_report()
    
    # Compare with previous data if requested
    if args.load:
        old_data = tracker.load_tracking_data(args.load)
        if old_data:
            # Get current data
            current_data = {
                'functions': tracker.functions_db,
                'tracked_modules': list(tracker.tracked_modules)
            }
            
            changes = tracker.check_function_signature_changes(old_data, current_data)
            
            if changes:
                print(f"\nFound {len(changes)} changes:")
                for change in changes:
                    print(f"- {change['type']}: {change.get('details', '')}")
            else:
                print("\nNo changes detected in function signatures.")


if __name__ == "__main__":
    main()